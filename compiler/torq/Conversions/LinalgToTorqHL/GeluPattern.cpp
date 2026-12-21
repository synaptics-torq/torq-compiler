// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Conversions/LinalgToTorqHL/Patterns.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/TorqMatcherBase.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/Debug.h"

#include <cmath>

#define DEBUG_TYPE "linalg-torq-gelu"

namespace mlir::syna::torq {

namespace {

// The model stores the constants in bf16 (e.g. 1.41406 for sqrt(2)): accept a 1% error
static bool isNear(double value, double expected) {
    return std::abs(value - expected) <= 0.01 * std::abs(expected);
}

static bool isConstantNear(linalg::GenericOp op, Value value, double expected) {
    auto constant = traceToConstFloat(op, value, SplatPolicy::Any);
    return constant && isNear(constant->convertToDouble(), expected);
}

// The input of the body, in bf16 or extended to f32
static bool isGeluInput(linalg::GenericOp op, Value value) {
    if (auto extf = value.getDefiningOp<arith::ExtFOp>()) {
        value = extf.getIn();
    }
    return value == op.getBody()->getArgument(0);
}

// The factors of a product, e.g. x, 0.5 and y for (x * 0.5) * y
static void collectFactors(Value value, SmallVector<Value> &factors) {
    if (auto mulf = value.getDefiningOp<arith::MulFOp>()) {
        collectFactors(mulf.getLhs(), factors);
        collectFactors(mulf.getRhs(), factors);
        return;
    }
    factors.push_back(value);
}

// True if `value` is 1 + erf(x / sqrt(2)), the erf argument being x / sqrt(2) or x * (1 / sqrt(2))
static bool isOnePlusErf(linalg::GenericOp op, Value value) {
    auto addf = value.getDefiningOp<arith::AddFOp>();
    if (!addf) {
        return false;
    }
    Value term = addf.getLhs(), one = addf.getRhs();
    if (!term.getDefiningOp<math::ErfOp>()) {
        std::swap(term, one);
    }
    auto erf = term.getDefiningOp<math::ErfOp>();
    if (!erf || !isConstantNear(op, one, 1.0)) {
        return false;
    }
    Value z = erf.getOperand();
    if (auto divf = z.getDefiningOp<arith::DivFOp>()) {
        return isGeluInput(op, divf.getLhs()) && isConstantNear(op, divf.getRhs(), M_SQRT2);
    }
    auto mulf = z.getDefiningOp<arith::MulFOp>();
    if (!mulf) {
        return false;
    }
    Value x = mulf.getLhs(), scale = mulf.getRhs();
    if (!isGeluInput(op, x)) {
        std::swap(x, scale);
    }
    return isGeluInput(op, x) && isConstantNear(op, scale, M_SQRT1_2);
}

// The exact GELU, x * 0.5 * (1 + erf(x / sqrt(2))), with the products in any order. The body
// computes in bf16, or in f32 between an extf of the input and a truncf of the result: the
// forms torch-mlir lowers an ONNX Gelu with approximate = "none" to, for an f32 model with
// --torq-convert-dtypes and for a bf16 model.
static bool isExactGeluBody(linalg::GenericOp op) {
    if (op.getNumDpsInputs() != 1 || op.getNumResults() != 1 ||
        op.getNumParallelLoops() != op.getNumLoops() ||
        !op.getBody()->getArgument(0).getType().isBF16() ||
        !getElementTypeOrSelf(op.getResult(0).getType()).isBF16() ||
        !llvm::all_of(op.getIndexingMapsArray(), [](AffineMap map) { return map.isIdentity(); })) {
        return false;
    }
    Value result = cast<linalg::YieldOp>(op.getBody()->getTerminator()).getOperand(0);
    if (auto truncf = result.getDefiningOp<arith::TruncFOp>()) {
        result = truncf.getIn();
    }
    SmallVector<Value> factors;
    collectFactors(result, factors);
    if (factors.size() != 3) {
        return false;
    }
    // x, 0.5 and 1 + erf(x / sqrt(2)), in any order
    bool hasInput = false, hasHalf = false, hasErf = false;
    for (Value factor : factors) {
        if (!hasInput && isGeluInput(op, factor)) {
            hasInput = true;
        }
        else if (!hasHalf && isConstantNear(op, factor, 0.5)) {
            hasHalf = true;
        }
        else if (!hasErf && isOnePlusErf(op, factor)) {
            hasErf = true;
        }
        else {
            return false;
        }
    }
    return true;
}

class GeluOpPattern : public OpRewritePattern<linalg::GenericOp> {
  public:
    GeluOpPattern(MLIRContext *context)
        : OpRewritePattern<linalg::GenericOp>(context, /*benefit=*/0) {
        setDebugName("GeluOpPattern");
    }

    LogicalResult
    matchAndRewrite(linalg::GenericOp srcOp, PatternRewriter &rewriter) const override {
        auto isBF16 = [](Type t) { return t.isBF16(); };
        // GELU body: yield(mul(mul(add(tanh(...), _), mul(add(mul(pow(x,3), _), x), _)), _))
        TorqStructuredOpMatcher<> bf16Matcher;
        bf16Matcher.numInputs(1)
            .numOutputs(1)
            .inputElementType(0, isBF16)
            .yieldChain<
                arith::MulFOp, arith::MulFOp, arith::AddFOp, math::TanhOp, arith::MulFOp,
                arith::AddFOp, arith::MulFOp, math::FPowIOp>();
        TorqStructuredOpMatcher<> f32Matcher;
        f32Matcher.numInputs(1)
            .numOutputs(1)
            .inputElementType(0, isBF16)
            .yieldChain<
                arith::TruncFOp, arith::MulFOp, arith::MulFOp, arith::AddFOp, math::TanhOp,
                arith::MulFOp, arith::AddFOp, arith::MulFOp, math::FPowIOp>();
        // The exact GELU takes the tables of the tanh one: the two differ by at most 4.7e-4 (at
        // x = 2.7, where a bf16 step is 0.016)
        if (!bf16Matcher.match(srcOp) && !f32Matcher.match(srcOp) && !isExactGeluBody(srcOp)) {
            return rewriter.notifyMatchFailure(srcOp, "not a GELU pattern");
        }

        auto input = srcOp.getInputs()[0];
        // The result type, not the input's: the tile-fit probe can give the input an LRAM encoding
        auto bf16TType = cast<RankedTensorType>(srcOp->getResultTypes()[0]);
        auto i16TType = RankedTensorType::get(bf16TType.getShape(), rewriter.getIntegerType(16));
        auto rank = bf16TType.getRank();

        auto fpConst = [&](float fp) {
            return arith::ConstantOp::create(
                rewriter, input.getLoc(), rewriter.getFloatAttr(rewriter.getBF16Type(), fp)
            );
        };
        auto i16Bitcast = [&](Value x) { return makeBitcast(srcOp, rewriter, i16TType, x); };
        auto bf16Bitcast = [&](Value x) { return makeBitcast(srcOp, rewriter, bf16TType, x); };
        auto fillScalar = [&](Value scalar) {
            auto emptyTensor =
                tensor::EmptyOp::create(rewriter, srcOp.getLoc(), bf16TType, ValueRange{});
            return linalg::FillOp::create(
                       rewriter, srcOp.getLoc(), ValueRange{scalar}, ValueRange{emptyTensor}
            )
                .getResult(0);
        };
        auto gt = [&](Value tensor, Value scalar) {
            auto expanded = fillScalar(scalar);
            return makeElementWiseBinary(
                srcOp, rewriter, tensor, expanded, torq_hl::ElementwiseOpEnum::GREATER
            );
        };
        auto max = [&](Value x, Value y) {
            return makeElementWiseBinary(
                srcOp, rewriter, x, y, torq_hl::ElementwiseOpEnum::MAXIMUM
            );
        };
        auto select = [&](Value b, Value ifTrue, Value ifFalse) {
            return makeSelect(srcOp, rewriter, b, ifTrue, ifFalse);
        };
        auto mul = [&](Value scalar, Value tensor) {
            return linalg::GenericOp::create(
                       rewriter, srcOp.getLoc(), TypeRange{bf16TType}, ValueRange{tensor},
                       ValueRange{tensor::EmptyOp::create(
                           rewriter, srcOp.getLoc(), bf16TType, ValueRange{}
                       )},
                       SmallVector<AffineMap>{2, rewriter.getMultiDimIdentityMap(rank)},
                       SmallVector<utils::IteratorType>(rank, utils::IteratorType::parallel),
                       [&](OpBuilder &b, Location l, ValueRange args) {
                           linalg::YieldOp::create(
                               b, l, ValueRange{arith::MulFOp::create(b, l, scalar, args[0])}
                           );
                       }
            ).getResult(0);
        };

        auto smallPosCutoff = fpConst(0.0030975342);
        auto largePosCutoff = fpConst(2.7343750000);
        auto farNegCutoff = fpConst(-5.03125);

        auto x = i16Bitcast(input);

        auto geluNegative = bf16Bitcast(makeScaledLut(
            srcOp, rewriter, x, 15918, 16, -32768, -32768,
            SmallVector<int32_t>{
                685697,    751241,    685714,    620187,    751267,    620205,    554678,
                685758,    751302,    620240,    751320,    620257,    685802,    685811,
                554752,    751368,    685841,    816921,    751394,    685867,    554805,
                685885,    554822,    554831,    751447,    620384,    751464,    685937,
                685946,    751487,    554888,    554897,    751512,    685986,    751530,
                686003,    620476,    751557,    620494,    554967,    751582,    686056,
                161779,    686069,    620542,    686087,    620560,    555033,    751648,
                686122,    620595,    686139,    620612,    686157,    30807,     555099,
                751714,    751723,    620661,    751741,    620678,    555151,    620696,
                555169,    751784,    686253,    620727,    751807,    620744,    555217,
                751833,    817377,    620779,    751859,    620801,    1341707,   686362,
                686367,    751912,    686384,    620857,    751937,    686411,    555348,
                686428,    31078,     555371,    883057,    620923,    752003,    686477,
                817557,    752030,    555427,    620972,    752052,    686525,    752069,
                752078,    227801,    752092,    621029,    621038,    752118,    817662,
                621064,    686604,    686613,    555551,    621095,    555568,    162364,
                686653,    817733,    686670,    621143,    555617,    31338,     555630,
                752245,    686719,    621192,    752272,    621205,    555678,    621223,
                555696,    752311,    686780,    621254,    752334,    621271,    555744,
                686820,    1407724,   621314,    1276684,   621344,    555817,    752429,
                555831,    752447,    686919,    621388,    752469,    883549,    555879,
                31601,     686964,    555902,    686981,    621450,    752530,    687004,
                228262,    752553,    555954,    621499,    752575,    818119,    752592,
                162779,    687070,    752615,    621552,    556021,    752636,    162825,
                621579,    687123,    228381,    556065,    621610,    425012,    752694,
                687167,    162891,    687181,    621654,    556123,    621667,    425070,
                752752,    883832,    162948,    752774,    752783,    556181,    621725,
                294054,    752809,    687283,    621752,    752832,    621769,    687318,
                1015012,   752883,    621825,    1277194,   1342743,   1342757,   32054,
                556345,    490819,    687430,    163154,    752979,    163166,    687457,
                32108,     556399,    294264,    687483,    687488,    753033,    687502,
                228760,    753051,    32165,     490922,    753069,    163257,    753082,
                687551,    687560,    753101,    32215,     425436,    753118,    687587,
                687596,    687601,    228859,    818686,    622083,    294412,    163348,
                687637,    622106,    163364,    228904,    556588,    622128,    294458,
                163393,    884289,    622151,    753227,    228949,    687705,    622174,
                556643,    753254,    1277544,   687736,    753281,    622222,    556695,
                1015457,   687788,    622261,    753341,    622283,    556756,    687836,
                687845,    753390,    687862,    1343227,   753420,    884500,    556830,
                687910,    556848,    294713,    687932,    622401,    753477,    163660,
                229201,    32598,     32602,     32606,     163681,    163685,    163689,
                687975,    622444,    32626,     32631,     32635,     163710,    163714,
                819071,    163718,    229258,    753545,    622478,    360339,    163735,
                163739,    622489,    163743,    229283,    819106,    32680,     425897,
                753575,    163759,    163763,    229299,    229303,    32696,     32701,
                294849,    753600,    163784,    163788,    229328,    229332,    557012,
                491482,    688089,    163809,    163813,    622563,    229353,    688104,
                32750,     32754,     163825,    163829,    163829,    163829,    229369,
                32762,     32762,     294906,    163837,    163837,    163837,    163837,
                229373,    32766,     32766,     32766,     163837,    163837,    163837,
                163837,    -425985,   32762,     32762,     32762,     -491523,   163829,
                163829,    -491528,   229361,    32754,     32750,     32750,     163817,
                163817,    163813,    163813,    229345,    32738,     32734,     -294946,
                163800,    163796,    -491561,   229328,    -491570,   -557110,   -491583,
                -622659,   -360526,   -426066,   -491610,   -360547,   -491623,   -557168,
                -491641,   -557185,   -360588,   -426132,   -491676,   -360613,   229201,
                -1147057,  -622782,   -884942,   -1081565,  -1016047,  -1147136,  -1016087,
                -1147175,  -885049,   -1081674,  -885086,   -885103,   -1016192,  -1147280,
                -1016227,  -1671602,  -1016266,  -754139,   -885226,   -885243,   -1016332,
                -1147420,  -1081902,  -1147455,  -688721,   -1081951,  -885361,   -885375,
                -885392,   -492195,   -1082030,  -1082043,  -1671884,  -1868519,  -1671941,
                -1475365,  -1540926,  -1606488,  -1672050,  -1672076,  -1672102,  -1344449,
                -1672151,  -3245041,  -2851875,  -2786383,  -2655355,  -2852002,  -2589898,
                -4621569,  -4425033,  -3769743,  -3769803,  -3442186,  -3769917,  -3376755,
                -2852520,  -4228814,  -5670675,  -4491116,  -4556726,  -3835903,  -3967040,
                -3377278,  -3311799,  -6129884,  -5605696,  -5015962,  -4950505,  -5147187,
                -4557435,  -4033214,  -5737206,  -6064983,  -5540795,  -5082132,  -5082211,
                -4426928,  -3902707,  -6851913,  -6327734,  -5606939,  -5017207,  -4427464,
                -6721285,  -7311220,  -6787047,  -6393932,  -5410985,  -5542137,  -7704925,
                -7180761,  -6656585,  -6132396,  -5149445,  -9212772,  -7967724,  -6722663,
                -5674194,  -7836959,  -9016738,  -7771694,  -6854309,  -12556041, -16422912,
                -18323672, -16292361, -15506172, -18979850, -16555292, -20094521, -20750150,
                -17604744, -20619692, -10265379, -21275749, -27501815, 612510,    -72918742,
                32768
            },
            15406, 8, -17309, -32768
        ));

        auto geluPositive = bf16Bitcast(makeScaledLut(
            srcOp, rewriter, x, 22048, 20, -32768, 15052,
            SmallVector<int32_t>{
                7307264,  7766108,  7766225,  7831876,  7635386,  7701038,  7701154,  7832342,
                7897994,  7701503,  7701619,  7636200,  7636316,  7636433,  7767620,  7767736,
                7833388,  7899041,  7702550,  7702666,  7768318,  166289,   7702967,  7899690,
                7637664,  7834388,  7900040,  7703549,  7769248,  7703829,  7835017,  7704062,
                7704178,  7769830,  7835482,  7901134,  7770178,  7442617,  7639340,  7836063,
                7770644,  7901831,  7639805,  7770993,  7836645,  7705690,  7967949,  7771458,
                7837110,  7640620,  7575200,  7640852,  7968646,  7837691,  7903343,  7641317,
                7772505,  7838157,  7969345,  7707318,  7707434,  7773086,  7838739,  7838854,
                7773435,  7708016,  7839203,  7904856,  7642829,  7774017,  7970740,  7839833,
                7839948,  237912,   7643527,  7512572,  7578224,  7906018,  7775063,  7971786,
                7775296,  7840948,  7972136,  7775645,  7775761,  7906949,  7644922,  7645039,
                7645155,  7776343,  7841994,  7973182,  7711156,  15116814, 7842508,  7777088,
                7711669,  7973927,  7842972,  7843088,  7646598,  7777786,  7777902,  7843554,
                7647063,  7647180,  7516225,  7778484,  7844135,  7778716,  7647762,  7778948,
                7779065,  7844717,  15053785, 7976068,  7779578,  7845229,  7648739,  7714391,
                7780043,  7845695,  7845811,  7649321,  7780508,  7452946,  7846229,  7911881,
                7715390,  7715506,  7650087,  7584668,  7650320,  7912578,  7716088,  7847275,
                7912928,  7913043,  7716553,  14335801, 7847904,  7716950,  7913672,  7717182,
                7848370,  7914022,  7717531,  7783183,  7652228,  7586809,  7652461,  15254718,
                7783812,  7980535,  7915116,  7718625,  7456599,  7784394,  7850046,  7719091,
                7915813,  14928271, 7588416,  7850675,  7523113,  7719836,  7719952,  7851139,
                7982329,  7720301,  7785953,  7786117,  7851769,  7917420,  7655395,  7655511,
                7786698,  7590160,  184694,   7721369,  7983627,  15061616, 7525159,  7656346,
                7721998,  7787650,  7918839,  7656811,  14734803, 7591556,  7853815,  7853930,
                7657440,  7657557,  7788744,  14997817, 7657953,  7723605,  7985864,  7789374,
                7855025,  7789654,  7789770,  7789886,  7921074,  7921190,  14605969, 7593792,
                7856051,  7856167,  7659676,  12640528, 7791028,  7856680,  7791261,  7791377,
                15590238, 7857192,  7857308,  7660818,  7792006,  15590878, 7857822,  7923473,
                7661448,  7792635,  7334048,  7858355,  256318,   4254061,  7793026,  14739906,
                7858794,  7662304,  7990098,  15395767, 7859307,  7597281,  7662933,  7794168,
                7859820,  7859936,  15134538, 7991287,  7729261,  7663842,  7664006,  7729658,
                7795309,  7664402,  7598983,  7730171,  7926941,  7795986,  7861638,  7927338,
                7927453,  7730963,  7796663,  7862315,  15333526, 7928130,  15006122, 7862876,
                7928528,  15465237, 7797736,  7666781,  7863551,  7732597,  7732761,  7667341,
                15531735, 7929764,  7667737,  196774,   7471316,  131381,   7536989,  131523,
                7340519,  131666,   7471728,  7668404,  7668520,  7734219,  7799871,  7931108,
                7669080,  7734780,  15402568, 7800596,  15533913, 7604269,  14944415, 7735620,
                7604713,  15403578, 7736064,  7932834,  14945288, 7474366,  15338777, 12586451,
                7736952,  14946023, 15142768, 7606325,  7606489,  14881086, 7803375,  7738004,
                15078151, 15078290, 14160970, 7869683,  15209821, 15537636, 14816928, 7804756,
                7608312,  6297708,  202957,   7346424,  7870777,  7608704,  7608773,  7412283,
                7805564,  7936705,  4201271,  203670,   7478209,  7609349,  7740489,  138467,
                7806257,  7806420,  7544442,  14819056, 7741377,  7807077,  7872776,  15081890,
                15082029, 15213284, 15147887, 15344678, 15148256, 7742899,  14689874, 15083229,
                15148949, 7743602,  15214854, 15477134, 15149642, 15280898, 15543226, 14888055,
                7810380,  15281637, 7745219,  14626650, 7614476,  7876688,  7680197,  7680265,
                7614846,  7614915,  7680567,  7746171,  7746287,  144269,   7877544,  7746588,
                7681122,  7746774,  144745,   7681423,  7878146,  7681608,  7616189,  7354164,
                7747445,  7747561,  7616606,  7813282,  15022351, 15219144, 14957232, 15416168,
                15088721, 15416585, 7683596,  15220397, 7815090,  15548493, 15614260, 14959134,
                15418070, 15418304, 7685335,  15418721, 15418954, 15419186, 7620598,  7555178,
                7751901,  7948624,  7817669,  7883321,  7752318,  7686899,  7621480,  7687132,
                7883855,  7687412,  7753063,  7818716,  7556690,  7753413,  7753529,  7819181,
                7884834,  7884949,  7622923,  7754111,  7819763,  15553081, 7754507,  7623552,
                7754740,  7885928,  7886044,  7689553,  7951859,  7755369,  7821020,  7624530,
                15226820, 15358124, 15358357, 15555244, 15227799, 15162544, 15359383, 15490734,
                7954349,  7626787,  7757975,  15032581, 7627183,  7758371,  7955094,  7758651,
                7824302,  7627812,  14836891, 7759164,  7824816,  15558147, 7628489,  7759677,
                15034274, 7628885,  7760073,  12609853, 7760353,  7760470,  7629515,  7695214,
                7957473,  7760982,  7826681,  7630191,  7630308,  7564888,  7761659,  7827311,
                7696356,  15495217, 7696636,  7827824,  7893476,  15299161, 7762684,  7631729,
                7828453,  14906448, 7566590,  7763313,  7828965,  15431331, 15497005, 7567362,
                7764085,  7829737,  7698782,  7895505,  7633479,  7830250,  7699295,  7699411,
                7765063,  7765179,  7830831,  7634341,  7699993,  7634573,  7831296,  8290164
            },
            13400, 8, 15179, -32768
        ));

        auto halfInput = mul(fpConst(0.5), input);
        auto neg = max(geluNegative, halfInput);
        auto isLarge = gt(input, largePosCutoff);
        auto isSmall = gt(input, smallPosCutoff);

        /// FIXME: This is a *temporary* workaround. Much like sigmoid, the underlying HW issue
        /// should be fixed.
        ///
        /// PyTorch tanh GELU is effectively zero in the far negative tail. The negative LUT is
        /// generated with that same zero tail, but the final 9.7 table bucket reached by bf16
        /// inputs below about -5.0625 can produce the GELU minimum on board/FPGA instead of the
        /// table endpoint. Clamp that tail explicitly before consuming the LUT result;
        /// the strict -5.03125 cutoff keeps the last non-endpoint bucket on the LUT path.
        auto isFarNegative = makeElementWiseBinary(
            srcOp, rewriter, fillScalar(farNegCutoff), input, torq_hl::ElementwiseOpEnum::GREATER
        );
        auto negativeZero = fillScalar(fpConst(-0.0f));
        auto negWithTailClamp = select(isFarNegative, negativeZero, neg);
        // Not makeSelect, which would give the result the type of `input`
        auto gelu =
            torq_hl::SelectOp::create(
                rewriter, srcOp.getLoc(), bf16TType, createInitTensor(srcOp, rewriter, bf16TType),
                isLarge, input, select(isSmall, geluPositive, negWithTailClamp)
            )
                .getOutput();

        rewriter.replaceOp(srcOp, gelu);
        return success();
    }
};

} // namespace

void populateGeluPatterns(MLIRContext *context, RewritePatternSet &patterns) {
    patterns.insert<GeluOpPattern>(context);
}

} // namespace mlir::syna::torq
