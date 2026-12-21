// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Conversions/LinalgToTorqHL/Patterns.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/TorqUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/Debug.h"

#include <optional>

#define DEBUG_TYPE "linalg-torq-exp"

namespace mlir::syna::torq {

namespace {

static llvm::cl::opt<bool> clEnableTorqGeneralExp(
    "torq-enable-general-exp",
    llvm::cl::desc("enable torq support for general exp in case no other component matches"),
    llvm::cl::init(false)
);

// The bound c of a body that yields exp(min(in0, c)) with a constant c <= 0, as FuseMinIntoExp
// builds it (the canonicalizer can move the constant out of the body); nullopt for any other body.
std::optional<APFloat> getMinBound(Block &body) {
    auto exp = dyn_cast<math::ExpOp>(body.getTerminator()->getOperand(0).getDefiningOp());
    auto min = exp ? exp.getOperand().getDefiningOp<arith::MinimumFOp>() : nullptr;
    if (!min || min->getBlock() != &body || exp->getBlock() != &body ||
        min.getLhs() != body.getArgument(0))
        return std::nullopt;
    auto cst = min.getRhs().getDefiningOp<arith::ConstantOp>();
    auto bound = cst ? dyn_cast<FloatAttr>(cst.getValue()) : nullptr;
    if (!bound || bound.getValue().isNaN() ||
        !(bound.getValue().isNegative() || bound.getValue().isZero()))
        return std::nullopt;
    // Nothing else in the body: the min, the exp, the yield and maybe the constant.
    size_t ops = body.getOperations().size();
    if (ops != (cst->getBlock() == &body ? 4u : 3u))
        return std::nullopt;
    return bound.getValue();
}

// True if the body yields exp(in0) and nothing else.
bool isPlainExpBody(Block &body) {
    auto exp = dyn_cast<math::ExpOp>(&body.front());
    return exp && body.getOperations().size() == 2 && exp.getOperand() == body.getArgument(0);
}

class ExpOpPattern : public OpRewritePattern<linalg::GenericOp> {
  public:
    ExpOpPattern(MLIRContext *context)
        : OpRewritePattern<linalg::GenericOp>(context, /*benefit=*/0) {
        setDebugName("ExpOpPattern");
    }

    LogicalResult
    matchAndRewrite(linalg::GenericOp srcOp, PatternRewriter &rewriter) const override {

        auto yieldOp = dyn_cast<linalg::YieldOp>(srcOp.getBody()->getTerminator());
        if (!yieldOp) {
            return rewriter.notifyMatchFailure(
                srcOp, "Expected a linalg.yield terminator for ExpOpPattern"
            );
        }

        auto yieldValues = yieldOp.getValues();
        if (yieldValues.size() != 1) {
            return rewriter.notifyMatchFailure(
                srcOp, "Expected exactly one yield value for ExpOpPattern"
            );
        }

        // The lowering computes exp of the one input: the body must be exactly that (any other op
        // or input would be dropped), or exp(min(in0, c)) with c <= 0, which FuseMinIntoExp
        // builds for the negative branch of Elu and Selu.
        if (srcOp.getNumDpsInputs() != 1 ||
            !srcOp.getMatchingIndexingMap(srcOp.getDpsInputOperand(0)).isIdentity())
            return rewriter.notifyMatchFailure(srcOp, "Expected one input with an identity map");
        Block &body = *srcOp.getBody();
        std::optional<APFloat> minBound = getMinBound(body);
        if (!minBound && !isPlainExpBody(body))
            return rewriter.notifyMatchFailure(
                srcOp, "Expected a body exp(in0) or exp(min(in0, c))"
            );

        // A general exp could be a part of another op (for example a sigmoid) that a better
        // pattern takes, so it needs the flag. exp(min(x, c)) with c <= 0 is not: it is always
        // taken.
        if (!clEnableTorqGeneralExp && !minBound)
            return rewriter.notifyMatchFailure(
                srcOp, "Must explicitly enable exp rewriting (usually you want something else to "
                       "match instead)."
            );

        Value input = srcOp.getInputs()[0];
        auto tType = dyn_cast<RankedTensorType>(input.getType());
        auto eType = tType.getElementType();

        if (!eType.isBF16()) {
            return rewriter.notifyMatchFailure(srcOp, "Expected bf16 output");
        }

        auto shape = tType.getShape();
        if (minBound) {
            // min(x, c) as a clamp of x to [-inf, c].
            bool losesInfo;
            APFloat maxFp = *minBound;
            maxFp.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &losesInfo);
            input = torq_hl::ActOp::create(
                        rewriter, srcOp.getLoc(), tType, createInitTensor(srcOp, rewriter, tType),
                        "clamp", 0, 0, 0, 0, APFloat::getInf(APFloat::IEEEsingle(), true), maxFp,
                        input, /*weights=*/Value()
            )
                        .getResult(0);
        }
        auto i16 = rewriter.getIntegerType(16);
        auto i1 = rewriter.getIntegerType(1);

        auto x = makeBitcast(srcOp, rewriter, RankedTensorType::get(shape, i16), input);

        auto msb = arith::ConstantOp::create(
            rewriter, x.getLoc(), RankedTensorType::get(shape, i16),
            DenseElementsAttr::get(
                RankedTensorType::get(shape, i16),
                {
                    APInt(16, (1 << 15) - 1),
                }
            )
        );
        auto isNegative = torq_hl::ElementWiseBinaryOp::create(
                              rewriter, srcOp.getLoc(), RankedTensorType::get(shape, i1),
                              createInitTensor(srcOp, rewriter, RankedTensorType::get(shape, i1)),
                              torq_hl::ElementwiseOpEnum::GREATER, x, msb, /*isUnsigned=*/true
        )
                              .getOutput();

        auto expNegative = makeScaledLut(
            srcOp, rewriter, x, 16256, 16, -32768, 0,
            SmallVector<int32_t>{
                -294914,   32762,     32762,     32762,     294905,    229369,    229369,
                163833,    32762,     32762,     32762,     294905,    294905,    229369,
                229369,    32762,     32762,     32762,     32762,     294905,    229369,
                229369,    32762,     32762,     32762,     32762,     294905,    229369,
                229369,    163833,    32762,     32762,     32762,     294905,    229369,
                229369,    229369,    32762,     32762,     32762,     294905,    294905,
                229369,    229369,    32762,     32762,     32762,     32762,     294905,
                -98309,    229365,    163829,    32758,     32758,     32758,     294901,
                229365,    229365,    229365,    32758,     32758,     32758,     294901,
                294901,    229365,    229365,    32758,     32758,     32758,     32758,
                294901,    229365,    229365,    163829,    -98313,    32754,     32754,
                294897,    229361,    229361,    229361,    32754,     32754,     32754,
                294897,    294897,    229361,    229361,    32754,     32754,     32754,
                -32782,    294893,    229357,    229357,    32750,     32750,     32750,
                32750,     294893,    229357,    229357,    229357,    32750,     32746,
                32746,     294889,    294889,    229353,    229353,    32746,     32746,
                -294934,   32742,     294885,    229349,    229349,    32742,     32742,
                32742,     -98329,    294881,    229345,    229345,    163809,    32738,
                32738,     32738,     294881,    -163870,   229341,    229341,    32734,
                32734,     32734,     -229410,   294873,    229337,    229337,    -32806,
                32726,     32726,     32726,     -98345,    229329,    229329,    163793,
                32722,     -294958,   32718,     294861,    229325,    -32818,    229321,
                32714,     32714,     -98357,    294853,    294853,    229317,    229317,
                -294970,   32706,     32706,     32706,     -32830,    229309,    -98369,
                163769,    32698,     -294982,   32694,     -163914,   229297,    -32846,
                229293,    -98385,    32682,     32682,     294821,    294821,    -98394,
                229281,    -98397,    32670,     32670,     32666,     294809,    229269,
                229269,    -32874,    32658,     -98413,    32654,     294797,    229257,
                229257,    -98422,    32646,     -295034,   -32894,    -98434,    -98438,
                229236,    229232,    -295055,   -32915,    -98454,    -98458,    294752,
                229212,    -98467,    -98470,    -98474,    32593,     32589,     -164019,
                -32951,    -98490,    229184,    -295103,   -32963,    -98502,    294708,
                294704,    -98511,    -32979,    32553,     32549,     -295131,   -32991,
                -98530,    -32999,    229136,    -98546,    -295159,   -33024,    -229636,
                -98571,    -98576,    -98583,    -98588,    -295200,   -98599,    -33068,
                -98611,    -33080,    -98620,    229051,    -98631,    -33100,    -295248,
                -98647,    -33116,    -98656,    229015,    -98667,    -33136,    -295284,
                -98683,    -98688,    -33157,    -98697,    163438,    32363,     -622998,
                -491936,   -33197,    -491954,   -426428,   -885186,   -491981,   -426453,
                -623068,   -33257,    -33265,    -33273,    -33282,    -1016330,  -492056,
                -950821,   -819765,   -950852,   -819796,   -688736,   -885359,   -623230,
                -1016458,  -492186,   -688806,   -885425,   -426690,   -885452,   -950999,
                -1016546,  -557808,   -557821,   -623368,   -1147668,  -1213224,  -1147711,
                -1344339,  -1213287,  -754560,   -951187,   -1147810,  -689079,   -1016777,
                -951257,   -1016808,  -885756,   -1999882,  -1934377,  -1541191,  -1672292,
                -2131069,  -1606810,  -1475765,  -1213648,  -1737956,  -1410304,  -1213720,
                -1475884,  -1148227,  -1082714,  -1148269,  -1082754,  -1213844,  -689579,
                -1082809,  -951757,   -2065879,  -2721271,  -3638820,  -3442271,  -3245719,
                -2721485,  -2721535,  -2918186,  -2262872,  -2525056,  -2066344,  -2131914,
                -1738735,  -3639307,  -3442760,  -3115139,  -3311797,  -3049704,  -2918680,
                -2132297,  -2656624,  -2328984,  -2132414,  -2001378,  -2656766,  -3639854,
                -3181164,  -2722469,  -2984662,  -3050245,  -2984756,  -2657119,  -2067340,
                -3574700,  -4295654,  -7506996,  -6720678,  -6065420,  -5082471,  -4558262,
                -6655472,  -7048794,  -6459079,  -5738281,  -4886400,  -4296653,  -7311368,
                -6656125,  -6066407,  -4821322,  -4559259,  -4166117,  -7639590,  -6591134,
                -5870341,  -5280608,  -4101046,  -4690936,  -7509064,  -6788282,  -5739809,
                -5215609,  -4494792,  -5019149,  -7181933,  -6461146,  -7509812,  -8624055,
                -13867087, -10721575, -10262979, -12819062, -10918719, -9673695,  -13606030,
                -10460507, -11902440, -12361397, -10067832, -11509769, -12558545, -9806224,
                -14066196, -11707123, -9479081,  -14656558, -11904271, -8758728,  -14394961,
                -11380524, -8562654,  -13412473, -10856780, -9218545,  -13609625, -10922852,
                -10791935, -12954811, -9678216,  -16494072, -20819747, -27373652, -23310803,
                -20165463, -23835818, -25212409, -20625288, -22722795, -25213493, -20757432,
                -21937446, -26656355, -23642073, -19513705, -24691374, -23184403, -19907988,
                -23709423, -25741371, -21481916, -21482292, -25873524, -22466021, -21876580,
                -26005677, -24105494, -20173732, -23713017, -26203711, -18470880, -23910702,
                -26335869, -21814267, -46194071, -49537097, -46523194, -50128362, -48425155,
                -46853026, -46329457, -46395709, -46789644, -46659292, -45480366, -50199649,
                -46530379, -46662163, -48235739, -46794680, -46991993, -46468442, -48107546,
                -46797548, -45356489, -47126670, -45095783, -46669353, -47915251, -43983839,
                -46409364, -49424731, -45689922, -48770807, -47067608, -46675112, -45234045,
                -99170851, -93863898, -96421241, -99633919, -96424117, -93541987, -92363790,
                -89088443, -93611842, -92040417, -91910792, -92829720, -27819560, -3702718,
                -360440
            },
            8482, 8, -17664, -32768
        );

        auto expPositive = makeScaledLut(
            srcOp, rewriter, x, 16384, 16, -32768, 16256,
            SmallVector<int32_t>{
                425984,   32770,    229377,   32770,    294913,   32770,    32770,    229377,
                32770,    294913,   32770,    32770,    229377,   32770,    294913,   32770,
                32770,    229377,   32770,    229377,   32770,    32770,    229377,   32770,
                229377,   32770,    32770,    229377,   32770,    229377,   32770,    32770,
                229377,   32770,    229377,   32770,    32770,    229377,   32770,    229377,
                32770,    32770,    229377,   32770,    229377,   32770,    32770,    229377,
                32770,    229377,   32770,    32770,    229377,   360452,   229381,   32774,
                32774,    229381,   32774,    229381,   32774,    32774,    229381,   32774,
                229381,   32774,    32774,    229381,   32774,    229381,   32774,    32774,
                229381,   32774,    229381,   32774,    32774,    229381,   32774,    229381,
                32778,    32778,    229385,   32778,    229385,   32778,    32778,    229385,
                32778,    229385,   32778,    32778,    229385,   32778,    229385,   32778,
                32778,    229389,   32782,    229389,   32782,    32782,    229389,   32782,
                229389,   32782,    32782,    229389,   32782,    229389,   360462,   32786,
                229393,   32786,    229393,   32786,    32786,    229393,   32786,    688145,
                32790,    294933,   229397,   32790,    229397,   32790,    294933,   753683,
                32794,    229401,   32794,    294937,   229401,   32794,    229401,   32794,
                294940,   229405,   32798,    229405,   32798,    294941,   229405,   557085,
                229409,   32802,    294945,   753695,   32806,    229413,   32806,    360485,
                229417,   32810,    229417,   32810,    294957,   229421,   32814,    229421,
                32818,    294961,   229425,   32818,    229429,   32822,    294965,   229429,
                32826,    229433,   32826,    294969,   229437,   32830,    229437,   32830,
                294977,   229441,   32834,    229445,   32838,    294985,   229449,   32846,
                229453,   32850,    491601,   229461,   557141,   229465,   491610,   295005,
                884827,   32866,    819296,   32870,    295017,   229481,   32878,    950379,
                32882,    491633,   229493,   360568,   229497,   426108,   360573,   229505,
                295042,   229509,   491654,   295049,   229517,   295054,   950415,   491670,
                295068,   229537,   295078,   950439,   491694,   295092,   229561,   491709,
                950463,   491718,   819401,   753871,   557269,   819416,   819422,   491749,
                884967,   884973,   950515,   491770,   360705,   753923,   360716,   229649,
                491798,   819481,   753951,   360744,   557356,   491826,   360761,   885051,
                885057,   1278278,  622934,   754018,   1278313,  950649,   1278338,  950674,
                754082,   1278377,  950713,   1278406,  950742,   1278435,  1278449,  885245,
                950787,   492046,   492053,   885275,   557605,   557612,   885298,   492093,
                754243,   557645,   950867,   623198,   754277,   754287,   819830,   819840,
                623242,   754322,   885403,   885413,   557744,   1278652,  1475279,  1737443,
                1803000,  1803021,  1606437,  1868602,  1737556,  1803116,  1803141,  1934237,
                1868730,  1999826,  1672178,  1213446,  951318,   1213475,  1737775,  951365,
                1606737,  1279078,  1344631,  1213577,  1344668,  1606829,  1475777,  1410263,
                1213677,  1606912,  1803541,  1606957,  1803587,  1738076,  1738101,  1934732,
                2524585,  3311065,  2000390,  2393635,  2590274,  2524774,  2655881,  2786991,
                2918102,  2918145,  3376940,  3639131,  4097930,  3573701,  1935356,  2328601,
                2394169,  2721880,  2394239,  2721954,  3180744,  3115251,  3574044,  3311950,
                3574143,  3836336,  2329071,  2001426,  2263599,  2591310,  2525810,  2722453,
                3050170,  2853606,  2919185,  3181375,  7113587,  4688872,  4623400,  4951147,
                5737651,  5999881,  7245154,  5541332,  4689436,  4689504,  5410474,  5672700,
                6655829,  6590398,  4558868,  4952147,  5542044,  6066412,  6590790,  7049643,
                4100621,  5018182,  5542543,  6263515,  6460215,  6984603,  4035586,  4625472,
                5608577,  5412051,  6329640,  7378310,  4232696,  4560437,  5281399,  9541300,
                14194506, 8230931,  11180179, 13670719, 8886790,  11115142, 13409072, 8952826,
                10067073, 13081888, 8822255,  10198643, 13475596, 8953827,  10199143, 13410557,
                8888792,  10265178, 11969272, 8823757,  10134606, 12297448, 10200504, 9283144,
                12232410, 10463148, 9480252,  12495047, 12364170, 9153073,  12167866, 12299129,
                9350181,  11119795, 12037489, 20360726, 20688750, 25079952, 19378694, 21345101,
                24163447, 18855411, 22984492, 22722664, 18856411, 23837446, 22592590, 16694738,
                23838442, 22003764, 17547701, 24560323, 20366375, 20432257, 24626854, 20367374,
                21285216, 24169099, 18861059, 21220679, 24104559, 18862059, 23843098, 22729312,
                18404312, 24106236, 22074954, 17684419, 25090263, 21682737, 28564326, 43965799,
                47374311, 43639447, 43902259, 47835052, 43772517, 41938184, 44232596, 43643446,
                41874646, 43972447, 47839704, 43646099, 43319084, 46793128, 43713633, 41879300,
                44173704, 42929204, 41815762, 44175695, 47780820, 43587211, 44374296, 46799776,
                42999387, 42737906, 44180352, 43853346, 41822410, 44378949, 46804431, 43987070,
                43725591, 45888928, 87308302, 86588738, 86917745, 87377829, 84823268, 87314950,
                86595386, 87317607, 86466975, 84240095, 86469635, 85750072, 87324255, 67271685
            },
            9103, 8, 15231, -32768
        );

        auto rawExp = makeSelect(srcOp, rewriter, isNegative, expNegative, expPositive);
        auto resultType = cast<RankedTensorType>(srcOp->getResultTypes()[0]);
        auto exp = makeBitcast(srcOp, rewriter, resultType, rawExp);
        rewriter.replaceOp(srcOp, exp);
        return success();
    }
};

} // namespace

void populateExpPatterns(MLIRContext *context, RewritePatternSet &patterns) {
    patterns.insert<ExpOpPattern>(context);
}

} // namespace mlir::syna::torq
