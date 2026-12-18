// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"
#include "Patterns.h"

#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/TorqMatcherBase.h"

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Debug.h"

#include <algorithm>
#include <cmath>
#include <limits>

#define DEBUG_TYPE "torq-precalc-i8-table-pattern"

namespace mlir::syna::torq {

namespace {

static llvm::cl::opt<bool> clDisablePreCalcI8Table(
    "torq-disable-precalc-i8-table",
    llvm::cl::desc("Keep an i8-in/i8-or-i16-out elementwise region as the ops the frontend emitted "
                   "instead of precomputing it into a single 256-entry lookup table. The "
                   "precomputation is on by default; this is the escape hatch for a graph whose "
                   "LRAM allocation it pushes over the limit"),
    llvm::cl::init(false)
);

/// An i8 activation takes 256 values, so one entry per value reproduces any function of it.
constexpr int kTableSize = 256;
/// What turns a signed i8 into a table index, matching how TosaToLinalg indexes an i8
/// tosa.table (TosaToLinalg.cpp, TableConverter i8 path).
constexpr int kTableBias = 128;

/// TOSA apply_scale_32, as TosaToArith lowers it (TosaToArith.cpp,
/// ApplyScaleGenericOpConverter). `round` follows the lowering's `(1 << shift) >> 1`, which
/// is 0 rather than undefined at shift 0.
static int32_t
constantFoldApplyScale32(int64_t value, int32_t multiplier, int32_t shift, bool doubleRound) {
    assert(shift >= 0 && shift <= 62 && "apply_scale shift out of the TOSA range");
    int64_t round = shift > 0 ? (int64_t(1) << (shift - 1)) : 0;
    if (doubleRound && shift > 31) {
        round += value >= 0 ? (int64_t(1) << 30) : -(int64_t(1) << 30);
    }
    int64_t result = (value * int64_t(multiplier) + round) >> shift;
    return static_cast<int32_t>(std::clamp(
        result, int64_t(std::numeric_limits<int32_t>::min()),
        int64_t(std::numeric_limits<int32_t>::max())
    ));
}

/// Predicate for the matcher's element-type checks; the matcher hands over an element type
/// already. The result may be i16 as well as i8: ExtractPattern lowers a 256-entry i16 table
/// indexed by an i8 to the same torq_hl.table (I16ExtractTableOpPattern), and the input
/// rescales CastI32MulPattern leaves in front of a mul are i8-in/i16-out.
static bool isTableElem(Type type) { return type.isInteger(8) || type.isInteger(16); }

/// The value an elementwise generic yields.
static Value yieldedValue(linalg::GenericOp op) {
    return cast<linalg::YieldOp>(op.getBody()->getTerminator()).getOperand(0);
}

/// Bit width of an integer or index type, as the width checks below use it.
static unsigned scalarWidth(Type type) {
    if (isa<IndexType>(type))
        return 64;
    return type.getIntOrFloatBitWidth();
}

/// Whether `value` is representable as a signed integer of `width` bits.
static bool fitsSigned(int64_t value, unsigned width) {
    if (width >= 64)
        return true;
    int64_t limit = int64_t(1) << (width - 1);
    return value >= -limit && value < limit;
}

/// A scalar of the replay: an integer (carried at 64 bits) or an f32. The quantized frontends
/// compute some int8 ops in f32 (e.g. the TFLite converter dequantizes, negates and requantizes
/// the per-pixel mean of an int8 LayerNorm), so an i8 region can hold f32 intermediates.
struct Scalar {
    bool isFloat = false;
    int64_t i = 0;
    float f = 0.0f;

    static Scalar ofInt(int64_t value) { return Scalar{false, value, 0.0f}; }
    static Scalar ofFloat(float value) { return Scalar{true, 0, value}; }
};

/// The single scalar a shaped constant stands for, if it has one: either a splat or a tensor
/// whose dimensions are all unit, as a rank-reduced broadcast constant is. Integers and f32.
static std::optional<Scalar> constantScalar(Value value) {
    DenseElementsAttr attr;
    if (!matchPattern(value, m_Constant(&attr)))
        return std::nullopt;
    if (!attr.isSplat() && attr.getNumElements() != 1)
        return std::nullopt;
    Type elementType = attr.getElementType();
    if (elementType.isIntOrIndex())
        return Scalar::ofInt((*attr.value_begin<APInt>()).getSExtValue());
    if (elementType.isF32())
        return Scalar::ofFloat((*attr.value_begin<APFloat>()).convertToFloat());
    return std::nullopt;
}

/// The value arith.cmpf gives for `lhs` and `rhs` under `predicate`.
static bool compareFloats(arith::CmpFPredicate predicate, float lhs, float rhs) {
    bool unordered = std::isnan(lhs) || std::isnan(rhs);
    switch (predicate) {
    case arith::CmpFPredicate::AlwaysFalse:
        return false;
    case arith::CmpFPredicate::OEQ:
        return !unordered && lhs == rhs;
    case arith::CmpFPredicate::OGT:
        return !unordered && lhs > rhs;
    case arith::CmpFPredicate::OGE:
        return !unordered && lhs >= rhs;
    case arith::CmpFPredicate::OLT:
        return !unordered && lhs < rhs;
    case arith::CmpFPredicate::OLE:
        return !unordered && lhs <= rhs;
    case arith::CmpFPredicate::ONE:
        return !unordered && lhs != rhs;
    case arith::CmpFPredicate::ORD:
        return !unordered;
    case arith::CmpFPredicate::UEQ:
        return unordered || lhs == rhs;
    case arith::CmpFPredicate::UGT:
        return unordered || lhs > rhs;
    case arith::CmpFPredicate::UGE:
        return unordered || lhs >= rhs;
    case arith::CmpFPredicate::ULT:
        return unordered || lhs < rhs;
    case arith::CmpFPredicate::ULE:
        return unordered || lhs <= rhs;
    case arith::CmpFPredicate::UNE:
        return unordered || lhs != rhs;
    case arith::CmpFPredicate::UNO:
        return unordered;
    case arith::CmpFPredicate::AlwaysTrue:
        return true;
    }
    return false;
}

/// Replays an i8-in/i8-or-i16-out elementwise region at compile time, one activation value at a
/// time.
///
/// Intermediates are carried at 64 bits and only an explicit arith.trunci narrows them,
/// because the widths in this IR are carriers for the backend matchers rather than
/// truncating operations. CastI32MulPattern narrows an i32 multiply to `arith.muli : i16`
/// after checking only that each arm fits i16 (CastI32MulPattern.cpp, isRescaleSafeForI16),
/// not that their product does -- and the product of two arms that do fit can exceed i16.
/// Measured on the simulator, the hardware still computes such a product wide: with the fold
/// disabled the torq result matches the llvm-cpu reference bit for bit. So a value an
/// explicit trunci cannot hold is one this replay cannot predict, and the fold declines
/// rather than guessing at the wrap.
///
/// f32 values are computed in f32, one IEEE operation per arith op, as the reference computes
/// them. The math functions (exp, tanh, erf, ...) use the f32 functions of the C library. The
/// host does not: IREE's CPU codegen replaces them with polynomial approximations
/// (MathTransform), so where the f32 result is at a rounding boundary of the quantize, a table
/// entry can be one step from what the host gives, and closer to the exact value. A NaN, or an
/// arith.fptosi out of the range of its result, is a value the replay cannot predict either,
/// and the fold declines.
class RegionEvaluator {
  public:
    explicit RegionEvaluator(Value source) : source(source) {}

    /// The value `root` yields for one i8 activation value, or nullopt if the region uses
    /// something this evaluator cannot replay.
    std::optional<int64_t> evaluate(Value root, int8_t activation) {
        env.clear();
        env.try_emplace(source, Scalar::ofInt(activation));
        auto result = evalValue(root);
        if (!result || result->isFloat)
            return std::nullopt;
        return result->i;
    }

  private:
    /// A tensor-level value, collapsed to the one scalar it carries.
    std::optional<Scalar> evalValue(Value value) {
        auto cached = env.find(value);
        if (cached != env.end())
            return cached->second;

        std::optional<Scalar> result;
        if (auto scalar = constantScalar(value)) {
            result = scalar;
        }
        else if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>()) {
            result = evalValue(expand.getSrc());
        }
        else if (auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>()) {
            result = evalValue(collapse.getSrc());
        }
        else if (auto generic = value.getDefiningOp<linalg::GenericOp>()) {
            result = evalGeneric(generic);
        }
        if (!result)
            return std::nullopt;
        env.try_emplace(value, *result);
        return result;
    }

    /// One elementwise generic: bind its inputs, then walk its body.
    ///
    /// The structure is not re-checked here. Every generic this reaches was matched at match
    /// time -- a region member by isElementwiseOnVarying, a constant arm by
    /// isCompileTimeScalar -- and the answer does not depend on the activation, so repeating
    /// it once per activation value would only rebuild the same matcher 256 times.
    std::optional<Scalar> evalGeneric(linalg::GenericOp op) {
        Block *body = op.getBody();
        for (auto [operand, arg] : llvm::zip(op.getInputs(), body->getArguments())) {
            auto scalar = evalValue(operand);
            if (!scalar)
                return std::nullopt;
            env.try_emplace(arg, *scalar);
        }

        for (Operation &bodyOp : body->without_terminator()) {
            auto result = evalBodyOp(&bodyOp);
            if (!result)
                return std::nullopt;
            env.try_emplace(bodyOp.getResult(0), *result);
        }
        return evalScalar(yieldedValue(op));
    }

    /// A scalar bound by a block argument or an earlier body op, or one the body captured.
    /// The frontend hoists the scale and zero-point constants out of the bodies that use
    /// them, so a captured constant is the common case rather than the exception.
    std::optional<Scalar> evalScalar(Value value) {
        auto it = env.find(value);
        if (it != env.end())
            return it->second;
        if (auto constOp = value.getDefiningOp<arith::ConstantOp>()) {
            if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue()))
                return Scalar::ofInt(intAttr.getValue().getSExtValue());
            if (auto floatAttr = dyn_cast<FloatAttr>(constOp.getValue());
                floatAttr && floatAttr.getType().isF32())
                return Scalar::ofFloat(floatAttr.getValue().convertToFloat());
        }
        return std::nullopt;
    }

    /// The closed set of body ops a quantized activation region is built from. Anything else
    /// fails the match rather than being approximated.
    std::optional<Scalar> evalBodyOp(Operation *op) {
        if (op->getNumResults() != 1)
            return std::nullopt;
        Type resultType = op->getResult(0).getType();

        if (isa<arith::ConstantOp>(op))
            return evalScalar(op->getResult(0));
        if (auto extract = dyn_cast<tensor::ExtractOp>(op))
            return evalExtract(extract);
        if (auto applyScale = dyn_cast<tosa::ApplyScaleOp>(op))
            return evalApplyScale(applyScale);

        // Everything below takes its operands from the environment.
        SmallVector<Scalar> operands;
        for (Value operand : op->getOperands()) {
            auto scalar = evalScalar(operand);
            if (!scalar)
                return std::nullopt;
            operands.push_back(*scalar);
        }

        if (auto select = dyn_cast<arith::SelectOp>(op)) {
            if (operands[0].isFloat)
                return std::nullopt;
            return operands[0].i ? operands[1] : operands[2];
        }

        bool anyFloat = llvm::any_of(operands, [](const Scalar &s) { return s.isFloat; });
        if (anyFloat || isa<arith::SIToFPOp, arith::UIToFPOp>(op))
            return evalFloatOp(op, operands);
        if (!resultType.isIntOrIndex())
            return std::nullopt;

        unsigned width = scalarWidth(resultType);
        SmallVector<int64_t> ints;
        for (const Scalar &s : operands)
            ints.push_back(s.i);

        // A widening cast keeps the value the carrier already holds.
        if (isa<arith::ExtSIOp, arith::IndexCastOp>(op))
            return Scalar::ofInt(ints[0]);
        if (isa<arith::ExtUIOp>(op)) {
            unsigned from = scalarWidth(op->getOperand(0).getType());
            if (from >= 64)
                return Scalar::ofInt(ints[0]);
            return Scalar::ofInt(int64_t(uint64_t(ints[0]) & ((uint64_t(1) << from) - 1)));
        }
        if (isa<arith::TruncIOp>(op)) {
            if (!fitsSigned(ints[0], width))
                return std::nullopt;
            return Scalar::ofInt(ints[0]);
        }
        int64_t result = 0;
        if (isa<arith::AddIOp>(op)) {
            if (__builtin_add_overflow(ints[0], ints[1], &result))
                return std::nullopt;
            return Scalar::ofInt(result);
        }
        if (isa<arith::SubIOp>(op)) {
            if (__builtin_sub_overflow(ints[0], ints[1], &result))
                return std::nullopt;
            return Scalar::ofInt(result);
        }
        if (isa<arith::MulIOp>(op)) {
            if (__builtin_mul_overflow(ints[0], ints[1], &result))
                return std::nullopt;
            return Scalar::ofInt(result);
        }
        if (isa<arith::MaxSIOp>(op))
            return Scalar::ofInt(std::max(ints[0], ints[1]));
        if (isa<arith::MinSIOp>(op))
            return Scalar::ofInt(std::min(ints[0], ints[1]));
        return std::nullopt;
    }

    /// The f32 ops of a dequantize / compute / requantize chain: int to float casts, the f32
    /// arithmetic, the rounding and clamping of the float to int cast, and the cast itself.
    std::optional<Scalar> evalFloatOp(Operation *op, ArrayRef<Scalar> operands) {
        auto floatOf = [](const Scalar &s) -> std::optional<float> {
            if (!s.isFloat)
                return std::nullopt;
            return s.f;
        };
        auto checked = [](float value) -> std::optional<Scalar> {
            if (std::isnan(value))
                return std::nullopt;
            return Scalar::ofFloat(value);
        };

        if (isa<arith::SIToFPOp>(op)) {
            if (operands[0].isFloat || !op->getResult(0).getType().isF32())
                return std::nullopt;
            return Scalar::ofFloat(static_cast<float>(operands[0].i));
        }
        if (isa<arith::UIToFPOp>(op)) {
            if (operands[0].isFloat || !op->getResult(0).getType().isF32())
                return std::nullopt;
            unsigned from = scalarWidth(op->getOperand(0).getType());
            uint64_t bits = from >= 64 ? uint64_t(operands[0].i)
                                       : uint64_t(operands[0].i) & ((uint64_t(1) << from) - 1);
            return Scalar::ofFloat(static_cast<float>(bits));
        }
        if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
            auto lhs = floatOf(operands[0]);
            auto rhs = floatOf(operands[1]);
            if (!lhs || !rhs)
                return std::nullopt;
            return Scalar::ofInt(compareFloats(cmp.getPredicate(), *lhs, *rhs) ? 1 : 0);
        }
        if (isa<arith::FPToSIOp>(op)) {
            auto value = floatOf(operands[0]);
            Type resultType = op->getResult(0).getType();
            if (!value || !resultType.isInteger() || std::isnan(*value))
                return std::nullopt;
            unsigned width = resultType.getIntOrFloatBitWidth();
            double truncated = std::trunc(double(*value));
            double limit = std::ldexp(1.0, int(width) - 1);
            // Out of the range of the result is poison: there is no value to bake in.
            if (truncated < -limit || truncated >= limit)
                return std::nullopt;
            return Scalar::ofInt(static_cast<int64_t>(truncated));
        }

        // f32 in, f32 out
        if (!op->getResult(0).getType().isF32())
            return std::nullopt;
        SmallVector<float> values;
        for (const Scalar &s : operands) {
            auto value = floatOf(s);
            if (!value)
                return std::nullopt;
            values.push_back(*value);
        }
        if (isa<arith::AddFOp>(op))
            return checked(values[0] + values[1]);
        if (isa<arith::SubFOp>(op))
            return checked(values[0] - values[1]);
        if (isa<arith::MulFOp>(op))
            return checked(values[0] * values[1]);
        if (isa<arith::DivFOp>(op))
            return checked(values[0] / values[1]);
        if (isa<arith::NegFOp>(op))
            return checked(-values[0]);
        if (isa<math::RoundEvenOp>(op))
            return checked(std::nearbyint(values[0]));
        // NaNs are already refused, so these only need the sign of zero right: maximumf
        // prefers +0 and minimumf -0, as the IEEE maximum and minimum do.
        if (isa<arith::MaximumFOp, arith::MaxNumFOp>(op)) {
            if (values[0] == values[1])
                return checked(std::signbit(values[0]) ? values[1] : values[0]);
            return checked(std::max(values[0], values[1]));
        }
        if (isa<arith::MinimumFOp, arith::MinNumFOp>(op)) {
            if (values[0] == values[1])
                return checked(std::signbit(values[0]) ? values[0] : values[1]);
            return checked(std::min(values[0], values[1]));
        }
        // The functions of quantized activations (Tanh, Elu, Gelu, Log, ...), with the C
        // library (see the class comment). A NaN, e.g. the log or the square root of a negative
        // value, fails the match.
        if (isa<math::ExpOp>(op))
            return checked(std::exp(values[0]));
        if (isa<math::ExpM1Op>(op))
            return checked(std::expm1(values[0]));
        if (isa<math::LogOp>(op))
            return checked(std::log(values[0]));
        if (isa<math::Log1pOp>(op))
            return checked(std::log1p(values[0]));
        if (isa<math::TanhOp>(op))
            return checked(std::tanh(values[0]));
        if (isa<math::ErfOp>(op))
            return checked(std::erf(values[0]));
        if (isa<math::SqrtOp>(op))
            return checked(std::sqrt(values[0]));
        if (isa<math::RsqrtOp>(op))
            return checked(1.0f / std::sqrt(values[0]));
        return std::nullopt;
    }

    /// A lookup into a constant table. The table is captured from outside the body, so it is
    /// read from the op rather than from the environment.
    std::optional<Scalar> evalExtract(tensor::ExtractOp op) {
        DenseElementsAttr table;
        if (!matchPattern(op.getTensor(), m_Constant(&table)))
            return std::nullopt;
        if (!table.getElementType().isIntOrIndex() || table.getType().getRank() != 1)
            return std::nullopt;
        if (op.getIndices().size() != 1)
            return std::nullopt;

        auto offset = evalScalar(op.getIndices()[0]);
        if (!offset || offset->isFloat)
            return std::nullopt;
        // A replay must not read past the table the graph carries: an out-of-range index is
        // undefined at runtime, so there is no value to bake in.
        if (offset->i < 0 || offset->i >= table.getNumElements())
            return std::nullopt;
        return Scalar::ofInt((*(table.value_begin<APInt>() + offset->i)).getSExtValue());
    }

    std::optional<Scalar> evalApplyScale(tosa::ApplyScaleOp op) {
        auto value = evalScalar(op.getValue());
        auto multiplier = evalScalar(op.getMultiplier());
        auto shift = evalScalar(op.getShift());
        if (!value || !multiplier || !shift || value->isFloat || multiplier->isFloat ||
            shift->isFloat)
            return std::nullopt;
        // Replaying apply_scale needs a shift the specification allows, and a multiplier the
        // i32 operand can hold.
        if (shift->i < 0 || shift->i > 62 || !fitsSigned(multiplier->i, 32))
            return std::nullopt;
        return Scalar::ofInt(int64_t(constantFoldApplyScale32(
            value->i, static_cast<int32_t>(multiplier->i), static_cast<int32_t>(shift->i),
            op.getRoundingMode() == tosa::RoundingMode::DOUBLE_ROUND
        )));
    }

    Value source;
    /// Both tensor-level values and body scalars, cleared for each activation value.
    DenseMap<Value, Scalar> env;
};

/// The region a single lookup table can replace: every generic between one varying i8 value
/// and one i8 or i16 result.
struct I8TableRegion {
    linalg::GenericOp root;                 ///< yields the i8 or i16 result
    Value source;                           ///< the one varying value, of i8 element type
    AffineMap sourceMap;                    ///< reads `source` from the root's iteration space
    SmallVector<linalg::GenericOp> members; ///< the generics the rewrite replaces
};

/// Whether `op` is a map RegionEvaluator can replay: one result, every loop parallel, and a
/// body that writes its init rather than reading it. The init block argument holds whatever
/// the output tensor already contains, which a replay has no value for.
static bool isReplayableMap(linalg::GenericOp op) {
    TorqStructuredOpMatcher<> matcher;
    if (!matcher.numOutputs(1).allParallel().match(op))
        return false;
    Block *body = op.getBody();
    return body->getArgument(body->getNumArguments() - 1).use_empty();
}

/// Whether `value` collapses to one scalar without knowing the activation, which is what
/// makes an operand a constant arm rather than part of the region. The recursion mirrors
/// RegionEvaluator::evalValue, so a value this accepts is one the evaluator can fold.
static bool isCompileTimeScalar(Value value, DenseMap<Value, bool> &memo) {
    auto cached = memo.find(value);
    if (cached != memo.end())
        return cached->second;
    // A cycle cannot be folded, and claiming so while the answer is still being computed
    // keeps the recursion finite.
    memo.try_emplace(value, false);

    bool result = false;
    if (constantScalar(value)) {
        result = true;
    }
    else if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>()) {
        result = isCompileTimeScalar(expand.getSrc(), memo);
    }
    else if (auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>()) {
        result = isCompileTimeScalar(collapse.getSrc(), memo);
    }
    else if (auto generic = value.getDefiningOp<linalg::GenericOp>()) {
        result = isReplayableMap(generic) && llvm::all_of(generic.getInputs(), [&](Value input) {
                     return isCompileTimeScalar(input, memo);
                 });
    }
    memo[value] = result;
    return result;
}

/// Whether `map` reads each operand element at a loop index or at index 0 of a unit dim, as an
/// identity or a broadcast does: every result is a loop dim or the constant 0.
static bool isIdentityOrBroadcastMap(AffineMap map, ArrayRef<int64_t> operandShape) {
    if (map.getNumResults() != operandShape.size())
        return false;
    for (auto [expr, size] : llvm::zip(map.getResults(), operandShape)) {
        if (isa<AffineDimExpr>(expr))
            continue;
        auto constant = dyn_cast<AffineConstantExpr>(expr);
        if (!constant || constant.getValue() != 0 || size != 1)
            return false;
    }
    return true;
}

/// Whether element i of the result of `op` depends only on one element of each varying input,
/// which is what lets one table stand for the whole region. The input may be read at element
/// i (identity map) or through a broadcast map, e.g. a [1,H,W,1] value read as [1,H,W,C].
///
/// `inputVaries` says which inputs carry the activation. A constant input is uniform, so any
/// map over it reads the same value and its map is left unconstrained -- which is what a
/// rank-reduced broadcast constant needs.
static bool isElementwiseOnVarying(linalg::GenericOp op, ArrayRef<bool> inputVaries) {
    if (!isReplayableMap(op))
        return false;

    auto resultType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!resultType || !resultType.hasStaticShape())
        return false;

    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    if (maps.size() != op.getNumOperands() || maps.size() != inputVaries.size() + 1)
        return false;
    AffineMap identity = AffineMap::getMultiDimIdentityMap(
        cast<linalg::LinalgOp>(op.getOperation()).getNumLoops(), op.getContext()
    );
    // The init map has to be the identity, or the result element the body computes is not
    // the one the table would be indexed for.
    if (maps.back() != identity)
        return false;
    for (auto [index, varies] : llvm::enumerate(inputVaries)) {
        if (!varies)
            continue;
        auto operandType = dyn_cast<RankedTensorType>(op.getInputs()[index].getType());
        if (!operandType || !operandType.hasStaticShape() ||
            !isIdentityOrBroadcastMap(maps[index], operandType.getShape()))
            return false;
    }
    return true;
}

/// Whether `value` has at least one user, and every use is by the same op (e.g. x * x reads
/// the same value twice).
static bool hasSingleUserOp(Value value) {
    if (value.use_empty())
        return false;
    Operation *user = *value.getUsers().begin();
    return llvm::all_of(value.getUsers(), [&](Operation *u) { return u == user; });
}

/// Whether `op` is a plain lookup into a constant table: one input, and a body that only
/// indexes a constant tensor with tensor.extract (index_cast, addi, constants and the extract).
static bool isConstantTableLookup(linalg::GenericOp op) {
    if (op.getNumDpsInputs() != 1)
        return false;
    auto extract = yieldedValue(op).getDefiningOp<tensor::ExtractOp>();
    return extract && matchPattern(extract.getTensor(), m_Constant()) &&
           llvm::all_of(op.getBody()->without_terminator(), [](Operation &bodyOp) {
               return isa<arith::IndexCastOp, arith::AddIOp, arith::ConstantOp, tensor::ExtractOp>(
                   bodyOp
               );
           });
}

/// Whether `op` only copies its input (a copy or a broadcast) or only looks it up in a
/// constant table: the two ops this pattern emits.
static bool isCopyOrLookup(linalg::GenericOp op) {
    Value yielded = yieldedValue(op);
    if (auto arg = dyn_cast<BlockArgument>(yielded))
        return arg.getOwner() == op.getBody() && arg.getArgNumber() < op.getNumDpsInputs();
    return isConstantTableLookup(op);
}

static bool canAbsorbSharedLookup(linalg::GenericOp lookup);

/// Whether the region may take `op` over rather than read its result as the activation. A
/// generic something outside the region also reads has to stay: absorbing it would leave
/// both forms in the graph instead of replacing one. Several uses by one op are fine: a
/// square (x * x) reads the same value twice. A shared constant table lookup is the
/// exception, but only when every reader of it folds into a table so the shared lookup goes
/// away: otherwise absorbing it keeps both the lookup and its input live and can turn a
/// single rescale into an extra table. When `sharedLookup` is set, only that lookup is
/// allowed as a multi-user producer (used while checking its readers).
static bool isAbsorbable(Value operand, linalg::GenericOp sharedLookup = nullptr) {
    auto producer = operand.getDefiningOp<linalg::GenericOp>();
    if (!producer || producer.getNumResults() != 1)
        return false;
    if (hasSingleUserOp(producer.getResult(0)))
        return true;
    if (!isConstantTableLookup(producer))
        return false;
    if (sharedLookup)
        return producer == sharedLookup;
    return canAbsorbSharedLookup(producer);
}

/// Whether `operand` is the single result of a generic. The region may take such a producer
/// over even when other ops read it too (e.g. the dequantize that both the max and the min
/// branch of an Elu read): collectRegion checks those readers once the region is complete.
static bool isGenericResult(Value operand) {
    auto producer = operand.getDefiningOp<linalg::GenericOp>();
    return producer && producer.getNumResults() == 1;
}

/// Whether `op` is a float function of `source` alone (every input is `source` or a compile-time
/// scalar), as the dequantize of the activation. Its float result cannot be the activation of a
/// region, so a region has to replay it. An integer producer (a shared lookup or rescale) is
/// not: a region can read its result as the activation instead.
static bool isFloatOfSource(linalg::GenericOp op, Value source, DenseMap<Value, bool> &foldable) {
    if (!isa<FloatType>(getElementTypeOrSelf(op.getResult(0).getType())))
        return false;
    for (Value input : op.getInputs()) {
        if (input != source && !isCompileTimeScalar(input, foldable))
            return false;
    }
    return true;
}

/// `members` with every consumer before its producers, as the rewrite and isOneKernelRegion
/// take them. The order the walk discovers them in has that property only while each member has
/// one reader in the region: a producer that two members read can come before the second one.
static SmallVector<linalg::GenericOp> consumersFirst(const SetVector<linalg::GenericOp> &members) {
    SmallVector<Operation *> ops;
    for (linalg::GenericOp member : members)
        ops.push_back(member.getOperation());
    // Producers first
    computeTopologicalSorting(ops);
    SmallVector<linalg::GenericOp> sorted;
    for (Operation *op : llvm::reverse(ops))
        sorted.push_back(cast<linalg::GenericOp>(op));
    return sorted;
}

/// Collect the region between `source` and `root`, absorbing every generic on the way.
/// Fails on anything the rewrite cannot reproduce exactly.
///
/// Each member is reached from the root's iteration space through a map (the identity for the
/// root, a broadcast for a member read through a broadcast map), and the source must be reached
/// through one map on every path: the table is then indexed by that one source element.
static std::optional<I8TableRegion>
collectRegion(linalg::GenericOp root, Value source, linalg::GenericOp sharedLookup = nullptr) {
    DenseMap<Value, bool> foldable;
    SetVector<linalg::GenericOp> members;
    // Producers with users outside what the region holds when they are reached.
    SetVector<linalg::GenericOp> fanOut;
    DenseMap<Operation *, AffineMap> fromRoot;
    AffineMap sourceMap;
    SmallVector<linalg::GenericOp> worklist{root};
    members.insert(root);
    fromRoot[root] = AffineMap::getMultiDimIdentityMap(root.getNumLoops(), root.getContext());

    while (!worklist.empty()) {
        linalg::GenericOp op = worklist.pop_back_val();

        SmallVector<bool> inputVaries;
        for (Value operand : op.getInputs())
            inputVaries.push_back(!isCompileTimeScalar(operand, foldable));
        if (!isElementwiseOnVarying(op, inputVaries))
            return std::nullopt;

        for (auto [index, operand, operandVaries] : llvm::enumerate(op.getInputs(), inputVaries)) {
            // A constant arm is already known to collapse to one scalar; how it is shaped
            // and how many ops build it do not matter, and it stays outside the region.
            if (!operandVaries)
                continue;
            AffineMap operandMap =
                op.getIndexingMapsArray()[index].compose(fromRoot.lookup(op.getOperation()));
            if (operand == source) {
                if (sourceMap && sourceMap != operandMap)
                    return std::nullopt;
                sourceMap = operandMap;
                continue;
            }
            bool absorbable = isAbsorbable(operand, sharedLookup);
            if (!absorbable && !isGenericResult(operand))
                return std::nullopt;
            auto producer = operand.getDefiningOp<linalg::GenericOp>();
            if (!absorbable)
                fanOut.insert(producer);
            // The producer's loops index its result, which this op reads through operandMap.
            if (members.insert(producer)) {
                fromRoot[producer] = operandMap;
                worklist.push_back(producer);
            }
            else if (fromRoot.lookup(producer.getOperation()) != operandMap) {
                return std::nullopt;
            }
        }
    }

    // A generic that something outside the region also reads has to stay: absorbing it would
    // leave both forms in the graph instead of replacing one. Except a float function of the
    // activation alone (e.g. the dequantize of an LSTM cell state that a Tanh and a Concat both
    // read): the region replays it from the activation, and it stays for its other readers,
    // which need it anyway.
    for (linalg::GenericOp producer : fanOut) {
        if (isFloatOfSource(producer, source, foldable))
            continue;
        for (Operation *user : producer.getResult(0).getUsers()) {
            auto userGeneric = dyn_cast<linalg::GenericOp>(user);
            if (!userGeneric || !members.contains(userGeneric))
                return std::nullopt;
        }
    }

    // A lone generic is already a single elementwise op; folding it would only rewrite it as
    // a table, and the pattern would then be handed the result again.
    if (members.size() < 2 || !sourceMap)
        return std::nullopt;
    // A table lookup followed by copies or broadcasts, as this pattern emits for a broadcast
    // activation, is already one table: rewriting it would only emit the same ops again.
    if (llvm::all_of(members, isCopyOrLookup))
        return std::nullopt;
    // The rewrite broadcasts the table result back to the root's shape with a same-rank
    // broadcast, so the source must be read as one: result i is d_i, or 0 on a unit dim.
    if (sourceMap.getNumResults() != sourceMap.getNumDims())
        return std::nullopt;
    for (auto [index, expr] : llvm::enumerate(sourceMap.getResults())) {
        auto dim = dyn_cast<AffineDimExpr>(expr);
        if (dim ? dim.getPosition() != index : !isa<AffineConstantExpr>(expr))
            return std::nullopt;
    }
    return I8TableRegion{root, source, sourceMap, consumersFirst(members)};
}

/// Whether activationCandidates walks on past `operand` to its producer: a producer the region
/// may absorb, or one that other ops read too but whose result is not i8, such as a shared
/// dequantize, which cannot be the activation. An i8 value that several ops read is a candidate
/// itself: past it, the walk would go on through the rest of the graph, trying a region for each
/// i8 value it finds.
static bool walksPast(Value operand) {
    if (isAbsorbable(operand))
        return true;
    return isGenericResult(operand) && !getElementTypeOrSelf(operand.getType()).isInteger(8);
}

/// Every value the region could read as its activation: an i8 value with a static shape (the
/// result's, or a smaller one the region broadcasts), on a path from `root` backward through
/// generics the region may absorb. Deepest last, so a caller trying them in reverse tries the
/// largest region first.
static SmallVector<Value> activationCandidates(linalg::GenericOp root) {
    /// A region big enough to exhaust this is not one a quantized activation produces.
    constexpr int kMaxCandidates = 32;

    SetVector<Value> candidates;
    SetVector<linalg::GenericOp> visited;
    SmallVector<linalg::GenericOp> worklist{root};
    visited.insert(root);

    while (!worklist.empty() && candidates.size() < kMaxCandidates) {
        linalg::GenericOp op = worklist.pop_back_val();
        for (Value operand : op.getInputs()) {
            auto operandType = dyn_cast<RankedTensorType>(operand.getType());
            if (operandType && operandType.hasStaticShape() &&
                operandType.getElementType().isInteger(8))
                candidates.insert(operand);
            if (!walksPast(operand))
                continue;
            auto producer = operand.getDefiningOp<linalg::GenericOp>();
            if (visited.insert(producer))
                worklist.push_back(producer);
        }
    }
    return candidates.takeVector();
}

/// Whether `op` is a valid root for PreCalcI8TablePattern: a single-output, all-parallel
/// generic with a ranked i8 or i16 result.
static bool isCandidateRoot(linalg::GenericOp op) {
    TorqStructuredOpMatcher<> matcher;
    return matcher.numOutputs(1).allParallel().outputElementType(0, isTableElem).match(op) &&
           isa<RankedTensorType>(op.getResult(0).getType());
}

/// Walk out from an i8- or i16-producing generic to the whole region one table can replace.
static std::optional<I8TableRegion> matchI8TableRegion(linalg::GenericOp root) {
    if (!isCandidateRoot(root))
        return std::nullopt;

    // Which value is the activation is a choice, not something the walk can read off: an
    // intermediate i8 tensor looks exactly like the activation from the root. Taking the
    // deepest one that works keeps the region as large as it can be, and a region that stops
    // short still leaves the pattern a smaller correct fold on the next round.
    SmallVector<Value> candidates = activationCandidates(root);
    for (Value source : llvm::reverse(candidates)) {
        if (auto region = collectRegion(root, source))
            return region;
    }
    return std::nullopt;
}

/// Whether `op` only rescales its one input: integer and float casts, zero-point and scale
/// arithmetic with constants, rounding and clamping. The NSS kernel of an elementwise binary
/// op applies such rescales to its inputs and its output itself.
static bool isRescaleOnly(linalg::GenericOp op) {
    if (op.getNumDpsInputs() != 1)
        return false;
    return llvm::all_of(op.getBody()->without_terminator(), [](Operation &bodyOp) {
        if (isa<arith::ConstantOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::SIToFPOp,
                arith::UIToFPOp, arith::FPToSIOp, tosa::ApplyScaleOp, math::RoundEvenOp>(bodyOp))
            return true;
        if (!isa<
                arith::AddIOp, arith::SubIOp, arith::MaxSIOp, arith::MinSIOp, arith::AddFOp,
                arith::SubFOp, arith::MulFOp, arith::DivFOp, arith::MaximumFOp, arith::MinimumFOp,
                arith::MaxNumFOp, arith::MinNumFOp>(bodyOp))
            return false;
        return llvm::any_of(bodyOp.getOperands(), [](Value operand) {
            return matchPattern(operand, m_Constant());
        });
    });
}

/// Whether one NSS kernel computes the region faster than a table lookup: a single add or
/// sub of the activation with itself or with a constant, or a mul of the activation with
/// itself, the other generics only rescaling (e.g. a TOSA add of two rescales of one input).
/// The elementwise binary kernels do the rescales themselves and run faster than the table,
/// most of all on one slice (SR200). Anything more, a lookup, a min/max or a second
/// arithmetic op, is cheaper as a table.
///
/// In f32 only the multiply by a constant, which the QDQ multiply lowering runs on the NSS:
/// another f32 op may have no NSS lowering and fall back to the host. A region that
/// broadcasts its activation stays a table too: the table runs at the activation's shape,
/// while the kernel would materialize its i32 operands at the output's shape (the ConvNeXt
/// LayerNorm scale then no longer fits LRAM).
static bool isOneKernelRegion(const I8TableRegion &region) {
    if (!region.sourceMap.isIdentity())
        return false;
    // The values computed from the activation, members in producer-to-consumer order
    // (collectRegion puts every consumer before its producers; an absorbed constant table lookup
    // is rejected below because it is not rescale-only and has one input).
    llvm::SmallPtrSet<Value, 8> fromSource{region.source};
    linalg::GenericOp combine;
    for (linalg::GenericOp member : llvm::reverse(region.members)) {
        if (llvm::any_of(member.getDpsInputs(), [&](Value in) { return fromSource.contains(in); }))
            fromSource.insert(member.getResult(0));
        if (isRescaleOnly(member))
            continue;
        if (combine || member.getNumDpsInputs() != 2)
            return false;
        combine = member;
    }
    if (!combine)
        return false;

    // One arithmetic op, with the casts and the zero points of its inputs (an add or sub of a
    // constant) that the rescales folded into it
    Operation *op = nullptr;
    for (Operation &bodyOp : combine.getBody()->without_terminator()) {
        if (isa<arith::ConstantOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(bodyOp))
            continue;
        if (isa<arith::AddIOp, arith::SubIOp>(bodyOp) &&
            matchPattern(bodyOp.getOperand(1), m_Constant()))
            continue;
        if (op)
            return false;
        op = &bodyOp;
    }
    auto isFromSource = [&](Value in) { return fromSource.contains(in); };
    if (isa_and_nonnull<arith::AddIOp, arith::SubIOp>(op))
        return true;
    // An integer multiply by a constant tensor (e.g. a DenseNet batch norm scale of shape
    // 1x1x1xC) does not fuse with the rescale of its activation, whose i16 result then goes
    // through XRAM: the table, which fuses with the next conv, is faster there
    if (isa_and_nonnull<arith::MulIOp>(op))
        return llvm::all_of(combine.getDpsInputs(), isFromSource);
    return isa_and_nonnull<arith::MulFOp>(op) &&
           !llvm::all_of(combine.getDpsInputs(), isFromSource);
}

/// Replay the region once for each activation value, at the width of its result. Entry i
/// stands for the activation value i - 128, matching how the table body indexes a signed i8.
/// Fails if the region uses something the evaluator cannot replay, or yields a value the
/// result type cannot hold.
static std::optional<SmallVector<APInt>> evaluateTable(Value source, Value result, unsigned width) {
    RegionEvaluator evaluator(source);
    SmallVector<APInt> table;
    for (int i = 0; i < kTableSize; ++i) {
        auto value = evaluator.evaluate(result, int8_t(i - kTableBias));
        if (!value || !fitsSigned(*value, width)) {
            LLVM_DEBUG(
                llvm::dbgs() << "[PreCalcI8Table] not replayable at activation " << (i - kTableBias)
                             << "\n"
            );
            return std::nullopt;
        }
        table.push_back(APInt(width, *value, /*isSigned=*/true));
    }
    return table;
}

/// Whether `user` of a shared constant table `lookup` leads to a candidate root that
/// PreCalcI8TablePattern can fold into a table reading `source`.
static bool userFoldsLookup(Operation *user, linalg::GenericOp lookup, Value source) {
    constexpr int kMaxChain = 32;
    SmallVector<linalg::GenericOp> candidateRoots;
    Operation *cur = user;
    for (int depth = 0; depth < kMaxChain; ++depth) {
        auto generic = dyn_cast<linalg::GenericOp>(cur);
        if (!generic || generic.getNumResults() != 1)
            break;
        if (isCandidateRoot(generic))
            candidateRoots.push_back(generic);
        if (!hasSingleUserOp(generic.getResult(0)))
            break;
        cur = *generic.getResult(0).getUsers().begin();
    }

    for (linalg::GenericOp root : llvm::reverse(candidateRoots)) {
        auto region = collectRegion(root, source, /*sharedLookup=*/lookup);
        if (!region || isOneKernelRegion(*region))
            continue;
        unsigned width =
            cast<RankedTensorType>(root.getResult(0).getType()).getElementTypeBitWidth();
        if (evaluateTable(source, root.getResult(0), width))
            return true;
    }
    return false;
}

/// Whether every distinct user of a shared constant table `lookup` folds into a table reading
/// the lookup's i8 input, so that absorbing the lookup lets it go away completely.
static bool canAbsorbSharedLookup(linalg::GenericOp lookup) {
    Value source = lookup.getInputs()[0];
    auto sourceType = dyn_cast<RankedTensorType>(source.getType());
    if (!sourceType || !sourceType.hasStaticShape() || !sourceType.getElementType().isInteger(8))
        return false;
    SmallPtrSet<Operation *, 8> distinctUsers;
    for (Operation *user : lookup.getResult(0).getUsers()) {
        if (!distinctUsers.insert(user).second)
            continue;
        if (!userFoldsLookup(user, lookup, source))
            return false;
    }
    return true;
}

/// Precompute an i8-in elementwise region with an i8 or i16 result into a single 256-entry
/// lookup table: the activation takes 256 values, so however many ops the region holds it
/// has only 256 possible results. What goes away with the region are the i16/i32 tensors its
/// intermediate ops materialize and, for a region of several ops, the slice tasks they take.
struct PreCalcI8TablePattern : public OpRewritePattern<linalg::GenericOp> {
    PreCalcI8TablePattern(MLIRContext *context) : OpRewritePattern(context) {
        setDebugName("PreCalcI8TablePattern");
    }

    LogicalResult
    matchAndRewrite(linalg::GenericOp root, PatternRewriter &rewriter) const override {
        auto region = matchI8TableRegion(root);
        if (!region)
            return rewriter.notifyMatchFailure(
                root, "not an i8-in/i8-or-i16-out elementwise region of one activation"
            );
        if (isOneKernelRegion(*region))
            return rewriter.notifyMatchFailure(
                root, "one elementwise kernel computes the region faster than a table"
            );
        LLVM_DEBUG(
            llvm::dbgs() << "[PreCalcI8Table] " << region->members.size()
                         << " generics over activation " << region->source << "\n"
        );

        auto outType = cast<RankedTensorType>(root.getResult(0).getType());
        Type elemType = outType.getElementType();
        auto table =
            evaluateTable(region->source, root.getResult(0), elemType.getIntOrFloatBitWidth());
        if (!table)
            return rewriter.notifyMatchFailure(root, "region is not replayable");

        Location loc = root.getLoc();
        auto i8Type = rewriter.getIntegerType(8);
        rewriter.setInsertionPoint(root);

        // A region that gives the same answer for every activation value is a constant, not
        // a table: fill the result with it. E.g. a quantized LayerNorm whose per-pixel scale
        // saturates, which would otherwise run its f32 dequantize / requantize chain.
        if (llvm::all_equal(*table)) {
            LLVM_DEBUG(
                llvm::dbgs() << "[PreCalcI8Table] constant region of " << region->members.size()
                             << " generics: " << (*table)[0].getSExtValue() << "\n"
            );
            Value value = arith::ConstantOp::create(
                rewriter, loc, rewriter.getIntegerAttr(elemType, (*table)[0])
            );
            Value empty =
                tensor::EmptyOp::create(rewriter, loc, outType.getShape(), elemType).getResult();
            Value fill = linalg::FillOp::create(rewriter, loc, value, empty).getResult(0);
            rewriter.replaceOp(root, fill);
            for (linalg::GenericOp member : region->members) {
                if (member != root && member.getResult(0).use_empty())
                    rewriter.eraseOp(member);
            }
            return success();
        }

        // A region that gives back every activation value unchanged, e.g. a dequantize and a
        // quantize with the same scale and zero point around a reshape, is no table at all.
        // Not when it broadcasts the activation: the broadcast left alone, read from the
        // activation's producer, then no longer tiles (the ConvNeXt LayerNorm scale on SR200,
        // whose trained weights make it an identity, failed LRAM allocation). Not with an i16
        // result either: the i8 activation does not have the type of the result.
        bool isIdentity = region->sourceMap.isIdentity() && elemType == i8Type &&
                          llvm::all_of(llvm::seq<int>(0, kTableSize), [&](int i) {
                              return (*table)[i].getSExtValue() == i - kTableBias;
                          });

        Value result = region->source;
        if (isIdentity) {
            LLVM_DEBUG(
                llvm::dbgs() << "[PreCalcI8Table] identity region of " << region->members.size()
                             << " generics\n"
            );
        }
        else {
            auto tableType = RankedTensorType::get({kTableSize}, elemType);
            Value tableConst =
                arith::ConstantOp::create(rewriter, loc, DenseElementsAttr::get(tableType, *table));

            // An elementwise generic mapping each i8 activation to table[value + 128]. It runs
            // at the activation's shape: the table lowering reads its input as a dense tensor
            // of the output's shape, so a region that broadcasts the activation is broadcast
            // after the lookup instead.
            auto sourceType = cast<RankedTensorType>(region->source.getType());
            auto lookupType = RankedTensorType::get(sourceType.getShape(), elemType);
            auto identityMap = rewriter.getMultiDimIdentityMap(lookupType.getRank());
            SmallVector<AffineMap> maps{identityMap, identityMap};
            SmallVector<utils::IteratorType> iterTypes(
                lookupType.getRank(), utils::IteratorType::parallel
            );
            Value init =
                tensor::EmptyOp::create(rewriter, loc, lookupType.getShape(), elemType).getResult();

            auto lookupOp = linalg::GenericOp::create(
                rewriter, loc, TypeRange{lookupType}, ValueRange{region->source}, ValueRange{init},
                maps, iterTypes
            );
            Block *body = rewriter.createBlock(
                &lookupOp.getRegion(), lookupOp.getRegion().end(), TypeRange{i8Type, elemType},
                SmallVector<Location>(2, loc)
            );
            rewriter.setInsertionPointToStart(body);
            Value index = arith::IndexCastOp::create(
                rewriter, loc, rewriter.getIndexType(), body->getArgument(0)
            );
            Value biased = arith::AddIOp::create(
                rewriter, loc, index, arith::ConstantIndexOp::create(rewriter, loc, kTableBias)
            );
            linalg::YieldOp::create(
                rewriter, loc,
                tensor::ExtractOp::create(rewriter, loc, tableConst, ValueRange{biased}).getResult()
            );
            rewriter.setInsertionPointAfter(lookupOp);
            result = lookupOp.getResult(0);
        }

        if (!region->sourceMap.isIdentity()) {
            // Broadcast the looked-up values to the root's shape, through the map the region
            // read the activation with.
            auto rootMap = rewriter.getMultiDimIdentityMap(outType.getRank());
            Value broadcastInit =
                tensor::EmptyOp::create(rewriter, loc, outType.getShape(), elemType).getResult();
            result =
                linalg::GenericOp::create(
                    rewriter, loc, TypeRange{outType}, ValueRange{result},
                    ValueRange{broadcastInit}, SmallVector<AffineMap>{region->sourceMap, rootMap},
                    SmallVector<utils::IteratorType>(
                        outType.getRank(), utils::IteratorType::parallel
                    ),
                    [](OpBuilder &b, Location l, ValueRange args) {
                        linalg::YieldOp::create(b, l, ValueRange{args[0]});
                    }
                ).getResult(0);
        }

        rewriter.replaceOp(root, result);
        // Erase explicitly so the driver cannot hand this pattern the same ops again.
        // collectRegion puts every consumer before its producers, so each erase drops the last
        // use of the next; the old tables and constants lose their last use with them. A
        // producer that other ops also read (a dequantize) stays for them.
        for (linalg::GenericOp member : region->members) {
            if (member != root && member.getResult(0).use_empty())
                rewriter.eraseOp(member);
        }
        return success();
    }
};

/// Whether `op` is a unary elementwise generic from `in` to `out` element types.
static bool
isUnaryElementwise(Operation *op, function_ref<bool(Type)> in, function_ref<bool(Type)> out) {
    auto generic = dyn_cast_or_null<linalg::GenericOp>(op);
    return generic && isUnaryElementwiseGeneric(generic) &&
           in(getElementTypeOrSelf(generic.getDpsInputs()[0].getType())) &&
           out(getElementTypeOrSelf(generic.getResult(0).getType()));
}

/// Whether the tensor.expand_shape that owns `operand` may move above the generic that produces
/// it: an i8-to-f32 elementwise generic (a dequantize) that only the reshape reads, with only
/// f32-to-i8 elementwise generics (requantizes) reading the reshape. The region of a table stops
/// at a reshape between two of its generics, and the f32 result of a dequantize cannot be its
/// activation. So the dequantize and the requantize stayed in f32, on the host: e.g. the slices
/// of a QDQ input, which dispatch creation loads rank-reduced (tensor<47xi8>) and expands back
/// (tensor<1x47xf32>). With the reshape above it, the dequantize reads the reshaped i8 tensor,
/// and the region goes from there to the requantize. A dequantize read otherwise (e.g. the
/// weight of a matmul) keeps its reshape, which the patterns of its reader expect.
static bool isExpandBetweenDequantizeAndRequantize(OpOperand *operand) {
    auto isI8 = [](Type type) { return type.isInteger(8); };
    auto isF32 = [](Type type) { return type.isF32(); };
    auto expand = dyn_cast<tensor::ExpandShapeOp>(operand->getOwner());
    if (!expand || expand->use_empty())
        return false;
    Operation *producer = operand->get().getDefiningOp();
    if (!producer || !producer->hasOneUse() || !isUnaryElementwise(producer, isI8, isF32))
        return false;
    return llvm::all_of(expand->getUsers(), [&](Operation *user) {
        return isUnaryElementwise(user, isF32, isI8);
    });
}

} // namespace

void populatePreCalcI8TablePatterns(MLIRContext *context, RewritePatternSet &patterns) {
    if (clDisablePreCalcI8Table)
        return;
    patterns.add<PreCalcI8TablePattern>(context);
    linalg::populateFoldReshapeOpsByExpansionPatterns(
        patterns, isExpandBetweenDequantizeAndRequantize
    );
}

} // namespace mlir::syna::torq
