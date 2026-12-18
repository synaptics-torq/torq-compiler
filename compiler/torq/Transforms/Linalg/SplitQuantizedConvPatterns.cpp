// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Rewrites a quantized conv (linalg.conv_2d_nchw_fchw_q) whose kernel, after dilation, is taller
// than the HW limit into convs that QConv2DConvert lowers. The conv1ds of the torch frontend
// reach here as conv2ds with a unit W axis ([N, C, L, 1]), followed by their tail: the bias add,
// a collapse to [N, F, L], the dequantization and the requantization to i8. QConv2DConvert fuses
// the tail into the torq_hl.conv2d only when it follows the conv, so each rewrite builds the
// tail again after its new convs (cloneQConvTail) and moves only the i8 results.
//
// - SplitTransposedQConvIntoPhases: a transposed conv with stride s reaches here as a stride-1
//   conv over its input upsampled with the input zero point (an insert_slice with stride s into
//   a fill). The outputs o = s * q + r of one phase r read the taps firstTap(r) + s * t of the
//   kernel only, one input apart: each phase is a stride-1 conv over the input with about K / s
//   taps, and its i8 result goes into the output with an insert_slice of stride s. This is the
//   TOSA TransposeConv2DStride2PhaseSplit for any stride, on the linalg form. The upsampled conv
//   multiplies s - 1 zero points for each input it reads.
// - DilatedQConvToRows: as DilatedConv1DToConv2DPattern (OptimizeConv1DPattern.cpp) for a float
//   conv1d, a dilation-d conv runs as a dilation-1 [K, 1] conv over the input cut into rows of d
//   columns. The input gets zero points at the end up to a whole number of rows, and the extra
//   outputs of the last row are sliced off the i8 result.

#include "Patterns.h"

#include "torq/Utils/HwInfo.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"

#include <algorithm>

namespace mlir::syna::torq {

namespace {

// The spatial dims start at dim 2, in the conv result [N, F, H, W] and in its collapse
// [N, F, H * W].
constexpr unsigned kFirstSpatialDim = 2;

// The tail of a conv has a bias add, a collapse, a dequantization and a requantization.
constexpr size_t kMaxTailOps = 6;

// True if `map` reads no spatial dim: the operand is per channel or a scalar.
bool readsNoSpatialDim(AffineMap map) {
    for (unsigned d = kFirstSpatialDim; d < map.getNumDims(); ++d)
        if (map.isFunctionOfDim(d))
            return false;
    return true;
}

// The broadcast of a per-channel value ([F] to [N, F, ...]) that defines `value`, or a null op.
linalg::BroadcastOp getChannelBroadcast(Value value) {
    auto broadcast = value.getDefiningOp<linalg::BroadcastOp>();
    if (!broadcast)
        return nullptr;
    int64_t rank = broadcast.getInit().getType().getRank();
    for (int64_t d = kFirstSpatialDim; d < rank; ++d)
        if (!llvm::is_contained(broadcast.getDimensions(), d))
            return nullptr;
    return broadcast;
}

// True if `generic` is an elementwise step of a conv tail on `chain`: it reads `chain` and writes
// its result at the same positions, and its other inputs are per channel or scalars.
bool isTailStep(linalg::GenericOp generic, Value chain) {
    if (!linalg::isElementwise(generic) || generic.getNumResults() != 1 ||
        generic.hasIndexSemantics() ||
        generic.payloadUsesValueFromOperand(generic.getDpsInitOperand(0)) ||
        !generic.getMatchingIndexingMap(generic.getDpsInitOperand(0)).isIdentity())
        return false;
    return llvm::all_of(generic.getDpsInputOperands(), [&](OpOperand *input) {
        AffineMap map = generic.getMatchingIndexingMap(input);
        if (input->get() == chain || getChannelBroadcast(input->get()))
            return map.isIdentity();
        return readsNoSpatialDim(map);
    });
}

// True if `collapse` merges spatial dims only, keeping N and F.
bool isSpatialCollapse(tensor::CollapseShapeOp collapse) {
    SmallVector<ReassociationIndices> groups = collapse.getReassociationIndices();
    return groups.size() > kFirstSpatialDim && groups[0] == ReassociationIndices{0} &&
           groups[1] == ReassociationIndices{1};
}

// The ops from the result of a quantized conv to its requantization (an integer narrower than
// the accumulator), each the only user of the result of the op before: tail steps (bias add,
// dequantization, requantization) and spatial collapses. Empty if the tail has another form.
SmallVector<Operation *> getQConvTail(Value convResult) {
    unsigned accWidth = getElementTypeOrSelf(convResult.getType()).getIntOrFloatBitWidth();
    SmallVector<Operation *> tail;
    Value chain = convResult;
    while (chain.hasOneUse() && tail.size() < kMaxTailOps) {
        Operation *user = *chain.getUsers().begin();
        auto generic = dyn_cast<linalg::GenericOp>(user);
        auto collapse = dyn_cast<tensor::CollapseShapeOp>(user);
        if (!(generic && isTailStep(generic, chain)) && !(collapse && isSpatialCollapse(collapse)))
            return {};
        tail.push_back(user);
        chain = user->getResult(0);
        Type type = getElementTypeOrSelf(chain.getType());
        if (generic && type.isInteger() && type.getIntOrFloatBitWidth() < accWidth)
            return tail;
    }
    return {};
}

// Builds `step` again on `chain`, which replaces its input `oldChain` and has other spatial
// extents. A per-channel broadcast input is built again with the new shape.
Value cloneTailStep(
    PatternRewriter &rewriter, linalg::GenericOp step, Value oldChain, Value chain
) {
    Location loc = step.getLoc();
    ArrayRef<int64_t> shape = cast<RankedTensorType>(chain.getType()).getShape();
    IRMapping mapping;
    mapping.map(oldChain, chain);
    for (Value input : step.getDpsInputs()) {
        linalg::BroadcastOp broadcast = getChannelBroadcast(input);
        if (input == oldChain || !broadcast)
            continue;
        Value init = tensor::EmptyOp::create(
            rewriter, loc, shape, broadcast.getInit().getType().getElementType()
        );
        mapping.map(
            input, linalg::BroadcastOp::create(
                       rewriter, loc, broadcast.getInput(), init, broadcast.getDimensions()
                   )
                       ->getResult(0)
        );
    }
    // The init is set after the clone: it can be an input too (the body does not read it).
    Type elementType = getElementTypeOrSelf(step.getResult(0).getType());
    Value init = tensor::EmptyOp::create(rewriter, loc, shape, elementType);
    auto clone = cast<linalg::GenericOp>(rewriter.clone(*step, mapping));
    clone.getDpsInitsMutable()[0].assign(init);
    clone.getResult(0).setType(cast<RankedTensorType>(init.getType()));
    return clone.getResult(0);
}

// Builds `tail`, the tail of `oldConv`, again on `newConv`, a conv result with other spatial
// extents. Returns the new requantized result.
Value cloneQConvTail(
    PatternRewriter &rewriter, ArrayRef<Operation *> tail, Value oldConv, Value newConv
) {
    Value oldChain = oldConv;
    Value chain = newConv;
    for (Operation *op : tail) {
        if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(op))
            chain = tensor::CollapseShapeOp::create(
                rewriter, op->getLoc(), chain, collapse.getReassociationIndices()
            );
        else
            chain = cloneTailStep(rewriter, cast<linalg::GenericOp>(op), oldChain, chain);
        oldChain = op->getResult(0);
    }
    return chain;
}

// Erases the conv and its tail but the last op, which the caller replaced.
void eraseConvAndTail(PatternRewriter &rewriter, Operation *convOp, ArrayRef<Operation *> tail) {
    for (Operation *op : llvm::reverse(tail.drop_back()))
        rewriter.eraseOp(op);
    rewriter.eraseOp(convOp);
}

// The static values of a dense i64 attribute (strides, dilations).
SmallVector<int64_t> getI64Values(DenseIntElementsAttr attr) {
    return llvm::to_vector(attr.getValues<int64_t>());
}

// The conv of `convOp` on a new input, filter and result shape, with its zero points, a zero
// accumulator and unit strides and dilations.
Value buildConv(
    PatternRewriter &rewriter, linalg::Conv2DNchwFchwQOp convOp, Value input, Value filter,
    ArrayRef<int64_t> resultShape
) {
    Location loc = convOp.getLoc();
    Type accType = getElementTypeOrSelf(convOp.getResult(0).getType());
    Value empty = tensor::EmptyOp::create(rewriter, loc, resultShape, accType);
    Value zero = arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(accType));
    Value init = linalg::FillOp::create(rewriter, loc, zero, empty).getResult(0);
    auto ones = rewriter.getI64TensorAttr({1, 1});
    return linalg::Conv2DNchwFchwQOp::create(
               rewriter, loc, init.getType(),
               ValueRange{input, filter, convOp.getInputs()[2], convOp.getInputs()[3]},
               ValueRange{init}, ones, ones
    )
        ->getResult(0);
}

// True if the accumulator of `convOp` starts at zero.
bool hasZeroInit(linalg::Conv2DNchwFchwQOp convOp) {
    auto fill = convOp.getOutputs()[0].getDefiningOp<linalg::FillOp>();
    return fill && isZeroInteger(fill.getInputs()[0]);
}

// `value` [N, C, L] padded with `padValue` to the extent `size` on dim 2: `low` elements before.
Value padDim2(
    PatternRewriter &rewriter, Location loc, Value value, int64_t low, int64_t size, Value padValue
) {
    auto type = cast<RankedTensorType>(value.getType());
    int64_t high = size - low - type.getDimSize(2);
    if (low == 0 && high == 0)
        return value;
    SmallVector<int64_t> shape(type.getShape());
    shape[2] = size;
    SmallVector<OpFoldResult> lows(type.getRank(), rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> highs(type.getRank(), rewriter.getIndexAttr(0));
    lows[2] = rewriter.getIndexAttr(low);
    highs[2] = rewriter.getIndexAttr(high);
    return tensor::PadOp::create(rewriter, loc, type.clone(shape), value, lows, highs, padValue);
}

// `value` cut to the elements [begin, end) on dim 2 (unit strides).
Value sliceDim2(PatternRewriter &rewriter, Location loc, Value value, int64_t begin, int64_t end) {
    auto type = cast<RankedTensorType>(value.getType());
    if (begin == 0 && end == type.getDimSize(2))
        return value;
    SmallVector<int64_t> offsets(type.getRank(), 0), sizes(type.getShape());
    offsets[2] = begin;
    sizes[2] = end - begin;
    MLIRContext *ctx = rewriter.getContext();
    return tensor::ExtractSliceOp::create(
        rewriter, loc, value, getAsIndexOpFoldResult(ctx, offsets),
        getAsIndexOpFoldResult(ctx, sizes),
        getAsIndexOpFoldResult(ctx, SmallVector<int64_t>(type.getRank(), 1))
    );
}

//===----------------------------------------------------------------------===//
// SplitTransposedQConvIntoPhases
//===----------------------------------------------------------------------===//

// The input of a transposed conv upsampled for a stride-1 conv: the inputs of `source`, a
// rank-reduced [N, C, M, 1] at most, go to offset + stride * i on dim 2 of a tensor filled with
// `zeroPoint`.
struct UpsampledInput {
    Value source;
    RankedTensorType type; // [N, C, M, 1]
    int64_t offset;
    int64_t stride;
    Value zeroPoint;
};

std::optional<UpsampledInput> matchUpsampledInput(linalg::Conv2DNchwFchwQOp convOp) {
    auto insert = convOp.getInputs()[0].getDefiningOp<tensor::InsertSliceOp>();
    auto fill = insert ? insert.getDest().getDefiningOp<linalg::FillOp>() : nullptr;
    if (!fill || ShapedType::isDynamicShape(insert.getStaticOffsets()) ||
        ShapedType::isDynamicShape(insert.getStaticSizes()) ||
        ShapedType::isDynamicShape(insert.getStaticStrides()))
        return std::nullopt;
    ArrayRef<int64_t> offsets = insert.getStaticOffsets();
    ArrayRef<int64_t> sizes = insert.getStaticSizes();
    ArrayRef<int64_t> strides = insert.getStaticStrides();
    ArrayRef<int64_t> destShape = insert.getDestType().getShape();
    if (destShape.size() != 4 || offsets[0] != 0 || offsets[1] != 0 || offsets[3] != 0 ||
        sizes[0] != destShape[0] || sizes[1] != destShape[1] || sizes[3] != 1 ||
        destShape[3] != 1 || strides[0] != 1 || strides[1] != 1 || strides[2] < 2 ||
        strides[3] != 1)
        return std::nullopt;
    // The fill must be the input zero point: the conv subtracts it from every input.
    std::optional<int64_t> fillValue = getConstantIntValue(fill.getInputs()[0]);
    std::optional<int64_t> inputZp = getConstantIntValue(convOp.getInputs()[2]);
    if (!fillValue || !inputZp || *fillValue != *inputZp)
        return std::nullopt;
    return UpsampledInput{
        insert.getSource(), insert.getDestType().clone(sizes), offsets[2], strides[2],
        fill.getInputs()[0]
    };
}

// The phase r of a stride-1 conv with K taps over an upsampled input: its outputs
// o = s * q + r, for q < outSize, read the taps firstTap + s * t, for t < taps, at the inputs
// firstInput + q + t.
struct Phase {
    int64_t firstTap;
    int64_t taps;
    int64_t firstInput;
    int64_t outSize;
};

Phase getPhase(const UpsampledInput &up, int64_t kernel, int64_t outSize, int64_t r) {
    int64_t s = up.stride;
    Phase phase;
    // Output o reads the upsampled element o + k, an input when o + k = offset + s * i.
    phase.firstTap = ((up.offset - r) % s + s) % s;
    phase.taps = std::max<int64_t>(llvm::divideCeil(kernel - phase.firstTap, s), 0);
    // r + firstTap - offset is a multiple of s.
    phase.firstInput = (r + phase.firstTap - up.offset) / s;
    phase.outSize = std::max<int64_t>(llvm::divideCeil(outSize - r, s), 0);
    return phase;
}

// True if QConv2DConvert can take the conv of `phase` and it reads at least one input (a phase
// with only zero points would give the bias).
bool isLowerablePhase(const Phase &phase, int64_t inputSize) {
    int64_t end = phase.firstInput + phase.outSize + phase.taps - 1;
    return phase.taps >= 1 && phase.taps <= HwInfo::nss_max_kernel_height && phase.outSize >= 1 &&
           phase.firstInput < inputSize && end > 0;
}

// The requantized result of `phase`: its stride-1 conv over the inputs it reads (the zero point
// outside the input), then a copy of `tail`.
Value buildPhase(
    PatternRewriter &rewriter, linalg::Conv2DNchwFchwQOp convOp, ArrayRef<Operation *> tail,
    const UpsampledInput &up, Value input, const Phase &phase
) {
    Location loc = convOp.getLoc();
    int64_t begin = phase.firstInput;
    int64_t size = phase.outSize + phase.taps - 1;
    int64_t inputSize = up.type.getDimSize(2);
    int64_t cropBegin = std::max<int64_t>(begin, 0);
    int64_t cropEnd = std::min(begin + size, inputSize);
    Value phaseInput = sliceDim2(rewriter, loc, input, cropBegin, cropEnd);
    phaseInput = padDim2(rewriter, loc, phaseInput, cropBegin - begin, size, up.zeroPoint);

    Value filter = convOp.getInputs()[1];
    auto filterType = cast<RankedTensorType>(filter.getType());
    MLIRContext *ctx = rewriter.getContext();
    Value phaseFilter = tensor::ExtractSliceOp::create(
        rewriter, loc, filter, getAsIndexOpFoldResult(ctx, {0, 0, phase.firstTap, 0}),
        getAsIndexOpFoldResult(
            ctx, {filterType.getDimSize(0), filterType.getDimSize(1), phase.taps, 1}
        ),
        getAsIndexOpFoldResult(ctx, {1, 1, up.stride, 1})
    );

    auto resultType = cast<RankedTensorType>(convOp.getResult(0).getType());
    Value phaseConv = buildConv(
        rewriter, convOp, phaseInput, phaseFilter,
        {resultType.getDimSize(0), resultType.getDimSize(1), phase.outSize, 1}
    );
    return cloneQConvTail(rewriter, tail, convOp.getResult(0), phaseConv);
}

// `phaseResult` inserted into `result` at the outputs r + s * q (dim 2).
Value insertPhase(
    PatternRewriter &rewriter, Location loc, Value phaseResult, Value result, int64_t r, int64_t s
) {
    auto type = cast<RankedTensorType>(phaseResult.getType());
    SmallVector<int64_t> offsets(type.getRank(), 0), strides(type.getRank(), 1);
    offsets[2] = r;
    strides[2] = s;
    MLIRContext *ctx = rewriter.getContext();
    return tensor::InsertSliceOp::create(
        rewriter, loc, phaseResult, result, getAsIndexOpFoldResult(ctx, offsets),
        getAsIndexOpFoldResult(ctx, type.getShape()), getAsIndexOpFoldResult(ctx, strides)
    );
}

struct SplitTransposedQConvIntoPhases : OpRewritePattern<linalg::Conv2DNchwFchwQOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(linalg::Conv2DNchwFchwQOp convOp, PatternRewriter &rewriter) const override {
        auto filterType = cast<RankedTensorType>(convOp.getInputs()[1].getType());
        auto resultType = cast<RankedTensorType>(convOp.getResult(0).getType());
        if (!filterType.hasStaticShape() || !resultType.hasStaticShape() ||
            filterType.getDimSize(3) != 1 || resultType.getDimSize(3) != 1)
            return rewriter.notifyMatchFailure(convOp, "not a static conv1d as conv2d");
        int64_t kernel = filterType.getDimSize(2);
        if (kernel <= HwInfo::nss_max_kernel_height)
            return rewriter.notifyMatchFailure(convOp, "QConv2DConvert takes this kernel");
        if (llvm::any_of(getI64Values(convOp.getStrides()), [](int64_t s) { return s != 1; }) ||
            llvm::any_of(getI64Values(convOp.getDilations()), [](int64_t d) { return d != 1; }))
            return rewriter.notifyMatchFailure(convOp, "not a stride-1 undilated conv");
        std::optional<UpsampledInput> up = matchUpsampledInput(convOp);
        if (!up || !hasZeroInit(convOp))
            return rewriter.notifyMatchFailure(convOp, "not a transposed conv");
        SmallVector<Operation *> tail = getQConvTail(convOp.getResult(0));
        if (tail.empty())
            return rewriter.notifyMatchFailure(convOp, "no requantization tail");

        int64_t outSize = resultType.getDimSize(2);
        SmallVector<Phase> phases;
        for (int64_t r = 0; r < up->stride; ++r) {
            phases.push_back(getPhase(*up, kernel, outSize, r));
            if (!isLowerablePhase(phases.back(), up->type.getDimSize(2)))
                return rewriter.notifyMatchFailure(convOp, "a phase the HW cannot run");
        }

        // The operands of the tail can be defined after the conv.
        Operation *quantOp = tail.back();
        rewriter.setInsertionPoint(quantOp);
        Location loc = convOp.getLoc();
        Value input = up->source;
        if (input.getType() != up->type) {
            auto reassociation =
                getReassociationIndicesForReshape(cast<ShapedType>(input.getType()), up->type);
            if (!reassociation)
                return rewriter.notifyMatchFailure(convOp, "unexpected rank-reduced input");
            input = tensor::ExpandShapeOp::create(rewriter, loc, up->type, input, *reassociation);
        }
        auto finalType = cast<RankedTensorType>(quantOp->getResult(0).getType());
        Value result = tensor::EmptyOp::create(
            rewriter, loc, finalType.getShape(), finalType.getElementType()
        );
        for (auto [r, phase] : llvm::enumerate(phases)) {
            Value phaseResult = buildPhase(rewriter, convOp, tail, *up, input, phase);
            result = insertPhase(rewriter, loc, phaseResult, result, r, up->stride);
        }
        rewriter.replaceOp(quantOp, result);
        eraseConvAndTail(rewriter, convOp, tail);
        return success();
    }
};

//===----------------------------------------------------------------------===//
// DilatedQConvToRows
//===----------------------------------------------------------------------===//

struct DilatedQConvToRows : OpRewritePattern<linalg::Conv2DNchwFchwQOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(linalg::Conv2DNchwFchwQOp convOp, PatternRewriter &rewriter) const override {
        Value input = convOp.getInputs()[0];
        auto inputType = cast<RankedTensorType>(input.getType());
        auto filterType = cast<RankedTensorType>(convOp.getInputs()[1].getType());
        auto resultType = cast<RankedTensorType>(convOp.getResult(0).getType());
        if (!inputType.hasStaticShape() || !filterType.hasStaticShape() ||
            !resultType.hasStaticShape() || inputType.getDimSize(3) != 1 ||
            filterType.getDimSize(3) != 1)
            return rewriter.notifyMatchFailure(convOp, "not a static conv1d as conv2d");
        SmallVector<int64_t> dilations = getI64Values(convOp.getDilations());
        int64_t d = dilations[0];
        int64_t kernel = filterType.getDimSize(2);
        if (llvm::any_of(getI64Values(convOp.getStrides()), [](int64_t s) { return s != 1; }) ||
            dilations[1] != 1 || d <= 1)
            return rewriter.notifyMatchFailure(convOp, "not a stride-1 dilated conv");
        if (kernel + (kernel - 1) * (d - 1) <= HwInfo::nss_max_kernel_height ||
            kernel > HwInfo::nss_max_kernel_height)
            return rewriter.notifyMatchFailure(convOp, "QConv2DConvert takes it, or no row conv");
        std::optional<int64_t> inputZp = getConstantIntValue(convOp.getInputs()[2]);
        SmallVector<Operation *> tail = getQConvTail(convOp.getResult(0));
        if (!inputZp || !hasZeroInit(convOp) || tail.empty() ||
            !llvm::any_of(tail, llvm::IsaPred<tensor::CollapseShapeOp>))
            return rewriter.notifyMatchFailure(convOp, "no requantized conv1d tail");

        // Output w = h * d + p reads the inputs (h + j) * d + p: row h + j of column p.
        int64_t outSize = resultType.getDimSize(2);
        int64_t outRows = llvm::divideCeil(outSize, d);
        int64_t inRows = outRows + kernel - 1;
        Operation *quantOp = tail.back();
        rewriter.setInsertionPoint(quantOp);
        Location loc = convOp.getLoc();
        Value rows = tensor::CollapseShapeOp::create(
            rewriter, loc, input, SmallVector<ReassociationIndices>{{0}, {1}, {2, 3}}
        );
        Value zeroPoint = arith::ConstantOp::create(
            rewriter, loc, rewriter.getIntegerAttr(inputType.getElementType(), *inputZp)
        );
        rows = padDim2(rewriter, loc, rows, 0, inRows * d, zeroPoint);
        rows = tensor::ExpandShapeOp::create(
            rewriter, loc,
            inputType.clone({inputType.getDimSize(0), inputType.getDimSize(1), inRows, d}), rows,
            SmallVector<ReassociationIndices>{{0}, {1}, {2, 3}}
        );
        Value conv = buildConv(
            rewriter, convOp, rows, convOp.getInputs()[1],
            {resultType.getDimSize(0), resultType.getDimSize(1), outRows, d}
        );
        Value result = cloneQConvTail(rewriter, tail, convOp.getResult(0), conv);
        rewriter.replaceOp(quantOp, sliceDim2(rewriter, loc, result, 0, outSize));
        eraseConvAndTail(rewriter, convOp, tail);
        return success();
    }
};

} // namespace

void populateSplitQuantizedConvPatterns(MLIRContext *ctx, RewritePatternSet &patterns) {
    patterns.add<SplitTransposedQConvIntoPhases, DilatedQConvToRows>(ctx);
}

} // namespace mlir::syna::torq
