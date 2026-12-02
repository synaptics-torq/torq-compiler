// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The TFLite to TOSA conversion puts a tosa.slice in front of a strided convolution whose input
// size the stride does not divide (56 -> 55 for a 1x1 stride-2 convolution). IREE
// (BubbleUpExpandShapes) moves this slice up through the single-use elementwise generics and
// stops at the result of the quantized convolution before them:
//
//   %acc  = linalg.conv_2d_nhwc_hwcf ...                         : 1x56x56xC i32
//   %s    = tensor.extract_slice %acc[0, 0, 0, 0] [1, 55, 55, C] : 55x55xC   i32
//   %bias = linalg.generic ins(%s, slice(%biasBroadcast))        : bias add
//   %izp  = linalg.generic ins(%bias, %weightSum)                : input zero-point correction
//   %out  = linalg.generic ins(%izp, %multiplier, %shift)        : rescale to i8
//
// The slice separates the convolution from its tail (bias add, zero-point correction and
// rescale), so they are not lowered together to one torq_hl.conv2d: the bias add becomes an i32
// add and the two other generics run on CSS (#3171).
//
// The pattern moves the slice below the tail:
//
//   %bias = linalg.generic ins(%acc, %biasBroadcast)             : 1x56x56xC i32
//   %izp  = linalg.generic ins(%bias, %weightSum)
//   %out  = linalg.generic ins(%izp, %multiplier, %shift)        : 1x56x56xC i8
//   %s    = tensor.extract_slice %out[0, 0, 0, 0] [1, 55, 55, C] : 55x55xC   i8
//
// The tail is the single-use chain of elementwise generics from the slice to the first op that
// gives a narrower integer than the accumulator (the rescale). The slice moves only when it can
// move below the whole tail.
//
// Only an integer accumulator that is wider than the input of the convolution is handled
// (isWiderThanInput). This check rejects a float convolution, whose tail has no op that shows
// where it ends, and a max pooling, which has no tail.
//
// SinkExtractSliceThroughElementwisePattern (OptimizeConv1DPattern.cpp) is related: it moves a
// slice that crops one dimension below one op whose inputs are all slices, for the bias add of
// a float ConvTranspose. It does not move a slice below an op with a per-channel input.

#include "Patterns.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"

namespace mlir::syna::torq {

namespace {

// True if `generic` computes each element of its single result from the elements at the same
// position of its inputs (or from element 0 of a unit dimension), without reading its init or
// the loop indices. Such an op gives the same elements on a slice of its inputs as on the whole
// inputs. On the whole inputs it also computes the elements outside the slice, so its body
// must have no effect and no failure condition (a division for example).
// linalg::isElementwise accepts linalg.index and ops that can fail in the body: the other checks
// reject them.
bool isElementwiseGeneric(linalg::GenericOp generic) {
    if (!linalg::isElementwise(generic) || generic.getNumResults() != 1 ||
        generic.hasIndexSemantics() ||
        generic.payloadUsesValueFromOperand(generic.getDpsInitOperand(0)))
        return false;
    return llvm::all_of(generic.getBody()->without_terminator(), [](Operation &op) {
        return isPure(&op);
    });
}

// True if `value`, the result of `convOp`, has a wider integer type than the input of this op
// (i8 to i32 for a quantized convolution): a tail then narrows it again. A max pooling has the
// convolution interface too, but it keeps the type of its input and has no tail.
bool isWiderThanInput(Value value, linalg::LinalgOp convOp) {
    Type inputType = getElementTypeOrSelf(convOp.getDpsInputOperand(0)->get().getType());
    Type resultType = getElementTypeOrSelf(value.getType());
    return inputType.isInteger() && resultType.isInteger() &&
           inputType.getIntOrFloatBitWidth() < resultType.getIntOrFloatBitWidth();
}

// True if `value` is the accumulator of a convolution (or of a sum pooling): the result of the
// convolution, or of elementwise generics that keep its type and the position of its elements.
// The second case is a bias add that SinkExtractSliceThroughElementwisePattern already moved
// above the slice. Nothing else reads the accumulator: the lowering of the convolution fuses
// its tail only then. Thus the search goes up through single-use values only and visits each
// op one time.
bool isConvAccumulator(Value value) {
    Operation *producer = value.getDefiningOp();
    if (!producer || !value.hasOneUse())
        return false;
    if (isa<linalg::ConvolutionOpInterface>(producer))
        return isWiderThanInput(value, cast<linalg::LinalgOp>(producer));

    auto generic = dyn_cast<linalg::GenericOp>(producer);
    if (!generic || !isElementwiseGeneric(generic))
        return false;
    AffineMap resultMap = generic.getMatchingIndexingMap(generic.getDpsInitOperand(0));
    return llvm::any_of(generic.getDpsInputOperands(), [&](OpOperand *input) {
        return input->get().getType() == value.getType() &&
               generic.getMatchingIndexingMap(input) == resultMap &&
               isConvAccumulator(input->get());
    });
}

// True if `slice` takes a static region with unit strides of the accumulator of a convolution.
bool isSliceOfConvAccumulator(tensor::ExtractSliceOp slice) {
    return slice.getSourceType().hasStaticShape() && slice.hasUnitStride() &&
           !ShapedType::isDynamicShape(slice.getStaticOffsets()) &&
           !ShapedType::isDynamicShape(slice.getStaticSizes()) &&
           isConvAccumulator(slice.getSource());
}

// True if `a` and `b` take the same static region of sources of the same shape.
bool takeSameRegion(tensor::ExtractSliceOp a, tensor::ExtractSliceOp b) {
    return a.getSourceType().getShape() == b.getSourceType().getShape() &&
           a.getType().getShape() == b.getType().getShape() &&
           a.getStaticOffsets() == b.getStaticOffsets() &&
           a.getStaticSizes() == b.getStaticSizes() && a.getStaticStrides() == b.getStaticStrides();
}

// How the loops of a tail op map to the loops of the same op on the unsliced tensors. The
// unsliced op has one loop for each dimension of the slice source.
struct LoopMapping {
    // For each loop of the tail op, the loop of the unsliced op.
    SmallVector<AffineExpr> unslicedLoops;
    // The loops of the tail op that the slice shortens.
    llvm::SmallBitVector shortenedLoops;
};

// `slicedMap` is the indexing map, a permutation, of an operand that has the layout of the
// result of `slice`.
LoopMapping mapLoopsToSliceSource(tensor::ExtractSliceOp slice, AffineMap slicedMap) {
    ArrayRef<int64_t> sourceShape = slice.getSourceType().getShape();
    ArrayRef<int64_t> sizes = slice.getStaticSizes();
    llvm::SmallBitVector droppedDims = slice.getDroppedDims();

    LoopMapping mapping;
    mapping.unslicedLoops.resize(slicedMap.getNumDims());
    mapping.shortenedLoops.resize(slicedMap.getNumDims());
    unsigned resultDim = 0;
    for (unsigned sourceDim = 0; sourceDim < sourceShape.size(); ++sourceDim) {
        if (droppedDims.test(sourceDim))
            continue;
        unsigned loop = slicedMap.getDimPosition(resultDim++);
        mapping.unslicedLoops[loop] = getAffineDimExpr(sourceDim, slice.getContext());
        if (sizes[sourceDim] != sourceShape[sourceDim])
            mapping.shortenedLoops.set(loop);
    }
    return mapping;
}

// A tail op and its operands on the unsliced tensors.
struct UnslicedTailOp {
    linalg::GenericOp slicedOp;
    // The inputs. The one that reads the accumulator is not set: it is the result of the op
    // before this one in the unsliced tail.
    SmallVector<Value> inputs;
    unsigned accumulatorInput;
    // The indexing maps of the inputs, then the map of the result.
    SmallVector<AffineMap> maps;
};

// Returns `tailOp` on the unsliced tensors. `tailOp` reads the accumulator, which has the
// layout of the result of `slice`, through `accumulator`, and writes its result with the same
// permutation of its loops: the result has this layout and this static shape too. An input that
// takes the region of `slice` is replaced by the source of its slice. An other input must not
// depend on a loop that the slice shortens (a per-channel constant for example): it has no elements
// for the positions outside the slice.
std::optional<UnslicedTailOp>
unsliceTailOp(linalg::GenericOp tailOp, OpOperand *accumulator, tensor::ExtractSliceOp slice) {
    if (!isElementwiseGeneric(tailOp) || !tailOp.isDpsInput(accumulator))
        return std::nullopt;
    AffineMap slicedMap = tailOp.getMatchingIndexingMap(accumulator);
    if (!slicedMap.isPermutation() ||
        slicedMap != tailOp.getMatchingIndexingMap(tailOp.getDpsInitOperand(0)) ||
        cast<RankedTensorType>(tailOp.getResult(0).getType()).getShape() !=
            slice.getType().getShape())
        return std::nullopt;

    LoopMapping loops = mapLoopsToSliceSource(slice, slicedMap);
    unsigned sourceRank = slice.getSourceType().getRank();
    AffineMap identityMap = AffineMap::getMultiDimIdentityMap(sourceRank, tailOp.getContext());

    UnslicedTailOp unsliced{tailOp, {}, accumulator->getOperandNumber(), {}};
    for (OpOperand *input : tailOp.getDpsInputOperands()) {
        if (input == accumulator) {
            unsliced.inputs.push_back(Value());
            unsliced.maps.push_back(identityMap);
            continue;
        }
        AffineMap map = tailOp.getMatchingIndexingMap(input);
        auto inputSlice = input->get().getDefiningOp<tensor::ExtractSliceOp>();
        if (inputSlice && map == slicedMap && takeSameRegion(inputSlice, slice)) {
            unsliced.inputs.push_back(inputSlice.getSource());
            unsliced.maps.push_back(identityMap);
            continue;
        }
        if (llvm::any_of(loops.shortenedLoops.set_bits(), [&](unsigned loop) {
                return map.isFunctionOfDim(loop);
            }))
            return std::nullopt;
        unsliced.inputs.push_back(input->get());
        unsliced.maps.push_back(map.replaceDimsAndSymbols(loops.unslicedLoops, {}, sourceRank, 0));
    }
    unsliced.maps.push_back(identityMap);
    return unsliced;
}

// True if `type` is an integer type narrower than `accumulatorType`, an integer type. The
// rescale at the end of a tail gives such a type (i32 to i8).
bool isNarrowerInteger(Type type, Type accumulatorType) {
    return type.isInteger() &&
           type.getIntOrFloatBitWidth() < accumulatorType.getIntOrFloatBitWidth();
}

// Returns the ops of the tail below `slice` on the unsliced tensors, or no op if the slice
// cannot move below the whole tail: a slice below a part of the tail still separates the
// convolution from the remainder. An op that changes the element type to a type that is not a
// narrower integer (a conversion to float for example) is not the end of a tail.
SmallVector<UnslicedTailOp> matchUnslicedTail(tensor::ExtractSliceOp slice) {
    Type accumulatorType = slice.getSourceType().getElementType();
    SmallVector<UnslicedTailOp> tail;
    Value sliced = slice.getResult();
    while (sliced.hasOneUse()) {
        OpOperand &use = *sliced.use_begin();
        auto tailOp = dyn_cast<linalg::GenericOp>(use.getOwner());
        std::optional<UnslicedTailOp> unsliced =
            tailOp ? unsliceTailOp(tailOp, &use, slice) : std::nullopt;
        if (!unsliced)
            break;
        tail.push_back(*unsliced);
        sliced = tailOp.getResult(0);
        Type slicedType = getElementTypeOrSelf(sliced.getType());
        if (isNarrowerInteger(slicedType, accumulatorType))
            return tail;
        if (slicedType != accumulatorType)
            break;
    }
    return {};
}

// Builds `tailOp` on the unsliced tensors in front of the op it replaces, with `accumulator` as
// the unsliced accumulator, and returns its result. The new op takes the body of the op it
// replaces, which the caller then erases.
Value buildUnslicedTailOp(
    const UnslicedTailOp &tailOp, Value accumulator, PatternRewriter &rewriter
) {
    linalg::GenericOp slicedOp = tailOp.slicedOp;
    Location loc = slicedOp.getLoc();
    auto slicedType = cast<RankedTensorType>(slicedOp.getResult(0).getType());
    auto unslicedType = RankedTensorType::get(
        cast<RankedTensorType>(accumulator.getType()).getShape(), slicedType.getElementType()
    );

    SmallVector<Value> inputs = tailOp.inputs;
    inputs[tailOp.accumulatorInput] = accumulator;

    rewriter.setInsertionPoint(slicedOp);
    auto init = tensor::EmptyOp::create(
        rewriter, loc, unslicedType.getShape(), unslicedType.getElementType()
    );
    SmallVector<utils::IteratorType> iterators(
        unslicedType.getRank(), utils::IteratorType::parallel
    );
    auto unslicedOp = linalg::GenericOp::create(
        rewriter, loc, TypeRange{unslicedType}, inputs, ValueRange{init.getResult()}, tailOp.maps,
        iterators
    );
    rewriter.inlineRegionBefore(
        slicedOp.getRegion(), unslicedOp.getRegion(), unslicedOp.getRegion().end()
    );
    unslicedOp->setDiscardableAttrs(slicedOp->getDiscardableAttrDictionary());
    return unslicedOp.getResult(0);
}

// Rewrites tail(slice(accumulator)) to slice(tail(accumulator)).
struct SinkSliceBelowConvTail : OpRewritePattern<tensor::ExtractSliceOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(tensor::ExtractSliceOp slice, PatternRewriter &rewriter) const override {
        if (!isSliceOfConvAccumulator(slice))
            return rewriter.notifyMatchFailure(slice, "not a slice of a convolution accumulator");
        SmallVector<UnslicedTailOp> tail = matchUnslicedTail(slice);
        if (tail.empty())
            return rewriter.notifyMatchFailure(slice, "cannot move below the whole tail");

        Value unsliced = slice.getSource();
        for (const UnslicedTailOp &tailOp : tail)
            unsliced = buildUnslicedTailOp(tailOp, unsliced, rewriter);

        linalg::GenericOp lastOp = tail.back().slicedOp;
        auto sliceOfTail = tensor::ExtractSliceOp::create(
            rewriter, slice.getLoc(), cast<RankedTensorType>(lastOp.getResult(0).getType()),
            unsliced, slice.getMixedOffsets(), slice.getMixedSizes(), slice.getMixedStrides()
        );
        rewriter.replaceOp(lastOp, sliceOfTail.getResult());

        // The op below was the only user of each tail op above the last one, and of the slice.
        for (const UnslicedTailOp &tailOp : llvm::reverse(ArrayRef(tail).drop_back()))
            rewriter.eraseOp(tailOp.slicedOp);
        rewriter.eraseOp(slice);
        return success();
    }
};

} // namespace

void populateSinkSliceBelowConvTailPatterns(MLIRContext *ctx, RewritePatternSet &patterns) {
    patterns.add<SinkSliceBelowConvTail>(ctx);
}

} // namespace mlir::syna::torq
