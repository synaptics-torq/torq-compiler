// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Rewrites the conv1ds of the torch frontend that the HW would run on zeros, or not at all, into
// convs that it runs. A quantized conv1d (linalg.conv_2d_nchw_fchw_q) reaches here as a conv2d
// with a unit W axis ([N, C, L, 1]), followed by its tail: the bias add, a collapse to [N, F, L],
// the dequantization and the requantization to i8. QConv2DConvert fuses the tail into the
// torq_hl.conv2d only when it follows the conv, so each rewrite builds the tail again after its
// new convs (cloneTail) and moves only the i8 results. A float conv1d (linalg.conv_1d_ncw_fcw,
// [N, C, L]) is followed by its bias add, which the conv lowering fuses the same way.
//
// - SplitTransposedConvIntoPhases: a transposed conv with stride s reaches here as a stride-1
//   conv over its input upsampled with the pad value (an insert_slice with stride s into a fill
//   of the input zero point, or of 0 for a float conv). The outputs o = s * q + r of one phase r
//   read the taps firstTap(r) + s * t of the kernel only, one input apart: each phase is a
//   stride-1 conv over the input with about K / s taps, and its result goes into the output with
//   an insert_slice of stride s. This is the TOSA TransposeConv2DStride2PhaseSplit for any
//   stride, on the linalg form. The upsampled conv multiplies s - 1 pad values for each input it
//   reads. The quantized form is split when its kernel is taller than the HW limit, in
//   OptimizeLinalgForTorqPass; the float form, in DecomposeConvsForHardwarePass before that pass
//   splits tall kernels.
// - DilatedConvToRows: as DilatedConv1DToConv2DPattern (OptimizeConv1DPattern.cpp) for a float
//   conv1d, a dilation-d conv with one unit spatial axis ([N, C, L, 1] or [N, C, 1, L]) runs as a
//   dilation-1 [K, 1] conv over the input cut into rows of d columns. The input gets zero points
//   at the end up to a whole number of rows, and the extra outputs of the last row are sliced off
//   the result of the tail. It takes the quantized conv1d of the torch frontend, the grouped one
//   of a depthwise conv1d (linalg.conv_2d_ngchw_gfchw_q), and, from
//   DecomposeConvsForHardwarePass, the float and TFLite convs and depthwise convs
//   (linalg.conv_2d_nchw_fchw, linalg.depthwise_conv_2d_nchw_chw), whose tail ends at the
//   truncation of a float accumulator or at the rescale of an integer one.
// - DilatedConvToPhases: a stride-1 quantized conv on a 2-D image (no unit spatial dim) whose
//   dilated kernel is too large for the HW runs as one dilation-1 conv per phase of the dilation,
//   as DecomposeConvsForHardwarePass does for the float and TFLite convs (rewriteDilatedConv):
//   the outputs p + i * d of phase p read the inputs p + (i + j) * d, a slice of stride d of the
//   image. Each phase conv reads its slice of the pad's source, padded with what it reads of the
//   border, and gets the tail again; its i8 results go into the output with an insert_slice of
//   stride d.

#include "Patterns.h"

#include "torq/Utils/HwInfo.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/Support/CommandLine.h"

#include <algorithm>

namespace mlir::syna::torq {

static llvm::cl::opt<bool> clSplitTransposedConv1D(
    "torq-split-transposed-conv1d",
    llvm::cl::desc("Run a float transposed conv1d as one conv per output phase over its input, "
                   "instead of one conv over its input upsampled with zeros"),
    llvm::cl::init(true)
);

static llvm::cl::opt<bool> clDilatedConvToRows(
    "torq-dilated-conv-to-rows",
    llvm::cl::desc("Run a dilated conv with one unit spatial axis, whose dilated kernel is too "
                   "wide for the HW, as a dilation-1 conv over its input cut into rows"),
    llvm::cl::init(true)
);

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

// The broadcast of a per-channel value ([F] to [N, F, ...]) that defines `value`: a
// linalg.broadcast, or a linalg.generic that yields its only input, read with no spatial dim. A
// null op for another value.
Operation *getChannelBroadcast(Value value) {
    if (auto broadcast = value.getDefiningOp<linalg::BroadcastOp>()) {
        int64_t rank = broadcast.getInit().getType().getRank();
        for (int64_t d = kFirstSpatialDim; d < rank; ++d)
            if (!llvm::is_contained(broadcast.getDimensions(), d))
                return nullptr;
        return broadcast;
    }
    auto generic = value.getDefiningOp<linalg::GenericOp>();
    if (!generic || generic.getNumDpsInputs() != 1 || generic.getNumDpsInits() != 1 ||
        generic.getNumParallelLoops() != generic.getNumLoops() ||
        !generic.getMatchingIndexingMap(generic.getDpsInitOperand(0)).isIdentity() ||
        !readsNoSpatialDim(generic.getMatchingIndexingMap(generic.getDpsInputOperand(0))))
        return nullptr;
    auto yield = cast<linalg::YieldOp>(generic.getBody()->getTerminator());
    if (yield.getValues()[0] != generic.getBody()->getArgument(0))
        return nullptr;
    return generic;
}

// The clone of `generic`, an all-parallel op with an identity init map whose other maps are
// identities or read no spatial dim, into an empty init of shape `shape`, with `mapping` applied.
// `shape` can have another number of spatial dims: the identity maps then get its rank.
Value cloneGenericInto(
    PatternRewriter &rewriter, Location loc, linalg::GenericOp generic, IRMapping &mapping,
    ArrayRef<int64_t> shape
) {
    Type elementType = getElementTypeOrSelf(generic.getResult(0).getType());
    Value init = tensor::EmptyOp::create(rewriter, loc, shape, elementType);
    auto clone = cast<linalg::GenericOp>(rewriter.clone(*generic, mapping));
    clone.getDpsInitsMutable()[0].assign(init);
    clone.getResult(0).setType(cast<RankedTensorType>(init.getType()));
    unsigned rank = shape.size();
    if (rank == generic.getNumLoops())
        return clone.getResult(0);
    auto maps = llvm::map_to_vector(generic.getIndexingMapsArray(), [&](AffineMap map) {
        if (map.isIdentity())
            return rewriter.getMultiDimIdentityMap(rank);
        return AffineMap::get(rank, map.getNumSymbols(), map.getResults(), rewriter.getContext());
    });
    clone.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(maps));
    SmallVector<Attribute> iterators(
        rank, linalg::IteratorTypeAttr::get(rewriter.getContext(), utils::IteratorType::parallel)
    );
    clone.setIteratorTypesAttr(rewriter.getArrayAttr(iterators));
    return clone.getResult(0);
}

// The broadcast `broadcast` (see getChannelBroadcast) built again into a tensor of shape `shape`,
// which can have another number of spatial dims.
Value buildChannelBroadcast(
    PatternRewriter &rewriter, Location loc, Operation *broadcast, ArrayRef<int64_t> shape
) {
    auto op = dyn_cast<linalg::BroadcastOp>(broadcast);
    if (!op) {
        IRMapping mapping;
        return cloneGenericInto(rewriter, loc, cast<linalg::GenericOp>(broadcast), mapping, shape);
    }
    SmallVector<int64_t> dims;
    for (int64_t d : op.getDimensions())
        if (d < kFirstSpatialDim)
            dims.push_back(d);
    llvm::append_range(dims, llvm::seq<int64_t>(kFirstSpatialDim, shape.size()));
    Type elementType = getElementTypeOrSelf(broadcast->getResult(0).getType());
    Value init = tensor::EmptyOp::create(rewriter, loc, shape, elementType);
    return linalg::BroadcastOp::create(rewriter, loc, op.getInput(), init, dims)->getResult(0);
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

// True if `collapse` merges spatial dims only, keeping N and the `channelDims` channel dims
// after it, which it merges into one: [N, F, H, W] -> [N, F, H * W] for one channel dim, and
// [N, G, F, H, W] -> [N, G * F, H * W] for the two of a grouped conv.
bool isSpatialCollapse(tensor::CollapseShapeOp collapse, int64_t channelDims = 1) {
    SmallVector<ReassociationIndices> groups = collapse.getReassociationIndices();
    ReassociationIndices channels = llvm::to_vector<2>(llvm::seq<int64_t>(1, 1 + channelDims));
    return groups.size() > kFirstSpatialDim && groups[0] == ReassociationIndices{0} &&
           groups[1] == channels;
}

// True if `type` is narrower than the accumulator type `accType`, both integers or both floats:
// the requantization of an integer accumulator, or the truncation of a float one.
bool isNarrowerResult(Type type, Type accType) {
    return isa<IntegerType>(type) == isa<IntegerType>(accType) && type.isIntOrFloat() &&
           type.getIntOrFloatBitWidth() < accType.getIntOrFloatBitWidth();
}

// The ops from the result of a conv to its requantization (an integer narrower than the
// accumulator) or, for a float conv, to its truncation, each the only user of the result of the
// op before: tail steps (bias add, dequantization, requantization) and spatial collapses (with
// `channelDims` channel dims, see isSpatialCollapse). Empty if the tail has another form.
SmallVector<Operation *> getQConvTail(Value convResult, int64_t channelDims = 1) {
    Type accType = getElementTypeOrSelf(convResult.getType());
    SmallVector<Operation *> tail;
    Value chain = convResult;
    while (chain.hasOneUse() && tail.size() < kMaxTailOps) {
        Operation *user = *chain.getUsers().begin();
        auto generic = dyn_cast<linalg::GenericOp>(user);
        auto collapse = dyn_cast<tensor::CollapseShapeOp>(user);
        if (!(generic && isTailStep(generic, chain)) &&
            !(collapse && isSpatialCollapse(collapse, channelDims)))
            return {};
        tail.push_back(user);
        chain = user->getResult(0);
        if (generic && isNarrowerResult(getElementTypeOrSelf(chain.getType()), accType))
            return tail;
    }
    return {};
}

// Builds `step` again on `chain`, which replaces its input `oldChain` and has other spatial
// extents, or another number of spatial dims. A per-channel broadcast input is built again with
// the new shape.
Value cloneTailStep(
    PatternRewriter &rewriter, linalg::GenericOp step, Value oldChain, Value chain
) {
    Location loc = step.getLoc();
    ArrayRef<int64_t> shape = cast<RankedTensorType>(chain.getType()).getShape();
    IRMapping mapping;
    mapping.map(oldChain, chain);
    for (Value input : step.getDpsInputs()) {
        Operation *broadcast = getChannelBroadcast(input);
        if (input == oldChain || !broadcast)
            continue;
        mapping.map(input, buildChannelBroadcast(rewriter, loc, broadcast, shape));
    }
    // The init is set after the clone: it can be an input too (the body does not read it).
    return cloneGenericInto(rewriter, loc, step, mapping, shape);
}

// The collapse that merges the channel dims of `value` ([N, channels..., H, W]) into one and
// keeps its spatial dims: `value` itself when it has one channel dim.
Value collapseChannels(PatternRewriter &rewriter, Location loc, Value value) {
    int64_t rank = cast<RankedTensorType>(value.getType()).getRank();
    if (rank <= 4)
        return value;
    SmallVector<ReassociationIndices> groups{
        {0}, llvm::to_vector<2>(llvm::seq<int64_t>(1, rank - 2))
    };
    groups.push_back({rank - 2});
    groups.push_back({rank - 1});
    return tensor::CollapseShapeOp::create(rewriter, loc, value, groups);
}

// Builds `tail`, the tail of `oldConv`, again on `newConv`, a conv result with other spatial
// extents. With `keepSpatialDims`, a collapse merges the channel dims only, and the tail steps
// after it keep the spatial dims of `newConv`. Returns the new result of the tail (`newConv` for
// an empty tail).
Value cloneTail(
    PatternRewriter &rewriter, ArrayRef<Operation *> tail, Value oldConv, Value newConv,
    bool keepSpatialDims = false
) {
    Value oldChain = oldConv;
    Value chain = newConv;
    for (Operation *op : tail) {
        auto collapse = dyn_cast<tensor::CollapseShapeOp>(op);
        if (collapse && keepSpatialDims)
            chain = collapseChannels(rewriter, op->getLoc(), chain);
        else if (collapse)
            chain = tensor::CollapseShapeOp::create(
                rewriter, op->getLoc(), chain, collapse.getReassociationIndices()
            );
        else
            chain = cloneTailStep(rewriter, cast<linalg::GenericOp>(op), oldChain, chain);
        oldChain = op->getResult(0);
    }
    return chain;
}

// Erases the conv and its tail but the last op, which the caller replaced (the conv itself for an
// empty tail).
void eraseConvAndTail(PatternRewriter &rewriter, Operation *convOp, ArrayRef<Operation *> tail) {
    if (tail.empty())
        return;
    for (Operation *op : llvm::reverse(tail.drop_back()))
        rewriter.eraseOp(op);
    rewriter.eraseOp(convOp);
}

// The static values of a dense i64 attribute (strides, dilations).
SmallVector<int64_t> getI64Values(DenseIntElementsAttr attr) {
    return llvm::to_vector(attr.getValues<int64_t>());
}

// The quantized conv of `convOp` on a new input, filter and result shape, with its zero points, a
// zero accumulator and unit strides and dilations.
Value buildQConv(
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

// A float conv1d of `input` with `filter`, with unit strides and dilations, into a zero init of
// shape `resultShape`.
Value buildConv1D(
    PatternRewriter &rewriter, Location loc, Value input, Value filter,
    ArrayRef<int64_t> resultShape, Type elementType
) {
    Value empty = tensor::EmptyOp::create(rewriter, loc, resultShape, elementType);
    Value zero = arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(elementType));
    Value init = linalg::FillOp::create(rewriter, loc, zero, empty).getResult(0);
    auto one = rewriter.getI64TensorAttr({1});
    return linalg::Conv1DNcwFcwOp::create(
               rewriter, loc, init.getType(), ValueRange{input, filter}, ValueRange{init}, one, one
    )
        ->getResult(0);
}

// True if `init` is a fill with 0 (an accumulator that starts at zero).
bool isZeroFill(Value init) {
    auto fill = init.getDefiningOp<linalg::FillOp>();
    return fill && (matchPattern(fill.getInputs()[0], m_Zero()) ||
                    matchPattern(fill.getInputs()[0], m_AnyZeroFloat()));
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
// SplitTransposedConvIntoPhases
//===----------------------------------------------------------------------===//

// The input of a transposed conv upsampled for a stride-1 conv: the inputs of `source`, a
// rank-reduced `type` at most, go to offset + stride * i on dim 2 of a tensor filled with
// `padValue`.
struct UpsampledInput {
    Value source;
    RankedTensorType type; // [N, C, M], or [N, C, M, 1]
    int64_t offset;
    int64_t stride;
    Value padValue;
};

// The upsampled input that `input` is, for a conv1d of rank `rank`: 3, or 4 with a unit W axis.
std::optional<UpsampledInput> matchUpsampledInput(Value input, int64_t rank) {
    auto insert = input.getDefiningOp<tensor::InsertSliceOp>();
    auto fill = insert ? insert.getDest().getDefiningOp<linalg::FillOp>() : nullptr;
    if (!fill || ShapedType::isDynamicShape(insert.getStaticOffsets()) ||
        ShapedType::isDynamicShape(insert.getStaticSizes()) ||
        ShapedType::isDynamicShape(insert.getStaticStrides()))
        return std::nullopt;
    ArrayRef<int64_t> offsets = insert.getStaticOffsets();
    ArrayRef<int64_t> sizes = insert.getStaticSizes();
    ArrayRef<int64_t> strides = insert.getStaticStrides();
    ArrayRef<int64_t> destShape = insert.getDestType().getShape();
    if (static_cast<int64_t>(destShape.size()) != rank || offsets[0] != 0 || offsets[1] != 0 ||
        sizes[0] != destShape[0] || sizes[1] != destShape[1] || strides[0] != 1 ||
        strides[1] != 1 || strides[2] < 2)
        return std::nullopt;
    if (rank == 4 && (offsets[3] != 0 || sizes[3] != 1 || destShape[3] != 1 || strides[3] != 1))
        return std::nullopt;
    return UpsampledInput{
        insert.getSource(), insert.getDestType().clone(sizes), offsets[2], strides[2],
        fill.getInputs()[0]
    };
}

// The source of `up` with the rank of the conv input, or failure.
FailureOr<Value> expandSource(PatternRewriter &rewriter, Location loc, const UpsampledInput &up) {
    if (up.source.getType() == up.type)
        return up.source;
    auto reassociation =
        getReassociationIndicesForReshape(cast<ShapedType>(up.source.getType()), up.type);
    if (!reassociation)
        return failure();
    return tensor::ExpandShapeOp::create(rewriter, loc, up.type, up.source, *reassociation)
        .getResult();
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

// True if the conv lowering can take the conv of `phase` and it reads at least one input (a phase
// with only pad values would give the bias).
bool isLowerablePhase(const Phase &phase, int64_t inputSize) {
    int64_t end = phase.firstInput + phase.outSize + phase.taps - 1;
    return phase.taps >= 1 && phase.taps <= HwInfo::nss_max_kernel_height && phase.outSize >= 1 &&
           phase.firstInput < inputSize && end > 0;
}

// The `up.stride` phases of a conv with `kernel` taps and `outSize` outputs over `up`, or nothing
// if one of them cannot be lowered.
std::optional<SmallVector<Phase>>
getPhases(const UpsampledInput &up, int64_t kernel, int64_t outSize) {
    SmallVector<Phase> phases;
    for (int64_t r = 0; r < up.stride; ++r) {
        phases.push_back(getPhase(up, kernel, outSize, r));
        if (!isLowerablePhase(phases.back(), up.type.getDimSize(2)))
            return std::nullopt;
    }
    return phases;
}

// The bias add that follows the float conv result `result`, which the conv lowering fuses, as a
// tail of one op; an empty tail if there is none.
SmallVector<Operation *> getBiasAddTail(Value result) {
    if (!result.hasOneUse())
        return {};
    auto generic = dyn_cast<linalg::GenericOp>(*result.getUsers().begin());
    if (!generic || generic.getNumDpsInputs() != 2 || !isTailStep(generic, result))
        return {};
    Block &body = *generic.getBody();
    if (body.getOperations().size() != 2 || !isa<arith::AddFOp>(body.front()))
        return {};
    return {generic.getOperation()};
}

// What the split of a transposed conv depends on, per conv op.
template <typename ConvOp> struct TransposedConvTraits;

// A quantized conv1d, as a conv2d with a unit W axis. QConv2DConvert takes a kernel up to the HW
// limit over the upsampled input, and it needs the requantization tail after each conv.
template <> struct TransposedConvTraits<linalg::Conv2DNchwFchwQOp> {
    static constexpr int64_t rank = 4;

    static bool isWorthSplitting(int64_t kernel) { return kernel > HwInfo::nss_max_kernel_height; }

    // The fill must be the input zero point: the conv subtracts it from every input.
    static bool isPadValue(linalg::Conv2DNchwFchwQOp convOp, Value value) {
        std::optional<int64_t> fillValue = getConstantIntValue(value);
        std::optional<int64_t> inputZp = getConstantIntValue(convOp.getInputs()[2]);
        return fillValue && inputZp && *fillValue == *inputZp;
    }

    static FailureOr<SmallVector<Operation *>> getTail(Value result) {
        SmallVector<Operation *> tail = getQConvTail(result);
        if (tail.empty())
            return failure();
        return tail;
    }

    static Value buildConv(
        PatternRewriter &rewriter, linalg::Conv2DNchwFchwQOp convOp, Value input, Value filter,
        ArrayRef<int64_t> resultShape
    ) {
        return buildQConv(rewriter, convOp, input, filter, resultShape);
    }
};

// A float conv1d. Every phase saves the MACs of s - 1 zeros for each input.
template <> struct TransposedConvTraits<linalg::Conv1DNcwFcwOp> {
    static constexpr int64_t rank = 3;

    static bool isWorthSplitting(int64_t) { return true; }

    static bool isPadValue(linalg::Conv1DNcwFcwOp, Value value) {
        return matchPattern(value, m_AnyZeroFloat());
    }

    static FailureOr<SmallVector<Operation *>> getTail(Value result) {
        return getBiasAddTail(result);
    }

    static Value buildConv(
        PatternRewriter &rewriter, linalg::Conv1DNcwFcwOp convOp, Value input, Value filter,
        ArrayRef<int64_t> resultShape
    ) {
        Type elementType = getElementTypeOrSelf(convOp.getResult(0).getType());
        return buildConv1D(rewriter, convOp.getLoc(), input, filter, resultShape, elementType);
    }
};

// The taps firstTap + stride * t, for t < taps, of `filter` [F, C, K] or [F, C, K, 1].
Value sliceTaps(
    PatternRewriter &rewriter, Location loc, Value filter, int64_t firstTap, int64_t taps,
    int64_t stride
) {
    auto type = cast<RankedTensorType>(filter.getType());
    SmallVector<int64_t> offsets(type.getRank(), 0), sizes(type.getShape()),
        strides(type.getRank(), 1);
    offsets[2] = firstTap;
    sizes[2] = taps;
    strides[2] = stride;
    MLIRContext *ctx = rewriter.getContext();
    return tensor::ExtractSliceOp::create(
        rewriter, loc, filter, getAsIndexOpFoldResult(ctx, offsets),
        getAsIndexOpFoldResult(ctx, sizes), getAsIndexOpFoldResult(ctx, strides)
    );
}

// The result of `phase`: its stride-1 conv over the inputs it reads (the pad value outside the
// input), then a copy of `tail`.
template <typename ConvOp>
Value buildPhase(
    PatternRewriter &rewriter, ConvOp convOp, ArrayRef<Operation *> tail, const UpsampledInput &up,
    Value input, const Phase &phase
) {
    Location loc = convOp.getLoc();
    int64_t begin = phase.firstInput;
    int64_t size = phase.outSize + phase.taps - 1;
    int64_t inputSize = up.type.getDimSize(2);
    int64_t cropBegin = std::max<int64_t>(begin, 0);
    int64_t cropEnd = std::min(begin + size, inputSize);
    Value phaseInput = sliceDim2(rewriter, loc, input, cropBegin, cropEnd);
    phaseInput = padDim2(rewriter, loc, phaseInput, cropBegin - begin, size, up.padValue);
    Value phaseFilter =
        sliceTaps(rewriter, loc, convOp.getInputs()[1], phase.firstTap, phase.taps, up.stride);

    auto resultType = cast<RankedTensorType>(convOp.getResult(0).getType());
    SmallVector<int64_t> shape(resultType.getShape());
    shape[2] = phase.outSize;
    Value phaseConv =
        TransposedConvTraits<ConvOp>::buildConv(rewriter, convOp, phaseInput, phaseFilter, shape);
    return cloneTail(rewriter, tail, convOp.getResult(0), phaseConv);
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

// True if `filterType` and `resultType` are static and have the rank of a conv1d of `rank`
// (with a unit W axis for rank 4).
bool isStaticConv1D(RankedTensorType filterType, RankedTensorType resultType, int64_t rank) {
    if (!filterType.hasStaticShape() || !resultType.hasStaticShape() ||
        filterType.getRank() != rank || resultType.getRank() != rank)
        return false;
    return rank == 3 || (filterType.getDimSize(3) == 1 && resultType.getDimSize(3) == 1);
}

template <typename ConvOp> bool hasUnitStridesAndDilations(ConvOp convOp) {
    auto isOne = [](int64_t v) { return v == 1; };
    return llvm::all_of(getI64Values(convOp.getStrides()), isOne) &&
           llvm::all_of(getI64Values(convOp.getDilations()), isOne);
}

template <typename ConvOp> struct SplitTransposedConvIntoPhases : OpRewritePattern<ConvOp> {
    using Traits = TransposedConvTraits<ConvOp>;
    using OpRewritePattern<ConvOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(ConvOp convOp, PatternRewriter &rewriter) const override {
        auto filterType = cast<RankedTensorType>(convOp.getInputs()[1].getType());
        auto resultType = cast<RankedTensorType>(convOp.getResult(0).getType());
        if (!isStaticConv1D(filterType, resultType, Traits::rank))
            return rewriter.notifyMatchFailure(convOp, "not a static conv1d");
        int64_t kernel = filterType.getDimSize(2);
        if (!Traits::isWorthSplitting(kernel))
            return rewriter.notifyMatchFailure(convOp, "the conv lowering takes this kernel");
        if (!hasUnitStridesAndDilations(convOp))
            return rewriter.notifyMatchFailure(convOp, "not a stride-1 undilated conv");
        std::optional<UpsampledInput> up = matchUpsampledInput(convOp.getInputs()[0], Traits::rank);
        if (!up || !Traits::isPadValue(convOp, up->padValue) || !isZeroFill(convOp.getOutputs()[0]))
            return rewriter.notifyMatchFailure(convOp, "not a transposed conv");
        FailureOr<SmallVector<Operation *>> tail = Traits::getTail(convOp.getResult(0));
        if (failed(tail))
            return rewriter.notifyMatchFailure(convOp, "no requantization tail");
        std::optional<SmallVector<Phase>> phases = getPhases(*up, kernel, resultType.getDimSize(2));
        if (!phases)
            return rewriter.notifyMatchFailure(convOp, "a phase the HW cannot run");

        // The operands of the tail can be defined after the conv.
        Operation *lastOp = tail->empty() ? convOp.getOperation() : tail->back();
        rewriter.setInsertionPoint(lastOp);
        Location loc = convOp.getLoc();
        FailureOr<Value> input = expandSource(rewriter, loc, *up);
        if (failed(input))
            return rewriter.notifyMatchFailure(convOp, "unexpected rank-reduced input");
        auto finalType = cast<RankedTensorType>(lastOp->getResult(0).getType());
        Value result = tensor::EmptyOp::create(
            rewriter, loc, finalType.getShape(), finalType.getElementType()
        );
        for (auto [r, phase] : llvm::enumerate(*phases)) {
            Value phaseResult = buildPhase(rewriter, convOp, *tail, *up, *input, phase);
            result = insertPhase(rewriter, loc, phaseResult, result, r, up->stride);
        }
        rewriter.replaceOp(lastOp, result);
        eraseConvAndTail(rewriter, convOp, *tail);
        return success();
    }
};

//===----------------------------------------------------------------------===//
// DilatedConvToRows
//===----------------------------------------------------------------------===//

// The convs that DilatedConvToRows rewrites. Their image is [N, channels..., H, W] and their filter
// [..., KH, KW]: the spatial dims are the last two of both. A grouped conv has two channel dims
// (G, C); a quantized conv takes the zero points of its input and filter after them.
template <typename ConvOp> struct RowsConvTraits {
    static constexpr int64_t channelDims = 1;
    static constexpr bool quantized = false;
};
template <> struct RowsConvTraits<linalg::Conv2DNchwFchwQOp> {
    static constexpr int64_t channelDims = 1;
    static constexpr bool quantized = true;
};
template <> struct RowsConvTraits<linalg::Conv2DNgchwGfchwQOp> {
    static constexpr int64_t channelDims = 2;
    static constexpr bool quantized = true;
};

// A stride-1 dilated conv with one unit spatial axis: its live axis has `kernel` taps `dilation`
// elements apart, and `outSize` outputs.
struct RowsGeometry {
    int64_t kernel;
    int64_t dilation;
    int64_t outSize;
};

// The geometry of `convOp` if it is a stride-1 dilated conv with one unit spatial axis whose
// dilated kernel is too wide for the HW, while its kernel is not.
template <typename ConvOp> std::optional<RowsGeometry> getRowsGeometry(ConvOp convOp) {
    auto imageType = cast<RankedTensorType>(convOp.getInputs()[0].getType());
    auto filterType = cast<RankedTensorType>(convOp.getInputs()[1].getType());
    auto resultType = cast<RankedTensorType>(convOp.getResult(0).getType());
    if (!imageType.hasStaticShape() || !filterType.hasStaticShape() || !resultType.hasStaticShape())
        return std::nullopt;
    auto spatial = [](RankedTensorType type, int64_t axis) {
        return type.getDimSize(type.getRank() - 2 + axis);
    };
    SmallVector<int64_t> strides = getI64Values(convOp.getStrides());
    SmallVector<int64_t> dilations = getI64Values(convOp.getDilations());
    for (int64_t live : {0, 1}) {
        int64_t unit = 1 - live;
        if (spatial(imageType, unit) != 1 || spatial(filterType, unit) != 1)
            continue;
        int64_t kernel = spatial(filterType, live);
        int64_t d = dilations[live];
        if (strides[live] != 1 || d <= 1 || kernel > HwInfo::nss_max_kernel_height ||
            (kernel - 1) * d + 1 <= HwInfo::nss_max_kernel_height)
            return std::nullopt;
        return RowsGeometry{kernel, d, spatial(resultType, live)};
    }
    return std::nullopt;
}

// True if `convOp`, a W-live depthwise conv with a stride-1 kernel wider than the HW limit once
// dilated, is left to the dedicated 1-D depthwise lowering of Conv2dConvert (Conv2DPattern.cpp,
// needsDW1DStride1): a bf16 or int8 conv whose channels are whole blocks of 16 (bf16) or 32
// (int8). That lowering runs it faster than the rows conv once the input is too large for LRAM
// (on SR200 and SL2610, 64 channels x 8000: 0.5-0.8 M cycles against 0.8-1.4 M, compile-time
// estimates). It runs a partial last block at the cost of a whole one: the rows conv is faster
// for 8 to 56 int8 channels on SR200, but on SL2610 only for 8.
bool takesDepthwise1DPath(linalg::DepthwiseConv2DNchwChwOp convOp) {
    auto imageType = cast<RankedTensorType>(convOp.getInputs()[0].getType());
    Type weightType = getElementTypeOrSelf(convOp.getInputs()[1].getType());
    Type elementType = imageType.getElementType();
    int64_t block = weightType.isBF16() ? 16 : 32;
    return imageType.getDimSize(2) == 1 && (elementType.isBF16() || elementType.isInteger(8)) &&
           imageType.getDimSize(1) % block == 0;
}

// The reassociation that merges the last two dims of a tensor of rank `rank`.
SmallVector<ReassociationIndices> mergeLastTwoDims(int64_t rank) {
    SmallVector<ReassociationIndices> groups;
    for (int64_t d = 0; d < rank - 2; ++d)
        groups.push_back({d});
    groups.push_back({rank - 2, rank - 1});
    return groups;
}

// True if `expand` keeps the two spatial dims at the end of its source as the two at the end of
// its result: it splits channel dims only, as the group split of a grouped conv.
bool keepsSpatialDims(tensor::ExpandShapeOp expand) {
    SmallVector<ReassociationIndices> groups = expand.getReassociationIndices();
    int64_t srcRank = expand.getSrcType().getRank();
    int64_t rank = expand.getResultType().getRank();
    return srcRank >= 3 && groups[srcRank - 2] == ReassociationIndices{rank - 2} &&
           groups[srcRank - 1] == ReassociationIndices{rank - 1};
}

// True if `pad` can take more elements at the end in place of a second pad: static widths and
// no other user.
bool isWidenablePad(tensor::PadOp pad) {
    return pad && pad->hasOneUse() && !pad.getNofold() &&
           !ShapedType::isDynamicShape(pad.getStaticLow()) &&
           !ShapedType::isDynamicShape(pad.getStaticHigh());
}

// `pad` with `extra` more elements at the end of its dim `dim`.
Value widenPadAtEnd(PatternRewriter &rewriter, tensor::PadOp pad, int64_t dim, int64_t extra) {
    auto widerPad = cast<tensor::PadOp>(rewriter.clone(*pad));
    SmallVector<int64_t> high(pad.getStaticHigh());
    high[dim] += extra;
    widerPad.setStaticHigh(high);
    SmallVector<int64_t> shape(pad.getResultType().getShape());
    shape[dim] += extra;
    widerPad.getResult().setType(pad.getResultType().clone(shape));
    return widerPad.getResult();
}

// The pad behind `expand` that takes the elements added to the dim `dim` of its result, and the
// dim of the pad that holds `dim`: `expand` only adds unit dims to it, as when a Conv1d is lifted
// to 2-D.
std::optional<std::pair<tensor::PadOp, int64_t>>
getPadBehindUnitExpand(tensor::ExpandShapeOp expand, int64_t dim) {
    auto pad = expand.getSrc().getDefiningOp<tensor::PadOp>();
    if (!expand->hasOneUse() || !isWidenablePad(pad))
        return std::nullopt;
    for (auto [srcDim, group] : llvm::enumerate(expand.getReassociationIndices())) {
        if (!llvm::is_contained(group, dim))
            continue;
        if (llvm::any_of(group, [&](int64_t d) {
                return d != dim && expand.getResultType().getDimSize(d) != 1;
            }))
            return std::nullopt;
        return std::make_pair(pad, int64_t(srcDim));
    }
    return std::nullopt;
}

// `value` [..., H, W], with a unit H or W, with `extra` elements of `padValue` at the end of its
// live dim. A pad with static widths that defines `value`, possibly through the expand_shape that
// lifts a Conv1d to 2-D, and has no other user gets them instead, with its own pad value, so that
// the input keeps a single pad: a second pad behind the first one costs a fill and a copy of the
// input, and when the input does not fit in LRAM it is tiled into pads of dynamic shapes.
// (DilatedConvToRows slices off the outputs that read these elements, so their value does not
// matter.)
Value padLiveDimAtEnd(
    PatternRewriter &rewriter, Location loc, Value value, int64_t extra, Value padValue
) {
    auto type = cast<RankedTensorType>(value.getType());
    int64_t rank = type.getRank();
    int64_t live = type.getDimSize(rank - 1) == 1 ? rank - 2 : rank - 1;
    SmallVector<int64_t> shape(type.getShape());
    shape[live] += extra;
    if (auto pad = value.getDefiningOp<tensor::PadOp>(); isWidenablePad(pad))
        return widenPadAtEnd(rewriter, pad, live, extra);
    if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>()) {
        if (auto padDim = getPadBehindUnitExpand(expand, live)) {
            Value wider = widenPadAtEnd(rewriter, padDim->first, padDim->second, extra);
            return tensor::ExpandShapeOp::create(
                rewriter, loc, type.clone(shape), wider, expand.getReassociationIndices()
            );
        }
    }
    SmallVector<OpFoldResult> lows(rank, rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> highs(rank, rewriter.getIndexAttr(0));
    highs[live] = rewriter.getIndexAttr(extra);
    return tensor::PadOp::create(rewriter, loc, type.clone(shape), value, lows, highs, padValue);
}

// `value` [..., H, W], with a unit H or W, as [..., rows, cols]: its H * W elements, cut to
// rows * cols or padded at the end with `padValue`.
Value toRows(
    PatternRewriter &rewriter, Location loc, Value value, int64_t rows, int64_t cols, Value padValue
) {
    auto type = cast<RankedTensorType>(value.getType());
    int64_t rank = type.getRank();
    if (type.getDimSize(rank - 2) == rows && type.getDimSize(rank - 1) == cols)
        return value;
    SmallVector<int64_t> shape(type.getShape());
    shape[rank - 2] = rows;
    shape[rank - 1] = cols;
    // The rows of the source of a group split, split again: the conv lowering expects the group
    // split right before the conv, and the rows padding can join a pad of the source.
    auto groupSplit = value.getDefiningOp<tensor::ExpandShapeOp>();
    if (groupSplit && keepsSpatialDims(groupSplit)) {
        Value source = toRows(rewriter, loc, groupSplit.getSrc(), rows, cols, padValue);
        return tensor::ExpandShapeOp::create(
            rewriter, loc, type.clone(shape), source, groupSplit.getReassociationIndices()
        );
    }
    int64_t size = type.getDimSize(rank - 2) * type.getDimSize(rank - 1);
    if (size < rows * cols)
        value = padLiveDimAtEnd(rewriter, loc, value, rows * cols - size, padValue);
    SmallVector<ReassociationIndices> groups = mergeLastTwoDims(rank);
    Value flat = tensor::CollapseShapeOp::create(rewriter, loc, value, groups);
    if (size > rows * cols) {
        auto flatType = cast<RankedTensorType>(flat.getType());
        SmallVector<int64_t> flatShape(flatType.getShape());
        flatShape.back() = rows * cols;
        MLIRContext *ctx = rewriter.getContext();
        flat = tensor::ExtractSliceOp::create(
            rewriter, loc, flat, getAsIndexOpFoldResult(ctx, SmallVector<int64_t>(rank - 1, 0)),
            getAsIndexOpFoldResult(ctx, flatShape),
            getAsIndexOpFoldResult(ctx, SmallVector<int64_t>(rank - 1, 1))
        );
    }
    return tensor::ExpandShapeOp::create(rewriter, loc, type.clone(shape), flat, groups);
}

// The per-channel broadcast (see getChannelBroadcast) that `init`, the init of a conv, is,
// possibly with a group split after it (see keepsSpatialDims), or a null op.
std::pair<Operation *, tensor::ExpandShapeOp> getInitBroadcast(Value init) {
    auto expand = init.getDefiningOp<tensor::ExpandShapeOp>();
    if (expand && !keepsSpatialDims(expand))
        return {};
    Operation *broadcast = getChannelBroadcast(expand ? expand.getSrc() : init);
    return {broadcast, broadcast ? expand : tensor::ExpandShapeOp()};
}

// True if buildInitAs can build the init `init` of a conv again: a fill or a per-channel
// broadcast.
bool isRebuildableInit(Value init) {
    return init.getDefiningOp<linalg::FillOp>() || getInitBroadcast(init).first;
}

// The init `init` of the conv, which isRebuildableInit accepts, built again as `type`: with the
// spatial dims of the rows conv, or of a phase conv.
Value buildInitAs(PatternRewriter &rewriter, Location loc, Value init, RankedTensorType type) {
    if (auto fill = init.getDefiningOp<linalg::FillOp>()) {
        Value empty =
            tensor::EmptyOp::create(rewriter, loc, type.getShape(), type.getElementType());
        return linalg::FillOp::create(rewriter, loc, fill.getInputs()[0], empty).getResult(0);
    }
    auto [broadcast, expand] = getInitBroadcast(init);
    auto broadcastType = cast<RankedTensorType>(broadcast->getResult(0).getType());
    int64_t rank = broadcastType.getRank();
    SmallVector<int64_t> shape(broadcastType.getShape());
    shape[rank - 2] = type.getDimSize(type.getRank() - 2);
    shape[rank - 1] = type.getDimSize(type.getRank() - 1);
    Value result = buildChannelBroadcast(rewriter, loc, broadcast, shape);
    if (expand)
        result = tensor::ExpandShapeOp::create(
            rewriter, loc, type, result, expand.getReassociationIndices()
        );
    return result;
}

// `value`, the rows result of a tail [N, channels..., rows, cols], as `type`: the first `outSize`
// outputs of each channel.
Value fromRows(
    PatternRewriter &rewriter, Location loc, Value value, RankedTensorType type, int64_t outSize
) {
    // [N, channels..., H, W] <-> [N, C, H * W].
    auto groups = [](int64_t rank) {
        SmallVector<ReassociationIndices> result{{0}};
        result.push_back(llvm::to_vector<2>(llvm::seq<int64_t>(1, rank - 2)));
        result.push_back({rank - 2, rank - 1});
        return result;
    };
    int64_t rank = cast<RankedTensorType>(value.getType()).getRank();
    if (rank > 3)
        value = tensor::CollapseShapeOp::create(rewriter, loc, value, groups(rank));
    value = sliceDim2(rewriter, loc, value, 0, outSize);
    if (type.getRank() > 3)
        value = tensor::ExpandShapeOp::create(rewriter, loc, type, value, groups(type.getRank()));
    return value;
}

// A stride-1 conv with dilation d > 1 on its only live spatial axis, and a kernel that fits the
// HW once dilated only when d is 1, runs as a dilation-1 [K, 1] conv over its input cut into rows
// of d columns: output w = h * d + p reads the inputs (h + j) * d + p, row h + j of column p. The
// input gets the input zero point (0 for a float conv) at the end up to a whole number of rows,
// and the extra outputs of the last row are sliced off the end of the tail, which is built again
// after the new conv so that the conv lowering fuses it.
template <typename ConvOp> struct DilatedConvToRows : OpRewritePattern<ConvOp> {
    using OpRewritePattern<ConvOp>::OpRewritePattern;
    using Traits = RowsConvTraits<ConvOp>;

    LogicalResult matchAndRewrite(ConvOp convOp, PatternRewriter &rewriter) const override {
        if (!clDilatedConvToRows)
            return rewriter.notifyMatchFailure(convOp, "disabled");
        std::optional<RowsGeometry> geometry = getRowsGeometry(convOp);
        if (!geometry)
            return rewriter.notifyMatchFailure(convOp, "not a dilated conv to cut into rows");
        if constexpr (std::is_same_v<ConvOp, linalg::DepthwiseConv2DNchwChwOp>) {
            if (takesDepthwise1DPath(convOp))
                return rewriter.notifyMatchFailure(convOp, "the 1-D depthwise lowering takes it");
        }
        Type inputElementType = getElementTypeOrSelf(convOp.getInputs()[0].getType());
        TypedAttr padAttr = cast<TypedAttr>(rewriter.getZeroAttr(inputElementType));
        if constexpr (Traits::quantized) {
            std::optional<int64_t> inputZp = getConstantIntValue(convOp.getInputs()[2]);
            if (!inputZp)
                return rewriter.notifyMatchFailure(convOp, "input zero point not constant");
            padAttr = rewriter.getIntegerAttr(inputElementType, *inputZp);
        }
        if (!isRebuildableInit(convOp.getOutputs()[0]))
            return rewriter.notifyMatchFailure(convOp, "unexpected init");

        // The conv lowering fuses the tail only when it follows the conv, so it is built again
        // after the rows conv; without it, the conv would be left with reshapes after it.
        SmallVector<Operation *> tail = getQConvTail(convOp.getResult(0), Traits::channelDims);
        if (tail.empty())
            return rewriter.notifyMatchFailure(convOp, "no requantization or truncation tail");
        Operation *lastOp = tail.back();
        rewriter.setInsertionPoint(lastOp);
        Location loc = convOp.getLoc();
        auto [kernel, d, outSize] = *geometry;
        int64_t outRows = llvm::divideCeil(outSize, d);
        Value padValue = arith::ConstantOp::create(rewriter, loc, padAttr);
        Value rows =
            toRows(rewriter, loc, convOp.getInputs()[0], outRows + kernel - 1, d, padValue);
        Value filter = toRows(rewriter, loc, convOp.getInputs()[1], kernel, 1, padValue);
        auto resultType = cast<RankedTensorType>(convOp.getResult(0).getType());
        SmallVector<int64_t> shape(resultType.getShape());
        shape[shape.size() - 2] = outRows;
        shape[shape.size() - 1] = d;
        Value init = buildInitAs(rewriter, loc, convOp.getOutputs()[0], resultType.clone(shape));

        SmallVector<Value> inputs(convOp.getInputs());
        inputs[0] = rows;
        inputs[1] = filter;
        auto ones = rewriter.getI64TensorAttr({1, 1});
        Value conv =
            ConvOp::create(rewriter, loc, init.getType(), inputs, ValueRange{init}, ones, ones)
                ->getResult(0);

        // The tail keeps the rows, so that tiling it along them keeps whole rows.
        Value result =
            cloneTail(rewriter, tail, convOp.getResult(0), conv, /*keepSpatialDims=*/true);
        auto finalType = cast<RankedTensorType>(lastOp->getResult(0).getType());
        rewriter.replaceOp(lastOp, fromRows(rewriter, loc, result, finalType, outSize));
        eraseConvAndTail(rewriter, convOp, tail);
        return success();
    }
};

//===----------------------------------------------------------------------===//
// DilatedConvToPhases
//===----------------------------------------------------------------------===//

// The dilations of `convOp` if it is a stride-1 conv on an image with no unit spatial dim whose
// kernel fits the HW but, dilated, does not. QConv2DConvert and QDepthwiseConv2DConvert take the
// dilated kernels that fit, and DilatedConvToRows the convs with a unit spatial dim. A grouped
// conv is split only when it is depthwise (one channel and one filter per group), the only one
// that QDepthwiseConv2DConvert lowers.
template <typename ConvOp> std::optional<SmallVector<int64_t>> getPhaseDilations(ConvOp convOp) {
    auto imageType = cast<RankedTensorType>(convOp.getInputs()[0].getType());
    auto filterType = cast<RankedTensorType>(convOp.getInputs()[1].getType());
    if (!imageType.hasStaticShape() || !filterType.hasStaticShape())
        return std::nullopt;
    if constexpr (std::is_same_v<ConvOp, linalg::Conv2DNgchwGfchwQOp>) {
        if (filterType.getDimSize(1) != 1 || filterType.getDimSize(2) != 1)
            return std::nullopt;
    }
    ArrayRef<int64_t> image = imageType.getShape().take_back(2);
    ArrayRef<int64_t> kernel = filterType.getShape().take_back(2);
    SmallVector<int64_t> strides = getI64Values(convOp.getStrides());
    SmallVector<int64_t> dilations = getI64Values(convOp.getDilations());
    const int64_t limits[] = {HwInfo::nss_max_kernel_height, HwInfo::nss_max_kernel_width};
    bool dilatedFits = true;
    for (int64_t axis : {0, 1}) {
        if (strides[axis] != 1 || image[axis] == 1 || kernel[axis] > limits[axis])
            return std::nullopt;
        dilatedFits &= (kernel[axis] - 1) * dilations[axis] + 1 <= limits[axis];
    }
    if (dilatedFits)
        return std::nullopt;
    return dilations;
}

// The slice of `image`, the input [N, channels..., H, W] of a conv, with `offsets`, `sizes` and
// `strides` on its two spatial dims and its other dims whole. A pad with static widths and a
// constant value, possibly behind a group split (see keepsSpatialDims), is sliced from its source
// (slicePaddedImage), so that the conv lowering folds the pad of the slice.
Value sliceSpatialDims(
    PatternRewriter &rewriter, Location loc, Value image, ArrayRef<int64_t> offsets,
    ArrayRef<int64_t> sizes, ArrayRef<int64_t> strides
) {
    auto type = cast<RankedTensorType>(image.getType());
    int64_t rank = type.getRank();
    SmallVector<int64_t> allOffsets(rank, 0), allSizes(type.getShape()), allStrides(rank, 1);
    llvm::copy(offsets, allOffsets.end() - 2);
    llvm::copy(sizes, allSizes.end() - 2);
    llvm::copy(strides, allStrides.end() - 2);
    auto groupSplit = image.getDefiningOp<tensor::ExpandShapeOp>();
    if (groupSplit && keepsSpatialDims(groupSplit)) {
        Value source =
            sliceSpatialDims(rewriter, loc, groupSplit.getSrc(), offsets, sizes, strides);
        return tensor::ExpandShapeOp::create(
            rewriter, loc, type.clone(allSizes), source, groupSplit.getReassociationIndices()
        );
    }
    auto pad = image.getDefiningOp<tensor::PadOp>();
    if (pad && pad.getLow().empty() && pad.getHigh().empty() && pad.getConstantPaddingValue())
        return slicePaddedImage(rewriter, loc, pad, allOffsets, allSizes, allStrides);
    MLIRContext *ctx = rewriter.getContext();
    return tensor::ExtractSliceOp::create(
        rewriter, loc, image, getAsIndexOpFoldResult(ctx, allOffsets),
        getAsIndexOpFoldResult(ctx, allSizes), getAsIndexOpFoldResult(ctx, allStrides)
    );
}

// The result of the tail `tail` of `convOp` for the phase of its dilation `dilations` whose
// outputs start at `offsets`, `sizes` of them on each spatial dim: a dilation-1 conv over the
// slice of the image that they read, into the init built again for them, followed by the tail.
template <typename ConvOp>
Value buildDilationPhase(
    PatternRewriter &rewriter, ConvOp convOp, ArrayRef<Operation *> tail,
    ArrayRef<int64_t> dilations, ArrayRef<int64_t> offsets, ArrayRef<int64_t> sizes
) {
    Location loc = convOp.getLoc();
    ArrayRef<int64_t> kernel =
        cast<RankedTensorType>(convOp.getInputs()[1].getType()).getShape().take_back(2);
    SmallVector<int64_t> imageSizes = {sizes[0] + kernel[0] - 1, sizes[1] + kernel[1] - 1};
    SmallVector<Value> inputs(convOp.getInputs());
    inputs[0] = sliceSpatialDims(rewriter, loc, inputs[0], offsets, imageSizes, dilations);
    auto resultType = cast<RankedTensorType>(convOp.getResult(0).getType());
    SmallVector<int64_t> shape(resultType.getShape());
    llvm::copy(sizes, shape.end() - 2);
    Value init = buildInitAs(rewriter, loc, convOp.getOutputs()[0], resultType.clone(shape));
    auto ones = rewriter.getI64TensorAttr({1, 1});
    Value conv = ConvOp::create(rewriter, loc, init.getType(), inputs, ValueRange{init}, ones, ones)
                     ->getResult(0);
    return cloneTail(rewriter, tail, convOp.getResult(0), conv);
}

// A stride-1 quantized conv on a 2-D image whose dilated kernel is too large for the HW runs as
// one dilation-1 conv per phase of the dilation (see the file comment), each followed by the tail,
// which the conv lowering fuses. The phases write their i8 results into the output.
template <typename ConvOp> struct DilatedConvToPhases : OpRewritePattern<ConvOp> {
    using OpRewritePattern<ConvOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(ConvOp convOp, PatternRewriter &rewriter) const override {
        std::optional<SmallVector<int64_t>> dilations = getPhaseDilations(convOp);
        if (!dilations)
            return rewriter.notifyMatchFailure(convOp, "not a dilated conv to split by phase");
        if (!isRebuildableInit(convOp.getOutputs()[0]))
            return rewriter.notifyMatchFailure(convOp, "unexpected init");
        SmallVector<Operation *> tail =
            getQConvTail(convOp.getResult(0), RowsConvTraits<ConvOp>::channelDims);
        if (tail.empty())
            return rewriter.notifyMatchFailure(convOp, "no requantization tail");
        Operation *lastOp = tail.back();
        auto finalType = cast<RankedTensorType>(lastOp->getResult(0).getType());
        ArrayRef<int64_t> outShape = finalType.getShape().take_back(2);
        if (outShape !=
            cast<RankedTensorType>(convOp.getResult(0).getType()).getShape().take_back(2))
            return rewriter.notifyMatchFailure(convOp, "the tail reshapes the spatial dims");

        // The operands of the tail can be defined after the conv.
        rewriter.setInsertionPoint(lastOp);
        Location loc = convOp.getLoc();
        Value result = tensor::EmptyOp::create(
            rewriter, loc, finalType.getShape(), finalType.getElementType()
        );
        int64_t rank = finalType.getRank();
        MLIRContext *ctx = rewriter.getContext();
        for (int64_t p = 0; p < std::min((*dilations)[0], outShape[0]); ++p) {
            for (int64_t q = 0; q < std::min((*dilations)[1], outShape[1]); ++q) {
                SmallVector<int64_t> offsets(rank, 0), sizes(finalType.getShape()),
                    strides(rank, 1);
                offsets[rank - 2] = p;
                offsets[rank - 1] = q;
                sizes[rank - 2] = llvm::divideCeil(outShape[0] - p, (*dilations)[0]);
                sizes[rank - 1] = llvm::divideCeil(outShape[1] - q, (*dilations)[1]);
                llvm::copy(*dilations, strides.end() - 2);
                Value phase = buildDilationPhase(
                    rewriter, convOp, tail, *dilations, ArrayRef(offsets).take_back(2),
                    ArrayRef(sizes).take_back(2)
                );
                result = tensor::InsertSliceOp::create(
                    rewriter, loc, phase, result, getAsIndexOpFoldResult(ctx, offsets),
                    getAsIndexOpFoldResult(ctx, sizes), getAsIndexOpFoldResult(ctx, strides)
                );
            }
        }
        rewriter.replaceOp(lastOp, result);
        eraseConvAndTail(rewriter, convOp, tail);
        return success();
    }
};

} // namespace

void populateSplitQuantizedConvPatterns(MLIRContext *ctx, RewritePatternSet &patterns) {
    patterns.add<
        SplitTransposedConvIntoPhases<linalg::Conv2DNchwFchwQOp>,
        DilatedConvToRows<linalg::Conv2DNchwFchwQOp>,
        DilatedConvToRows<linalg::Conv2DNgchwGfchwQOp>,
        DilatedConvToPhases<linalg::Conv2DNchwFchwQOp>,
        DilatedConvToPhases<linalg::Conv2DNgchwGfchwQOp>>(ctx);
}

void populateDilatedConvToRowsPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns, PatternBenefit benefit
) {
    patterns.add<
        DilatedConvToRows<linalg::Conv2DNchwFchwOp>,
        DilatedConvToRows<linalg::DepthwiseConv2DNchwChwOp>>(ctx, benefit);
}

void populateSplitTransposedConv1DPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns, PatternBenefit benefit
) {
    if (!clSplitTransposedConv1D)
        return;
    patterns.add<SplitTransposedConvIntoPhases<linalg::Conv1DNcwFcwOp>>(ctx, benefit);
}

} // namespace mlir::syna::torq
