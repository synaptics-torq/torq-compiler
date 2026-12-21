// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
// DecomposeConvsForHardware Pass
//===----------------------------------------------------------------------===//
//
// Rewrites named linalg convolutions that fall outside the Torq hardware
// limits into equivalent combinations of supported convolutions.  Limits:
//   - strides in {1, 2}
//   - dilations == 1
//   - kernel dims < 8 for regular convs and for depthwise convs with no
//     degenerate axis (unit extent and unit kernel); a 1D depthwise conv
//     may reach -torq-max-depthwise-kernel-dim (a hyperparameter, default
//     1024) on its live axis, but only with stride 1 (the dedicated 1-D
//     depthwise lowering that admits large kernels is stride-1 only)
//
// The linalg shape verifier requires every conv's output to be exactly the
// valid-conv output of its inputs (out = (in - (k - 1) * d - 1) / s + 1,
// with in >= (k - 1) * d + 1), so the slice sizes chosen below keep the
// generated sub-convs exact fits as well.
//
// Three rewrites (algorithms developed in scripts/mlir.py), applied to a
// fixed point by the greedy driver, so compositions such as dilated +
// strided + oversized kernels decompose completely:
//
// 1. rewriteDilatedConv (dilate_conv): fires when any dilation > 1, except
//    when the conv keeps the native weight-dilation path
//    (useNativeDilatedConv: constant filter, expanded kernel within the
//    caps, strides in {1, 2}, and a conv2d/dwconv2d whose output element
//    type is integer or f32 - bf16/f16 outputs take the residue split, and
//    named 1-D/3-D convs have no native path at all).  With
//    rstride = stride/gcd(stride, dilation) and
//    rdilation = dilation/gcd(stride, dilation), the output positions split
//    into residue classes; for each offset o in {0, stride, ...,
//    dilation*rstride - stride} a stride-rstride, dilation-1 conv over the
//    o-aligned, dilation-thinned input slice is inserted into the output at
//    position o/stride (step rdilation). The elementwise epilogue of the
//    conv (bias, zero-point correction, rescale) runs on each sub-conv before
//    the merge. On a padded image (a static tensor.pad, stride 1, 2-D) each
//    sub-conv reads the pad's source with its own padding.
//
// 2. rewriteNoPadStride (no_pad_stride): fires when a conv has a stride the
//    hardware cannot take (>= 3, or == 2 with a kernel above the stride-2
//    cap).  Per axis the filter is sampled at a thinning factor g in
//    {stride, stride/2}: for each offset r in {0, ..., g-1} a conv of the
//    r-aligned, g-thinned input with the corresponding thinned filter taps,
//    running at stride stride/g, contributes one residue class of the
//    output; the sum over offsets reproduces the strided conv.  Since
//    stride 2 is native hardware, g = stride/2 (two residue classes per
//    stride-2 conv, one elementwise add) is preferred whenever the thinned
//    kernel still fits; the axis is only split all the way to stride 1
//    (g = stride) when it must be.  If a fully split axis would still carry
//    an oversized kernel, every axis is split to stride 1 so that
//    rewriteSplitKernel (stride-1 only) can fire afterwards.  The thinned
//    input is sized to subStride * (out - 1) + filterPrime elements: the
//    full thinned slice of a valid conv is exactly that long.
//
// 3. rewriteSplitKernel (split_kernel): fires when stride == 1, dilation ==
//    1 and any kernel dim > max.  The kernel is split into max-sized chunks
//    at offsets 0, max, 2*max, ...; each chunk is a stride-1 conv of
//    input[off:] with the chunked filter, whose input is sized
//    input - kernel + chunk so every chunk (not just the final one) outputs
//    exactly the original extent; the sum reproduces the original.
//
// Supported ops (channels in NCHW/NCW positions, which the rest of the
// pipeline guarantees): linalg.conv_1d_ncw_fcw, linalg.conv_2d_nchw_fchw,
// linalg.conv_3d_ncdhw_fcdhw, linalg.depthwise_conv_1d_ncw_cw,
// linalg.depthwise_conv_2d_nchw_chw, linalg.depthwise_conv_3d_ncdhw_cdhw.
//===----------------------------------------------------------------------===//

#include "Passes.h"
#include "Patterns.h"

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/LayoutTransformUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"

#include <numeric>
#include <optional>

#define DEBUG_TYPE "torq-decompose-convs-for-hardware"

namespace mlir::syna::torq {

namespace {

/// The Torq hardware supports regular convs with kernel dims < 8.
constexpr int64_t kMaxRegularKernelDim = 7;

/// The Torq hardware supports depthwise convs with a much larger kernel dim;
/// this is a hyperparameter that can change.
static llvm::cl::opt<int64_t> clMaxDepthwiseKernelDim(
    "torq-max-depthwise-kernel-dim",
    llvm::cl::desc("Maximum spatial kernel dimension supported by the Torq "
                   "hardware for 1D depthwise convolutions; larger kernels "
                   "are decomposed"),
    llvm::cl::init(1024), llvm::cl::Hidden
);

/// Strategy override for the dilated-conv gate (A/B testing; "auto" runs
/// the cost/availability gate in useNativeDilatedConv).
static llvm::cl::opt<std::string> clDilatedConvStrategy(
    "torq-dilated-conv-strategy",
    llvm::cl::desc("Strategy for dilated convs that fit the native "
                   "weight-dilation limits: auto (default gate), native "
                   "(zero-interleaved weight), or decompose (residue split)"),
    llvm::cl::init("auto"), llvm::cl::Hidden
);

/// Extract the named conv index attributes (strides/dilations, stored as
/// dense i64 tensors) to int64 values.
static SmallVector<int64_t> toI64Array(Attribute attr) {
    SmallVector<int64_t> out;
    if (auto elements = dyn_cast<DenseIntElementsAttr>(attr)) {
        for (APInt v : elements)
            out.push_back(v.getSExtValue());
    }
    else if (auto array = dyn_cast<DenseI64ArrayAttr>(attr)) {
        for (int64_t v : array.asArrayRef())
            out.push_back(v);
    }
    return out;
}

/// Convert static index values to the OpFoldResult lists expected by the
/// tensor.extract_slice / tensor.insert_slice builders.
static SmallVector<OpFoldResult> toIndexList(PatternRewriter &rewriter, ArrayRef<int64_t> values) {
    SmallVector<OpFoldResult> out;
    out.reserve(values.size());
    for (int64_t v : values)
        out.push_back(rewriter.getIndexAttr(v));
    return out;
}

/// Common view over the six supported named convolution ops.  Channels are
/// assumed to be in NCHW/NCW positions.
struct ConvInfo {
    Location loc;
    int64_t sdim;
    bool depthwise;
    Value input, filter, init;
    int64_t batch, inC, outC;
    SmallVector<int64_t> activ, kernel, out;
    SmallVector<int64_t> strides, dilations;
    Type elemType;
};

template <typename ConvOpT> struct ConvOpTrait;

template <> struct ConvOpTrait<linalg::Conv1DNcwFcwOp> {
    static constexpr int64_t sdim = 1;
    static constexpr bool depthwise = false;
};
template <> struct ConvOpTrait<linalg::Conv2DNchwFchwOp> {
    static constexpr int64_t sdim = 2;
    static constexpr bool depthwise = false;
};
template <> struct ConvOpTrait<linalg::Conv3DNcdhwFcdhwOp> {
    static constexpr int64_t sdim = 3;
    static constexpr bool depthwise = false;
};
template <> struct ConvOpTrait<linalg::DepthwiseConv1DNcwCwOp> {
    static constexpr int64_t sdim = 1;
    static constexpr bool depthwise = true;
};
template <> struct ConvOpTrait<linalg::DepthwiseConv2DNchwChwOp> {
    static constexpr int64_t sdim = 2;
    static constexpr bool depthwise = true;
};
template <> struct ConvOpTrait<linalg::DepthwiseConv3DNcdhwCdhwOp> {
    static constexpr int64_t sdim = 3;
    static constexpr bool depthwise = true;
};

template <typename ConvOpT> static std::optional<ConvInfo> getConvInfo(ConvOpT op) {
    constexpr int64_t S = ConvOpTrait<ConvOpT>::sdim;
    constexpr bool kDepthwise = ConvOpTrait<ConvOpT>::depthwise;
    Value input = op.getInputs()[0];
    Value filter = op.getInputs()[1];
    Value init = op.getOutputs()[0];
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto filterType = dyn_cast<RankedTensorType>(filter.getType());
    auto initType = dyn_cast<RankedTensorType>(init.getType());
    if (!inputType || !filterType || !initType || !inputType.hasStaticShape() ||
        !filterType.hasStaticShape() || !initType.hasStaticShape())
        return std::nullopt;
    if (inputType.getRank() != 2 + S || initType.getRank() != 2 + S ||
        filterType.getRank() != (kDepthwise ? 1 + S : 2 + S))
        return std::nullopt;

    SmallVector<int64_t> activ(inputType.getShape().begin() + 2, inputType.getShape().end());
    SmallVector<int64_t> out(initType.getShape().begin() + 2, initType.getShape().end());
    ArrayRef<int64_t> kernelShape =
        kDepthwise ? filterType.getShape().drop_front(1) : filterType.getShape().drop_front(2);
    SmallVector<int64_t> kernel(kernelShape.begin(), kernelShape.end());
    SmallVector<int64_t> strides = toI64Array(op.getStrides());
    SmallVector<int64_t> dilations = toI64Array(op.getDilations());
    if (strides.size() != static_cast<size_t>(S) || dilations.size() != static_cast<size_t>(S))
        return std::nullopt;
    // Location has no default constructor, so ConvInfo must be aggregate-
    // initialized rather than default-constructed.
    return ConvInfo{
        op.getLoc(),
        S,
        kDepthwise,
        input,
        filter,
        init,
        inputType.getShape()[0],
        inputType.getShape()[1],
        initType.getShape()[1],
        activ,
        kernel,
        out,
        strides,
        dilations,
        initType.getElementType()
    };
}

/// Build a named conv of type ConvOpT with the given strides/dilations.
template <typename ConvOpT>
static Value buildNamedConv(
    PatternRewriter &rewriter, const ConvInfo &info, Value input, Value filter, Value init,
    ArrayRef<int64_t> strides, ArrayRef<int64_t> dilations
) {
    return ConvOpT::create(
               rewriter, info.loc, init.getType(), ValueRange{input, filter}, ValueRange{init},
               rewriter.getI64TensorAttr(strides), rewriter.getI64TensorAttr(dilations)
    )
        ->getResult(0);
}

/// Elementwise tensor add: arith.addf for float element types, arith.addi for
/// integers (mirrors the Add op in scripts/mlir.py).
static Value addTensors(PatternRewriter &rewriter, Location loc, Value lhs, Value rhs) {
    if (isa<FloatType>(cast<RankedTensorType>(lhs.getType()).getElementType()))
        return arith::AddFOp::create(rewriter, loc, lhs, rhs);
    return arith::AddIOp::create(rewriter, loc, lhs, rhs);
}

/// Iterate the cartesian product of the ranges [0, count[d]) calling fn(idx)
/// for each combination.  Returns true if fn signals a stop.
static bool forEachCombo(
    int64_t sdim, ArrayRef<int64_t> count, llvm::function_ref<bool(ArrayRef<int64_t>)> fn
) {
    SmallVector<int64_t> idx(sdim, 0);
    while (true) {
        if (fn(idx))
            return true;
        int64_t d = sdim - 1;
        while (d >= 0 && idx[d] + 1 == count[d]) {
            idx[d] = 0;
            --d;
        }
        if (d < 0)
            return false;
        ++idx[d];
    }
}

/// Per-axis kernel caps for convs that may still be further rewritten:
///  - capS1[d]: the largest kernel dim a stride-1 sub-conv may carry on axis
///    d before rewriteSplitKernel must fire.  For a 1D depthwise conv (a
///    genuine 1-D depthwise op, or a higher-rank one with a degenerate
///    spatial axis) this is the depthwise hyperparameter; elsewhere the
///    regular cap.
///  - capS2[d]: the same for a stride-2 sub-conv.  The dedicated 1-D
///    depthwise lowering that admits kernels above the regular cap is
///    stride-1 only, so a stride-2 depthwise sub-conv is bound by the
///    regular cap even on the live axis.
static void axisKernelCaps(
    const ConvInfo &info, int64_t maxKernelDim, SmallVectorImpl<int64_t> &capS1,
    SmallVectorImpl<int64_t> &capS2
) {
    int64_t S = info.sdim;
    capS1.assign(S, maxKernelDim);
    capS2.assign(S, kMaxRegularKernelDim);
    if (info.depthwise && S > 1) {
        bool is1D = false;
        for (int64_t d = 0; d < S; ++d)
            if (info.activ[d] == 1 && info.kernel[d] == 1)
                is1D = true;
        if (!is1D)
            capS1.assign(S, kMaxRegularKernelDim);
    }
}

/// True when the conv could run as a single native conv with the dilation
/// materialized into the weights (the conversion path zero-interleaves the
/// constant filter and runs one conv): every stride is in {1, 2}, the
/// dilation-expanded kernel fits the per-axis cap on every axis, and the
/// filter is a compile-time constant (the native weight-dilation fold
/// requires a constant weight; with a runtime weight the conv falls to the
/// CSS generic even when the expanded kernel fits).  Mirrors the limits of
/// getDilatedWts / expandWeightsForDilation in
/// Conversions/LinalgToTorqHL/Conv2DPattern.cpp.
template <typename ConvOpT>
static bool fitsAfterWeightDilation(const ConvInfo &info, int64_t maxKernelDim) {
    constexpr int64_t S = ConvOpTrait<ConvOpT>::sdim;
    if (!isConstantLikeProducer(info.filter))
        return false;
    SmallVector<int64_t> capS1, capS2;
    axisKernelCaps(info, maxKernelDim, capS1, capS2);
    for (int64_t d = 0; d < S; ++d) {
        if (info.strides[d] != 1 && info.strides[d] != 2)
            return false;
        int64_t expanded = info.kernel[d] + (info.kernel[d] - 1) * (info.dilations[d] - 1);
        if (expanded > (info.strides[d] == 1 ? capS1[d] : capS2[d]))
            return false;
    }
    return true;
}

/// Pick the strategy for a dilated conv (useNativeDilatedConv true => keep
/// the conv for the native zero-interleaved-weight path; false => rewriteDilatedConv
/// residue split).
///
/// The native form zero-interleaves the filter (E = k + (k-1)(d-1) taps, up
/// to 2.5x the real MACs and weight stream) and keeps the epilogue fused
/// into the conv; the residue form runs one sub-conv per residue class over
/// dilation-thinned inputs (no zero taps) and merges them with
/// insert_slice. It runs the elementwise epilogue on each sub-conv
/// (getElementwiseEpilogue); before that, the epilogue stayed behind the
/// merge, as in the measurements below.
///
/// Measured A/B on both sim chips (C 2..64, spatial 16..80000, bf16, f32
/// and int8 outputs):
///   - bf16/f16 outputs: the residue form is equal or 1.6-7.8x faster in
///     cmodel (the zero MACs inflate every channel tile and the
///     zero-padded weight inflates the binary ~3x) and stays all-NSS (the
///     bias add runs as an ek program).  On the small end (output bytes x
///     inC below ~1MB) the split's per-program/per-DMA fixed costs
///     dominate the compile-time estimate and the native form wins there
///     instead (measured on the sweepconv-bf16 corpus plus dilated probes
///     on both sim chips; cmodel is equal in that regime, so the native
///     pick is not a cmodel regression).
///   - f32 outputs: the residue epilogue (bias add / truncf) is a
///     standalone f32 linalg op, which --torq-fallback-f32-to-host (the
///     default) routes to the CSS host; the native form fuses it into the
///     conv and stays 0 CSS.
///   - integer (quantized) outputs: when the tiler channel-slices the group
///     (large F), the per-channel rescale table is IV-sliced and the
///     stranded tail falls to CSS (2.7x binary, 5.9-15x
///     cmodel); the native form keeps 0 CSS.
/// Named 1-D and 3-D convs have no native path at all: the conv1d->conv2d
/// promotion refuses dilations, so they always decompose. A stride-1 dilated
/// conv1d that the decomposition leaves (it reads a padded image) becomes a
/// conv2d over rows of `dilation` columns (DilatedConv1DToConv2DPattern).
/// A conv2d or dwconv2d with one unit spatial axis whose dilated kernel is
/// wider than the regular cap is cut into rows the same way before this gate
/// (DilatedConvToRows, SplitQuantizedConvPatterns.cpp).
// Small-end crossover of the bf16/f16 rule (output bytes x inC): measured
// native below (sweepconv-bf16-20: 4.5KB, C4 64x64 probe: 115KB), residue
// split above (C16 64x64 probe: 1.8MB, 51% estimate win there); cmodel
// equal in the below regime.
static constexpr int64_t kNativeDilatedSmallOutBytesTimesInC = 1 << 20;

template <typename ConvOpT>
static bool useNativeDilatedConv(const ConvInfo &info, int64_t maxKernelDim) {
    if (clDilatedConvStrategy == "decompose")
        return false;
    if (!fitsAfterWeightDilation<ConvOpT>(info, maxKernelDim))
        return false;
    if (clDilatedConvStrategy == "native")
        return true;
    if (std::is_same_v<ConvOpT, linalg::Conv1DNcwFcwOp> ||
        std::is_same_v<ConvOpT, linalg::Conv3DNcdhwFcdhwOp> ||
        std::is_same_v<ConvOpT, linalg::DepthwiseConv1DNcwCwOp> ||
        std::is_same_v<ConvOpT, linalg::DepthwiseConv3DNcdhwCdhwOp>)
        return false; // no native lowering for named 1-D/3-D convs
    if (isa<IntegerType>(info.elemType))
        return true; // quantized: avoid the channel-sliced CSS cliff
    if (info.elemType.isF32())
        return true; // f32 residue epilogue would fall to the host
    // bf16/f16: native in the fixed-cost regime, residue split once the
    // output*channel work outweighs the split's merge traffic and the zero
    // taps stop inflating the estimate.
    int64_t outBytes = info.batch * info.outC;
    for (int64_t d : info.out)
        outBytes *= d;
    outBytes *= info.elemType.getIntOrFloatBitWidth() / 8;
    return outBytes * info.inC < kNativeDilatedSmallOutBytesTimesInC;
}

} // namespace

/// True when the conv image carries backward padding (border zeros in
/// memory): a tensor.pad, or a fill written by tensor.insert_slice, fed
/// through any number of extract_slice ops.  Such convs are the EK path's
/// jurisdiction (it forges the tall-kernel border from memory); the sliced
/// sub-convs these rewrites emit would end inside the padded region, which
/// foldBackwardPadding cannot fold.  Mirrors convImageIsPrePadded in
/// Conversions/LinalgToTorqHL/Conv2DPattern.cpp.
bool imageHasBackwardPadding(Value image) {
    Value v = image;
    while (auto extract = v.getDefiningOp<tensor::ExtractSliceOp>())
        v = extract.getSource();
    if (v.getDefiningOp<tensor::PadOp>())
        return true;
    if (auto insert = v.getDefiningOp<tensor::InsertSliceOp>())
        return insert.getDest().getDefiningOp<linalg::FillOp>() != nullptr;
    return false;
}

namespace {

// True if `map`, of an operand of an op over [N, C, spatial...], reads no spatial dim.
static bool readsNoSpatialDim(AffineMap map) {
    for (unsigned d = 2; d < map.getNumDims(); ++d)
        if (map.isFunctionOfDim(d))
            return false;
    return true;
}

// The op that defines `value` if it broadcasts a tensor over the spatial dims, e.g. a bias: a
// linalg.broadcast, or a linalg.generic that yields its only input, read on the batch and channel
// dims only.
static Operation *getSpatialBroadcast(Value value) {
    if (auto broadcast = value.getDefiningOp<linalg::BroadcastOp>()) {
        int64_t rank = broadcast.getInit().getType().getRank();
        for (int64_t d = 2; d < rank; ++d)
            if (!llvm::is_contained(broadcast.getDimensions(), d))
                return nullptr;
        return broadcast;
    }
    auto generic = value.getDefiningOp<linalg::GenericOp>();
    if (!generic || generic.getNumDpsInputs() != 1 || generic.getNumDpsInits() != 1 ||
        generic.getNumParallelLoops() != generic.getNumLoops() ||
        !readsNoSpatialDim(generic.getMatchingIndexingMap(generic.getDpsInputOperand(0))) ||
        !generic.getMatchingIndexingMap(generic.getDpsInitOperand(0)).isIdentity())
        return nullptr;
    auto yield = cast<linalg::YieldOp>(generic.getBody()->getTerminator());
    if (yield.getNumOperands() != 1 || yield.getOperand(0) != generic.getBody()->getArgument(0))
        return nullptr;
    return generic;
}

// True if the epilogue step that reads `input` with `map` can take it for a sub-conv: an input
// on the batch and channel dims only, or a spatial broadcast, rebuilt with the sub-conv shape.
static bool isSpatialFreeInput(Value input, AffineMap map) {
    return readsNoSpatialDim(map) || (map.isIdentity() && getSpatialBroadcast(input));
}

// Clones `op`, which writes a tensor of the shape of its only init, with `shape`.
static Value cloneWithShape(
    PatternRewriter &rewriter, Location loc, Operation *op, ArrayRef<int64_t> shape,
    IRMapping &mapping
) {
    Value init = cast<DestinationStyleOpInterface>(op).getDpsInits()[0];
    Type elementType = getElementTypeOrSelf(init.getType());
    mapping.map(init, tensor::EmptyOp::create(rewriter, loc, shape, elementType));
    Operation *clone = rewriter.clone(*op, mapping);
    clone->getResult(0).setType(RankedTensorType::get(shape, elementType));
    return clone->getResult(0);
}

// True if `generic` is an elementwise step that `use`, a conv result or the result of the step
// before, can take through a residue split: all parallel, identity maps on `use` and on its init
// (which its payload doesn't read), and its other inputs spatial-free (isSpatialFreeInput).
static bool isEpilogueStep(linalg::GenericOp generic, OpOperand &use) {
    int64_t rank = cast<RankedTensorType>(use.get().getType()).getRank();
    if (generic.getNumDpsInits() != 1 || generic->getNumResults() != 1 ||
        !generic.isDpsInput(&use) || generic.getNumLoops() != rank ||
        generic.getNumParallelLoops() != rank)
        return false;
    OpOperand *init = generic.getDpsInitOperand(0);
    if (generic.payloadUsesValueFromOperand(init) ||
        !generic.getMatchingIndexingMap(&use).isIdentity() ||
        !generic.getMatchingIndexingMap(init).isIdentity())
        return false;
    for (OpOperand *input : generic.getDpsInputOperands())
        if (input != &use &&
            !isSpatialFreeInput(input->get(), generic.getMatchingIndexingMap(input)))
            return false;
    return true;
}

// The elementwise epilogue of the conv result `value` (zero-point correction, bias, rescale,
// clamp): the chain of single-use isEpilogueStep generics after it. A residue split runs it on
// each sub-conv, before the merge, where the conversion fuses it into the sub-conv.
static SmallVector<linalg::GenericOp> getElementwiseEpilogue(Value value) {
    SmallVector<linalg::GenericOp> chain;
    while (value.hasOneUse()) {
        OpOperand &use = *value.use_begin();
        auto generic = dyn_cast<linalg::GenericOp>(use.getOwner());
        if (!generic || !isEpilogueStep(generic, use))
            break;
        chain.push_back(generic);
        value = generic->getResult(0);
    }
    return chain;
}

// Runs the epilogue `chain` of `convResult` on `subResult`, the result of a sub-conv.
static Value cloneEpilogue(
    PatternRewriter &rewriter, Location loc, ArrayRef<linalg::GenericOp> chain, Value convResult,
    Value subResult
) {
    ArrayRef<int64_t> shape = cast<RankedTensorType>(subResult.getType()).getShape();
    for (linalg::GenericOp generic : chain) {
        IRMapping mapping;
        mapping.map(convResult, subResult);
        for (Value input : generic.getDpsInputs())
            if (Operation *broadcast = input != convResult ? getSpatialBroadcast(input) : nullptr)
                mapping.map(input, cloneWithShape(rewriter, loc, broadcast, shape, mapping));
        convResult = generic->getResult(0);
        subResult = cloneWithShape(rewriter, loc, generic, shape, mapping);
    }
    return subResult;
}

// The image of a residue split over a padded image: a tensor.pad with static widths and a
// constant value, for a stride-1 2-D conv on an image with no unit spatial dim (the one-row and
// one-column convs take the rows rewrite or the 1-D depthwise lowering). The sub-convs then read
// its source (slicePaddedImage), each with its own padding, which the conversion folds as for any
// padded conv.
static tensor::PadOp getSplittablePad(const ConvInfo &info) {
    auto pad = info.input.getDefiningOp<tensor::PadOp>();
    if (!pad || info.sdim != 2 ||
        llvm::is_contained(pad.getSourceType().getShape().drop_front(2), 1) ||
        !pad.getConstantPaddingValue() || !pad.getLow().empty() || !pad.getHigh().empty() ||
        llvm::any_of(info.strides, [](int64_t s) { return s != 1; }))
        return nullptr;
    return pad;
}

// True if rewriteDilatedConv splits `info`, a conv over a padded image (getSplittablePad).
template <typename ConvOpT>
static bool splitsPaddedImage(const ConvInfo &info, int64_t maxKernelDim) {
    return getSplittablePad(info) &&
           llvm::any_of(info.dilations, [](int64_t d) { return d != 1; }) &&
           !useNativeDilatedConv<ConvOpT>(info, maxKernelDim);
}

// The strided slice (`off`, `size`, `stride`) of the result of `pad`, built from its source: the
// elements the slice reads of the source, padded with the pad value where it reads the border.
static Value slicePaddedImage(
    PatternRewriter &rewriter, Location loc, tensor::PadOp pad, ArrayRef<int64_t> off,
    ArrayRef<int64_t> size, ArrayRef<int64_t> stride
) {
    ArrayRef<int64_t> srcShape = pad.getSourceType().getShape();
    int64_t rank = off.size();
    SmallVector<int64_t> srcOff(rank), srcSize(rank), low(rank), high(rank);
    for (int64_t d = 0; d < rank; ++d) {
        // The slice reads off + j * stride (j < size); the source is at [begin, end).
        int64_t begin = pad.getStaticLow()[d], end = begin + srcShape[d];
        auto countBelow = [&](int64_t pos) {
            return std::clamp<int64_t>((pos - off[d] + stride[d] - 1) / stride[d], 0, size[d]);
        };
        low[d] = countBelow(begin);
        srcSize[d] = countBelow(end) - low[d];
        high[d] = size[d] - low[d] - srcSize[d];
        srcOff[d] = off[d] + low[d] * stride[d] - begin;
    }
    Value padValue = pad.getConstantPaddingValue();
    if (llvm::any_of(srcSize, [](int64_t n) { return n <= 0; })) {
        // The slice reads the border only.
        Value empty = tensor::EmptyOp::create(rewriter, loc, size, padValue.getType());
        return linalg::FillOp::create(rewriter, loc, padValue, empty).getResult(0);
    }
    Value slice = tensor::ExtractSliceOp::create(
        rewriter, loc, pad.getSource(), toIndexList(rewriter, srcOff),
        toIndexList(rewriter, srcSize), toIndexList(rewriter, stride)
    );
    if (llvm::all_of(low, [](int64_t n) { return n == 0; }) &&
        llvm::all_of(high, [](int64_t n) { return n == 0; }))
        return slice;
    auto type = RankedTensorType::get(size, padValue.getType());
    return tensor::PadOp::create(
        rewriter, loc, type, slice, toIndexList(rewriter, low), toIndexList(rewriter, high),
        padValue
    );
}

//===----------------------------------------------------------------------===//
// 1. Dilated conv decomposition (dilate_conv in scripts/mlir.py)
//===----------------------------------------------------------------------===////

template <typename ConvOpT>
static LogicalResult rewriteDilatedConv(
    ConvOpT op, PatternRewriter &rewriter, const ConvInfo &info, int64_t maxKernelDim
) {

    constexpr int64_t S = ConvOpTrait<ConvOpT>::sdim;
    if (llvm::all_of(info.dilations, [](int64_t d) { return d == 1; }))
        return failure();
    if (useNativeDilatedConv<ConvOpT>(info, maxKernelDim))
        return failure(); // the native weight-dilation path takes this conv
    LLVM_DEBUG(llvm::dbgs() << "[DecomposeConvs] decomposing dilated conv: " << op << "\n");

    SmallVector<int64_t> rstride(S), rdilation(S), count(S);
    for (int64_t d = 0; d < S; ++d) {
        int64_t g = std::gcd(info.strides[d], info.dilations[d]);
        rstride[d] = info.strides[d] / g;
        rdilation[d] = info.dilations[d] / g;
        // offsets = 0, stride, 2*stride, ... < dilation * rstride
        count[d] = (info.dilations[d] * rstride[d] - 1) / info.strides[d] + 1;
    }

    tensor::PadOp pad = getSplittablePad(info);
    // The epilogue runs on each sub-conv, so the merge takes place after it.
    Value convResult = op->getResult(0);
    SmallVector<linalg::GenericOp> epilogue = getElementwiseEpilogue(convResult);
    Value current = info.init;
    if (!epilogue.empty()) {
        rewriter.setInsertionPoint(epilogue.back());
        auto resultType = cast<RankedTensorType>(epilogue.back()->getResult(0).getType());
        current = tensor::EmptyOp::create(
            rewriter, info.loc, resultType.getShape(), resultType.getElementType()
        );
    }
    forEachCombo(S, count, [&](ArrayRef<int64_t> idx) {
        SmallVector<int64_t> inOff(S), inSize(S), inStride(S);
        SmallVector<int64_t> outOff(S), outSize(S), outStride(S);
        bool skip = false;
        for (int64_t d = 0; d < S; ++d) {
            int64_t off = idx[d] * info.strides[d];
            // Length of the dilation-thinned input starting at off (0 when
            // off is at or past the input end).
            int64_t lattice =
                off < info.activ[d] ? (info.activ[d] - off - 1) / info.dilations[d] + 1 : 0;
            if (lattice < info.kernel[d]) {
                // No original output of this residue class fits the kernel.
                skip = true;
                break;
            }
            // Kernel placements in the thinned slice; each maps to one
            // original output at off/stride + q * rdilation.
            int64_t outDim = (lattice - info.kernel[d]) / rstride[d] + 1;
            // Clamp to the conv's actual output extent: the residue class's
            // positions are outOffD + q * outStride, and a truncated (non-max
            // valid) output stops the class short of the thinned slice's
            // full placement range.  Without this the insert_slice below
            // runs out of bounds (verified in the linalg shape rule).
            int64_t outOffD = off / info.strides[d];
            if (outOffD >= info.out[d]) {
                skip = true;
                break;
            }
            outDim = std::min(outDim, (info.out[d] - 1 - outOffD) / rdilation[d] + 1);
            inSize[d] = (outDim - 1) * rstride[d] + info.kernel[d];
            inOff[d] = off;
            inStride[d] = info.dilations[d];
            outOff[d] = outOffD;
            outSize[d] = outDim;
            outStride[d] = rdilation[d];
        }
        if (skip)
            return false;

        SmallVector<int64_t> aOff(2 + S, 0), aSize(2 + S, 1), aStr(2 + S, 1);
        aSize[0] = info.batch;
        aSize[1] = info.inC;
        for (int64_t d = 0; d < S; ++d) {
            aOff[2 + d] = inOff[d];
            aSize[2 + d] = inSize[d];
            aStr[2 + d] = inStride[d];
        }
        Value extracted = pad ? slicePaddedImage(rewriter, info.loc, pad, aOff, aSize, aStr)
                              : tensor::ExtractSliceOp::create(
                                    rewriter, info.loc, info.input, toIndexList(rewriter, aOff),
                                    toIndexList(rewriter, aSize), toIndexList(rewriter, aStr)
                                );

        SmallVector<int64_t> subInitShape = {info.batch, info.outC};
        for (int64_t d = 0; d < S; ++d)
            subInitShape.push_back(outSize[d]);
        Value subInit = createZeroFilledTensor(rewriter, info.loc, subInitShape, info.elemType);

        SmallVector<int64_t> ones(S, 1);
        Value subConv =
            buildNamedConv<ConvOpT>(rewriter, info, extracted, info.filter, subInit, rstride, ones);
        if (!epilogue.empty())
            subConv = cloneEpilogue(rewriter, info.loc, epilogue, convResult, subConv);

        SmallVector<int64_t> oOff(2 + S, 0), oSize(2 + S, 1), oStr(2 + S, 1);
        oSize[0] = info.batch;
        oSize[1] = info.outC;
        for (int64_t d = 0; d < S; ++d) {
            oOff[2 + d] = outOff[d];
            oSize[2 + d] = outSize[d];
            oStr[2 + d] = outStride[d];
        }
        current = tensor::InsertSliceOp::create(
            rewriter, info.loc, subConv, current, toIndexList(rewriter, oOff),
            toIndexList(rewriter, oSize), toIndexList(rewriter, oStr)
        );
        return false;
    });

    if (epilogue.empty()) {
        rewriter.replaceOp(op, current);
        return success();
    }
    rewriter.replaceOp(epilogue.back(), current);
    for (linalg::GenericOp generic : llvm::reverse(ArrayRef(epilogue).drop_back()))
        rewriter.eraseOp(generic);
    rewriter.eraseOp(op);
    return success();
}

//===----------------------------------------------------------------------===//
// 2. Strided conv decomposition (no_pad_stride in scripts/mlir.py)
//===----------------------------------------------------------------------===//

template <typename ConvOpT>
static LogicalResult rewriteNoPadStride(
    ConvOpT op, PatternRewriter &rewriter, const ConvInfo &info, int64_t maxKernelDim
) {
    constexpr int64_t S = ConvOpTrait<ConvOpT>::sdim;
    if (llvm::any_of(info.dilations, [](int64_t d) { return d != 1; }))
        return failure();

    // Per-axis thinning factor (see the pass header): g = stride keeps the
    // old behaviour (stride-1 sub-convs, one per residue class); g = stride/2
    // stops at the native stride 2 and halves the sub-conv count and the
    // elementwise adds.  Prefer the stop when the thinned kernel fits the
    // stride-2 cap.
    SmallVector<int64_t> capS1, capS2;
    axisKernelCaps(info, maxKernelDim, capS1, capS2);
    SmallVector<int64_t> thin = info.strides;
    if (S != 3) { // 3D is not supported by the rest of the pipeline yet: full split
        for (int64_t d = 0; d < S; ++d)
            if (info.strides[d] % 2 == 0 &&
                (info.kernel[d] - 1) / (info.strides[d] / 2) + 1 <= capS2[d])
                thin[d] = info.strides[d] / 2;
        // 2-D depthwise: the HW depthwise path only takes the stride pairs
        // (1, 1), (2, 1) and (2, 2) (see depthwiseStridesCapable in
        // Conversions/LinalgToTorqHL/Conv2DPattern.cpp), so the W axis may
        // stop at stride 2 only when the H axis does as well.
        if (S == 2 && info.depthwise && thin[1] < info.strides[1] && thin[0] >= info.strides[0])
            thin[1] = info.strides[1];
    }
    // A sub-conv whose kernel still exceeds the stride-1 cap needs
    // rewriteSplitKernel afterwards, which only handles stride-1 convs:
    // split every axis down to stride 1 so that it can fire.
    for (int64_t d = 0; d < S; ++d)
        if ((info.kernel[d] - 1) / thin[d] + 1 > capS1[d]) {
            thin = info.strides;
            break;
        }
    if (llvm::all_of(thin, [](int64_t t) { return t == 1; }))
        return failure(); // stride in {1, 2} and the kernels fit

    LLVM_DEBUG(llvm::dbgs() << "[DecomposeConvs] decomposing strided conv: " << op << "\n");

    SmallVector<int64_t> subStride(S);
    for (int64_t d = 0; d < S; ++d)
        subStride[d] = info.strides[d] / thin[d];

    SmallVector<int64_t> count(S);
    for (int64_t d = 0; d < S; ++d)
        count[d] = thin[d]; // offsets 0 .. thin-1

    Value current = info.init;
    forEachCombo(S, count, [&](ArrayRef<int64_t> idx) {
        SmallVector<int64_t> aOff(2 + S, 0), aSize(2 + S, 1), aStr(2 + S, 1);
        aSize[0] = info.batch;
        aSize[1] = info.inC;
        SmallVector<int64_t> wOff, wSize, wStr;
        if (info.depthwise) {
            wOff = {0};
            wSize = {info.inC};
            wStr = {1};
        }
        else {
            wOff = {0, 0};
            wSize = {info.outC, info.inC};
            wStr = {1, 1};
        }
        bool skip = false;
        for (int64_t d = 0; d < S; ++d) {
            int64_t off = idx[d];
            if (off >= info.kernel[d]) {
                skip = true;
                break;
            }
            // Thinned filter taps and the exact-fit thinned input size for
            // them (see the pass header).
            int64_t filterPrime = (info.kernel[d] - off - 1) / thin[d] + 1;
            int64_t activPrime = subStride[d] * (info.out[d] - 1) + filterPrime;
            aOff[2 + d] = off;
            aSize[2 + d] = activPrime;
            aStr[2 + d] = thin[d];
            wOff.push_back(off);
            wSize.push_back(filterPrime);
            wStr.push_back(thin[d]);
        }
        if (skip)
            return false;

        Value extractedInput = tensor::ExtractSliceOp::create(
            rewriter, info.loc, info.input, toIndexList(rewriter, aOff),
            toIndexList(rewriter, aSize), toIndexList(rewriter, aStr)
        );
        Value extractedFilter = tensor::ExtractSliceOp::create(
            rewriter, info.loc, info.filter, toIndexList(rewriter, wOff),
            toIndexList(rewriter, wSize), toIndexList(rewriter, wStr)
        );

        SmallVector<int64_t> subInitShape = {info.batch, info.outC};
        for (int64_t d = 0; d < S; ++d)
            subInitShape.push_back(info.out[d]);
        Value subInit = createZeroFilledTensor(rewriter, info.loc, subInitShape, info.elemType);

        SmallVector<int64_t> ones(S, 1);
        Value subConv = buildNamedConv<ConvOpT>(
            rewriter, info, extractedInput, extractedFilter, subInit, subStride, ones
        );
        current = addTensors(rewriter, info.loc, current, subConv);
        return false;
    });

    rewriter.replaceOp(op, current);
    return success();
}

//===----------------------------------------------------------------------===//
// 3. Large-kernel decomposition (split_kernel in scripts/mlir.py)
//===----------------------------------------------------------------------===//

template <typename ConvOpT>
static LogicalResult rewriteSplitKernel(
    ConvOpT op, PatternRewriter &rewriter, const ConvInfo &info, int64_t maxKernelDim
) {
    constexpr int64_t S = ConvOpTrait<ConvOpT>::sdim;
    if (llvm::any_of(info.dilations, [](int64_t d) { return d != 1; }))
        return failure();
    if (llvm::any_of(info.strides, [](int64_t s) { return s != 1; }))
        return failure();
    // Per-axis kernel caps (see the pass header): a depthwise conv with a
    // degenerate spatial axis (unit extent and unit kernel) is a 1D conv and
    // its live axis may use the depthwise cap; every other case is bound by
    // the regular cap.  The chunks are stride-1 convs, so the stride-1 caps
    // apply.
    SmallVector<int64_t> axisCap, capS2;
    axisKernelCaps(info, maxKernelDim, axisCap, capS2);
    bool withinLimits = true;
    for (int64_t d = 0; d < S; ++d)
        withinLimits = withinLimits && info.kernel[d] <= axisCap[d];
    if (withinLimits)
        return failure();
    LLVM_DEBUG(llvm::dbgs() << "[DecomposeConvs] decomposing large-kernel conv: " << op << "\n");

    SmallVector<int64_t> count(S);
    for (int64_t d = 0; d < S; ++d)
        count[d] = (info.kernel[d] - 1) / axisCap[d] + 1; // offsets 0, cap, 2*cap, ...

    SmallVector<int64_t> ones(S, 1);
    Value current = info.init;
    forEachCombo(S, count, [&](ArrayRef<int64_t> idx) {
        SmallVector<int64_t> aOff(2 + S, 0), aSize(2 + S, 1), aStr(2 + S, 1);
        aSize[0] = info.batch;
        aSize[1] = info.inC;
        SmallVector<int64_t> wOff, wSize, wStr;
        if (info.depthwise) {
            wOff = {0};
            wSize = {info.inC};
            wStr = {1};
        }
        else {
            wOff = {0, 0};
            wSize = {info.outC, info.inC};
            wStr = {1, 1};
        }
        for (int64_t d = 0; d < S; ++d) {
            int64_t off = idx[d] * axisCap[d];
            int64_t chunk = std::min(info.kernel[d] - off, axisCap[d]);
            // Exact-fit input size for this chunk (see the pass header).
            aOff[2 + d] = off;
            aSize[2 + d] = info.activ[d] - info.kernel[d] + chunk;
            wOff.push_back(off);
            wSize.push_back(chunk);
            wStr.push_back(1);
        }

        Value extractedInput = tensor::ExtractSliceOp::create(
            rewriter, info.loc, info.input, toIndexList(rewriter, aOff),
            toIndexList(rewriter, aSize), toIndexList(rewriter, aStr)
        );
        Value extractedFilter = tensor::ExtractSliceOp::create(
            rewriter, info.loc, info.filter, toIndexList(rewriter, wOff),
            toIndexList(rewriter, wSize), toIndexList(rewriter, wStr)
        );

        SmallVector<int64_t> subInitShape = {info.batch, info.outC};
        for (int64_t d = 0; d < S; ++d)
            subInitShape.push_back(info.out[d]);
        Value subInit = createZeroFilledTensor(rewriter, info.loc, subInitShape, info.elemType);

        Value subConv = buildNamedConv<ConvOpT>(
            rewriter, info, extractedInput, extractedFilter, subInit, ones, ones
        );
        current = addTensors(rewriter, info.loc, current, subConv);
        return false;
    });

    rewriter.replaceOp(op, current);
    return success();
}

//===----------------------------------------------------------------------===//
// Pattern and pass
//===----------------------------------------------------------------------===//

// True when the rewrites may decompose a conv whose image carries backward
// padding ("same"-style borders in memory).  The sub-convs they emit take
// strided input slices that end inside the padded region, which
// foldBackwardPadding cannot fold into a kernel halo - so only halo-free
// (kernel-1 on every axis) sub-convs are safe there.  Mirrors
// rewriteNoPadStride's thinning decision; everything else (dilated convs,
// stride-1 axes with real kernels) needs a halo and stays with the EK path.
template <typename ConvOpT>
static bool paddedImageDecompositionSafe(const ConvInfo &info, int64_t maxKernelDim) {
    constexpr int64_t S = ConvOpTrait<ConvOpT>::sdim;
    if (llvm::any_of(info.dilations, [](int64_t d) { return d != 1; }))
        return false;
    SmallVector<int64_t> capS1, capS2;
    axisKernelCaps(info, maxKernelDim, capS1, capS2);
    SmallVector<int64_t> thin = info.strides;
    if (S != 3) {
        for (int64_t d = 0; d < S; ++d)
            if (info.strides[d] % 2 == 0 &&
                (info.kernel[d] - 1) / (info.strides[d] / 2) + 1 <= capS2[d])
                thin[d] = info.strides[d] / 2;
        if (S == 2 && info.depthwise && thin[1] < info.strides[1] && thin[0] >= info.strides[0])
            thin[1] = info.strides[1];
    }
    for (int64_t d = 0; d < S; ++d)
        if ((info.kernel[d] - 1) / thin[d] + 1 > capS1[d]) {
            thin = info.strides;
            break;
        }
    for (int64_t d = 0; d < S; ++d) {
        if (info.strides[d] == 1) {
            // No stride rewrite on this axis: the sub-convs keep the full
            // kernel, which needs a halo.
            if (info.kernel[d] != 1)
                return false;
        }
        else if (info.kernel[d] > thin[d]) {
            // Thinned sub-kernel is still > 1: halo needed.
            return false;
        }
    }
    return true;
}

template <typename ConvOpT>
class DecomposeConvForHardwarePattern : public OpRewritePattern<ConvOpT> {
  public:
    DecomposeConvForHardwarePattern(MLIRContext *context, int64_t maxKernelDim)
        : OpRewritePattern<ConvOpT>(context, /*benefit=*/1), maxKernelDim(maxKernelDim) {}

    LogicalResult matchAndRewrite(ConvOpT op, PatternRewriter &rewriter) const override {
        auto infoOr = getConvInfo<ConvOpT>(op);
        if (!infoOr)
            return rewriter.notifyMatchFailure(op, "conv has unsupported (dynamic) shape");
        const ConvInfo &info = *infoOr;
        // Convs whose image carries backward padding ("same"-style borders in
        // memory) are handled by the EK path; the sliced sub-convs these
        // rewrites emit end inside the padded region, which
        // foldBackwardPadding cannot fold.  The exception is a decomposition
        // whose sub-convs are kernel-1 on every axis (halo-free): their strided
        // slices may end in the pad, the pad zeros are simply read as data.
        // That is what makes e.g. a stride-3 kernel-3 padded conv1d
        // decomposable into three stride-1 kernel-1 sub-convs.
        // A dilated conv over a tensor.pad is split too, when the native path doesn't take it:
        // its sub-convs read the pad's source with their own padding (splitsPaddedImage).
        if (imageHasBackwardPadding(info.input) &&
            !paddedImageDecompositionSafe<ConvOpT>(info, maxKernelDim) &&
            !splitsPaddedImage<ConvOpT>(info, maxKernelDim))
            return rewriter.notifyMatchFailure(op, "image has backward padding (EK path)");
        // A large-stride (s > 2) undilated conv1d is not decomposed here: the
        // stride split accumulates its sub-convs through elementwise adds,
        // which does not fit the small-LRAM single-slice targets.
        // DecomposeConvToSpaceToDepthPass (always run before this pass) takes
        // these instead: it promotes them to stride-[s,1] conv2d, S2D-folds
        // the divisible ones into a single in-limits conv, and lets the prime
        // stride/kernel combos fall through to this pass' conv2d pattern as a
        // residue split. A conv with one or a few output points takes
        // Conv1DtoMatmulPattern below. Dilated conv1ds keep
        // the decomposition: the dilation rewrite emits disjoint slices (no
        // accumulation).
        if (ConvOpTrait<ConvOpT>::depthwise == false && info.strides.size() == 1 &&
            info.strides[0] > 2 && info.dilations[0] == 1) {
            return rewriter.notifyMatchFailure(op, "large-stride conv1d (S2D territory)");
        }
        if (succeeded(rewriteDilatedConv<ConvOpT>(op, rewriter, info, maxKernelDim)))
            return success();
        if (succeeded(rewriteNoPadStride<ConvOpT>(op, rewriter, info, maxKernelDim)))
            return success();
        if (succeeded(rewriteSplitKernel<ConvOpT>(op, rewriter, info, maxKernelDim)))
            return success();
        return rewriter.notifyMatchFailure(op, "conv is within hardware limits");
    }

  private:
    int64_t maxKernelDim;
};

// A conv1d with one or a few output points is a GEMM, not a convolution:
//   out[n, o, p] = sum_c sum_l W[o, c, l] * x[n, c, p * stride + l]
// (dilation 1).  Lowering it to a linalg.matmul over its input windows,
// [rows, C*kL] x [C*kL, O], lets the fully-connected kernel take it, far
// cheaper than the S2D-inflated (C*b channels) or residue-split conv forms on
// these degenerate geometries.
// - One output point: the window is the whole input (no materialized pad; a
//   SAME conv with a single output point has an unknown forward-pad offset at
//   this level and stays on the decomposition path), and the rows are the
//   batch.  The stride is irrelevant: the only output position selects tap 0.
// - A few output points (batch 1, stride > 2): the rows are the windows,
//   gathered from the input.  The matmul result [points, O] is transposed and
//   expanded back to [1, O, points], the layout Conv1DMatmulToTorqHlFCPattern
//   folds a per-channel bias and requantization into.
// isConv1dMatmulCandidate gives the exact conditions.
struct Conv1DtoMatmulPattern : public OpRewritePattern<linalg::Conv1DNcwFcwOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(linalg::Conv1DNcwFcwOp op, PatternRewriter &rewriter) const override {
        auto infoOr = getConvInfo<linalg::Conv1DNcwFcwOp>(op);
        if (!infoOr)
            return rewriter.notifyMatchFailure(op, "not a static conv1d");
        const ConvInfo &info = *infoOr;
        if (!isConv1dMatmulCandidate(op))
            return rewriter.notifyMatchFailure(op, "not the zero-init conv1d GEMM form");

        int64_t N = info.batch, C = info.inC, O = info.outC, kL = info.kernel[0];
        int64_t points = info.out[0];
        auto inTy = cast<RankedTensorType>(info.input.getType());
        auto filterTy = cast<RankedTensorType>(info.filter.getType());
        auto outTy = cast<RankedTensorType>(info.init.getType());
        int64_t rows = points == 1 ? N : points;

        Value flatIn;
        if (points == 1) {
            // [N, C, kL] -> [N, C*kL]
            flatIn =
                tensor::CollapseShapeOp::create(
                    rewriter, info.loc, info.input, SmallVector<ReassociationIndices>{{0}, {1, 2}}
                ).getResult();
        }
        else {
            // Gather window p, [1, C, kL] at p * stride, into row p of [points, C*kL].
            auto rowsTy = RankedTensorType::get({points, C * kL}, inTy.getElementType());
            flatIn = tensor::EmptyOp::create(rewriter, info.loc, rowsTy, ValueRange{}).getResult();
            for (int64_t p = 0; p < points; ++p) {
                Value window = tensor::ExtractSliceOp::create(
                    rewriter, info.loc, info.input,
                    ArrayRef<OpFoldResult>{
                        rewriter.getIndexAttr(0), rewriter.getIndexAttr(0),
                        rewriter.getIndexAttr(p * info.strides[0])
                    },
                    ArrayRef<OpFoldResult>{
                        rewriter.getIndexAttr(1), rewriter.getIndexAttr(C),
                        rewriter.getIndexAttr(kL)
                    },
                    ArrayRef<OpFoldResult>{
                        rewriter.getIndexAttr(1), rewriter.getIndexAttr(1), rewriter.getIndexAttr(1)
                    }
                );
                Value row = tensor::CollapseShapeOp::create(
                    rewriter, info.loc, window, SmallVector<ReassociationIndices>{{0}, {1, 2}}
                );
                flatIn = tensor::InsertSliceOp::create(
                    rewriter, info.loc, row, flatIn,
                    ArrayRef<OpFoldResult>{rewriter.getIndexAttr(p), rewriter.getIndexAttr(0)},
                    ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1), rewriter.getIndexAttr(C * kL)},
                    ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1), rewriter.getIndexAttr(1)}
                );
            }
        }

        // [O, C, kL] -> [C, kL, O] -> [C*kL, O]; canonicalization folds the
        // transpose into the weight constant when the filter is a constant.
        auto transTy = RankedTensorType::get({C, kL, O}, filterTy.getElementType());
        Value transInit =
            tensor::EmptyOp::create(rewriter, info.loc, transTy, ValueRange{}).getResult();
        Value trans = linalg::TransposeOp::create(
                          rewriter, info.loc, info.filter, transInit, ArrayRef<int64_t>{1, 2, 0}
        )
                          .getResult()[0];
        Value flatW = tensor::CollapseShapeOp::create(
                          rewriter, info.loc, trans, SmallVector<ReassociationIndices>{{0, 1}, {2}}
        ).getResult();

        // matmul [rows, C*kL] x [C*kL, O] -> [rows, O], accumulating in the
        // conv's output element type (a zero fill init keeps the matmul's
        // accumulating semantics explicit for the downstream patterns).
        auto mmTy = RankedTensorType::get({rows, O}, outTy.getElementType());
        Value mmInitEmpty =
            tensor::EmptyOp::create(rewriter, info.loc, mmTy, ValueRange{}).getResult();
        Value zero = arith::ConstantOp::create(
            rewriter, info.loc, rewriter.getZeroAttr(mmTy.getElementType())
        );
        Value mmInit = linalg::FillOp::create(rewriter, info.loc, zero, mmInitEmpty).getResult(0);
        Value mm =
            linalg::MatmulOp::create(
                rewriter, info.loc, TypeRange{mmTy}, ValueRange{flatIn, flatW}, ValueRange{mmInit}
            )
                .getResult(0);

        Value result;
        if (points == 1) {
            // [N, O] -> [N, O, 1]
            result =
                tensor::ExpandShapeOp::create(
                    rewriter, info.loc, outTy, mm, SmallVector<ReassociationIndices>{{0}, {1, 2}}
                ).getResult();
        }
        else {
            // [points, O] -> [O, points] -> [1, O, points]
            auto transTy = RankedTensorType::get({O, points}, outTy.getElementType());
            Value transInit =
                tensor::EmptyOp::create(rewriter, info.loc, transTy, ValueRange{}).getResult();
            Value transposed = linalg::TransposeOp::create(
                                   rewriter, info.loc, mm, transInit, ArrayRef<int64_t>{1, 0}
            )
                                   .getResult()[0];
            result = tensor::ExpandShapeOp::create(
                         rewriter, info.loc, outTy, transposed,
                         SmallVector<ReassociationIndices>{{0, 1}, {2}}
            ).getResult();
        }

        rewriter.replaceOp(op, result);
        return success();
    }
};

class DecomposeConvsForHardwarePass
    : public PassWrapper<DecomposeConvsForHardwarePass, OperationPass<func::FuncOp>> {
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DecomposeConvsForHardwarePass)

    DecomposeConvsForHardwarePass() = default;
    DecomposeConvsForHardwarePass(const DecomposeConvsForHardwarePass &other) = default;

    StringRef getArgument() const override { return "torq-decompose-convs-for-hardware"; }

    StringRef getDescription() const override {
        return "Decompose named linalg convolutions outside Torq hardware limits "
               "(stride in {1, 2}, dilation 1, kernel dim < 8 for regular convs, "
               "kernel dim <= the depthwise limit) into sums of supported "
               "convolutions";
    }

    void getDependentDialects(DialectRegistry &registry) const override {
        registry.insert<arith::ArithDialect, linalg::LinalgDialect, tensor::TensorDialect>();
    }

    void runOnOperation() override {
        func::FuncOp funcOp = getOperation();
        MLIRContext *context = funcOp.getContext();
        RewritePatternSet patterns(context);
        constexpr int64_t kMax = kMaxRegularKernelDim;
        // A transposed conv1d first runs as one conv per output phase, on its input instead of
        // the input upsampled with zeros; the phase convs fit the HW limits.
        populateSplitTransposedConv1DPatterns(context, patterns, /*benefit=*/3);
        // A dilated conv with one unit spatial axis whose dilated kernel is too wide for the HW
        // runs as one dilation-1 conv over rows, with its tail fused, instead of a residue split
        // or the CSS.
        populateDilatedConvToRowsPatterns(context, patterns, /*benefit=*/3);
        // The matmul form wins over the decomposition for the convs it
        // matches; the decomposition then sees nothing to do.
        patterns.add<Conv1DtoMatmulPattern>(context, /*benefit=*/2);
        patterns.add<DecomposeConvForHardwarePattern<linalg::Conv1DNcwFcwOp>>(context, kMax);
        patterns.add<DecomposeConvForHardwarePattern<linalg::Conv2DNchwFchwOp>>(context, kMax);
        patterns.add<DecomposeConvForHardwarePattern<linalg::Conv3DNcdhwFcdhwOp>>(context, kMax);
        patterns.add<DecomposeConvForHardwarePattern<linalg::DepthwiseConv1DNcwCwOp>>(
            context, clMaxDepthwiseKernelDim
        );
        patterns.add<DecomposeConvForHardwarePattern<linalg::DepthwiseConv2DNchwChwOp>>(
            context, clMaxDepthwiseKernelDim
        );
        patterns.add<DecomposeConvForHardwarePattern<linalg::DepthwiseConv3DNcdhwCdhwOp>>(
            context, clMaxDepthwiseKernelDim
        );
        if (failed(applyPatternsGreedily(funcOp, std::move(patterns))))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> createDecomposeConvsForHardwarePass() {
    return std::make_unique<DecomposeConvsForHardwarePass>();
}

} // namespace mlir::syna::torq
