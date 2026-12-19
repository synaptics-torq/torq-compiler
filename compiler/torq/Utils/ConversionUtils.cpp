// Copyright 2024 SYNAPTICS inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/Kernel.h"
#include "torq/Utils/TorqUtils.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include <cstdint>

#define DEBUG_TYPE "torq-conversion-utils"

using namespace mlir;

namespace mlir::syna::torq {

Operation *getSingleUser(Value value) {
    if (!value.hasOneUse())
        return {};
    return *value.getUsers().begin();
}

Value createInitTensor(OpBuilder &builder, Location loc, RankedTensorType type, Value shapeSource) {
    SmallVector<Value> dynamicSizes;
    for (auto [i, dim] : llvm::enumerate(type.getShape())) {
        if (ShapedType::isDynamic(dim))
            dynamicSizes.push_back(tensor::DimOp::create(builder, loc, shapeSource, i));
    }
    return tensor::EmptyOp::create(builder, loc, type, dynamicSizes).getResult();
}

std::pair<int32_t, int32_t> getDTypeRange(Type type) {
    /// Check if type is float
    if (isa<FloatType>(type)) {
        constexpr int32_t minusInfinity = 0xff800000;
        constexpr int32_t plusInfinity = 0x7f800000;
        return {minusInfinity, plusInfinity};
    }

    // For integer operations we decide to wraparound as done by the LLVM CPU implementation
    // We could instead saturate by choosing the limits according to the type bitwidth
    // e.g., for int8_t: -128 to 127 but this would generate mismatches with the CPU implementation
    // in case of overflow
    return {std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()};
}

bool extractBF16ConstantValue(Value v, double &out) {
    auto constOp = v.getDefiningOp<arith::ConstantOp>();
    if (!constOp)
        return false;
    // Case 1: scalar bf16 float constant.
    if (auto floatAttr = dyn_cast<FloatAttr>(constOp.getValue())) {
        if (!floatAttr.getType().isBF16())
            return false;
        out = floatAttr.getValueAsDouble();
        return true;
    }
    // Cases 2 & 3: dense bf16 tensor constant (0-d or single-element rank-1).
    auto denseAttr = dyn_cast<DenseElementsAttr>(constOp.getValue());
    if (!denseAttr || !denseAttr.isSplat())
        return false;
    auto tensorTy = dyn_cast<RankedTensorType>(denseAttr.getType());
    if (!tensorTy || !tensorTy.getElementType().isBF16() || tensorTy.getNumElements() != 1)
        return false;
    out = denseAttr.getSplatValue<APFloat>().convertToDouble();
    return true;
}

// Reduce a traced arith.constant's attribute to a scalar attribute, unwrapping
// a qualifying dense splat.
static TypedAttr getConstScalarAttr(Attribute attr, SplatPolicy policy) {
    if (auto denseAttr = dyn_cast<DenseElementsAttr>(attr)) {
        if (policy == SplatPolicy::SingleElement && denseAttr.getNumElements() != 1) {
            return nullptr;
        }
        if (!denseAttr.isSplat()) {
            return nullptr;
        }
        return denseAttr.getSplatValue<TypedAttr>();
    }
    return dyn_cast<TypedAttr>(attr);
}

// If `val` is a block argument of `op`'s body fed by a DPS input, return that
// input; null otherwise.
static Value getMatchingDpsInput(linalg::GenericOp op, Value val) {
    auto blockArg = dyn_cast<BlockArgument>(val);
    if (!blockArg || blockArg.getOwner() != op.getBody()) {
        return nullptr;
    }
    unsigned argIdx = blockArg.getArgNumber();
    // Block args: first N are inputs, last M are outputs (inits)
    auto inputs = op.getDpsInputs();
    if (argIdx < inputs.size()) {
        return inputs[argIdx];
    }
    return nullptr;
}

// Looks through pure copies/broadcasts (linalg.broadcast or a linalg.generic that only yields its
// input), which replicate the elements of their source without changing their values.
Value lookThroughBroadcastCopies(Value val) {
    while (true) {
        if (auto broadcast = val.getDefiningOp<linalg::BroadcastOp>()) {
            val = broadcast.getInput();
            continue;
        }
        auto generic = val.getDefiningOp<linalg::GenericOp>();
        if (!generic || generic.getNumDpsInputs() != 1 || generic.getNumDpsInits() != 1 ||
            generic.getNumResults() != 1 || generic.getNumLoops() != generic.getNumParallelLoops())
            return val;
        auto yield = dyn_cast<linalg::YieldOp>(generic.getBody()->getTerminator());
        if (!yield || yield.getNumOperands() != 1 ||
            yield.getOperand(0) != generic.getBody()->getArgument(0))
            return val;
        val = generic.getDpsInputs()[0];
    }
}

std::optional<llvm::APFloat>
traceToConstFloat(linalg::GenericOp op, Value val, SplatPolicy policy) {
    assert(
        val.getParentRegion()->isAncestor(&op.getRegion()) && "val must be usable inside op's body"
    );
    if (auto truncOp = val.getDefiningOp<arith::TruncFOp>()) {
        auto value = traceToConstFloat(op, truncOp.getIn(), policy);
        if (!value) {
            return std::nullopt;
        }
        return convertFloatToType(*value, truncOp.getOut().getType());
    }
    if (auto extOp = val.getDefiningOp<arith::ExtFOp>()) {
        auto value = traceToConstFloat(op, extOp.getIn(), policy);
        if (!value) {
            return std::nullopt;
        }
        return convertFloatToType(*value, extOp.getOut().getType());
    }
    if (Value input = getMatchingDpsInput(op, val)) {
        return traceToConstFloat(op, input, policy);
    }
    auto constOp = lookThroughBroadcastCopies(val).getDefiningOp<arith::ConstantOp>();
    if (!constOp) {
        return std::nullopt;
    }
    auto scalarAttr = dyn_cast_or_null<FloatAttr>(getConstScalarAttr(constOp.getValue(), policy));
    if (!scalarAttr) {
        return std::nullopt;
    }
    return scalarAttr.getValue();
}

std::optional<int64_t> traceToConstInt(linalg::GenericOp op, Value val, SplatPolicy policy) {
    assert(
        val.getParentRegion()->isAncestor(&op.getRegion()) && "val must be usable inside op's body"
    );
    if (Value input = getMatchingDpsInput(op, val)) {
        val = input;
    }
    auto constOp = lookThroughBroadcastCopies(val).getDefiningOp<arith::ConstantOp>();
    if (!constOp) {
        return std::nullopt;
    }
    auto scalarAttr = dyn_cast_or_null<IntegerAttr>(getConstScalarAttr(constOp.getValue(), policy));
    if (!scalarAttr) {
        return std::nullopt;
    }
    return scalarAttr.getInt();
}

bool isUnaryElementwiseGeneric(linalg::GenericOp op) {
    if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 || op.getNumReductionLoops() != 0)
        return false;
    for (AffineMap map : op.getIndexingMapsArray()) {
        if (!map.isIdentity())
            return false;
    }
    return op.getMatchingBlockArgument(op.getDpsInitOperand(0)).use_empty();
}

std::optional<llvm::APFloat> convertFloatToType(llvm::APFloat value, Type type) {
    auto floatType = dyn_cast<FloatType>(type);
    if (!floatType) {
        return std::nullopt;
    }
    bool losesInfo = false;
    value.convert(floatType.getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
    return value;
}

template <typename T>
static std::vector<T>
interleaveVectors(const std::vector<T> &a, const std::vector<T> &b, bool broadcast_b) {
    if (a.size() != b.size()) {
        if (!broadcast_b || b.size() != 1) {
            llvm::errs() << "interleaving arrays of different sizes:" << a.size() << " and "
                         << b.size() << "\n";
            llvm::report_fatal_error("", true);
        }
    }
    std::vector<T> result;
    result.reserve(2 * a.size());
    for (size_t i = 0; i < a.size(); i++) {
        result.push_back(a[i]);
        result.push_back(b[i < b.size() ? i : 0]);
    }
    return result;
}

std::vector<int32_t>
interleave(const std::vector<int32_t> &a, const std::vector<int32_t> &b, bool broadcast_b) {
    return interleaveVectors(a, b, broadcast_b);
}

std::vector<APInt>
interleave(const std::vector<APInt> &a, const std::vector<APInt> &b, bool broadcast_b) {
    return interleaveVectors(a, b, broadcast_b);
}

std::vector<double>
computeScaleDouble(::llvm::ArrayRef<int32_t> tosaMultiplier, ::llvm::ArrayRef<int8_t> tosaShift) {
    if (tosaMultiplier.size() != tosaShift.size()) {
        llvm::errs() << "multiplier and shift arrays have different sizes:" << tosaMultiplier.size()
                     << " and " << tosaShift.size() << "\n";
        llvm::report_fatal_error("", true);
    }

    std::vector<double> scale;
    scale.reserve(tosaMultiplier.size());
    for (int i = 0; i < tosaMultiplier.size(); i++) {
        scale.push_back(computeScaleDouble(tosaMultiplier[i], tosaShift[i]));
    }
    return scale;
}

std::vector<int32_t> compute_scale(
    ::llvm::ArrayRef<int32_t> tosaMultiplier, ::llvm::ArrayRef<int8_t> tosaShift, int32_t shift
) {
    if (tosaMultiplier.size() != tosaShift.size()) {
        llvm::errs() << "multiplier and shift arrays have different sizes:" << tosaMultiplier.size()
                     << " and " << tosaShift.size() << "\n";
        llvm::report_fatal_error("", true);
    }

    // Here we compute the scale factor as a floating point value
    // then we transform it into a 32bits integer by multiplying it by 2^shift
    // as required by the hardware
    const int64_t int_multiplier = 1LL << shift;
    std::vector<int32_t> scale;
    for (int i = 0; i < tosaMultiplier.size(); i++) {
        double scale_factor = computeScaleDouble(tosaMultiplier[i], tosaShift[i]);
        double int_scale_factor = scale_factor * int_multiplier;
        if (int_scale_factor > std::numeric_limits<int32_t>::max() ||
            int_scale_factor < std::numeric_limits<int32_t>::min()) {
            llvm::errs() << "scale factor is too large: " << int_scale_factor << "\n";
            llvm::report_fatal_error("", true);
        }
        assert(static_cast<int>(int_scale_factor) <= ((1l << 31) - 1));
        scale.push_back(int_scale_factor);
    }
    return scale;
}

RankedTensorType transposeType(Type origType, const SmallVector<int64_t> &permutation) {
    auto inputType = mlir::cast<RankedTensorType>(origType);
    if (permutation.empty()) {
        return inputType;
    }
    auto inputShape = inputType.getShape();
    assert(inputType.getRank() == permutation.size());
    SmallVector<int64_t> newShape = applyPermutation(inputShape, permutation);
    return RankedTensorType::get(newShape, inputType.getElementType());
}

/// Emit a transpose at the builder's current insertion point.
static Value emitTranspose(
    Value input, RankedTensorType outputType, ArrayRef<int64_t> permutation, Location loc,
    OpBuilder &builder
) {
    auto initValue =
        tensor::EmptyOp::create(builder, loc, outputType.getShape(), outputType.getElementType())
            .getResult();
    return linalg::TransposeOp::create(builder, loc, input, initValue, permutation).getResult()[0];
}

Value transposeValue(
    Value input, const SmallVector<int64_t> &permutation, Location loc, OpBuilder &builder
) {
    if (permutation.empty()) {
        return input;
    }
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointAfterValue(input);
    return emitTranspose(
        input, transposeType(input.getType(), permutation), permutation, loc, builder
    );
}

static RankedTensorType
convertFourDimensionalLayout(Type origType, const Permutation &permutation) {
    auto inputType = cast<RankedTensorType>(origType);
    if (inputType.getRank() < 4) {
        return inputType;
    }
    if (inputType.getRank() != 4) {
        llvm::report_fatal_error("Unsupported input shape", true);
    }
    return transposeType(origType, permutation);
}

RankedTensorType convertTypeNCHWtoNHWC(Type origType) {
    return convertFourDimensionalLayout(origType, Permutation::nchw2nhwc());
}

RankedTensorType convertTypeNHWCtoNCHW(Type origType) {
    return convertFourDimensionalLayout(origType, Permutation::nhwc2nchw());
}

Value convertNHWCtoNCHW(Value input, Location loc, PatternRewriter &rewriter) {
    return emitTranspose(
        input, convertTypeNHWCtoNCHW(input.getType()), Permutation::nhwc2nchw(), loc, rewriter
    );
}

Value convertNCHWtoNHWC(Value input, Location loc, PatternRewriter &rewriter) {
    return emitTranspose(
        input, convertTypeNCHWtoNHWC(input.getType()), Permutation::nchw2nhwc(), loc, rewriter
    );
}

RankedTensorType convertTypeNHCtoNCH(Type origType) {
    auto inputType = cast<RankedTensorType>(origType);
    if (inputType.getRank() != 3) {
        llvm::report_fatal_error("Unsupported input shape", true);
    }
    return transposeType(origType, Permutation::nhc2nch());
}

Value convertNHCtoNCH(Value input, Location loc, PatternRewriter &rewriter) {
    return emitTranspose(
        input, convertTypeNHCtoNCH(input.getType()), Permutation::nhc2nch(), loc, rewriter
    );
}

Value convertNCHtoNHC(Value input, Location loc, PatternRewriter &rewriter) {
    return convertNHCtoNCH(input, loc, rewriter);
}

Value createInitTensorNCHW(Operation *srcOp, PatternRewriter &rewriter) {
    auto nchwType = convertTypeNHWCtoNCHW(srcOp->getResult(0).getType());
    return tensor::EmptyOp::create(
               rewriter, srcOp->getLoc(), nchwType.getShape(), nchwType.getElementType()
    )
        .getResult();
}

Permutation Permutation::reverse() const {
    assert(isPermutationVector(*this) && "Permutation is not a permutation");
    auto inverse = invertPermutationVector(*this);
    return Permutation(inverse.begin(), inverse.end());
}

const Permutation &Permutation::hwcf2fchw() {
    const static Permutation perm = {3, 2, 0, 1};
    return perm;
}

const Permutation &Permutation::nhwc2nchw() {
    const static Permutation perm = {0, 3, 1, 2};
    return perm;
}

const Permutation &Permutation::nchw2nhwc() {
    const static Permutation perm = {0, 2, 3, 1};
    return perm;
}

const Permutation &Permutation::hwc2chw() {
    const static Permutation perm = {2, 0, 1};
    return perm;
}

const Permutation &Permutation::nhc2nch() {
    const static Permutation perm = {0, 2, 1};
    return perm;
}

const Permutation &Permutation::none() {
    const static Permutation perm = {};
    return perm;
}

bool isGroupSwapTranspose(ArrayRef<int64_t> perm, int &batchDims, int &rowDims) {
    int rank = perm.size();
    int l = 0;
    while (l < rank && perm[l] == l) {
        l++;
    }
    if (l == rank) {
        // Identity permutation
        return false;
    }
    int r = perm[l] - l;
    int c = rank - l - r;
    if (r < 1 || c < 1) {
        return false;
    }
    for (int i = 0; i < c; i++) {
        if (perm[l + i] != l + r + i) {
            return false;
        }
    }
    for (int i = 0; i < r; i++) {
        if (perm[l + c + i] != l + i) {
            return false;
        }
    }
    batchDims = l;
    rowDims = r;
    return true;
}

bool useBlockTranspose(
    ArrayRef<int64_t> perm, ArrayRef<int64_t> inputShape, int elementSize, int &batchDims,
    int &rowDims
) {
    if (!isGroupSwapTranspose(perm, batchDims, rowDims) || elementSize > 2) {
        return false;
    }
    int64_t inRows = 1; // product of the first group of swapped dims
    int64_t inCols = 1; // product of the second group of swapped dims
    for (int i = batchDims; i < (int)inputShape.size(); i++) {
        (i < batchDims + rowDims ? inRows : inCols) *= inputShape[i];
    }
    return inRows >= 32 && inCols >= 32;
}

bool usePaddedBlockTranspose(int batchDims, int rank) { return batchDims == rank - 2; }

// Function to create alternative 0's and 1's for each of the input of D2S
//  8bit output:
//  0, 1, 0, 1
//  1, 0, 1, 0
//  16bit output
//  0,0,1,1,0,0,1,1
//  1,1,0,0,1,1,0,0
std::vector<int8_t> genD2SWeights(size_t result_size) {
    const int num_inputs = 2;
    std::vector<int8_t> result;
    result.reserve(result_size * num_inputs);
    for (size_t n = 0; n < num_inputs; ++n) {
        for (size_t i = 0; i < result_size; i++) {
            result.push_back(static_cast<int8_t>((i + n + 1) % 2));
        }
    }
    return result;
}

// A 1D conv (one input row, one kernel row) with a kernel wider than the HW border and no padding:
// each output column reads the kernel-width input columns that start at it, so no border has to
// be forged. The frontend keeps the padding of such convs explicit (isHwLegalConvPad).
// Integer only: the kernel can read one input column past the end, which is harmless only when
// junk * 0 is 0.
bool isWideKernel1DValidConv(mlir::syna::torq_hl::Conv2DOp op) {
    auto weightShape = cast<ShapedType>(op.getWeights().getType()).getShape();
    auto inputType = cast<ShapedType>(op.getInput().getType());
    auto inputShape = inputType.getShape(); // NCHW
    return inputType.getElementType().isInteger() &&
           weightShape[3] > HwInfo::nss_max_kernel_width && weightShape[2] == 1 &&
           inputShape.size() == 4 && inputShape[2] == 1 &&
           llvm::all_of(op.getStride(), [](int64_t s) { return s == 1; }) &&
           llvm::all_of(op.getPad(), [](int64_t p) { return p == 0; });
}

// Check if the Conv2DOp can be lowered using EK kernel
bool hasEkLoweringConv(mlir::syna::torq_hl::Conv2DOp op) {
    auto weightShape = cast<ShapedType>(op.getWeights().getType()).getShape();
    int kh = weightShape[2];
    int kw = weightShape[3];
    int stride = op.getStride()[0];
    // Common HW/kernel limitations. The border zeros are forged by the data engine and each axis
    // has its own limit on how wide a border it will forge; see the cap definitions.
    if (stride > 2 || kh > HwInfo::nss_max_kernel_height) {
        return false;
    }
    // A wider kernel has no border to forge only when it runs as a 1D valid conv
    if (kw > HwInfo::nss_max_kernel_width && !isWideKernel1DValidConv(op)) {
        return false;
    }

    if (weightShape.size() == 5) {
        auto inputElemTy = cast<ShapedType>(op.getInput().getType()).getElementType();
        auto weightElemTy = cast<ShapedType>(op.getWeights().getType()).getElementType();
        int64_t maxInnerOutCh = (inputElemTy.isInteger(8) && weightElemTy.isInteger(8)) ? 16 : 4;
        if (weightShape[4] > maxInnerOutCh) {
            return false;
        }
    }

    return true;
}

// Parallel ALU pass count when LinalgSlicing splits `outChannels` with grouping `modeChannels`
// across `sliceCount` slices. Matches getPeelingTileSize / getSlicingTileSize in
// LinalgSlicingPass, except it approximates both peeled parts (main part and remainder) with the
// same mode. LinalgSlicing re-runs getConvChannelGrouping on both peeled ops, so a peeled main
// part can switch to a wider single-slice mode via the tie rule (for example on SL2610, 3x4 with
// OC=24 peels 16 + 8 and the 16-channel part picks single-slice 16x16, keeping the same pass
// count).
static int64_t convAluPassCount(
    int64_t outFrameSize, int64_t outChannels, int64_t modePixels, int64_t modeChannels,
    int64_t sliceCount
) {
    int64_t spatialBlocks = div_ceil(outFrameSize, modePixels);
    auto tilePasses = [&](int64_t ch) { return spatialBlocks * div_ceil(ch, modeChannels); };
    if (sliceCount <= 1 || outChannels < 2 * modeChannels) {
        return tilePasses(outChannels);
    }
    int64_t chunk = sliceCount * modeChannels;
    if (outChannels >= chunk) {
        int64_t rem = outChannels % chunk;
        int64_t perSlice = (outChannels - rem) / sliceCount;
        return tilePasses(perSlice) +
               (rem > 0 ? convAluPassCount(outFrameSize, rem, modePixels, modeChannels, sliceCount)
                        : 0);
    }
    int64_t rem = outChannels % modeChannels;
    return tilePasses(modeChannels) + (rem > 0 ? tilePasses(rem) : 0);
}

// Prefer fewer parallel ALU passes. On a tie across multiple slices, prefer a wider mode that
// keeps all output channels on one slice: a single DMA In channel serves both slices, so splitting
// adds per-tile DMA and launch overhead without increasing weight bandwidth and occupies the second
// slice.
static bool isBetterConvMode(
    int64_t passes, int64_t bestPasses, int64_t modeChannels,
    torq_hl::VectorizationModeEnum currentMode, int64_t outChannels, int64_t sliceCount
) {
    if (passes < bestPasses) {
        return true;
    }
    return sliceCount > 1 && passes == bestPasses &&
           outChannels >= 2 * static_cast<int64_t>(currentMode) && outChannels <= modeChannels;
}

static llvm::cl::opt<bool> clEnableConv2DWideModes(
    "torq-enable-conv2d-32x8-16x16-modes",
    llvm::cl::desc("Let small-frame int8 Conv2D ops use the 32x8 and 16x16 ALU modes "
                   "(on by default; set false to force 64x4)"),
    llvm::cl::init(true)
);

torq_hl::VectorizationModeEnum selectConv2DVectorizationMode(
    int64_t outFrameSize, int64_t outChannels, Type inputElemType, Type weightElemType,
    int64_t sliceCount
) {
    // Only int8*int8 small single-block frames (H*W <= 48, where 64x4 leaves at least a quarter of
    // its 64 spatial lanes idle) use 32x8 or 16x16 (disable with
    // --torq-enable-conv2d-32x8-16x16-modes=false). Multi-block frames (H*W > 64) can also have a
    // partial last 64-pixel block where 32x8 or 16x16 needs fewer ALU passes, but narrower spatial
    // vectors multiply per-vector WRAM weight loads and shorter ACT drains in Conv2DToHw; capping
    // at H*W <= 48 restricts 32x8/16x16 to small single-block frames.
    // ConvPoolKernelLayoutPass runs after TileAndFuse, so this check applies per tile; a tail
    // H-tile with <= 48 pixels can pick a different mode than the main tile.
    if (!clEnableConv2DWideModes || !inputElemType || !weightElemType ||
        !inputElemType.isInteger(8) || !weightElemType.isInteger(8) || outFrameSize <= 0 ||
        outFrameSize > 48 || outChannels <= 0) {
        return torq_hl::VectorizationModeEnum::_64x4;
    }

    auto mode = torq_hl::VectorizationModeEnum::_64x4;
    int64_t bestPasses = convAluPassCount(outFrameSize, outChannels, 64, 4, sliceCount);

    // Only pick 32x8 or 16x16 when weights pack with zero padding: either all channels fit in
    // one group (packed tightly to `outChannels`), or `outChannels` divides evenly.
    if (outChannels <= 8 || outChannels % 8 == 0) {
        int64_t passes32x8 = convAluPassCount(outFrameSize, outChannels, 32, 8, sliceCount);
        if (isBetterConvMode(passes32x8, bestPasses, 8, mode, outChannels, sliceCount)) {
            bestPasses = passes32x8;
            mode = torq_hl::VectorizationModeEnum::_32x8;
        }
    }
    if (outChannels <= 16 || outChannels % 16 == 0) {
        int64_t passes16x16 = convAluPassCount(outFrameSize, outChannels, 16, 16, sliceCount);
        if (isBetterConvMode(passes16x16, bestPasses, 16, mode, outChannels, sliceCount)) {
            mode = torq_hl::VectorizationModeEnum::_16x16;
        }
    }
    return mode;
}

// Check if the DepthwiseConv2DOp can be lowered using EK kernel
bool hasEkLoweringConv(mlir::syna::torq_hl::DepthwiseConv2DOp op) {
    if (op.getIsDw1dStride1()) {
        return true;
    }
    auto weightShape = cast<ShapedType>(op.getWeights().getType()).getShape();

    const int kh = weightShape[2];
    const int kw = weightShape[3];

    // Common HW/kernel limitations; the two axes have different limits, see the Conv2DOp
    // overload above for what sets each.
    //
    // isValidConv is fragile: ConvPoolSamePaddingPass runs first, so a zero pad here means that
    // pass declined this kernel, not that the user wrote a valid conv. Widening its cap flips
    // this to false and makes large 1D kernels fail to compile.
    //
    // A genuine 1D depthwise is exempt from both limits: with one spatial extent degenerate it
    // takes lowerDw1dStride1ToHw, which never reaches convAdjustPadding and so is not bound by
    // the forged halo at all.
    const auto inShape = cast<ShapedType>(op.getInput().getType()).getShape(); // NCHW
    const bool is1D =
        inShape.size() == 4 && ((inShape[2] == 1 && kh == 1) || (inShape[3] == 1 && kw == 1));
    const bool isValidConv = llvm::all_of(op.getPad(), [](int64_t p) { return p == 0; });
    if (!(isValidConv && is1D) &&
        (kw > HwInfo::nss_max_kernel_width || kh > HwInfo::nss_max_kernel_height)) {
        return false;
    }

    if (weightShape.size() == 5 && weightShape[4] != 4) {
        return false;
    }

    return true;
}

// Check if the MaxPool2dOp can be lowered using EK kernel
bool hasEkLoweringMaxPool(mlir::syna::torq_hl::MaxPool2dOp op) {
    auto kernel = op.getKernel();
    int kh = kernel[0];
    int kw = kernel[1];

    auto stride = op.getStride();
    int strideH = stride[0];
    int strideW = stride[1];

    // Stride > 2 and different strides along H and W are not supported by EK kernel
    if (strideH > 2 || strideW > 2 || strideH != strideW) {
        return false;
    }

    // Kernel size is limited by the HW like for convolutions
    if (kw > HwInfo::nss_max_kernel_width || kh > HwInfo::nss_max_kernel_height) {
        return false;
    }
    return true;
}

MaxPoolLowering getMaxPoolLowering(
    ArrayRef<int64_t> kernel, ArrayRef<int64_t> stride, ArrayRef<int64_t> pad, int64_t inputH,
    int64_t inputW
) {
    // The reshape-based 1D lowerings only handle exact non-overlapping, unpadded windows
    bool hasNoPadding = llvm::all_of(pad, [](int64_t p) { return p == 0; });
    if (kernel[1] == 1 && stride[1] == 1 && kernel[0] != 1 && stride[0] == kernel[0] &&
        hasNoPadding && inputH % kernel[0] == 0) {
        return MaxPoolLowering::Vertical1D;
    }
    if (kernel[0] == 1 && stride[0] == 1 && kernel[1] != 1 && stride[1] == kernel[1] &&
        hasNoPadding && inputW % kernel[1] == 0) {
        return MaxPoolLowering::Horizontal1D;
    }
    if (stride[0] == stride[1] && stride[0] <= 2) {
        if (kernel[0] > HwInfo::nss_max_kernel_height || kernel[1] > HwInfo::nss_max_kernel_width) {
            return MaxPoolLowering::None;
        }
        return MaxPoolLowering::Generic;
    }
    return MaxPoolLowering::None;
}

SmallVector<int64_t> getMaxPoolInputPadding(Value input, int hDim, int wDim) {
    if (auto padOp = input.getDefiningOp<tensor::PadOp>()) {
        auto low = padOp.getStaticLow();
        auto high = padOp.getStaticHigh();
        SmallVector<int64_t> pad = {low[wDim], high[wDim], low[hDim], high[hDim]};
        if (llvm::any_of(pad, [](int64_t p) { return ShapedType::isDynamic(p); })) {
            return SmallVector<int64_t>(4, -1);
        }
        return pad;
    }
    // A 1D pooling lifted to 2D can have a unit-dim expand between its padding and the pooling
    if (auto expandOp = input.getDefiningOp<tensor::ExpandShapeOp>()) {
        input = expandOp.getSrc();
    }
    if (input.getDefiningOp<tensor::PadOp>() || input.getDefiningOp<tensor::InsertSliceOp>()) {
        return SmallVector<int64_t>(4, -1);
    }
    return SmallVector<int64_t>(4, 0);
}

/// Clone the operations in order and return the final result.
static Value
cloneAndReplaceToBody(OpBuilder &destBuilder, ArrayRef<Operation *> ops, IRMapping &mapping) {
    Operation *clonedOp = nullptr;
    for (auto op : ops) {
        clonedOp = destBuilder.clone(*op, mapping);
    }
    assert(clonedOp->getNumResults() == 1 && "Expected single result for op");
    return clonedOp->getResult(0);
}

// Clones a contiguous segment of fusion-plan operations into the current builder context,
// clone with a zero-initialized tensor to replace the anchor(including runtime dynamic sizes),
// remaps intermediate values through IRMapping, and returns the cloned segment's final value.
// Any source ops consumed by the cloned segment are appended to `opsToDelete` for cleanup.
Value createClonedBlock(
    OpBuilder &builder, FusionPlan &fusionPlan, SmallVectorImpl<Operation *> &opsToFuse,
    int fusionStartIdx, int fusionEndIdx, llvm::SmallVectorImpl<Operation *> &opsToDelete
) {
    Operation *parent = fusionPlan.anchor;
    auto pResultTy = dyn_cast<ShapedType>(parent->getResult(0).getType());

    // For dynamic result shapes, tensor.empty requires runtime index operands for dynamic dims.
    // Walk backward from the anchor op to recover those runtime size values.
    // Current heuristic prioritizes tensor.extract_slice mixed sizes when present.
    SmallVector<Value> indexV;
    {
        SmallVector<Operation *, 8> toAnalyze{parent};
        while (toAnalyze.size() > 0) {
            auto currentOp = toAnalyze.pop_back_val();
            if (auto extractOp = dyn_cast<tensor::ExtractSliceOp>(currentOp)) {
                // Collect dynamic sizes from extract_slice; static sizes are attributes and
                // ignored.
                for (auto s : extractOp.getMixedSizes()) {
                    if (auto sVal = dyn_cast<Value>(s)) {
                        indexV.push_back(sVal);
                    }
                }
                continue;
            }
            for (auto operand : currentOp->getOperands()) {
                // If an operand is dynamically shaped, continue traversing its defining op to
                // locate index values that can materialize the destination tensor shape.
                if (auto opTy = dyn_cast<ShapedType>(operand.getType())) {
                    if (!opTy.hasStaticShape()) {
                        toAnalyze.push_back(operand.getDefiningOp());
                        break;
                    }
                }
            }
            if (!indexV.empty()) {
                // Stop once we have enough runtime sizes for the current clone scenario.
                // FIXME: gather all dynamic size values across all relevant parent paths.
                break;
            }
        }
    }

    auto zeroAttr = builder.getZeroAttr(pResultTy.getElementType());
    auto zeroTensor =
        arith::ConstantOp::create(builder, parent->getLoc(), pResultTy.getElementType(), zeroAttr)
            .getResult();
    // Pass recovered runtime indices into tensor.empty when pResultTy has dynamic dims.
    auto emptyTensor =
        tensor::EmptyOp::create(builder, parent->getLoc(), pResultTy, indexV).getResult();
    zeroTensor =
        linalg::FillOp::create(builder, parent->getLoc(), pResultTy, zeroTensor, emptyTensor)
            .getResult(0);

    llvm::SmallVector<Operation *, 8> opsToMove;
    opsToMove.reserve(fusionEndIdx - fusionStartIdx);
    llvm::DenseMap<Value, Value> valueMap;

    Value lastV;
    IRMapping mapping;
    mapping.map(fusionPlan.anchor->getResult(0), zeroTensor);
    ArrayRef<Operation *> segmentOps(
        opsToFuse.data() + fusionStartIdx, fusionEndIdx - fusionStartIdx
    );
    // A linalg op whose payload doesn't read an init (e.g. linalg.fill, linalg.broadcast, or a
    // generic that ignores its output block argument) overwrites it: the init only provides the
    // shape. Replace such an init produced outside the segment with tensor.empty so the cloned
    // block does not depend on (and keep alive) a runtime value. The mapping applies to every
    // use in the segment, so a value that some op of the segment reads is kept.
    llvm::SetVector<OpOperand *> unreadInits;
    for (Operation *op : segmentOps) {
        if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
            for (OpOperand &initOperand : linalgOp.getDpsInitsMutable()) {
                if (!linalgOp.payloadUsesValueFromOperand(&initOperand))
                    unreadInits.insert(&initOperand);
            }
        }
    }
    llvm::DenseSet<Value> readValues;
    for (Operation *op : segmentOps) {
        for (OpOperand &operand : op->getOpOperands()) {
            if (!unreadInits.contains(&operand))
                readValues.insert(operand.get());
        }
    }
    for (OpOperand *initOperand : unreadInits) {
        Value init = initOperand->get();
        auto initTy = dyn_cast<RankedTensorType>(init.getType());
        if (!initTy)
            continue;
        // Keep an initializer if it is already remapped, if its producer is in this segment
        // (cloning the segment remaps it), or if an op of the segment reads it.
        if (mapping.contains(init) || readValues.contains(init) ||
            llvm::is_contained(segmentOps, init.getDefiningOp()))
            continue;
        SmallVector<Value> initDynamicSizes;
        for (OpFoldResult size : tensor::getMixedSizes(builder, parent->getLoc(), init)) {
            if (auto sizeValue = dyn_cast<Value>(size))
                initDynamicSizes.push_back(sizeValue);
        }
        mapping.map(
            init,
            tensor::EmptyOp::create(builder, parent->getLoc(), initTy, initDynamicSizes).getResult()
        );
    }

    for (Operation *op : segmentOps) {
        opsToMove.push_back(op);

        // We are moving linalg.generic and support ops till that point to produces the bias
        if (isa<linalg::GenericOp, linalg::BroadcastOp>(op)) {
            lastV = cloneAndReplaceToBody(builder, opsToMove, mapping);
            opsToDelete.insert(opsToDelete.end(), opsToMove.begin(), opsToMove.end());
            opsToMove.clear();
        }
    }
    return lastV;
}

DenseTypedElementsAttr returnDenseElementAttr(Value constV) {
    return dyn_cast_or_null<DenseTypedElementsAttr>(returnAttr(constV));
}

Attribute returnAttr(Value constV) {
    if (auto op = constV.getDefiningOp<arith::ConstantOp>()) {
        return op.getValue();
    }
    return {};
}

Value getDefaultBiasScale(
    Operation *srcOp, RankedTensorType opType, PatternRewriter &rewriter, int biasDim
) {
    Value biasV;
    if (opType.getElementType().isFloat()) {
        const std::vector<APFloat> bias(opType.getShape()[biasDim], APFloat(0.0f));
        biasV = createFConst(
            rewriter, *srcOp, bias, llvm::ArrayRef<int64_t>{opType.getShape()[biasDim]}
        );
    }
    else {
        const std::vector<int32_t> bias(opType.getShape()[biasDim], 0);
        const std::vector<int32_t> scale(opType.getShape()[biasDim], 1);
        biasV = createI32Const(
            rewriter, *srcOp, interleave(bias, scale), opType.getShape()[biasDim] * 2
        );
    }
    return biasV;
}

int64_t stride2LoweringOffset(::llvm::ArrayRef<int64_t> pads, int64_t kh, int64_t kw) {
    return (pads[LRTBDim::Left] == (kw - 1) / 2 && pads[LRTBDim::Top] == (kh - 1) / 2) ? 0 : 1;
}

// Whether the kernels need the trailing border of an axis forged: the window of the last of
// `out` outputs ends past the `n` input elements. When they compute fewer outputs than the
// quadrant has, a forged trailing border lands on real input instead, so it must stay disabled.
static bool stride2NeedsTrail(int64_t n, int64_t out, int64_t k, int64_t s) {
    return 2 * (out - 1) + s - (k - 1) / 2 + k - 1 >= n;
}

bool isStride2ConvPadLegal(
    ::llvm::ArrayRef<int64_t> inputShape, ::llvm::ArrayRef<int64_t> outputShape, int64_t kh,
    int64_t kw, ::llvm::ArrayRef<int64_t> pads
) {
    const int64_t s = stride2LoweringOffset(pads, kh, kw);
    // Even kernels are only right with the leading padding B (#2717), i.e. s == 0.
    if (s == 1 && (kh % 2 == 0 || kw % 2 == 0))
        return false;
    const int64_t h = inputShape[NCHW::H], w = inputShape[NCHW::W];
    const int64_t outH = outputShape[NCHW::H], outW = outputShape[NCHW::W];
    if (h % 2 || w % 2 || outW != w / 2 || outH <= 0 || outH > h / 2)
        return false;
    if (pads[LRTBDim::Top] != (kh - 1) / 2 - s || pads[LRTBDim::Left] != (kw - 1) / 2 - s)
        return false;
    const bool trailH = stride2NeedsTrail(h, outH, kh, s);
    if (outH < h / 2 ? (trailH || pads[LRTBDim::Bottom] > 0) : (trailH && !pads[LRTBDim::Bottom]))
        return false;
    return !(stride2NeedsTrail(w, outW, kw, s) && !pads[LRTBDim::Right]);
}

std::optional<Stride2PadPlan> planStride2ConvPad(
    ::llvm::ArrayRef<int64_t> inputShape, ::llvm::ArrayRef<int64_t> outputShape, int64_t kh,
    int64_t kw, ::llvm::ArrayRef<int64_t> pads
) {
    struct AxisPlan {
        int64_t grow, extract, padded, out, lead, trail;
        bool fill;
    };
    // Output o of the op reads from 2*o - p. On the input shifted by `grow`, output o + extract of
    // the kernel reads from 2*(o + extract) + s - B - grow, so grow = 2*extract + s - B + p.
    auto planAxis = [](int64_t n, int64_t m, int64_t k, int64_t p, int64_t s,
                       bool fullQuadrant) -> std::optional<AxisPlan> {
        const int64_t b = (k - 1) / 2;
        if (b - s < 0)
            return std::nullopt;
        const int64_t d = s - b + p;
        AxisPlan a;
        a.grow = d >= 0 ? d : (-d) % 2;
        a.extract = (a.grow - d) / 2;
        a.padded = std::max((a.grow + n + 1) / 2 * 2, 2 * (a.extract + m));
        // Fewer outputs than the quadrant only when no trailing border is needed (see
        // stride2NeedsTrail).
        a.out = a.extract + m;
        if (fullQuadrant || stride2NeedsTrail(a.padded, a.out, k, s))
            a.out = a.padded / 2;
        a.lead = b - s;
        a.trail = stride2NeedsTrail(a.padded, a.out, k, s) ? k - 1 - b : 0;
        // The kept windows read [-p, 2*(m-1) - p + k - 1] of the original input: the part
        // outside [0, n) is padding, which the grown elements must hold where they are read.
        const int64_t last = 2 * (m - 1) - p + k - 1;
        a.fill = (p > 0 && a.grow > 0) || (last >= n && a.padded > a.grow + n);
        return a;
    };

    std::optional<Stride2PadPlan> best;
    int64_t bestCost = 0;
    for (int64_t s : {0, 1}) {
        // Even kernels are only right with the leading padding B (#2717), i.e. s == 0.
        if (s == 1 && (kh % 2 == 0 || kw % 2 == 0))
            continue;
        auto h =
            planAxis(inputShape[NCHW::H], outputShape[NCHW::H], kh, pads[LRTBDim::Top], s, false);
        auto w =
            planAxis(inputShape[NCHW::W], outputShape[NCHW::W], kw, pads[LRTBDim::Left], s, true);
        if (!h || !w)
            continue;
        Stride2PadPlan plan;
        plan.growBegin = {0, 0, h->grow, w->grow};
        plan.extractOffset = {0, 0, h->extract, w->extract};
        plan.paddedInputShape = {inputShape[NCHW::N], inputShape[NCHW::C], h->padded, w->padded};
        plan.newPads = {w->lead, w->trail, h->lead, h->trail};
        plan.newOutShape = {outputShape[NCHW::N], outputShape[NCHW::C], h->out, w->out};
        plan.needsGrow = h->padded != inputShape[NCHW::H] || w->padded != inputShape[NCHW::W] ||
                         h->grow || w->grow;
        plan.needsFill = plan.needsGrow && (h->fill || w->fill);
        // Prefer no input copy, then rows of the original width (a wider row moves every
        // quadrant column), then the smallest buffer and output.
        const bool wGrown = w->grow || w->padded != inputShape[NCHW::W];
        int64_t cost = h->padded * w->padded + h->out * w->out +
                       (plan.needsGrow ? (int64_t(1) << 40) : 0) +
                       (wGrown ? (int64_t(1) << 32) : 0);
        if (!best || cost < bestCost) {
            best = plan;
            bestCost = cost;
        }
    }
    return best;
}

} // namespace mlir::syna::torq
