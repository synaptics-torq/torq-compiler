// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Conversions/LinalgToTorqHL/Patterns.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/ComputeConstants.h"
#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/ExecutorAssignment.h"
#include "torq/Utils/TorqMatcherBase.h"
#include "torq/Utils/TorqUtils.h"

#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "torq/Conversions/LinalgToTorqHL/MatchingFunctions.h"
#include "llvm/ADT/TypeSwitch.h"

#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Utils/Utils.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/Debug.h"
#include <optional>

#define DEBUG_TYPE "linalg-torq-conv2d-pattern"

namespace mlir::syna::torq {

static FailureOr<Value> expandWeightsForDilation(
    Value weights, ArrayRef<int64_t> dilations, PatternRewriter &rewriter, int64_t maxKernelH,
    int64_t maxKernelW
) {
    auto weightType = mlir::cast<ShapedType>(weights.getType());
    auto shape = weightType.getShape();
    auto elemType = weightType.getElementType();

    int64_t kh = shape[shape.size() - 2];
    int64_t kw = shape[shape.size() - 1];
    int64_t dh = dilations[0], dw = dilations[1];

    int64_t khNew = kh + (kh - 1) * (dh - 1);
    int64_t kwNew = kw + (kw - 1) * (dw - 1);

    if (khNew > maxKernelH || kwNew > maxKernelW) {
        LLVM_DEBUG(llvm::dbgs() << "Expanded kernel size exceeds limit\n");
        return failure();
    }

    SmallVector<int64_t> newShape(shape.begin(), shape.end());
    newShape[newShape.size() - 2] = khNew;
    newShape[newShape.size() - 1] = kwNew;

    Location loc = rewriter.getUnknownLoc();
    auto emptyTensor = tensor::EmptyOp::create(rewriter, loc, newShape, elemType);

    TypedAttr zeroAttr;
    if (elemType.isBF16() || elemType.isF16() || elemType.isF32()) {
        zeroAttr = rewriter.getFloatAttr(elemType, 0.0);
    }
    else if (elemType.isInteger()) {
        zeroAttr = rewriter.getIntegerAttr(elemType, 0);
    }
    else {
        LLVM_DEBUG(llvm::dbgs() << "Unsupported element type for dilation expansion\n");
        return failure();
    }

    auto zeroConst = arith::ConstantOp::create(rewriter, loc, zeroAttr);
    auto filledTensor =
        linalg::FillOp::create(rewriter, loc, ValueRange{zeroConst}, ValueRange{emptyTensor});

    SmallVector<AffineMap> indexingMaps;
    SmallVector<utils::IteratorType> iteratorTypes;
    indexingMaps.push_back(rewriter.getMultiDimIdentityMap(shape.size()));

    SmallVector<AffineExpr> outputExprs;
    for (size_t i = 0; i < shape.size() - 2; ++i) {
        outputExprs.push_back(rewriter.getAffineDimExpr(i));
    }
    outputExprs.push_back(rewriter.getAffineDimExpr(shape.size() - 2) * dh);
    outputExprs.push_back(rewriter.getAffineDimExpr(shape.size() - 1) * dw);
    indexingMaps.push_back(AffineMap::get(shape.size(), 0, outputExprs, rewriter.getContext()));

    for (size_t i = 0; i < shape.size(); ++i) {
        iteratorTypes.push_back(utils::IteratorType::parallel);
    }

    auto genericOp = linalg::GenericOp::create(
        rewriter, loc, RankedTensorType::get(newShape, elemType), ValueRange{weights},
        ValueRange{filledTensor.getResult(0)}, indexingMaps, iteratorTypes,
        [&](OpBuilder &b, Location loc, ValueRange args) {
            linalg::YieldOp::create(b, loc, args[0]);
        }
    );

    return createCompileTimeConstOp(genericOp, rewriter).value_or(genericOp.getResult(0));
}

// Helper function to convert tensor.insert_slice with stride > 1 to InterleavedInsertOp
// and calculate padding for transposed convolution
namespace {

// Result of lowering a strided insert_slice (transpose-conv upsample) to
// InterleavedInsertOp. Border padding that is not HW-legal SAME stays as
// fill+insert_slice around the interleaved tensor (VALID conv on padded input).
struct InterleaveConversion {
    Value interleaved;
    PaddingInfo padInfo;
};

} // namespace

static FailureOr<InterleaveConversion> convertToInterleaved(
    Value input, PatternRewriter &rewriter, Operation *parentOp, bool hasStridedInsertSlice
) {
    if (!hasStridedInsertSlice) {
        return failure();
    }
    auto insertSliceOp = input.getDefiningOp<tensor::InsertSliceOp>();
    if (!insertSliceOp) {
        return failure();
    }

    auto staticStrides = insertSliceOp.getStaticStrides();
    auto staticOffsets = insertSliceOp.getStaticOffsets();
    auto staticSizes = insertSliceOp.getStaticSizes();

    // Check for stride > 1 in any dimension (interleaving pattern)
    int interleavedDim = -1;
    int64_t strideValue = 1;
    for (size_t i = 0; i < staticStrides.size(); ++i) {
        if (staticStrides[i] > 1) {
            if (interleavedDim >= 0) {
                // More than one strided dimension (a 2-D ConvTranspose upsample,
                // e.g. stride 2x2): InterleavedInsertOp expands rows along a single
                // axis, so lowering here would silently drop the second axis'
                // interleave and scramble the conv input. Keep such cases on the
                // plain strided-insert path.
                return failure();
            }
            interleavedDim = i;
            strideValue = staticStrides[i];
        }
    }

    // Only handle stride-2 interleaving
    if (interleavedDim < 0 || strideValue != 2) {
        return failure();
    }

    // Rank-4 NCHW insert_slice only (ConvTranspose upsample).
    if (staticOffsets.size() != 4 || staticSizes.size() != 4) {
        return failure();
    }
    if (ShapedType::isDynamicShape(staticOffsets) || ShapedType::isDynamicShape(staticSizes)) {
        return failure();
    }

    Value source = insertSliceOp.getSource();
    Value dest = insertSliceOp.getDest();
    auto sourceType = cast<RankedTensorType>(source.getType());
    auto destType = cast<RankedTensorType>(dest.getType());
    auto destShape = destType.getShape();
    auto elemType = sourceType.getElementType();
    auto loc = input.getLoc();

    // Build interleaved shape (output size after interleaving)
    SmallVector<int64_t> interleavedShape4D;
    for (size_t i = 0; i < staticSizes.size(); ++i) {
        if (i == static_cast<size_t>(interleavedDim)) {
            interleavedShape4D.push_back(staticSizes[i] * strideValue);
        }
        else {
            interleavedShape4D.push_back(staticSizes[i]);
        }
    }

    // No padding on N/C for the upsample insert.
    if (staticOffsets[0] != 0 || staticOffsets[1] != 0 || interleavedShape4D[0] != destShape[0] ||
        interleavedShape4D[1] != destShape[1]) {
        return failure();
    }
    // Interleaved spatial region must fit in the destination.
    const int hDim = 2, wDim = 3;
    if (staticOffsets[hDim] + interleavedShape4D[hDim] > destShape[hDim] ||
        staticOffsets[wDim] + interleavedShape4D[wDim] > destShape[wDim]) {
        return failure();
    }

    auto interleavedResultType = RankedTensorType::get(interleavedShape4D, elemType);
    Value interleavedInit = tensor::EmptyOp::create(rewriter, loc, interleavedShape4D, elemType);

    // Set clipping values based on data type
    int32_t output_min, output_max;
    if (elemType.isInteger(8)) {
        output_min = -128;
        output_max = 127;
    }
    else if (elemType.isInteger(16)) {
        output_min = -32768;
        output_max = 32767;
    }
    else if (elemType.isBF16()) {
        output_min = 0xff800000; // -inf in bf16 (as int32 bits)
        output_max = 0x7f800000; // +inf in bf16 (as int32 bits)
    }
    else {
        return failure();
    }

    // Create weights tensor [1, 0] or [1.0, 0.0] for stride-2
    Value weights;
    if (elemType.isInteger(8)) {
        std::vector<int8_t> weightsData = {1, 0};
        weights = createI8Const(rewriter, *parentOp, weightsData, llvm::ArrayRef<int64_t>{2});
    }
    else if (elemType.isInteger(16)) {
        std::vector<int16_t> weightsData = {1, 0};
        weights = createI16Const(rewriter, *parentOp, weightsData, llvm::ArrayRef<int64_t>{2});
    }
    else if (elemType.isBF16()) {
        const llvm::fltSemantics &bf16 = llvm::APFloat::BFloat();
        std::vector<llvm::APFloat> weightsData = {
            llvm::APFloat(bf16, "1.0"), llvm::APFloat(bf16, "0.0")
        };
        weights = createFConst(rewriter, *parentOp, weightsData, llvm::ArrayRef<int64_t>{2});
    }
    else {
        return failure();
    }

    auto interleavedOp = torq_hl::InterleavedInsertOp::create(
        rewriter, loc, interleavedResultType, interleavedInit,
        rewriter.getI32IntegerAttr(strideValue), rewriter.getI32IntegerAttr(output_min),
        rewriter.getI32IntegerAttr(output_max), weights, source
    );

    Value interleavedOutput = interleavedOp.getOutput();

    // Keep upsample border padding as fill+insert_slice when it is not a HW-legal
    // SAME pad (common for ConvTranspose output_padding). TorqHL conv stays VALID
    // (pad=0) on the padded tensor; ConvPoolSamePaddingPass then converts it to SAME padding.
    bool needsPad = false;
    for (size_t i = 0; i < destShape.size(); ++i) {
        if (interleavedShape4D[i] != destShape[i] || staticOffsets[i] != 0)
            needsPad = true;
    }

    PaddingInfo padInfo{{0, 0, 0, 0}, 0};
    if (needsPad) {
        SmallVector<int64_t> paddedShape4D(destShape.begin(), destShape.end());
        Value paddedInit = tensor::EmptyOp::create(rewriter, loc, paddedShape4D, elemType);
        Value zeroVal =
            arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(elemType)).getResult();
        auto fillOp =
            linalg::FillOp::create(rewriter, loc, ValueRange{zeroVal}, ValueRange{paddedInit});

        SmallVector<OpFoldResult> offsets;
        SmallVector<OpFoldResult> sizes;
        SmallVector<OpFoldResult> strides;
        for (size_t i = 0; i < paddedShape4D.size(); ++i) {
            offsets.push_back(rewriter.getIndexAttr(staticOffsets[i]));
            sizes.push_back(rewriter.getIndexAttr(interleavedShape4D[i]));
            strides.push_back(rewriter.getIndexAttr(1));
        }

        interleavedOutput = tensor::InsertSliceOp::create(
            rewriter, loc, interleavedOutput, fillOp.getResult(0), offsets, sizes, strides
        );
        LLVM_DEBUG({
            llvm::dbgs() << "Kept tensor pad around InterleavedInsert, dest shape [";
            llvm::interleaveComma(paddedShape4D, llvm::dbgs());
            llvm::dbgs() << "]\n";
        });
    }

    LLVM_DEBUG({ llvm::dbgs() << "Converted strided insert_slice to InterleavedInsertOp\n"; });
    return InterleaveConversion{interleavedOutput, padInfo};
}

template <class LinalgConvOp>
static bool checkDW1DStride1(LinalgConvOp convOp, Value weights, int channelDim) {
    // Identify a depthwise-Conv1D-on-Conv2D form that should remain on a 1D-like path
    // when equivalent 2D expanded dilation would exceed kernel-size limits.
    auto weightType = llvm::cast<RankedTensorType>(weights.getType());
    auto weightShape = weightType.getShape();

    int weightHeightDim = (channelDim == 3) ? 2 : 1;
    bool filterHeightIs1 = (weightShape[weightHeightDim] == 1);
    auto strides = convOp.getStrides().template getValues<int64_t>();
    bool strideHeightIs1 = (strides[0] == 1);

    if (filterHeightIs1 && strideHeightIs1) {
        // Check if expanded kernel size exceeds 7x7 limit of regular 2D depthwise conv
        // Only use 1D stride-1 path if expansion would exceed this limit
        auto dilations = convOp.getDilations().template getValues<int64_t>();
        int64_t kh = weightShape[weightShape.size() - 2];
        int64_t kw = weightShape[weightShape.size() - 1];
        int64_t dh = dilations[0], dw = dilations[1];
        int64_t khExpanded = kh + (kh - 1) * (dh - 1);
        int64_t kwExpanded = kw + (kw - 1) * (dw - 1);

        // Use 1D stride-1 path only if the expanded kernel exceeds the 2D limit
        if (khExpanded > HwInfo::nss_max_kernel_height ||
            kwExpanded > HwInfo::nss_max_kernel_width) {
            return true;
        }
    }
    return false;
}

// True when only the 1D depthwise stride-1 lowering takes the conv: a depthwise conv on a one-row
// bf16 or int8 image whose dilated kernel is wider than the 2D limit (checkDW1DStride1).
template <class LinalgConvOp> static bool needsDW1DStride1(LinalgConvOp convOp, int channelDim) {
    if (!isa<linalg::DepthwiseConv2DNhwcHwcOp, linalg::DepthwiseConv2DNchwChwOp>(convOp))
        return false;
    auto inputType = cast<RankedTensorType>(convOp.image().getType());
    Type elementType = inputType.getElementType();
    const int heightDim = (channelDim == 3) ? 1 : 2;
    bool isConv1D = (elementType.isBF16() || elementType.isInteger(8)) &&
                    inputType.getRank() == 4 && inputType.getShape()[heightDim] == 1;
    return isConv1D && checkDW1DStride1(convOp, convOp.filter(), channelDim);
}

int64_t getDepthwise1DChannelBlock(Operation *op) {
    bool needsDW1D = llvm::TypeSwitch<Operation *, bool>(op)
                         .Case([](linalg::DepthwiseConv2DNchwChwOp conv) {
                             return needsDW1DStride1(conv, /*channelDim=*/1);
                         })
                         .Case([](linalg::DepthwiseConv2DNhwcHwcOp conv) {
                             return needsDW1DStride1(conv, /*channelDim=*/3);
                         })
                         .Default(false);
    if (!needsDW1D)
        return 0;
    auto linalgOp = cast<linalg::LinalgOp>(op);
    return getElementTypeOrSelf(linalgOp.getDpsInputs()[1].getType()).isBF16() ? 16 : 32;
}

static bool isStridedInsertSlice(Value input, bool isDW1DStride1) {
    if (isDW1DStride1) {
        // Dedicated DW1D path handles stride semantics separately.
        return false;
    }
    if (auto insertSliceOp = input.getDefiningOp<tensor::InsertSliceOp>()) {
        auto staticStrides = insertSliceOp.getStaticStrides();
        for (size_t i = 0; i < staticStrides.size(); ++i) {
            if (staticStrides[i] == 2) {
                return true;
            }
        }
    }
    return false;
}

mlir::FailureOr<Value> getDilatedWts(
    Value weights, std::vector<int64_t> &finalDilationVec, bool isDW1DStride1,
    PatternRewriter &rewriter
) {
    // Materialize dilation into the weight tensor itself, then run with dilation=[1,1].
    SmallVector<int64_t> dilationVec(finalDilationVec.begin(), finalDilationVec.end());

    const int64_t maxKernelH = isDW1DStride1 ? 1024 : HwInfo::nss_max_kernel_height;
    const int64_t maxKernelW = isDW1DStride1 ? 1024 : HwInfo::nss_max_kernel_width;

    if (llvm::any_of(dilationVec, [](int64_t d) { return d > 1; })) {
        auto expanded =
            expandWeightsForDilation(weights, dilationVec, rewriter, maxKernelH, maxKernelW);
        if (failed(expanded)) {
            LLVM_DEBUG(llvm::dbgs() << "expanded kernel size exceeds 7x7 limit\n");
            return failure();
        }
        finalDilationVec = {1, 1};
        weights = *expanded;
    }
    return weights;
}

static Value preConversion(
    Value input, Permutation dataPerm, Location loc, PatternRewriter &rewriter, bool isNchw,
    bool isDW1DStride1
) {
    // Normalize activation layout only when needed by the chosen lowering path.
    if (!isNchw && isDW1DStride1) {
        return input;
    }
    if (isNchw && !isDW1DStride1) {
        return input;
    }
    if (isNchw && isDW1DStride1 && dataPerm == Permutation::none()) {
        dataPerm = Permutation::nhwc2nchw().reverse();
    }
    LLVM_DEBUG(llvm::dbgs() << "Transposing input before Conv2D\n";
               llvm::dbgs() << "IsNCHW: " << isNchw << ", isDW1DStride1: " << isDW1DStride1 << "\n";
               llvm::dbgs() << "Using data permutation: "; for (auto d
                                                                : dataPerm) {
                   llvm::dbgs() << d << " ";
               } llvm::dbgs() << "\n";);
    auto newInput = transposeValue(input, dataPerm, loc, rewriter);
    return newInput;
}

// The expand_shape that follows the collapse_shape of a fusion plan, if any: together they
// reshape the conv result, e.g. [N,C,W,1] -> [N,C,1,W] when the conv is a W-live conv run H-live.
static std::optional<Operation *> getExpandAfterCollapse(const FusionPlan &plan) {
    if (!plan.includedCollapseShape || !plan.includedExpandShape ||
        !(*plan.includedCollapseShape)->isBeforeInBlock(*plan.includedExpandShape))
        return std::nullopt;
    return plan.includedExpandShape;
}

// Applies the collapse_shape of a fusion plan to the torq op result, then the expand_shape that
// follows it, so the result has the type of the group's terminal.
static Value
applyFusedReshapes(Value torqOut, const FusionPlan &plan, Location loc, PatternRewriter &rewriter) {
    auto withShape = [&](Operation *op) {
        return RankedTensorType::get(
            cast<RankedTensorType>(op->getResult(0).getType()).getShape(),
            cast<RankedTensorType>(torqOut.getType()).getElementType()
        );
    };
    if (plan.includedCollapseShape) {
        auto collapseOp = cast<tensor::CollapseShapeOp>(*plan.includedCollapseShape);
        torqOut = tensor::CollapseShapeOp::create(
            rewriter, loc, withShape(collapseOp), torqOut, collapseOp.getReassociationIndices()
        );
    }
    if (auto expand = getExpandAfterCollapse(plan)) {
        auto expandOp = cast<tensor::ExpandShapeOp>(**expand);
        torqOut = tensor::ExpandShapeOp::create(
            rewriter, loc, withShape(expandOp), torqOut, expandOp.getReassociationIndices()
        );
    }
    return torqOut;
}

static Value createOutput(
    Value output, Permutation dataPerm, PatternRewriter &rewriter, bool isNchw, bool isDW1DStride1,
    const FusionPlan &plan
) {
    std::optional<Operation *> collapseShapeOp = plan.includedCollapseShape;
    // Create init tensor in the same normalized layout expected by the Torq op.
    if (!isNchw && isDW1DStride1) {
        dataPerm = Permutation::none();
    }
    if (isNchw && !isDW1DStride1) {
        dataPerm = Permutation::none();
    }
    if (isNchw && isDW1DStride1 && dataPerm == Permutation::none()) {
        dataPerm = Permutation::nhwc2nchw().reverse();
    }
    auto outTy = mlir::cast<RankedTensorType>(output.getType());
    if (collapseShapeOp && (outTy.getRank() == 3 || getExpandAfterCollapse(plan))) {
        auto collapseShape = cast<tensor::CollapseShapeOp>(collapseShapeOp.value());
        auto collapseSrcTy = cast<RankedTensorType>(collapseShape.getSrc().getType());
        outTy = RankedTensorType::get(collapseSrcTy.getShape(), outTy.getElementType());
    }
    auto torqOutType = transposeType(outTy, dataPerm);
    auto newOutput = createInitTensor(output, rewriter, torqOutType);
    return newOutput;
}

Value preConversionWeights(
    Value weights, const Permutation &_weightsPerm, std::optional<Value> weightZpV,
    ScaleClampInfo &scInfo, PatternRewriter &rewriter, bool isDepthwise
) {
    // Normalize filter layout first, then fold optional weight zero-point.
    auto transposedWeights = transposeValue(weights, _weightsPerm, weights.getLoc(), rewriter);

    if (weightZpV) {
        auto modifiedWeights = buildWeightWithZp(transposedWeights, *weightZpV, rewriter);
        if (succeeded(modifiedWeights)) {
            LLVM_DEBUG(llvm::dbgs() << "Folded weight zero-point into weights\n");
            transposedWeights = *modifiedWeights;
        }
    }

    if (isDepthwise) {

        // Depthwise op expects a 4D filter form; expand transposed [IC, KH, KW] to
        // [IC, 1, KH, KW] for Torq HL emission.

        auto tWeightTy = mlir::cast<RankedTensorType>(transposedWeights.getType());
        auto tWeightShape = tWeightTy.getShape();
        assert(
            tWeightTy.getRank() == 3 &&
            "Expected transposed weights to have rank 3 for depthwise conv"
        );
        SmallVector<ReassociationIndices> reassoc;
        reassoc.push_back({0, 1}); // IC
        reassoc.push_back({2});    // KH
        reassoc.push_back({3});    // KW
        SmallVector<int64_t> newShape{tWeightShape[0], 1, tWeightShape[1], tWeightShape[2]};
        transposedWeights = tensor::ExpandShapeOp::create(
            rewriter, weights.getLoc(), RankedTensorType::get(newShape, tWeightTy.getElementType()),
            transposedWeights, reassoc
        );
    }
    auto cOp = createCompileTimeConstOp(transposedWeights.getDefiningOp(), rewriter)
                   .value_or(transposedWeights);
    LLVM_DEBUG({
        llvm::dbgs() << "Created compile-time constant for weights\n";
        cOp.getDefiningOp()->dump();
    });
    return cOp;
}

static Value postConversion(
    Value output, Permutation dataPerm, bool isNchw, bool isDW1DStride1, PatternRewriter &rewriter
) {
    // Convert back from normalized layout to original graph layout if needed.
    auto loc = output.getLoc();
    if (!isNchw && isDW1DStride1) {
        return output;
    }
    if (isNchw && !isDW1DStride1) {
        return output;
    }
    if (isNchw && isDW1DStride1 && dataPerm == Permutation::none()) {
        dataPerm = Permutation::nhwc2nchw().reverse();
    }
    auto newOutput = transposeValue(output, dataPerm.reverse(), loc, rewriter);
    return newOutput;
}

static bool isLinalgDW(Operation *op) {
    return llvm::isa<linalg::DepthwiseConv2DNhwcHwcOp, linalg::DepthwiseConv2DNchwChwOp>(op);
}

namespace {

// Only these operand pairs have Torq HL Conv2D/Depthwise lowering.
static auto dataTypeCapable() {
    return [](auto op) -> bool {
        Type inputType = cast<ShapedType>(op.image().getType()).getElementType();
        Type weightType = cast<ShapedType>(op.filter().getType()).getElementType();
        return (inputType.isInteger(8) && weightType.isInteger(8)) ||
               (inputType.isInteger(8) && weightType.isInteger(16)) ||
               (inputType.isInteger(16) && weightType.isInteger(8)) ||
               (inputType.isBF16() && weightType.isBF16());
    };
}
// Dilation is intentionally not checked here: dilations > 1 are folded into
// the weight tensor by `getDilatedWts` later in the rewrite phase.
static auto depthwiseStridesCapable() {
    return [](auto op) -> bool {
        if (!isLinalgDW(op.getOperation())) {
            return true;
        }
        auto strides = op.getStrides().template getValues<int64_t>();
        return !(strides[1] != 1 && (strides[0] > 2 || strides[0] != strides[1]));
    };
}

// Padding that the rewrite will fold into the conv comes from a tensor.pad, or from a
// linalg.fill written into by a tensor.insert_slice, feeding the image through any number of
// extract_slice ops. This mirrors the detection in foldBackwardPadding without touching the IR,
// so the matcher can decline before the rewrite starts replacing ops.
static bool convImageIsPrePadded(Value image) {
    Value v = image;
    while (auto extractSliceOp = v.template getDefiningOp<tensor::ExtractSliceOp>()) {
        v = extractSliceOp.getSource();
    }
    if (v.getDefiningOp<tensor::PadOp>()) {
        return true;
    }
    if (auto insertSliceOp = v.getDefiningOp<tensor::InsertSliceOp>()) {
        return insertSliceOp.getDest().getDefiningOp<linalg::FillOp>() != nullptr;
    }
    return false;
}

// A kernel taller than the width cap reaches the EK path only when the border is already in
// memory and the stride is one that path takes.
//
// The conv/pool padding passes only reach ops the pre-conversion already turned into torq_hl, so a
// conv matched here has not been through them: a genuinely valid one arrives unpadded and
// convAdjustPadding aborts on pad.left != kernelBorder.left. A stride above 2 is refused by
// hasEkLoweringConv, and there is no other lowering. Neither was reachable while the axes shared
// one cap, and this stays dormant while the height cap equals the width cap.
static auto tallKernelIsLowerable() {
    return [](auto op) -> bool {
        Operation *rawOp = op.getOperation();
        if (!isa<linalg::Conv2DNchwFchwOp, linalg::DepthwiseConv2DNchwChwOp>(rawOp)) {
            return true;
        }
        // NCHW conv weights are [F,C,kH,kW]; NCHW depthwise weights are [C,kH,kW].
        auto wShape = cast<RankedTensorType>(op.filter().getType()).getShape();
        const int64_t kh = wShape[wShape.size() - 2];
        const int64_t kw = wShape[wShape.size() - 1];
        // Anything within the width cap was already reachable and is unaffected.
        if (kh <= HwInfo::nss_max_kernel_width) {
            return true;
        }
        // A genuine 1D depthwise takes lowerDw1dStride1ToHw, which never reaches
        // convAdjustPadding, so no border has to be in memory for it.
        auto inShape = cast<RankedTensorType>(op.image().getType()).getShape(); // NCHW
        if (isa<linalg::DepthwiseConv2DNchwChwOp>(rawOp) && inShape.size() == 4 &&
            ((inShape[2] == 1 && kh == 1) || (inShape[3] == 1 && kw == 1))) {
            return true;
        }
        auto strides = op.getStrides().template getValues<int64_t>();
        if (llvm::any_of(strides, [](int64_t s) { return s > 2; })) {
            return false;
        }
        return convImageIsPrePadded(op.image());
    };
}

// The dilation of a conv is folded into its weights (getDilatedWts), so the dilated kernel must
// fit the 2D kernel limit unless the conv takes the 1D depthwise stride-1 lowering. A conv refused
// here stays in linalg (CSS): the torq op would otherwise keep a dilation that its lowering does
// not handle.
static auto kernelIsLowerable(int channelDim) {
    return [channelDim](auto op) -> bool {
        if (needsDW1DStride1(op, channelDim))
            return true;
        auto dilations = op.getDilations().template getValues<int64_t>();
        // NCHW weights end with [kH, kW]; NHWC depthwise weights are [kH, kW, C].
        auto wShape = cast<RankedTensorType>(op.filter().getType()).getShape();
        const size_t hDim =
            isa<linalg::DepthwiseConv2DNhwcHwcOp>(op.getOperation()) ? 0 : wShape.size() - 2;
        const int64_t kh = (wShape[hDim] - 1) * dilations[0] + 1;
        const int64_t kw = (wShape[hDim + 1] - 1) * dilations[1] + 1;
        return (dilations[0] == 1 && dilations[1] == 1) ||
               (kh <= HwInfo::nss_max_kernel_height && kw <= HwInfo::nss_max_kernel_width);
    };
}

template <typename MatchFn> static auto shapeMatchOrPass(MatchFn matchFn) {
    return [matchFn](auto op) {
        if (!matchFn) {
            return true;
        }
        auto inShape = llvm::cast<RankedTensorType>(op.image().getType()).getShape();
        auto wShape = llvm::cast<RankedTensorType>(op.filter().getType()).getShape();
        return matchFn(inShape, wShape);
    };
}

} // namespace

// The result of an int8 table lookup that is the only user of `fusedOutput`, or `fusedOutput` when
// there is none. `fusedOutput` is the output of the conv after its fused epilogue (rescale,
// transpose), not the raw conv result. The lookup is an elementwise generic that reads a constant
// LUT with tensor.extract: any int8 lookup after a conv or a depthwise conv, e.g. the SiLU after
// each conv of YOLO or a folded batch norm. Marked in the fuse group of the conv, the lookup is
// tiled and sliced with the conv, so it reads that output from LRAM.
static Value lookupAfterConvOutput(Value fusedOutput) {
    if (!fusedOutput.hasOneUse())
        return fusedOutput;
    auto generic = dyn_cast<linalg::GenericOp>(*fusedOutput.getUsers().begin());
    if (!generic || !linalg::isElementwise(generic) || generic.getNumDpsInputs() != 1 ||
        generic.getNumResults() != 1 || generic.getDpsInputs()[0] != fusedOutput)
        return fusedOutput;
    auto inType = dyn_cast<RankedTensorType>(fusedOutput.getType());
    auto outType = dyn_cast<RankedTensorType>(generic->getResult(0).getType());
    if (!inType || !outType || !inType.getElementType().isInteger(8) ||
        !outType.getElementType().isInteger(8))
        return fusedOutput;
    return isConstantTableLookup(generic) ? generic->getResult(0) : fusedOutput;
}

template <class LinalgConvOp, class TorqConvOp>
struct Conv2dConvert : public OpRewritePattern<LinalgConvOp> {
  private:
    using MatchFn = bool(ArrayRef<int64_t> inputShape, ArrayRef<int64_t> weightShape);

    const int _channelDim;          // Channel dimension index in data shape
    const Permutation _dataPerm;    // Dim permutation for data transpose
    const Permutation _weightsPerm; // Weights permutation for weight transpose
    const int _shift8b;             // Scale shift for 8-bit integer operations
    const int _shift16b;            // Scale shift for 16-bit integer operations
    MatchFn *_matchFn;              // Function to match the convolution operation
    const bool _markFuseGroups;     // When true, mark the TI operations, don't convert.
    const bool
        _2DNchwChw; // set nchw/nhwc info from linalg conv op which give accurate input layout

  public:
    using OpRewritePattern<LinalgConvOp>::OpRewritePattern;
    Conv2dConvert(
        MLIRContext *context, int channelDim, const Permutation &dataPerm,
        const Permutation &weightsPerm, int shift8b, int shift16b, MatchFn *matchFn,
        bool markFuseGroups, bool isNchw = false
    )
        : OpRewritePattern<LinalgConvOp>(context), _channelDim(channelDim), _dataPerm(dataPerm),
          _weightsPerm(weightsPerm), _shift8b(shift8b), _shift16b(shift16b), _matchFn(matchFn),
          _markFuseGroups(markFuseGroups), _2DNchwChw(isNchw) {}

    LogicalResult matchAndRewrite(LinalgConvOp convOp, PatternRewriter &rewriter) const override {

        // High-level flow:
        // 1) validate Conv2D/Conv1D-depthwise shape+stride capability,
        // 2) build fusion plan and extract bias/scale/zp metadata,
        // 3) normalize input/weights/layout and emit Torq Conv2D/DepthwiseConv2D.

        TorqStructuredOpMatcher<LinalgConvOp> matcher;
        if (!matcher.addPredicate(notMarkedFuseGroupIf(_markFuseGroups))
                 .addPredicate(dataTypeCapable())
                 .addPredicate(depthwiseStridesCapable())
                 .addPredicate(tallKernelIsLowerable())
                 .addPredicate(kernelIsLowerable(_channelDim))
                 .addPredicate(shapeMatchOrPass(_matchFn))
                 .match(convOp)) {
            return rewriter.notifyMatchFailure(convOp, "Conv2D match failed");
        }

        LLVM_DEBUG(llvm::dbgs() << "Matched Conv2D/DepthwiseConv2D\n";);
        // Recover values used by the rewrite half.
        bool isDepthwise = isLinalgDW(convOp.getOperation());
        Value input = convOp.image();
        Value weights = convOp.filter();
        Value output = convOp.getResultTensors()[0];
        // The conv's own result tensor: foldBackwardPadding reasons about the conv's
        // spatial geometry and must not see the fusion-rebound (possibly rank-reduced)
        // terminal output.
        Value convOutput = output;

        auto inputType = llvm::cast<RankedTensorType>(input.getType());
        // Layout: NHWC → height is dim 1,  NCHW → height is dim 2
        const int heightDim = (_channelDim == 3) ? 1 : 2;
        bool isDW1DStride1 = needsDW1DStride1(convOp, _channelDim);
        LLVM_DEBUG(
            if (isDW1DStride1) llvm::dbgs() << "Detected depthwise 1D stride-1 convolution\n"
        );

        int groups = isDW1DStride1 ? inputType.getShape()[_channelDim] : 1;
        const auto loc = convOp.getLoc();

        bool hasStridedInsertSlice = isStridedInsertSlice(input, isDW1DStride1);
        LLVM_DEBUG({
            if (hasStridedInsertSlice) {
                llvm::dbgs() << "Input has strided insert_slice pattern\n";
            }
        });

        DominanceInfo dom(convOp->template getParentOfType<FunctionOpInterface>());
        FailureOr<FusionPlan> fusionPlanOr = buildFusionPlanAndRebindOutput(output, _channelDim);
        if (failed(fusionPlanOr)) {
            return rewriter.notifyMatchFailure(
                convOp, "Failed to compute fusion group for per-channel add"
            );
        }
        auto finalType = cast<RankedTensorType>(output.getType());

        // The epilogue transpose is absorbed into the torq op's output only when it
        // is a layout conversion (NCHW <-> NHWC): the H and W extents must land in
        // the H and W slots of the result layout. A transpose that swaps them in
        // place (e.g. [0,1,3,2]) would emit a torq op whose output shape disagrees
        // with the conv geometry. When the swap occurs, the fusion plan is cut back
        // to before the transpose and the transpose is materialized after the
        // torq_hl op. Discovery and conversion modes must agree on the cut: the
        // fuse-group marks (discovery) drive tile-and-fuse's grouping, and a group
        // that spans the transpose while the converted torq op stops before it
        // would tile ops the conversion does not fuse.
        auto swapTranspose = [](FusionPlan &plan, int channelDim) -> std::optional<Operation *> {
            if (!plan.includedTranspose)
                return std::nullopt;
            auto transposeOp = *plan.includedTranspose;
            auto perm = cast<linalg::TransposeOp>(transposeOp).getPermutation();
            if (perm.size() != 4)
                return std::nullopt;
            const int srcH = (channelDim == 1) ? 2 : 1;
            const int srcW = (channelDim == 1) ? 3 : 2;
            int dstChannel = 1;
            for (size_t i = 0; i < 4; ++i)
                if (perm[i] == channelDim)
                    dstChannel = static_cast<int>(i);
            const int dstH = (dstChannel == 1) ? 2 : 1;
            const int dstW = (dstChannel == 1) ? 3 : 2;
            if (perm[dstH] != srcH || perm[dstW] != srcW)
                return transposeOp;
            return std::nullopt;
        };

        if (_markFuseGroups) {
            // Discovery mode: annotate only. Do not fold padding / rewrite inputs here;
            // those mutations requeue the worklist and prevent greedy convergence.
            Value markRoot = output;
            if (auto trans = swapTranspose(*fusionPlanOr, _channelDim)) {
                // Cut the mark root back to the same truncated terminal the
                // conversion will use, so the transpose and everything after it
                // stay out of the conv's fuse group.
                Value convResult = convOp.getResultTensors()[0];
                auto truncated = buildFusionPlanAndRebindOutput(convResult, _channelDim, *trans);
                if (succeeded(truncated))
                    markRoot = truncated->getFusedOutput();
            }
            // A table lookup that reads the conv output joins the fuse group of the conv. The
            // conversion keeps it as a separate torq_hl.table: the group only decides what
            // TileAndFuse and LinalgSlicing tile and slice together. The lookup is elementwise on
            // the conv output, so it takes the tile and the slice of that output and reads it from
            // LRAM; the conv stays the principal op of the group. The transpose cut above is
            // different: a transpose changes the layout, so its tiles do not match those of the
            // conv.
            markRoot = lookupAfterConvOutput(markRoot);
            if (!markFuseGroupBackward(
                    markRoot, {peelPadAndReshapeSource(input), weights}, rewriter,
                    convOp->template getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID)
                ))
                return failure();
            return success();
        }

        if (auto transposeOp = swapTranspose(*fusionPlanOr, _channelDim)) {
            // An H<->W swap cannot be absorbed into the torq op's output
            // (its H and W extents would not land in the H and W slots of
            // the result layout).  Cut the fusion plan back to before the
            // transpose and rebuild it: the conv keeps the pre-transpose
            // epilogue fused, while the transpose and everything after it
            // stay materialized and read the torq op's output.  Keeping the
            // full plan would fold the post-transpose epilogue into the
            // torq op while the transpose/requant generics survive to
            // apply it a second time.
            Operation *trans = *transposeOp;
            Value convResult = convOp.getResultTensors()[0];
            auto truncated = buildFusionPlanAndRebindOutput(convResult, _channelDim, trans);
            if (failed(truncated)) {
                return rewriter.notifyMatchFailure(
                    convOp, "failed to cut the fusion plan back before the transpose"
                );
            }
            fusionPlanOr = std::move(truncated);
            output = convResult;
            finalType = cast<RankedTensorType>(output.getType());
        }

        bool isNchw = _2DNchwChw;
        // Convert strided insert_slice (transpose-conv upsample) to InterleavedInsertOp
        // plus optional tensor border pad (when pads are not HW-legal SAME).
        PaddingInfo padInfo{{0, 0, 0, 0}, 0};

        // Large-kernel depthwise "same" conv: the DW HW forges implicit boundary zeros only up
        // to a ~7-row halo (HW requires pad_top in {0, kernel_top}, and kernel_top > 7
        // miscomputes the frame edges on silicon). Keep the padding explicit as a valid conv
        // (pad_top = 0) so the HW reads real zeros, and add a tail read-margin: the DEDR starts
        // kernel_top before the data (baseOffset) and reads a full max_input tile, so the last
        // tile would over-read the same-padded buffer. See synaptics-torq/torq-compiler-dev#1954.
        bool handledLargeKernelDw = false;
        if (isNchw && isDepthwise && !isDW1DStride1) {
            auto wShape = cast<RankedTensorType>(weights.getType()).getShape();
            int64_t kH = wShape[wShape.size() - 2]; // depthwise filter is [C, kH, kW]
            int64_t kernelTop = (kH - 1) / 2;
            auto inShape = cast<RankedTensorType>(input.getType()).getShape();
            auto outShape = cast<RankedTensorType>(output.getType()).getShape();
            if (kernelTop > 7 && inShape[heightDim] == outShape[heightDim] + kH - 1) {
                // out_frame rounds the output up to max_input (<= 64) tiles; size the margin so
                // the last tile's read (baseOffset kernel_top + a full aligned frame) fits.
                int64_t outH = outShape[heightDim];
                int64_t alignedOutH = ((outH + 63) / 64) * 64;
                int64_t margin = kernelTop + (alignedOutH - outH);
                auto inTy = cast<RankedTensorType>(input.getType());
                SmallVector<int64_t> newShape(inShape.begin(), inShape.end());
                newShape[heightDim] += margin;
                OpBuilder::InsertionGuard g(rewriter);
                rewriter.setInsertionPoint(convOp);
                Value zero = arith::ConstantOp::create(
                    rewriter, loc, cast<TypedAttr>(rewriter.getZeroAttr(inTy.getElementType()))
                );
                input = tensor::createPadHighOp(
                            RankedTensorType::get(newShape, inTy.getElementType()), input, zero,
                            /*nofold=*/false, loc, rewriter
                )
                            .getResult();
                handledLargeKernelDw = true;
            }
        }

        // An even-kw ConvTranspose whose upsample border needs no W padding requires a VALID
        // (unpadded) W dimension. The interleaved/EK conv path cannot express that: EK SAME for
        // even kw forces an asymmetric (0,1)/(1,0) W pad, which the kernel mis-executes. Keep such
        // cases on the plain strided-insert path (foldBackwardPadding) instead.
        //
        // OPTIMIZATION OPPORTUNITY (perf, not correctness): the interleaved/EK path materializes
        // the stride-interleaved tensor and convolves it. For strided ConvTranspose upsamples with
        // a low input-channel count, this is slower than the strided-insert path, which does less
        // work when the interleaved zeros dominate the compute. Such low-channel upsamples could be
        // routed to foldBackwardPadding to run faster. The strided-insert path, however, does not
        // scale in compile time as the input-channel count grows (high-channel upsamples can time
        // out), so high-channel upsamples must stay on the EK path. Splitting the two cleanly needs
        // a real cost model rather than a fixed channel threshold, so it is intentionally left out
        // here.
        bool forceBackwardPad = false;
        if (hasStridedInsertSlice && isNchw) {
            if (auto ins = input.getDefiningOp<tensor::InsertSliceOp>()) {
                auto offs = ins.getStaticOffsets();
                auto szs = ins.getStaticSizes();
                auto destSh = cast<RankedTensorType>(ins.getDest().getType()).getShape();
                auto wsh = cast<RankedTensorType>(weights.getType()).getShape();
                if (offs.size() == 4 && szs.size() == 4 && wsh.size() == 4 &&
                    !ShapedType::isDynamic(offs[3]) && !ShapedType::isDynamic(szs[3])) {
                    int64_t wLeft = offs[3];
                    int64_t wRight = destSh[3] - offs[3] - szs[3];
                    int64_t kw = wsh[3];
                    if (wLeft == 0 && wRight == 0 && (kw % 2 == 0))
                        forceBackwardPad = true;
                }
            }
        }

        auto foldOrKeepExplicitPad = [&]() {
            // An NHWC depthwise conv (other than the 1D one) has a kernel that covers the whole
            // padded image (isDepthwiseKernelShape). Its lowering takes no padding, so its pad
            // stays explicit, e.g. a 3x3 kernel with stride 2 on a 2x2 image with a "same" pad.
            if (isDepthwise && !isNchw && !isDW1DStride1) {
                return;
            }
            Value origInput = input;
            SmallVector<Operation *> foldOps;
            // The conv's own result tensor: foldBackwardPadding reasons about the conv's
            // spatial geometry and must not see the fusion-rebound (possibly rank-reduced)
            // terminal output.
            padInfo = foldBackwardPadding(input, rewriter, isNchw, convOutput, &foldOps);
            auto wShape = cast<RankedTensorType>(weights.getType()).getShape();
            auto strideVals = attrValuesAsVec(convOp.getStrides());
            int64_t strideH = strideVals.empty() ? 1 : strideVals[0];
            int64_t strideW = strideVals.size() > 1 ? strideVals[1] : strideH;
            selectFoldedOrExplicitConvPad(
                input, origInput, padInfo, rewriter, foldOps, wShape[wShape.size() - 2],
                wShape[wShape.size() - 1], strideH, strideW
            );
        };

        if (!handledLargeKernelDw && hasStridedInsertSlice && !forceBackwardPad) {
            Operation *oldInsertOp = input.getDefiningOp<tensor::InsertSliceOp>();
            FailureOr<InterleaveConversion> interleaved =
                convertToInterleaved(input, rewriter, convOp, true);
            if (succeeded(interleaved)) {
                input = interleaved->interleaved;
                padInfo = interleaved->padInfo;
                // Interleaved result matches the original insert_slice type; replace it.
                // The next canonicalizer DCEs the now-dead zero-fill.
                if (oldInsertOp && input.getType() == oldInsertOp->getResult(0).getType())
                    rewriter.replaceOp(oldInsertOp, input);
            }
            else {
                foldOrKeepExplicitPad();
            }
        }
        else if (!handledLargeKernelDw) {
            foldOrKeepExplicitPad();
        }

        // Fold any per-channel bias
        std::optional<Value> optionalWeightZpV;

        ScaleClampInfo scInfo = getDefaultScaleClampInfo(finalType, convOp);

        FailureOr<Value> biasV =
            computeBiasAndRescaleInfo(*fusionPlanOr, _channelDim, optionalWeightZpV, scInfo);
        if (failed(biasV)) {
            LLVM_DEBUG({ llvm::dbgs() << "computeBias: no bias found, setting zero bias\n"; });
            biasV = getDefaultBiasScale(convOp, finalType, rewriter, 1);
        }
        for (auto &op : llvm::reverse(fusionPlanOr->opsToFuse)) {
            if (op->use_empty()) {
                // Remove now-dead ops from fused tail after bias/scale extraction.
                rewriter.eraseOp(op);
            }
        }
        LLVM_DEBUG({
            assert(
                succeeded(verify(convOp->getParentOp())) && "Parent function verification failed"
            );
        });

        // Convert weights to the required format
        auto torqWeights = preConversionWeights(
            weights, _weightsPerm, optionalWeightZpV, scInfo, rewriter, isDepthwise
        );

        auto dilations = convOp.getDilations().template getValues<int64_t>();
        std::vector<int64_t> finalDilationVec(dilations.begin(), dilations.end());
        auto mWts = getDilatedWts(torqWeights, finalDilationVec, isDW1DStride1, rewriter);
        assert(succeeded(mWts) && "kernelIsLowerable admits only kernels that fit once dilated");
        if (succeeded(mWts)) {
            torqWeights = *mWts;
        }

        // Generate torq_hl op with input/output in the expected format
        input = preConversion(input, _dataPerm, loc, rewriter, isNchw, isDW1DStride1);
        bool nhwcInput = (!isNchw && _dataPerm == Permutation::none()) || isDW1DStride1;
        auto newConvOutput =
            createOutput(output, _dataPerm, rewriter, isNchw, isDW1DStride1, *fusionPlanOr);
        auto torqOutType = newConvOutput.getType();

        {
            OpBuilder::InsertionGuard g(rewriter);
            rewriter.setInsertionPoint(output.getDefiningOp());
            Value outV;
            if (isDepthwise) {
                // Depthwise path (including optional DW1D-stride1 specialization).
                outV = torq_hl::DepthwiseConv2DOp::create(
                           rewriter, loc, torqOutType, newConvOutput, padInfo.padValue, 0,
                           scInfo.zp, scInfo.min, scInfo.max, scInfo.scaleShift, groups,
                           padInfo.lrtbPad, attrValuesAsVec(convOp.getStrides()), finalDilationVec,
                           torq_hl::VectorizationModeEnum::None, torqWeights, *biasV, input,
                           nhwcInput, false, isDW1DStride1
                )
                           .getResult(0);
            }
            else {
                // Standard Conv2D path.
                outV =
                    torq_hl::Conv2DOp::create(
                        rewriter, loc, torqOutType, newConvOutput, padInfo.padValue, 0, scInfo.zp,
                        scInfo.min, scInfo.max, scInfo.scaleShift, groups, padInfo.lrtbPad,
                        attrValuesAsVec(convOp.getStrides()), finalDilationVec,
                        torq_hl::VectorizationModeEnum::None, torqWeights, *biasV, input, nhwcInput
                    )
                        .getResult(0);
            }
            auto torqOut = postConversion(outV, _dataPerm, isNchw, isDW1DStride1, rewriter);

            torqOut = applyFusedReshapes(torqOut, *fusionPlanOr, loc, rewriter);
            // The fusion walk steps through linalg.transpose ops, so the group's
            // terminal can be a transpose whose layout the reconstruction above
            // does not produce. Rebuild it so the replacement types match; otherwise
            // an unrealized_conversion_cast is left behind and the conversion fails.
            if (auto terminalTrans = dyn_cast_or_null<linalg::TransposeOp>(output.getDefiningOp()))
                torqOut = transposeValue(
                    torqOut, SmallVector<int64_t>(terminalTrans.getPermutation()), loc, rewriter
                );
            rewriter.replaceOp(output.getDefiningOp(), torqOut);

            // insert_slice was replaced above (its dead fill is DCE'd by canonicalize);
            // just erase the now-unused linalg conv.
            if (convOp->use_empty())
                rewriter.eraseOp(convOp);
        }
        return success();
    }
};

// Checker methods for convolutions with input: NHWC, weights: HWC(F) or NCHW, weights: (F)CHW
//
// This must admit exactly what hasEkLoweringConv admits: a kernel that matches here and is then
// refused by the EK lowering fails to compile, since there is no fallback once the op is torq_hl.
// Both limits live in ConversionUtils so the two cannot drift apart. Input is NCHW here, so the
// frame width is inputShape[3].
static bool
isKerSmall(int kernelHIndex, ArrayRef<int64_t> inputShape, ArrayRef<int64_t> kernelShape) {
    int kernelWIndex = kernelHIndex + 1;
    if (inputShape.size() != 4 || kernelShape.size() < 3) {
        return false;
    }
    const int64_t kH = kernelShape[kernelHIndex], kW = kernelShape[kernelWIndex];
    return kW <= HwInfo::nss_max_kernel_width && kH <= HwInfo::nss_max_kernel_height;
}

static bool isDepthwiseKernelShape(
    int kernelHIndex, ArrayRef<int64_t> inputShape, ArrayRef<int64_t> kernelShape
) {
    int kernelWIndex = kernelHIndex + 1;
    return inputShape.size() == 4 && kernelShape.size() >= 3 &&
           kernelShape[kernelHIndex] == inputShape[1] && kernelShape[kernelWIndex] == inputShape[2];
}

// A genuine 1D depthwise (one spatial extent == 1 with a unit kernel there) takes a separate
// lowering that is not bound by the forged halo, so it can carry a large kernel on the other
// axis. The high-level match must admit those, otherwise the op falls back to the host.
// Layout here is NCHW input [N,C,H,W] and depthwise weights [C,kH,kW].
//
// The 2D case must admit exactly what hasEkLoweringConv admits, for the same reason as
// isKerSmall: a kernel refused by EK fails to compile. depthwise_conv2d_k9_valid guards the
// numerics.
static bool isDepthwiseKerOk(ArrayRef<int64_t> inputShape, ArrayRef<int64_t> kernelShape) {
    if (inputShape.size() != 4 || kernelShape.size() < 3) {
        return false;
    }
    const int64_t inH = inputShape[2], inW = inputShape[3];
    const int64_t kH = kernelShape[1], kW = kernelShape[2];
    constexpr int64_t maxKer1D = 1024;
    if (inH == 1 && kH == 1) {
        return kW <= maxKer1D; // 1D depthwise along W
    }
    if (inW == 1 && kW == 1) {
        return kH <= maxKer1D; // 1D depthwise along H
    }
    return kW <= HwInfo::nss_max_kernel_width && kH <= HwInfo::nss_max_kernel_height;
}

void populateLinalgToTorqHLConv2DPatterns(
    MLIRContext *context, RewritePatternSet &patterns, bool markFuseGroups
) {
    // NHWC Conv/Depthwise are converted to NCHW at linalg stage
    patterns.insert<Conv2dConvert<linalg::DepthwiseConv2DNchwChwOp, torq_hl::DepthwiseConv2DOp>>(
        context, 1, Permutation::none(), Permutation::none(), 20, 12,
        [](auto i, auto w) { return isDepthwiseKerOk(i, w); }, markFuseGroups, true
    );
    patterns.insert<Conv2dConvert<linalg::DepthwiseConv2DNhwcHwcOp, torq_hl::DepthwiseConv2DOp>>(
        context, 3, Permutation::none(), Permutation::none(), 20, 12,
        [](auto i, auto w) { return isDepthwiseKernelShape(0, i, w); }, markFuseGroups, false
    );
    patterns.insert<Conv2dConvert<linalg::Conv2DNchwFchwOp, syna::torq_hl::Conv2DOp>>(
        context, 1, Permutation::none(), Permutation::none(), 28, 12,
        [](auto i, auto w) { return isKerSmall(2, i, w); }, markFuseGroups, true
    );
}

} // namespace mlir::syna::torq
