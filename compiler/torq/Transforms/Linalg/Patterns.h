// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::linalg {
class Conv1DNcwFcwOp;
}
namespace mlir::tensor {
class PadOp;
}

namespace mlir::syna::torq {

void populateOptimizeConv1DPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Shared claim predicate for the conv1d GEMM form (dilation 1, all-zero init,
// no bias input; a single output point whose window is the whole input, or a
// few output points of a stride > 2 conv with batch 1):
// DecomposeConvsForHardwarePass lowers it to linalg.matmul
// (Conv1DtoMatmulPattern).  The conv1d->conv2d promotion must bail exactly
// where this pattern claims, no wider and no narrower: a conv it does not
// claim (say, a bias folded into the init) must still be promoted, or nothing
// lowers it.
bool isConv1dMatmulCandidate(linalg::Conv1DNcwFcwOp op);

// True when the conv image has a border in memory: a tensor.pad, or an insert_slice into a fill,
// under zero or more extract_slice ops. DecomposeConvsForHardwarePass splits such a conv only when
// all its sub-kernels are 1.
bool imageHasBackwardPadding(Value image);

// The strided slice (`off`, `size`, `stride`, on every dim) of the result of `pad`, a pad with
// static widths and a constant value, built from its source: the elements the slice reads of the
// source, padded with the pad value where it reads the border, or a fill of the pad value when it
// reads the border only. The convs of a dilated conv split by phase read their image this way:
// the conv lowering folds the pad of each, while it cannot fold a strided slice of a pad.
Value slicePaddedImage(
    PatternRewriter &rewriter, Location loc, tensor::PadOp pad, ArrayRef<int64_t> off,
    ArrayRef<int64_t> size, ArrayRef<int64_t> stride
);

// Registers the conv1d->conv2d promotion patterns for strides in
// [minStride, maxStride]; see the pattern for what the range means.
void populateConv1dPromotionPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns, int64_t minStride, int64_t maxStride
);

// Registers the patterns that thin the kernel-1 axes of stride (2, 2) conv2d and depthwise
// convs; see the patterns for the convs they take.
void populateThinUnitKernelStride2ConvPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Registers the pattern that gives a stride of (1, 1) to a depthwise conv when each of its
// strided axes has one output.
void populateUnitOutputStrideConvPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

void populateOptimizeElementwiseBinaryOpPatterns(MLIRContext *context, RewritePatternSet &patterns);

void populateBroadcastElementwiseBinaryOpPatterns(
    MLIRContext *context, RewritePatternSet &patterns
);

void populateOptimizeSelectPatterns(MLIRContext *context, RewritePatternSet &patterns);

void populateDecomposeLinalgOpsPatterns(MLIRContext *context, RewritePatternSet &patterns);

void populateSpecializeTransposeOpPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Value-preserving transpose normalization
void populateEliminateTransposePatterns(MLIRContext *ctx, RewritePatternSet &patterns);

void populateOptimizeMatmuOpPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Rewrite the batch_matmul ops whose lhs or rhs map has no batch dim (IREE 3.14 folds broadcasts
// into the indexing maps) to forms that the Torq matmul patterns lower.
void populateCollapseBroadcastWeightBatchMatmulPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns
);

// Fold k=1/n=1 matmuls (a single-term contraction) into the elementwise
// product of their operands.
void populateFoldScalarMatmulPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// When both operands of a float matmul are multiplied by a scalar, multiply only the smaller one
// by both scalars (the key and query scales of attention).
void populateMoveMatmulScaleToSmallerOperandPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Rewrite a tensor.pad that appends a scalar constant along one axis into a
// tensor.concat of the source and a constant-filled tensor.
void populatePadToConcatPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Rewrite a copy that reverses one short dimension (a reflect pad) as copies of single elements
// along it, which run on the NPU.
void populateReversedCopyPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

void populateRaiseSoftmaxOpPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

void populateRaiseDynamicQuantizeOpPatterns(MLIRContext *context, RewritePatternSet &patterns);

void populateRaiseIntMeanToPoolingPatterns(MLIRContext *context, RewritePatternSet &patterns);

void populateRaiseMatMulIntegerOpPatterns(MLIRContext *context, RewritePatternSet &patterns);

void populateOptimizeArithElementwiseBinaryOpPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns
);

// Replace a tanh GELU decomposed into one elementwise generic per step with one generic that
// GeluOpPattern lowers
void populateFuseDecomposedGeluPatterns(MLIRContext *context, RewritePatternSet &patterns);

void populateCastI32MulPatterns(FunctionOpInterface funcOp, IRRewriter &rewriter);

// Replace quantize(maxpool(pad(dequantize(x)))) with an int8 maxpool on x when the quantize undoes
// the dequantize
void populateFoldMaxPoolQuantizationPatterns(MLIRContext *context, RewritePatternSet &patterns);

// Split max poolings with kernels larger than the HW limits in chains of smaller max poolings
void populateDecomposeLargeMaxPoolPatterns(MLIRContext *context, RewritePatternSet &patterns);

// Split stride-4 max poolings in a stride-2 max pooling and a 1x1 stride-2 max pooling
void populateSplitStride4MaxPoolPatterns(MLIRContext *context, RewritePatternSet &patterns);

// Split max poolings with other strides (e.g. 3, or different along H and W) in a stride-1 max
// pooling and exact 1D max poolings
void populateSplitStridedMaxPoolPatterns(MLIRContext *context, RewritePatternSet &patterns);

// Lower horizontal 1D max poolings with the vertical kernel between two transposes swapping H and W
void populateSwapHorizontalMaxPoolPatterns(MLIRContext *context, RewritePatternSet &patterns);

// Compute max poolings from the result of another max pooling of the same input when their windows
// are nested, e.g. the 9x9 and 13x13 pools of a YOLO SPP block from its 5x5 pool
void shareMaxPoolStages(FunctionOpInterface funcOp, IRRewriter &rewriter);

void populateSwishActivationPatterns(MLIRContext *context, RewritePatternSet &patterns);
void populatePreCalcI8TablePatterns(MLIRContext *context, RewritePatternSet &patterns);

void populateFuseReluClampWithTruncfPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

void populateAbsorbDecomposedWzpCorrectionPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Move a slice that separates a quantized convolution from its bias add, zero-point correction
// and rescale below them, so that they are lowered together.
void populateSinkSliceBelowConvTailPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Split a quantized conv whose kernel is larger than the HW limit after dilation (a transposed
// conv with a large stride, a dilated conv) into convs that QConv2DConvert or
// QDepthwiseConv2DConvert lower, each followed by a copy of the requantization tail.
void populateSplitQuantizedConvPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Split a float transposed conv1d (a stride-1 conv over its input upsampled with zeros) into one
// conv per output phase over the input, each followed by a copy of the bias add.
void populateSplitTransposedConv1DPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns, PatternBenefit benefit
);

// Run a float or integer (TFLite) conv or depthwise conv with dilation d on its only live spatial
// axis, whose dilated kernel is too wide for the HW, as a dilation-1 conv over its input cut into
// rows of d columns, followed by a copy of its tail.
void populateDilatedConvToRowsPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns, PatternBenefit benefit
);

// Replace quant(concat(dequant_i(x_i))) of i8 tensors with concat(quant(dequant_i(x_i))), so
// that each input is requantized in i8 and the concat moves i8 data, not f32 data.
void populatePushQuantizeThroughConcatPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Move min(x, c) with a constant c <= 0 into the exp generic that reads it (the negative branch of
// Elu and Selu), so that the exp generic computes exp(min(x, c)) from x.
void populateFuseMinIntoExpPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

// Split the i32 zero-point correction of a matmul of two activations into shifts and broadcast
// adds that slice kernels support.
void populateSplitMatmulZeroPointCorrectionPatterns(
    MLIRContext *context, RewritePatternSet &patterns
);

// Converts to standardized representation of the many ops that may not be handled by
// canonicalization patterns, to make them easier to match for torq-specific patterns
void populateCommonStandardizationPatterns(MLIRContext *ctx, RewritePatternSet &patterns);

void convertNhwcOpToNchwOp(FunctionOpInterface funcOp);

} // namespace mlir::syna::torq
