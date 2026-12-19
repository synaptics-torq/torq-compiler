// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
// Layout Transformation Utilities
//===----------------------------------------------------------------------===//
//
// Shared utilities for NHWC↔NCHW layout transformations.
// Used by: ConvertNhwcOpToNchwPass, OptimizeTransposeLayoutPass
//
//===----------------------------------------------------------------------===//

#ifndef TORQ_UTILS_LAYOUTTRANSFORMUTILS_H
#define TORQ_UTILS_LAYOUTTRANSFORMUTILS_H

#include "torq/Utils/ConversionUtils.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::syna::torq {

//===----------------------------------------------------------------------===//
// Permutation Utilities
//===----------------------------------------------------------------------===//

/// Permute shape from NHWC to NCHW.
/// Supports 3D (HWC→CHW) and 4D (NHWC→NCHW) tensors.
SmallVector<int64_t> nhwcToNchwShape(ArrayRef<int64_t> shape);

/// Adapts a 4D layout permutation that leaves axis zero in place to a rank
/// of at least three. Leaves leading axes in place and applies the
/// permutation to the last three axes.
///
/// For example, [0,3,1,2] becomes [2,0,1] at rank three and [0,1,4,2,3]
/// at rank five.
SmallVector<int64_t> adaptPermToRank(ArrayRef<int64_t> perm4D, int64_t rank);

//===----------------------------------------------------------------------===//
// Layout Conversion Checks
//===----------------------------------------------------------------------===//

/// Check if permutation is NCHW→NHWC [0,2,3,1].
inline bool isNchwToNhwcTranspose(ArrayRef<int64_t> perm) {
    return perm.equals(Permutation::nchw2nhwc());
}

/// Check if permutation is NHWC→NCHW [0,3,1,2].
inline bool isNhwcToNchwTranspose(ArrayRef<int64_t> perm) {
    return perm.equals(Permutation::nhwc2nchw());
}

/// Check if transpose op is a 4D NCHW↔NHWC layout conversion.
bool isLayoutConversionTranspose(linalg::TransposeOp transposeOp);

//===----------------------------------------------------------------------===//
// SpaceToDepth Utility
//===----------------------------------------------------------------------===//

/// Folds spatial blocks into the channel dimension of a 4-D NCHW tensor.
///
/// Input layout : [N,  C,      H,    W   ]
/// Output layout: [N,  C*bH*bW, H/bH, W/bW]
/// Channel order: c * (bH*bW) + bh * bW + bw  (C-major, bh/bw innermost)
///
/// DecomposeConvToSpaceToDepthPass uses it for both the input and the weights.
/// Applying it to a weight tensor [F, C, kH, kW] (treating F as N) gives
/// [F, C*bH*bW, kH/bH, kW/bW], which is exactly the kernel repack needed
/// when the corresponding input undergoes the same SpaceToDepth.
///
/// Preconditions (asserted): H % bH == 0, W % bW == 0.
Value getSpaceToDepth(Value input, int64_t bH, int64_t bW, PatternRewriter &rewriter);

/// Pad the specified tensor dimension to a given alignment with trailing zeros.
Value weights_pad_with_zero(
    PatternRewriter &rewriter, Location loc, Value weights, int padDim, int padDimAlignment
);

//===----------------------------------------------------------------------===//
// Tensor Utilities
//===----------------------------------------------------------------------===//

/// Create a zero-filled tensor of the given shape and element type.
Value createZeroFilledTensor(
    OpBuilder &rewriter, Location loc, ArrayRef<int64_t> shape, Type elemType
);

/// Create a min-filled tensor of the given shape and element type.
Value createMinFilledTensor(
    OpBuilder &rewriter, Location loc, ArrayRef<int64_t> shape, Type elemType
);

/// Rebuild a linalg.generic with new inputs, output init, and indexing maps.
/// Element types must be unchanged. If the loop domain is permuted, supply
/// oldLoopToNewLoop so linalg.index still refers to the same physical axis.
Value rebuildGenericWithNewLayout(
    OpBuilder &rewriter, linalg::GenericOp origOp, ValueRange newInputs, Value newOutputInit,
    ArrayRef<AffineMap> newMaps, ArrayRef<int64_t> oldLoopToNewLoop = {}
);

} // namespace mlir::syna::torq

#endif // TORQ_UTILS_LAYOUTTRANSFORMUTILS_H
