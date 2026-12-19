// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::syna::torq {

/// Evaluates values in a batch and returns dense element attributes.
/// On success, filters values in place to the retained inputs and returns
/// one attribute per retained value, in the same order. Empty input produces
/// an empty result. Returns failure if no input can be computed or the batch
/// evaluation fails. Treats dependencies in assumeZero as zero.
FailureOr<SmallVector<Attribute>> computeAllConstAttr(
    llvm::SmallVectorImpl<Value> &values, bool recursive = true,
    llvm::ArrayRef<Value> assumeZero = {}
);

/// Returns an arith.constant result for value, or failure if it cannot be
/// computed. With recursive false, external dependencies must already be
/// constants or be listed in assumeZero.
FailureOr<Value>
computeArithConst(Value value, bool recursive = true, llvm::ArrayRef<Value> assumeZero = {});

/// Creates arith.constant results from computeAllConstAttr(). The results
/// correspond in order to the values retained in the input vector.
FailureOr<SmallVector<Value>> computeAllArithConst(
    llvm::SmallVectorImpl<Value> &values, bool recursive = true,
    llvm::ArrayRef<Value> assumeZero = {}
);

/// Returns an arith.constant for the single result of linalgOp, or failure
/// if it cannot be computed. Uses the value overload's dependency rules.
FailureOr<Value> computeArithConst(
    linalg::LinalgOp linalgOp, bool recursive = true, llvm::ArrayRef<Value> assumeZero = {}
);

/// Evaluates single-result operations in a batch. On success, filters ops
/// to the retained inputs and returns their arith.constant results in the
/// same order. Fails if an input has zero or multiple results, or if the
/// value batch fails.
FailureOr<SmallVector<Value>> computeAllArithConst(
    llvm::SmallVectorImpl<mlir::Operation *> &ops, bool recursive = true,
    llvm::ArrayRef<Value> assumeZero = {}
);

/// Collects the operations needed to compute a ranked tensor result in
/// use-def order. Skips the producers of dependencies in assumeZero.
/// Returns failure if the dependencies cannot be outlined.
FailureOr<SmallVector<Operation *>>
outlineAndReturnOps(Value value, bool recursive = true, llvm::ArrayRef<Value> assumeZero = {});

} // namespace mlir::syna::torq
