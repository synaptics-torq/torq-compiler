// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/STLExtras.h"

#define DEBUG_TYPE "torq-sort-in-place"

namespace mlir::syna::torq {

namespace {

using mlir::iree_compiler::IREE::LinalgExt::SortOp;

// True if `sortOp` uses `buffer` once and every other user of `buffer` is a non-view op in the
// block of `sortOp`, before it if `before` is set, after it otherwise.
static bool isUsedOnlyOnOneSide(Value buffer, SortOp sortOp, bool before) {
    if (llvm::count(sortOp->getOperands(), buffer) != 1) {
        return false;
    }
    for (Operation *user : buffer.getUsers()) {
        if (user == sortOp) {
            continue;
        }
        if (isa<ViewLikeOpInterface>(user) || user->getBlock() != sortOp->getBlock()) {
            return false;
        }
        if (before ? !user->isBeforeInBlock(sortOp) : !sortOp->isBeforeInBlock(user)) {
            return false;
        }
    }
    return true;
}

class SortInPlacePass : public impl::SortInPlaceBase<SortInPlacePass> {
  public:
    using SortInPlaceBase::SortInPlaceBase;

    void runOnOperation() override {
        getOperation().walk([](SortOp sortOp) {
            if (!sortOp.hasPureBufferSemantics()) {
                return;
            }
            for (auto [input, output] :
                 llvm::zip_equal(sortOp.getDpsInputs(), sortOp.getDpsInits())) {
                auto inputAlloca = input.getDefiningOp<memref::AllocaOp>();
                auto outputAlloca = output.getDefiningOp<memref::AllocaOp>();
                if (!inputAlloca || !outputAlloca || input.getType() != output.getType() ||
                    !isUsedOnlyOnOneSide(input, sortOp, /*before=*/true) ||
                    !isUsedOnlyOnOneSide(output, sortOp, /*before=*/false)) {
                    continue;
                }
                output.replaceAllUsesWith(input);
                outputAlloca.erase();
            }
        });
    }
};

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>> createSortInPlacePass() {
    return std::make_unique<SortInPlacePass>();
}

} // namespace mlir::syna::torq
