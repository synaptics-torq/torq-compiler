// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "torq/Dialect/TorqHL/TorqHLOps.h"

#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"

#define DEBUG_TYPE "torq-lower-dispatch-load-store-to-cdma-copy"

namespace mlir::syna::torq {
namespace {

using namespace mlir::iree_compiler;

// An empty tensor with the type of `value`. It is the destination of a CDMA copy of `value`.
static Value createEmptyLike(OpBuilder &builder, Location loc, Value value) {
    auto type = cast<RankedTensorType>(value.getType());
    SmallVector<Value> dynamicSizes;
    for (int64_t dim = 0; dim < type.getRank(); ++dim) {
        if (type.isDynamicDim(dim)) {
            dynamicSizes.push_back(tensor::DimOp::create(builder, loc, value, dim));
        }
    }
    return tensor::EmptyOp::create(builder, loc, type, dynamicSizes);
}

// Copy `value` to a new tensor with the CDMA.
static Value createCdmaCopy(OpBuilder &builder, Location loc, Value value) {
    Value dest = createEmptyLike(builder, loc, value);
    return torq_hl::CdmaCopyOp::create(builder, loc, value.getType(), dest, value).getOutput();
}

// Read a binding through the CDMA: the users of the load get a copy of the loaded tensor. After
// bufferization the copy moves the data from the binding (LRAM) to a buffer on the stack (DTCM).
static void lowerLoad(IREE::TensorExt::DispatchTensorLoadOp loadOp) {
    if (loadOp.use_empty()) {
        return;
    }
    // Collect existing uses before createCdmaCopy adds tensor.dim uses for dynamic shapes.
    SmallVector<OpOperand *> originalUses;
    for (OpOperand &use : loadOp.getResult().getUses()) {
        originalUses.push_back(&use);
    }
    OpBuilder builder(loadOp.getContext());
    builder.setInsertionPointAfter(loadOp);
    Value copy = createCdmaCopy(builder, loadOp.getLoc(), loadOp.getResult());
    for (OpOperand *use : originalUses) {
        use->set(copy);
    }
}

// Write a binding through the CDMA: the store gets a copy of the stored tensor. After
// bufferization the copy moves the data from a buffer on the stack (DTCM) to the binding (LRAM).
static void lowerStore(IREE::TensorExt::DispatchTensorStoreOp storeOp) {
    OpBuilder builder(storeOp);
    Value copy = createCdmaCopy(builder, storeOp.getLoc(), storeOp.getValue());
    storeOp.getValueMutable().assign(copy);
}

// Collect all dispatch tensor loads and stores inside `root`.
static void collectDispatchLoadsAndStores(
    Operation *root, SmallVectorImpl<IREE::TensorExt::DispatchTensorLoadOp> &loadOps,
    SmallVectorImpl<IREE::TensorExt::DispatchTensorStoreOp> &storeOps
) {
    root->walk([&](Operation *op) {
        if (auto loadOp = dyn_cast<IREE::TensorExt::DispatchTensorLoadOp>(op)) {
            loadOps.push_back(loadOp);
        }
        else if (auto storeOp = dyn_cast<IREE::TensorExt::DispatchTensorStoreOp>(op)) {
            storeOps.push_back(storeOp);
        }
    });
}

class LowerDispatchLoadStoreToCdmaCopyPass
    : public impl::LowerDispatchLoadStoreToCdmaCopyBase<LowerDispatchLoadStoreToCdmaCopyPass> {
  public:
    using impl::LowerDispatchLoadStoreToCdmaCopyBase<
        LowerDispatchLoadStoreToCdmaCopyPass>::LowerDispatchLoadStoreToCdmaCopyBase;

    void runOnOperation() override {
        SmallVector<IREE::TensorExt::DispatchTensorLoadOp> loadOps;
        SmallVector<IREE::TensorExt::DispatchTensorStoreOp> storeOps;
        collectDispatchLoadsAndStores(getOperation(), loadOps, storeOps);

        for (auto loadOp : loadOps) {
            lowerLoad(loadOp);
        }
        for (auto storeOp : storeOps) {
            lowerStore(storeOp);
        }
    }
};

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>> createLowerDispatchLoadStoreToCdmaCopyPass() {
    return std::make_unique<LowerDispatchLoadStoreToCdmaCopyPass>();
}

} // namespace mlir::syna::torq
