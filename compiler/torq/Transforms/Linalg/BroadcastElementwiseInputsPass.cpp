// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"
#include "Patterns.h"

#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::syna::torq {

namespace {

class BroadcastElementwiseInputsPass
    : public impl::BroadcastElementwiseInputsBase<BroadcastElementwiseInputsPass> {
  public:
    using BroadcastElementwiseInputsBase::BroadcastElementwiseInputsBase;

    void runOnOperation() override {
        RewritePatternSet patterns(&getContext());
        populateBroadcastElementwiseBinaryOpPatterns(&getContext(), patterns);
        populateOptimizeSelectPatterns(&getContext(), patterns);
        if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>> createBroadcastElementwiseInputsPass() {
    return std::make_unique<BroadcastElementwiseInputsPass>();
}

} // namespace mlir::syna::torq
