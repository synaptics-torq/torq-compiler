// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "torq-fold-binding-casts-into-generic"

namespace mlir::syna::torq {

namespace {

// Return the arith.trunci defining `value` when it truncates a ranked i8 tensor to i1.
static arith::TruncIOp getI8ToI1Trunc(Value value) {
    auto truncOp = value.getDefiningOp<arith::TruncIOp>();
    if (!truncOp || !isa<RankedTensorType>(truncOp.getType()) ||
        !getElementTypeOrSelf(truncOp.getType()).isInteger(1) ||
        !getElementTypeOrSelf(truncOp.getIn().getType()).isInteger(8)) {
        return {};
    }
    return truncOp;
}

// True when `extOp` extends a ranked i1 tensor to i8.
static bool isI1ToI8Ext(arith::ExtUIOp extOp) {
    return isa<RankedTensorType>(extOp.getType()) &&
           getElementTypeOrSelf(extOp.getIn().getType()).isInteger(1) &&
           getElementTypeOrSelf(extOp.getType()).isInteger(8);
}

// True when `op` consumes an i8->i1 trunc or produces a tensor consumed by an i1->i8 ext.
static bool hasI1BindingCast(linalg::LinalgOp op) {
    for (Value operand : op->getOperands()) {
        if (getI8ToI1Trunc(operand)) {
            return true;
        }
    }
    for (Value result : op->getResults()) {
        for (Operation *user : result.getUsers()) {
            if (auto extOp = dyn_cast<arith::ExtUIOp>(user); extOp && isI1ToI8Ext(extOp)) {
                return true;
            }
        }
    }
    return false;
}

// Generalize named linalg ops that connect to i1/i8 binding casts (such as linalg.fill or
// linalg.transpose) so the generic fold patterns can absorb the casts.
class GeneralizeNamedI1OpPattern : public OpInterfaceRewritePattern<linalg::LinalgOp> {
  public:
    using OpInterfaceRewritePattern::OpInterfaceRewritePattern;

    LogicalResult matchAndRewrite(linalg::LinalgOp op, PatternRewriter &rewriter) const override {
        if (isa<linalg::GenericOp>(op) || !hasI1BindingCast(op)) {
            return failure();
        }
        return linalg::generalizeNamedOp(rewriter, op);
    }
};

// Make `op` read the source of `truncOp` in place of its result: the body truncates each element.
static void truncateInputInBody(
    PatternRewriter &rewriter, linalg::GenericOp op, OpOperand *input, arith::TruncIOp truncOp
) {
    Block *body = op.getBlock();
    unsigned index = input->getOperandNumber();
    BlockArgument oldArg = body->getArgument(index);
    Type sourceElementType = getElementTypeOrSelf(truncOp.getIn().getType());

    rewriter.startOpModification(op);
    input->set(truncOp.getIn());
    BlockArgument newArg = body->insertArgument(index, sourceElementType, truncOp.getLoc());
    rewriter.setInsertionPointToStart(body);
    Value truncated = arith::TruncIOp::create(rewriter, truncOp.getLoc(), oldArg.getType(), newArg);
    rewriter.replaceAllUsesWith(oldArg, truncated);
    body->eraseArgument(index + 1);
    rewriter.finalizeOpModification(op);
}

// A linalg.generic that reads the truncation of an i8 tensor to i1 reads the i8 tensor itself and
// truncates each element in its body. A CPU program reads an i1 tensor from an i8 binding in this
// way, see OutlineCpuProgramsPass. Without the tensor of truncated values between the binding and
// the operation, the operation can load its input in tiles.
class FoldInputTruncPattern : public OpRewritePattern<linalg::GenericOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(linalg::GenericOp op, PatternRewriter &rewriter) const override {
        for (OpOperand *input : op.getDpsInputOperands()) {
            arith::TruncIOp truncOp = getI8ToI1Trunc(input->get());
            if (!truncOp) {
                continue;
            }
            truncateInputInBody(rewriter, op, input, truncOp);
            return success();
        }
        return failure();
    }
};

// Build the i8 init operand for result `resultIdx` of `op` when folding `extOp` into `op`.
// Returns null if `init` cannot be widened safely.
static Value getExtendedInit(
    PatternRewriter &rewriter, linalg::GenericOp op, Value init, RankedTensorType resultType,
    bool readsInit
) {
    if (arith::TruncIOp truncOp = getI8ToI1Trunc(init)) {
        if (truncOp.getIn().getType() == resultType) {
            return truncOp.getIn();
        }
    }
    if (!readsInit) {
        if (auto emptyOp = init.getDefiningOp<tensor::EmptyOp>()) {
            rewriter.setInsertionPoint(op);
            return tensor::EmptyOp::create(
                rewriter, emptyOp.getLoc(), resultType, emptyOp.getDynamicSizes()
            );
        }
    }
    return {};
}

// Create a copy of `op` whose `resultIdx`-th result has the i8 type of `extOp`: the body extends
// that yielded element (and truncates the matching init block argument when the body reads it).
static linalg::GenericOp createWithExtendedOutput(
    PatternRewriter &rewriter, linalg::GenericOp op, unsigned resultIdx, arith::ExtUIOp extOp,
    Value newInit, bool readsInit
) {
    auto resultType = cast<RankedTensorType>(extOp.getType());
    Type elementType = resultType.getElementType();

    SmallVector<Type> resultTypes(op.getResultTypes());
    resultTypes[resultIdx] = resultType;

    rewriter.setInsertionPoint(op);
    auto newOp = cast<linalg::GenericOp>(
        op->clone(Operation::CloneOptions::all().withResultTypes(resultTypes))
    );
    newOp.getDpsInitOperand(resultIdx)->set(newInit);

    Block *body = newOp.getBlock();
    unsigned outArgIdx = newOp.getNumDpsInputs() + resultIdx;
    BlockArgument oldArg = body->getArgument(outArgIdx);
    BlockArgument newArg = body->insertArgument(outArgIdx, elementType, extOp.getLoc());
    if (readsInit) {
        OpBuilder bodyBuilder = OpBuilder::atBlockBegin(body);
        Value truncated =
            arith::TruncIOp::create(bodyBuilder, extOp.getLoc(), oldArg.getType(), newArg);
        oldArg.replaceAllUsesWith(truncated);
    }
    body->eraseArgument(outArgIdx + 1);

    Operation *yieldOp = body->getTerminator();
    OpBuilder yieldBuilder(yieldOp);
    yieldOp->setOperand(
        resultIdx, arith::ExtUIOp::create(
                       yieldBuilder, extOp.getLoc(), elementType, yieldOp->getOperand(resultIdx)
                   )
    );

    rewriter.insert(newOp);
    return newOp;
}

// The i1->i8 extension of a result of a linalg.generic becomes a linalg.generic that extends each
// element in its body. A CPU program writes an i1 tensor to an i8 binding in this way, see
// OutlineCpuProgramsPass. Without the tensor of the values before the extension, the operation can
// store its result in tiles.
class FoldOutputExtPattern : public OpRewritePattern<arith::ExtUIOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(arith::ExtUIOp extOp, PatternRewriter &rewriter) const override {
        if (!isI1ToI8Ext(extOp)) {
            return failure();
        }
        auto result = dyn_cast<OpResult>(extOp.getIn());
        if (!result || !result.hasOneUse()) {
            return failure();
        }
        auto op = dyn_cast<linalg::GenericOp>(result.getOwner());
        if (!op) {
            return failure();
        }

        unsigned resultIdx = result.getResultNumber();
        OpOperand *init = op.getDpsInitOperand(resultIdx);
        bool readsInit = !op.getMatchingBlockArgument(init).use_empty();
        auto resultType = cast<RankedTensorType>(extOp.getType());

        Value newInit = getExtendedInit(rewriter, op, init->get(), resultType, readsInit);
        if (!newInit) {
            return failure();
        }

        linalg::GenericOp newOp =
            createWithExtendedOutput(rewriter, op, resultIdx, extOp, newInit, readsInit);
        rewriter.replaceOp(extOp, newOp.getResult(resultIdx));
        for (unsigned i = 0, e = op.getNumResults(); i < e; ++i) {
            if (i != resultIdx) {
                rewriter.replaceAllUsesWith(op.getResult(i), newOp.getResult(i));
            }
        }
        rewriter.eraseOp(op);

        return success();
    }
};

class FoldBindingCastsIntoGenericPass
    : public impl::FoldBindingCastsIntoGenericBase<FoldBindingCastsIntoGenericPass> {
  public:
    using FoldBindingCastsIntoGenericBase<
        FoldBindingCastsIntoGenericPass>::FoldBindingCastsIntoGenericBase;

    void runOnOperation() override {
        auto funcOp = getOperation();

        RewritePatternSet patterns(funcOp.getContext());
        patterns.add<GeneralizeNamedI1OpPattern, FoldInputTruncPattern, FoldOutputExtPattern>(
            funcOp.getContext()
        );

        if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
            return signalPassFailure();
        }
    }
};

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>> createFoldBindingCastsIntoGenericPass() {
    return std::make_unique<FoldBindingCastsIntoGenericPass>();
}

} // namespace mlir::syna::torq
