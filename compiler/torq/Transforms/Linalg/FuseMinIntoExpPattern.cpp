// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// ONNX lowers Elu (and Selu) to max(x, 0) + alpha * (exp(min(x, 0)) - 1): the exp reads the
// result of a generic that computes min(x, c) with a constant c <= 0. This pattern moves the min
// into the exp generic, which then computes exp(min(x, c)) from x. ExpOpPattern lowers that form
// to the slices without --torq-enable-general-exp. Done before tiling, so the tile-fit probe and
// the conversion see the same generic, and tiling keeps the min and the exp together.

#include "torq/Transforms/Linalg/Patterns.h"
#include "torq/Utils/ConversionUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/Debug.h"

#include <optional>

#define DEBUG_TYPE "torq-fuse-min-into-exp"

namespace mlir::syna::torq {

namespace {

// The value of a splat float constant, if `value` is one.
std::optional<APFloat> getSplatFloatConstant(Value value) {
    auto cst = value.getDefiningOp<arith::ConstantOp>();
    if (!cst)
        return std::nullopt;
    if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue())) {
        if (dense.isSplat() && isa<FloatType>(dense.getElementType()))
            return dense.getSplatValue<APFloat>();
        return std::nullopt;
    }
    if (auto attr = dyn_cast<FloatAttr>(cst.getValue()))
        return attr.getValue();
    return std::nullopt;
}

// True if {a, b} is {x, y} in any order.
bool isPairOf(Value a, Value b, Value x, Value y) {
    return (a == x && b == y) || (a == y && b == x);
}

// True if the body of `op` yields min(lhsArg, rhsArg): a minimum op, or a compare and a select.
bool yieldsMin(linalg::GenericOp op, BlockArgument lhsArg, BlockArgument rhsArg) {
    Block &body = op.getRegion().front();
    if (body.getOperations().size() != 2 && body.getOperations().size() != 3)
        return false;
    Value result = cast<linalg::YieldOp>(body.getTerminator()).getOperand(0);
    Operation *def = result.getDefiningOp();
    if (isa_and_present<arith::MinimumFOp, arith::MinNumFOp>(def))
        return isPairOf(def->getOperand(0), def->getOperand(1), lhsArg, rhsArg);

    auto select = dyn_cast_or_null<arith::SelectOp>(def);
    auto cmp = select ? select.getCondition().getDefiningOp<arith::CmpFOp>() : nullptr;
    if (!cmp || !isPairOf(cmp.getLhs(), cmp.getRhs(), lhsArg, rhsArg))
        return false;
    // select(lhs < rhs, lhs, rhs) and select(lhs > rhs, rhs, lhs) are min(lhs, rhs).
    switch (cmp.getPredicate()) {
    case arith::CmpFPredicate::OLT:
    case arith::CmpFPredicate::OLE:
        return select.getTrueValue() == cmp.getLhs() && select.getFalseValue() == cmp.getRhs();
    case arith::CmpFPredicate::OGT:
    case arith::CmpFPredicate::OGE:
        return select.getTrueValue() == cmp.getRhs() && select.getFalseValue() == cmp.getLhs();
    default:
        return false;
    }
}

class FuseMinIntoExp : public OpRewritePattern<linalg::GenericOp> {
  public:
    FuseMinIntoExp(MLIRContext *context) : OpRewritePattern(context) {
        setDebugName("FuseMinIntoExp");
    }

    LogicalResult
    matchAndRewrite(linalg::GenericOp expOp, PatternRewriter &rewriter) const override {
        // The exp generic: yield exp(in0), nothing else.
        if (!isUnaryElementwiseGeneric(expOp))
            return rewriter.notifyMatchFailure(expOp, "not a unary elementwise generic");
        Block &expBody = expOp.getRegion().front();
        auto exp = dyn_cast<math::ExpOp>(&expBody.front());
        if (!exp || expBody.getOperations().size() != 2 ||
            exp.getOperand() != expBody.getArgument(0))
            return rewriter.notifyMatchFailure(expOp, "the body is not exp of the input");

        // Its input: min(x, c) of a single-use generic, with a constant c <= 0.
        auto minOp = expOp.getDpsInputs()[0].getDefiningOp<linalg::GenericOp>();
        if (!minOp || !minOp->hasOneUse() || minOp.getNumDpsInputs() != 2 ||
            minOp.getNumDpsInits() != 1 || minOp.getNumReductionLoops() != 0 ||
            !minOp.getMatchingIndexingMap(minOp.getDpsInitOperand(0)).isIdentity())
            return rewriter.notifyMatchFailure(expOp, "the input is not a single-use min generic");

        Value x;
        BlockArgument xArg, cArg;
        std::optional<APFloat> bound;
        for (OpOperand *operand : minOp.getDpsInputOperands()) {
            std::optional<APFloat> constant = getSplatFloatConstant(operand->get());
            BlockArgument arg = minOp.getMatchingBlockArgument(operand);
            if (constant && !bound) {
                bound = constant;
                cArg = arg;
            }
            else if (minOp.getMatchingIndexingMap(operand).isIdentity()) {
                x = operand->get();
                xArg = arg;
            }
        }
        if (!bound || !x)
            return rewriter.notifyMatchFailure(expOp, "no constant bound and input");
        if (bound->isNaN() || !(bound->isNegative() || bound->isZero()))
            return rewriter.notifyMatchFailure(expOp, "the bound is not <= 0");
        if (!yieldsMin(minOp, xArg, cArg))
            return rewriter.notifyMatchFailure(expOp, "the input generic is not min(x, c)");
        auto elemType = cast<FloatType>(getElementTypeOrSelf(x.getType()));
        if (elemType != getElementTypeOrSelf(expOp.getResult(0).getType()))
            return rewriter.notifyMatchFailure(expOp, "min and exp types differ");

        // exp(min(x, c)) in one generic that reads x.
        bool losesInfo;
        APFloat c = *bound;
        c.convert(elemType.getFloatSemantics(), APFloat::rmNearestTiesToEven, &losesInfo);
        Location loc = expOp.getLoc();
        auto identity = rewriter.getMultiDimIdentityMap(expOp.getNumLoops());
        auto fused = linalg::GenericOp::create(
            rewriter, loc, expOp.getResultTypes(), ValueRange{x}, expOp.getDpsInits(),
            SmallVector<AffineMap>{identity, identity}, expOp.getIteratorTypesArray()
        );
        Block *body = rewriter.createBlock(
            &fused.getRegion(), fused.getRegion().end(), TypeRange{elemType, elemType},
            SmallVector<Location>(2, loc)
        );
        rewriter.setInsertionPointToStart(body);
        Value cst = arith::ConstantOp::create(rewriter, loc, rewriter.getFloatAttr(elemType, c));
        Value min = arith::MinimumFOp::create(rewriter, loc, body->getArgument(0), cst);
        Value e = math::ExpOp::create(rewriter, loc, min);
        linalg::YieldOp::create(rewriter, loc, e);

        LLVM_DEBUG(llvm::dbgs() << "[FuseMinIntoExp] fused " << minOp << "\n");
        rewriter.replaceOp(expOp, fused.getResults());
        rewriter.eraseOp(minOp);
        return success();
    }
};

} // namespace

void populateFuseMinIntoExpPatterns(MLIRContext *ctx, RewritePatternSet &patterns) {
    patterns.add<FuseMinIntoExp>(ctx);
}

} // namespace mlir::syna::torq
