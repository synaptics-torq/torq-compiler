// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license details.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"
#include "Patterns.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"

#include <optional>

#define DEBUG_TYPE "torq-optimize-linalg-for-torq"

namespace mlir::syna::torq {

enum class ReversedCopyMode { Enable, Disable };

static llvm::cl::opt<ReversedCopyMode> clReversedCopyMode(
    "torq-reversed-copy-mode",
    llvm::cl::desc("Choose how to handle a copy that reverses one short dimension"),
    llvm::cl::values(
        clEnumValN(
            ReversedCopyMode::Enable, "enable",
            "Rewrite the copy as one copy per element of the reversed dimension (the reflect "
            "pads of torch-mlir), which run on the NPU instead of the CSS. Value-preserving; on "
            "by default"
        ),
        clEnumValN(ReversedCopyMode::Disable, "disable", "Leave reversed copies as is")
    ),
    llvm::cl::init(ReversedCopyMode::Enable)
);

// Longest reversed dimension rewritten: each element costs one copy.
static llvm::cl::opt<int64_t> clReversedCopyMaxSize(
    "torq-reversed-copy-max-size",
    llvm::cl::desc("Longest reversed dimension that --torq-reversed-copy-mode rewrites"),
    llvm::cl::init(16)
);

namespace {

/// The dimension that `inputMap` reads backwards (at `size - 1 - d`) while it reads every other
/// dimension in place, or nullopt.
std::optional<unsigned> reversedDim(AffineMap inputMap, RankedTensorType type) {
    if (inputMap.getNumResults() != type.getRank() ||
        inputMap.getNumDims() != static_cast<unsigned>(type.getRank()))
        return std::nullopt;
    MLIRContext *ctx = inputMap.getContext();
    std::optional<unsigned> reversed;
    for (auto [dim, expr] : llvm::enumerate(inputMap.getResults())) {
        AffineExpr d = getAffineDimExpr(dim, ctx);
        if (expr == d)
            continue;
        AffineExpr backwards = getAffineConstantExpr(type.getDimSize(dim) - 1, ctx) - d;
        if (reversed || simplifyAffineExpr(expr - backwards, type.getRank(), 0) !=
                            getAffineConstantExpr(0, ctx))
            return std::nullopt;
        reversed = dim;
    }
    return reversed;
}

/// A linalg.generic that copies its input with one dimension reversed, as torch-mlir lowers a
/// reflect pad. No slice kernel reads backwards, so the copy would run on the CSS. A reversed
/// dimension of size 1 is a plain copy, which folds away; a longer one becomes one copy of a
/// single element along it per position.
class ReversedCopyToSlices : public OpRewritePattern<linalg::GenericOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(linalg::GenericOp op, PatternRewriter &rewriter) const override {
        if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 ||
            op.getNumParallelLoops() != op.getNumLoops())
            return failure();
        Block &body = *op.getBody();
        auto yield = cast<linalg::YieldOp>(body.getTerminator());
        if (body.getOperations().size() != 1 || yield.getValues()[0] != body.getArgument(0))
            return failure();

        Value input = op.getDpsInputOperand(0)->get();
        auto type = dyn_cast<RankedTensorType>(input.getType());
        if (!type || !type.hasStaticShape() || type != op.getResult(0).getType() ||
            !op.getMatchingIndexingMap(op.getDpsInitOperand(0)).isIdentity())
            return failure();
        std::optional<unsigned> dim =
            reversedDim(op.getMatchingIndexingMap(op.getDpsInputOperand(0)), type);
        if (!dim)
            return failure();
        int64_t size = type.getDimSize(*dim);
        if (size > clReversedCopyMaxSize)
            return failure();
        if (size == 1) {
            rewriter.replaceOp(op, input);
            return success();
        }

        Location loc = op.getLoc();
        SmallVector<OpFoldResult> offsets(type.getRank(), rewriter.getIndexAttr(0));
        SmallVector<OpFoldResult> sizes = getAsIndexOpFoldResult(op.getContext(), type.getShape());
        SmallVector<OpFoldResult> strides(type.getRank(), rewriter.getIndexAttr(1));
        sizes[*dim] = rewriter.getIndexAttr(1);
        Value result =
            tensor::EmptyOp::create(rewriter, loc, type.getShape(), type.getElementType());
        for (int64_t i = 0; i < size; ++i) {
            offsets[*dim] = rewriter.getIndexAttr(size - 1 - i);
            Value element =
                tensor::ExtractSliceOp::create(rewriter, loc, input, offsets, sizes, strides);
            offsets[*dim] = rewriter.getIndexAttr(i);
            result = tensor::InsertSliceOp::create(
                rewriter, loc, element, result, offsets, sizes, strides
            );
        }
        rewriter.replaceOp(op, result);
        return success();
    }
};

} // namespace

void populateReversedCopyPatterns(MLIRContext *ctx, RewritePatternSet &patterns) {
    if (clReversedCopyMode == ReversedCopyMode::Disable)
        return;
    patterns.add<ReversedCopyToSlices>(ctx);
}

} // namespace mlir::syna::torq
