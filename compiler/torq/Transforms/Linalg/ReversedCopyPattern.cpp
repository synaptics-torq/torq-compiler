// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license details.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"
#include "Patterns.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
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

/// A copy of part of `source`, read backwards along at most one dimension. Source dimension k is
/// read from `offsets[k]` onwards, along result dimension `resultDims[k]`, or at that one position
/// if it has no result dimension. Source dimension `backwardDim` is read backwards from its offset.
/// The result dimensions that no source dimension is read along have size 1.
struct ReversedCopy {
    Value source;
    SmallVector<int64_t> offsets;
    SmallVector<std::optional<unsigned>> resultDims;
    std::optional<unsigned> backwardDim;
};

/// A generic that copies its input with one dimension read at `size - 1 - d` (a reflect pad, as
/// torch-mlir lowered it before llvm/torch-mlir#4822).
std::optional<ReversedCopy> matchReversedMap(linalg::GenericOp op, RankedTensorType type) {
    if (op.getNumDpsInputs() != 1)
        return std::nullopt;
    Block &body = *op.getBody();
    if (body.getOperations().size() != 1 ||
        body.getTerminator()->getOperand(0) != body.getArgument(0))
        return std::nullopt;
    Value input = op.getDpsInputOperand(0)->get();
    if (input.getType() != type)
        return std::nullopt;
    std::optional<unsigned> dim =
        reversedDim(op.getMatchingIndexingMap(op.getDpsInputOperand(0)), type);
    if (!dim)
        return std::nullopt;
    ReversedCopy copy{input, SmallVector<int64_t>(type.getRank(), 0), {}, dim};
    copy.offsets[*dim] = type.getDimSize(*dim) - 1;
    for (unsigned resultDim = 0; resultDim < type.getRank(); ++resultDim)
        copy.resultDims.push_back(resultDim);
    return copy;
}

/// `index` as an affine expression of the loop dimensions, when it is computed from linalg.index
/// and constants with arith.addi and arith.subi, or nullopt.
std::optional<AffineExpr> getIndexExpr(Value index, MLIRContext *ctx) {
    if (auto loopIndex = index.getDefiningOp<linalg::IndexOp>())
        return getAffineDimExpr(loopIndex.getDim(), ctx);
    if (std::optional<int64_t> constant = getConstantIntValue(index))
        return getAffineConstantExpr(*constant, ctx);
    Operation *op = index.getDefiningOp();
    if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp>(op))
        return std::nullopt;
    std::optional<AffineExpr> lhs = getIndexExpr(op->getOperand(0), ctx);
    std::optional<AffineExpr> rhs = getIndexExpr(op->getOperand(1), ctx);
    if (!lhs || !rhs)
        return std::nullopt;
    return isa<arith::AddIOp>(op) ? *lhs + *rhs : *lhs - *rhs;
}

/// How an index reads its dimension: at `offset + d`, or at `offset - d` if `backward`, where d
/// is loop dimension `loopDim`, or at `offset` without a loop dimension.
struct IndexRead {
    std::optional<unsigned> loopDim;
    int64_t offset;
    bool backward;
};

std::optional<IndexRead> getIndexRead(Value index, unsigned numLoops, MLIRContext *ctx) {
    std::optional<AffineExpr> expr = getIndexExpr(index, ctx);
    if (!expr)
        return std::nullopt;
    if (auto c = dyn_cast<AffineConstantExpr>(simplifyAffineExpr(*expr, numLoops, 0)))
        return IndexRead{std::nullopt, c.getValue(), false};
    for (unsigned loopDim = 0; loopDim < numLoops; ++loopDim) {
        if (!expr->isFunctionOfDim(loopDim))
            continue;
        AffineExpr d = getAffineDimExpr(loopDim, ctx);
        if (auto c = dyn_cast<AffineConstantExpr>(simplifyAffineExpr(*expr - d, numLoops, 0)))
            return IndexRead{loopDim, c.getValue(), false};
        if (auto c = dyn_cast<AffineConstantExpr>(simplifyAffineExpr(*expr + d, numLoops, 0)))
            return IndexRead{loopDim, c.getValue(), true};
        return std::nullopt;
    }
    return std::nullopt;
}

/// A generic without input that copies part of a tensor defined outside it with tensor.extract,
/// reading at most one dimension backwards (the sides of a reflect pad, as torch-mlir lowers them
/// since llvm/torch-mlir#4822). The source may lack unit dimensions of the result.
std::optional<ReversedCopy> matchReversedExtract(linalg::GenericOp op, RankedTensorType type) {
    if (op.getNumDpsInputs() != 0)
        return std::nullopt;
    auto extract = op.getBody()->getTerminator()->getOperand(0).getDefiningOp<tensor::ExtractOp>();
    if (!extract || extract->getParentOp() != op)
        return std::nullopt;
    ReversedCopy copy{extract.getTensor(), {}, {}, std::nullopt};
    auto sourceType = dyn_cast<RankedTensorType>(copy.source.getType());
    if (!sourceType || !sourceType.hasStaticShape() ||
        op->getRegion(0).isAncestor(copy.source.getParentRegion()))
        return std::nullopt;

    std::optional<unsigned> lastLoopDim;
    for (auto [dim, index] : llvm::enumerate(extract.getIndices())) {
        std::optional<IndexRead> read = getIndexRead(index, type.getRank(), op.getContext());
        if (!read || (read->backward && copy.backwardDim))
            return std::nullopt;
        // Read the loop dimensions in order, as the slices of the source must be slices of the
        // result without some of their unit dimensions.
        if (read->loopDim && lastLoopDim && *read->loopDim <= *lastLoopDim)
            return std::nullopt;
        int64_t size = read->loopDim ? type.getDimSize(*read->loopDim) : 1;
        int64_t first = read->backward ? read->offset - size + 1 : read->offset;
        if (first < 0 || first + size > sourceType.getDimSize(dim))
            return std::nullopt;
        if (read->loopDim)
            lastLoopDim = read->loopDim;
        if (read->backward)
            copy.backwardDim = dim;
        copy.offsets.push_back(read->offset);
        copy.resultDims.push_back(read->loopDim);
    }
    for (auto [dim, size] : llvm::enumerate(type.getShape()))
        if (size != 1 && !llvm::is_contained(copy.resultDims, std::optional<unsigned>(dim)))
            return std::nullopt;
    return copy;
}

/// The result of `copy`, of type `type`, built with slices of the source: one per position
/// along the dimension read backwards, or one in all. Fails, before building anything, if a slice
/// of the source is not a slice of the result without some of its unit dimensions.
FailureOr<Value> buildSliceCopies(
    PatternRewriter &rewriter, Location loc, const ReversedCopy &copy, RankedTensorType type
) {
    std::optional<unsigned> backwardResultDim;
    if (copy.backwardDim)
        backwardResultDim = copy.resultDims[*copy.backwardDim];
    SmallVector<int64_t> sliceShape, insertShape(type.getShape());
    for (auto [dim, resultDim] : llvm::enumerate(copy.resultDims))
        sliceShape.push_back(
            resultDim && dim != copy.backwardDim ? type.getDimSize(*resultDim) : 1
        );
    if (backwardResultDim)
        insertShape[*backwardResultDim] = 1;
    Type elementType = type.getElementType();
    if (isRankReducedType(
            RankedTensorType::get(insertShape, elementType),
            RankedTensorType::get(sliceShape, elementType)
        ) != SliceVerificationResult::Success)
        return failure();

    MLIRContext *ctx = rewriter.getContext();
    SmallVector<OpFoldResult> offsets = getAsIndexOpFoldResult(ctx, copy.offsets);
    SmallVector<OpFoldResult> sizes = getAsIndexOpFoldResult(ctx, sliceShape);
    SmallVector<OpFoldResult> strides(sliceShape.size(), rewriter.getIndexAttr(1));
    if (llvm::equal(insertShape, type.getShape())) {
        // One slice, which is the result without some of its unit dimensions: add them back.
        auto sliceType = RankedTensorType::get(sliceShape, elementType);
        std::optional<SmallVector<ReassociationIndices>> reassociation =
            getReassociationIndicesForReshape(sliceType, type);
        if (sliceType != type && !reassociation)
            return failure();
        Value slice =
            tensor::ExtractSliceOp::create(rewriter, loc, copy.source, offsets, sizes, strides);
        if (sliceType == type)
            return slice;
        return tensor::ExpandShapeOp::create(rewriter, loc, type, slice, *reassociation)
            .getResult();
    }

    SmallVector<OpFoldResult> insertOffsets(type.getRank(), rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> insertSizes = getAsIndexOpFoldResult(ctx, insertShape);
    SmallVector<OpFoldResult> insertStrides(type.getRank(), rewriter.getIndexAttr(1));
    Value result = tensor::EmptyOp::create(rewriter, loc, type.getShape(), elementType);
    int64_t count = backwardResultDim ? type.getDimSize(*backwardResultDim) : 1;
    for (int64_t i = 0; i < count; ++i) {
        if (copy.backwardDim) {
            offsets[*copy.backwardDim] = rewriter.getIndexAttr(copy.offsets[*copy.backwardDim] - i);
            insertOffsets[*backwardResultDim] = rewriter.getIndexAttr(i);
        }
        Value slice =
            tensor::ExtractSliceOp::create(rewriter, loc, copy.source, offsets, sizes, strides);
        result = tensor::InsertSliceOp::create(
            rewriter, loc, slice, result, insertOffsets, insertSizes, insertStrides
        );
    }
    return result;
}

/// A linalg.generic that copies part of a tensor reading one dimension backwards, as torch-mlir
/// lowers the sides of a reflect pad. No slice kernel reads backwards, so the copy would run on the
/// CSS. It becomes one copy of a single element along the reversed dimension per position (a
/// plain slice for a side of 1).
class ReversedCopyToSlices : public OpRewritePattern<linalg::GenericOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(linalg::GenericOp op, PatternRewriter &rewriter) const override {
        if (op.getNumResults() != 1 || op.getNumParallelLoops() != op.getNumLoops())
            return failure();
        auto type = dyn_cast<RankedTensorType>(op.getResult(0).getType());
        if (!type || !type.hasStaticShape() ||
            !op.getMatchingIndexingMap(op.getDpsInitOperand(0)).isIdentity())
            return failure();
        std::optional<ReversedCopy> copy = matchReversedMap(op, type);
        if (!copy)
            copy = matchReversedExtract(op, type);
        if (!copy || (copy->backwardDim && type.getDimSize(*copy->resultDims[*copy->backwardDim]) >
                                               clReversedCopyMaxSize))
            return failure();
        FailureOr<Value> result = buildSliceCopies(rewriter, op.getLoc(), *copy, type);
        if (failed(result))
            return failure();
        rewriter.replaceOp(op, *result);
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
