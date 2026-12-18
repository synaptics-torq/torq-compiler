
// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Utils/ShapeUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torq-optimize-elementwise-binary-op-pattern"

namespace mlir::syna::torq {

/// The reshape that consumes `value` as its source as its only use, or null.
static Operation *nextReshapeInChain(Value value) {
    if (!value.hasOneUse() || value.use_begin()->getOperandNumber() != 0)
        return nullptr;
    Operation *next = value.use_begin()->getOwner();
    return isa<tensor::ReshapeOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp>(next) ? next
                                                                                        : nullptr;
}

/// Number of non-unit dims (at least 1).
static int64_t reducedRank(RankedTensorType type) {
    return std::max<int64_t>(1, llvm::count_if(type.getShape(), [](int64_t d) { return d != 1; }));
}

/// Standardizes reshapes into tensor.collapse_shape / tensor.expand_shape: a
/// chain of consecutive reshape ops (tensor.reshape, collapse_shape,
/// expand_shape, each the single-use source of the next) starting at the
/// anchor is replaced by its net reshape, emitted as a single collapse/expand
/// or, for a mid-shape net, as a collapse+expand pair through the reduced
/// shape. A lone tensor.reshape is a one-op chain.
template <typename ReshapeOpTy>
class ReshapeToCollapseExpand : public OpRewritePattern<ReshapeOpTy> {
  public:
    ReshapeToCollapseExpand(MLIRContext *ctx) : OpRewritePattern<ReshapeOpTy>(ctx) {
        this->setDebugName("ReshapeToCollapseExpand");
    }

    LogicalResult matchAndRewrite(ReshapeOpTy op, PatternRewriter &rewriter) const override {
        SmallVector<Operation *> chain = {op};
        while (Operation *next = nextReshapeInChain(chain.back()->getResult(0)))
            chain.push_back(next);
        for (Operation *link : chain) {
            auto srcTy = dyn_cast<RankedTensorType>(link->getOperand(0).getType());
            auto dstTy = dyn_cast<RankedTensorType>(link->getResult(0).getType());
            if (!srcTy || !dstTy || !srcTy.hasStaticShape() || !dstTy.hasStaticShape())
                return rewriter.notifyMatchFailure(op, "expected static shapes");
        }

        auto srcTy = cast<RankedTensorType>(chain.front()->getOperand(0).getType());
        auto dstTy = cast<RankedTensorType>(chain.back()->getResult(0).getType());
        bool hasReshape = llvm::any_of(chain, llvm::IsaPred<tensor::ReshapeOp>);
        // A lone tensor.reshape that changes the number of non-unit dims is left
        // to its consumers; a lone collapse/expand is already standard.
        if (chain.size() == 1 && (!hasReshape || reducedRank(srcTy) != reducedRank(dstTy)))
            return rewriter.notifyMatchFailure(op, "single reshape left as is");
        // A collapse+expand pair whose net is mid-shape is already at its 2-op
        // floor; refolding it would ping-pong in the greedy driver.
        if (chain.size() == 2 && !hasReshape && srcTy != dstTy &&
            !getReassociationIndicesForReshape(srcTy, dstTy))
            return rewriter.notifyMatchFailure(op, "2-op chain at mid-shape floor");

        Value replacement =
            emitValuePreservingReshape(rewriter, op.getLoc(), op->getOperand(0), srcTy, dstTy);
        rewriter.replaceAllUsesWith(chain.back()->getResult(0), replacement);
        // Erase tail-first: every intermediate result is used only by the next op.
        for (Operation *link : llvm::reverse(chain))
            rewriter.eraseOp(link);
        return success();
    }
};

/// The non-zero constant that a linalg.fill, possibly behind reshapes, writes into `init`, or
/// null.
static TypedAttr getNonZeroFillConstant(Value init) {
    while (isa_and_nonnull<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(init.getDefiningOp()))
        init = init.getDefiningOp()->getOperand(0);
    auto fill = init.getDefiningOp<linalg::FillOp>();
    TypedAttr value;
    if (!fill || !matchPattern(fill.value(), m_Constant(&value)))
        return nullptr;
    if (auto floatAttr = dyn_cast<FloatAttr>(value))
        return floatAttr.getValue().isZero() ? nullptr : value;
    if (auto intAttr = dyn_cast<IntegerAttr>(value))
        return intAttr.getValue().isZero() ? nullptr : value;
    return nullptr;
}

/// True if `op` adds products into its init, as a convolution does (a pooling does not).
static bool accumulatesProducts(linalg::LinalgOp op) {
    Block *body = op.getBlock();
    Operation *sum = body->getTerminator()->getOperand(0).getDefiningOp();
    if (!isa_and_nonnull<arith::AddFOp, arith::AddIOp>(sum) ||
        !llvm::is_contained(sum->getOperands(), body->getArguments().back()))
        return false;
    return llvm::any_of(body->getOperations(), llvm::IsaPred<arith::MulFOp, arith::MulIOp>);
}

/// The dim of the convolution result that holds its output channels, if there is one.
static std::optional<unsigned> getOutputChannelDim(linalg::LinalgOp op) {
    FailureOr<linalg::ConvolutionDimensions> dims = linalg::inferConvolutionDims(op);
    if (failed(dims))
        return std::nullopt;
    // The output channels of a depthwise conv are its depth dim.
    SmallVector<unsigned, 2> channels = dims->outputChannel;
    if (channels.empty())
        channels = dims->depth;
    else if (!dims->depth.empty())
        return std::nullopt;
    if (channels.size() != 1)
        return std::nullopt;
    AffineMap outputMap = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
    return outputMap.getResultPosition(getAffineDimExpr(channels[0], op.getContext()));
}

/// Moves a non-zero constant fill out of the init of a convolution into a bias add:
///   conv(x, w, init = fill(c))  ->  conv(x, w, init = fill(0)) + [c, ..., c] (per channel)
/// IREE moves the bias of a conv out of its init (DetachElementwiseFromNamedOps) unless the
/// init is a fill. The bias of a conv with a single output channel ends up as one: its
/// broadcast is folded into a splat constant, then into a fill. The torq conv lowering
/// reads the bias from the add after the conv and does not read the init.
class DetachConstantFillFromConvInit : public OpInterfaceRewritePattern<linalg::LinalgOp> {
  public:
    // Runs before the conv1d -> conv2d rewrites, which reshape or pad the init.
    DetachConstantFillFromConvInit(MLIRContext *ctx)
        : OpInterfaceRewritePattern<linalg::LinalgOp>(ctx, /*benefit=*/2) {
        setDebugName("DetachConstantFillFromConvInit");
    }

    LogicalResult matchAndRewrite(linalg::LinalgOp op, PatternRewriter &rewriter) const override {
        if (!op.hasPureTensorSemantics() || op->getNumResults() != 1 ||
            !linalg::isaConvolutionOpInterface(op) || !accumulatesProducts(op))
            return rewriter.notifyMatchFailure(op, "not a convolution on tensors");
        Value init = op.getDpsInits()[0];
        auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
        Type elementType = resultType.getElementType();
        TypedAttr fillValue = getNonZeroFillConstant(init);
        if (!fillValue || fillValue.getType() != elementType)
            return rewriter.notifyMatchFailure(op, "init is not a non-zero constant fill");
        std::optional<unsigned> channelDim = getOutputChannelDim(op);
        if (!channelDim || resultType.isDynamicDim(*channelDim))
            return rewriter.notifyMatchFailure(op, "no static output channel dim");

        Location loc = op.getLoc();
        Value zero = arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(elementType));
        Value zeroInit =
            linalg::FillOp::create(
                rewriter, loc, zero,
                tensor::EmptyOp::create(
                    rewriter, loc, tensor::getMixedSizes(rewriter, loc, init), elementType
                )
                    .getResult()
            )
                .getResult(0);
        rewriter.modifyOpInPlace(op, [&] { op.setDpsInitOperand(0, zeroInit); });

        auto biasType = RankedTensorType::get({resultType.getDimSize(*channelDim)}, elementType);
        Value bias =
            arith::ConstantOp::create(rewriter, loc, DenseElementsAttr::get(biasType, fillValue));
        rewriter.setInsertionPointAfter(op);
        Value conv = op->getResult(0);
        int64_t rank = resultType.getRank();
        SmallVector<AffineMap> maps = {
            rewriter.getMultiDimIdentityMap(rank),
            AffineMap::get(rank, 0, rewriter.getAffineDimExpr(*channelDim)),
            rewriter.getMultiDimIdentityMap(rank)
        };
        SmallVector<utils::IteratorType> iterators(rank, utils::IteratorType::parallel);
        Value addInit = tensor::EmptyOp::create(
            rewriter, loc, tensor::getMixedSizes(rewriter, loc, conv), elementType
        );
        auto add = linalg::GenericOp::create(
            rewriter, loc, resultType, ValueRange{conv, bias}, addInit, maps, iterators,
            [&](OpBuilder &b, Location l, ValueRange args) {
                Value sum = isa<FloatType>(elementType)
                                ? arith::AddFOp::create(b, l, args[0], args[1]).getResult()
                                : arith::AddIOp::create(b, l, args[0], args[1]).getResult();
                linalg::YieldOp::create(b, l, sum);
            }
        );
        rewriter.replaceAllUsesExcept(conv, add.getResult(0), add);
        return success();
    }
};

void populateCommonStandardizationPatterns(MLIRContext *context, RewritePatternSet &patterns) {
    patterns.add<
        ReshapeToCollapseExpand<tensor::ReshapeOp>,
        ReshapeToCollapseExpand<tensor::CollapseShapeOp>,
        ReshapeToCollapseExpand<tensor::ExpandShapeOp>>(context);
    patterns.add<DetachConstantFillFromConvInit>(context);
    tensor::populateReassociativeReshapeFoldingPatterns(patterns);
    patterns.add<
        ComposeExpandOfCollapseOp<tensor::ExpandShapeOp, tensor::CollapseShapeOp, tensor::CastOp>>(
        context
    );
}
} // namespace mlir::syna::torq