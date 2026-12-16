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
#include "mlir/IR/PatternMatch.h"

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torq-optimize-linalg-for-torq"

namespace mlir::syna::torq {

namespace {

/// The scaled input of `op` when `op` multiplies each element of one float input by one scalar,
/// or null. The scalar is the same for every element: the generic's other inputs have one element,
/// read at a constant index, and the body may also use values defined outside of it.
OpOperand *getScaledInput(linalg::GenericOp op) {
    if (op.getNumDpsInits() != 1 || op.getNumResults() != 1 || !op.isAllParallelLoops() ||
        op.hasIndexSemantics() || op.payloadUsesValueFromOperand(op.getDpsInitOperand(0)) ||
        !op.getMatchingIndexingMap(op.getDpsInitOperand(0)).isIdentity())
        return nullptr;
    auto resultType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!resultType || !resultType.hasStaticShape() || !isa<FloatType>(resultType.getElementType()))
        return nullptr;

    auto yield = cast<linalg::YieldOp>(op.getBody()->getTerminator());
    auto mul = yield.getValues()[0].getDefiningOp<arith::MulFOp>();
    if (!mul || mul->getBlock() != op.getBody())
        return nullptr;

    OpOperand *scaled = nullptr;
    for (OpOperand *input : op.getDpsInputOperands()) {
        auto type = dyn_cast<RankedTensorType>(input->get().getType());
        AffineMap map = op.getMatchingIndexingMap(input);
        if (!type || !type.hasStaticShape())
            return nullptr;
        if (map.isIdentity() && type == resultType && !scaled) {
            // Its element is only multiplied, once.
            BlockArgument element = op.getMatchingBlockArgument(input);
            if (!element.hasOneUse() || *element.user_begin() != mul.getOperation())
                return nullptr;
            scaled = input;
        }
        else if (!map.isConstant() || type.getNumElements() != 1) {
            return nullptr;
        }
    }
    return scaled;
}

/// The scalar multiply that gives `value` through a chain of reshapes, each with one user, or
/// null.
linalg::GenericOp getScaleThroughReshapes(Value value) {
    while (isa_and_nonnull<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(value.getDefiningOp())) {
        if (!value.hasOneUse())
            return {};
        value = value.getDefiningOp()->getOperand(0);
    }
    auto op = value.getDefiningOp<linalg::GenericOp>();
    if (!op || !value.hasOneUse() || !getScaledInput(op))
        return {};
    return op;
}

/// Scales only the smaller operand of a float matmul whose two operands are scaled:
///
///   matmul(reshape(a * s), reshape(b * t))  ->  matmul(reshape(a * s) * t, reshape(b))
///
/// when `a` has fewer elements than `b`. The scalar t multiplies the product either way. Exports of
/// attention scale both the query and the key by d^-1/4. In a decoder step, the key is the whole
/// cache and the query one row: the multiply as large as the cache becomes one as large as the
/// query.
///
/// The moved multiply is a copy of the generic of `b * t`, applied to the matmul's operand. With
/// bf16, the result differs from the original by one rounding: of `a * s * t` instead of `b * t`.
/// The two scalars are not folded into one constant: s * t would be rounded to bf16 once more, a
/// bias of up to 0.4 % on every product.
template <typename MatmulOp>
class MoveMatmulScaleToSmallerOperand : public OpRewritePattern<MatmulOp> {
  public:
    explicit MoveMatmulScaleToSmallerOperand(MLIRContext *ctx) : OpRewritePattern<MatmulOp>(ctx) {
        this->setDebugName("MoveMatmulScaleToSmallerOperand");
    }

    LogicalResult matchAndRewrite(MatmulOp matmul, PatternRewriter &rewriter) const override {
        if (matmul.getNumDpsInputs() != 2)
            return failure();
        auto lhsType = dyn_cast<RankedTensorType>(matmul.getDpsInputs()[0].getType());
        auto rhsType = dyn_cast<RankedTensorType>(matmul.getDpsInputs()[1].getType());
        if (!lhsType || !rhsType || !lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
            lhsType.getElementType() != rhsType.getElementType() ||
            !isa<FloatType>(lhsType.getElementType()) ||
            lhsType.getNumElements() == rhsType.getNumElements())
            return failure();
        unsigned large = lhsType.getNumElements() > rhsType.getNumElements() ? 0 : 1;
        Value small = matmul.getDpsInputs()[1 - large];

        linalg::GenericOp scale = getScaleThroughReshapes(matmul.getDpsInputs()[large]);
        if (!scale || !getScaleThroughReshapes(small))
            return failure();
        OpOperand *scaled = getScaledInput(scale);

        // The same generic on the smaller operand: its scalar inputs keep their constant index.
        MLIRContext *ctx = rewriter.getContext();
        auto smallType = cast<RankedTensorType>(small.getType());
        int64_t rank = smallType.getRank();
        AffineMap identity = AffineMap::getMultiDimIdentityMap(rank, ctx);
        SmallVector<Value> inputs;
        SmallVector<AffineMap> maps;
        for (OpOperand *input : scale.getDpsInputOperands()) {
            inputs.push_back(input == scaled ? small : input->get());
            maps.push_back(
                input == scaled
                    ? identity
                    : AffineMap::get(rank, 0, scale.getMatchingIndexingMap(input).getResults(), ctx)
            );
        }
        maps.push_back(identity);

        rewriter.setInsertionPoint(matmul);
        Value init = tensor::EmptyOp::create(
            rewriter, scale.getLoc(), smallType.getShape(), smallType.getElementType()
        );
        auto moved = linalg::GenericOp::create(
            rewriter, scale.getLoc(), TypeRange{smallType}, inputs, ValueRange{init}, maps,
            SmallVector<utils::IteratorType>(rank, utils::IteratorType::parallel)
        );
        rewriter.cloneRegionBefore(scale.getRegion(), moved.getRegion(), moved.getRegion().end());

        rewriter.modifyOpInPlace(matmul, [&] {
            matmul.getDpsInputOperand(1 - large)->set(moved.getResult(0));
        });
        // The scale keeps the type of its input, so its reshapes and the matmul take the input.
        rewriter.replaceOp(scale, scaled->get());
        LLVM_DEBUG(
            llvm::dbgs() << "[MoveMatmulScaleToSmallerOperand] moved the scale of operand " << large
                         << " to operand " << 1 - large << " " << smallType << "\n"
        );
        return success();
    }
};

} // namespace

void populateMoveMatmulScaleToSmallerOperandPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns
) {
    patterns.add<MoveMatmulScaleToSmallerOperand<linalg::MatmulOp>>(ctx);
    patterns.add<MoveMatmulScaleToSmallerOperand<linalg::BatchMatmulOp>>(ctx);
}

} // namespace mlir::syna::torq
