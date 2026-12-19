// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "torq/Conversions/LinalgToTorqHL/MatchingFunctions.h"
#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Utils/ComputeConstants.h"
#include "torq/Utils/ShapeUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torq-optimize-elementwise-binary-op-pattern"

namespace mlir::syna::torq {

// Canonicalize tensor-output constant linalg.generic into linalg.fill so it can
// be lowered by downstream fill conversion patterns.
class GenericConstantToFillPattern : public OpRewritePattern<linalg::GenericOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(linalg::GenericOp srcOp, PatternRewriter &rewriter) const override {
        if (std::optional<Value> fillValue = isaFillOpInterface(srcOp)) {
            // Always use the detected fill value, regardless of pattern
            rewriter.replaceOpWithNewOp<linalg::FillOp>(srcOp, *fillValue, srcOp.getDpsInits()[0]);
            return success();
        }
        return failure();
    }
};

// elementwise binary ops with 2 inputs

// x + 0 and x - 0 are x. On floats this deliberately ignores the sign of zero: IEEE gives
// -0.0 + 0.0 = +0.0, the fold keeps -0.0.
class FoldAddZeroSplatPattern : public OpRewritePattern<linalg::GenericOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(linalg::GenericOp srcOp, PatternRewriter &rewriter) const override {
        if (srcOp.getNumDpsInputs() != 2 || srcOp.getNumDpsInits() != 1 ||
            srcOp.getNumLoops() != srcOp.getNumParallelLoops()) {
            return failure();
        }
        Block *body = srcOp.getBody();
        if (body->getOperations().size() != 2) {
            return failure();
        }
        Operation *op = &body->front();
        if (!isa<arith::AddIOp, arith::SubIOp, arith::AddFOp, arith::SubFOp>(op) ||
            body->getTerminator()->getOperand(0) != op->getResult(0)) {
            return failure();
        }
        for (unsigned zeroIdx = 0; zeroIdx < 2; ++zeroIdx) {
            // only the subtrahend may be the zero
            if (isa<arith::SubIOp, arith::SubFOp>(op) && zeroIdx == 0) {
                continue;
            }
            if (op->getOperand(zeroIdx) != body->getArgument(zeroIdx) ||
                op->getOperand(1 - zeroIdx) != body->getArgument(1 - zeroIdx)) {
                continue;
            }
            auto zeroAttr = returnDenseElementAttr(srcOp.getDpsInputs()[zeroIdx]);
            if (!zeroAttr || !zeroAttr.isSplat()) {
                continue;
            }
            bool isZero = zeroAttr.getElementType().isInteger()
                              ? zeroAttr.getSplatValue<APInt>().isZero()
                              : zeroAttr.getSplatValue<APFloat>().isZero();
            if (!isZero) {
                continue;
            }
            OpOperand *other = srcOp.getDpsInputOperand(1 - zeroIdx);
            Value result = srcOp->getResult(0);
            if (other->get().getType() != result.getType() ||
                srcOp.getMatchingIndexingMap(other) !=
                    srcOp.getMatchingIndexingMap(srcOp.getDpsInitOperand(0))) {
                continue;
            }
            // Keep zero bias adds attached to contractions so conv/matmul fusion can extract them.
            Operation *producer = other->get().getDefiningOp();
            auto producerLinalg = dyn_cast_if_present<linalg::LinalgOp>(producer);
            if (producer &&
                (isa<linalg::ConvolutionOpInterface>(producer) ||
                 (producerLinalg && linalg::isaContractionOpInterface(producerLinalg)))) {
                continue;
            }
            rewriter.replaceOp(srcOp, other->get());
            return success();
        }
        return failure();
    }
};

class RewriteIfScalarConstantPattern : public OpRewritePattern<linalg::GenericOp> {
  public:
    using OpRewritePattern::OpRewritePattern;
    // Rewrites a multi dimensional scalar value passed to a linalg genericOp as single dim scalar
    // Ex: tensor<1x1x1xbf16> -> tensor<1xbf16>
    // A splat constant holds one value too, so it is rewritten the same way and never broadcast:
    // Ex: dense<0> : tensor<1x32x1x1xi32> -> dense<0> : tensor<1xi32>
    // While doing this any linalg iteration map has to be changed. Since the input is multi
    // dimensional with 1x1x1 or similar shape the indexing map will have affine dim expressions
    // like (d0, d1, d2) -> (d0, d1, d2) or (d0, d1, d2) -> (d0, d1, 0) etc. After the rewrite the
    // indexing map has to be changed to (d0, d1, d2) -> (0)
    LogicalResult rewriteIfScalarConstant(
        linalg::GenericOp gOp, OpOperand &operand, bool allowSplat, PatternRewriter &rewriter
    ) const {
        auto denseAttr = returnDenseElementAttr(operand.get());
        if (!denseAttr ||
            (denseAttr.getNumElements() != 1 && !(allowSplat && denseAttr.isSplat())) ||
            (denseAttr.getType().getRank() == 1 && denseAttr.getNumElements() == 1)) {
            return failure();
        }

        auto iteratorTypes = gOp.getIteratorTypesArray();
        if (!llvm::all_of(iteratorTypes, [](utils::IteratorType iter) {
                return iter == utils::IteratorType::parallel;
            })) {
            return failure();
        }
        ShapedType type = cast<ShapedType>(operand.get().getType());

        auto elementType = type.getElementType();
        auto newType = RankedTensorType::get({1}, elementType);
        auto loc = operand.get().getLoc();
        auto newConst = arith::ConstantOp::create(
            rewriter, loc, newType,
            DenseElementsAttr::get(newType, denseAttr.getSplatValue<Attribute>())
        );

        auto opIdx = operand.getOperandNumber();
        auto itrMap = gOp.getIndexingMapsArray();
        SmallVector<AffineMap> newIndexingMaps;
        newIndexingMaps.reserve(itrMap.size());

        for (auto [i, map] : llvm::enumerate(itrMap)) {
            if (i == opIdx) {
                auto newMap = AffineMap::get(
                    map.getNumDims(), map.getNumSymbols(), {rewriter.getAffineConstantExpr(0)},
                    rewriter.getContext()
                );
                newIndexingMaps.push_back(newMap);
            }
            else {
                newIndexingMaps.push_back(map);
            }
        }

        rewriter.modifyOpInPlace(gOp, [&]() {
            gOp.setOperand(opIdx, newConst);
            gOp.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(newIndexingMaps));
        });

        return success();
    }

    LogicalResult
    matchAndRewrite(linalg::GenericOp srcOp, PatternRewriter &rewriter) const override {
        // If the generic op matches a broadcast then don't do anything because the broadcast
        // pattern will handle the scalar constant and we don't want to interfere with that
        if (linalg::isaBroadcastOpInterface(srcOp)) {
            return failure();
        }

        // Only handle elementwise binary ops for now, we can add more ops later if needed
        // Other ops (e.g. dequantization) may rely on the shape of their splat operands.
        bool allowSplat = getElementwiseBinaryOp(srcOp, true) != nullptr;
        bool changed = false;
        for (auto operand : srcOp.getDpsInputOperands()) {
            if (succeeded(rewriteIfScalarConstant(srcOp, *operand, allowSplat, rewriter))) {
                changed = true;
            }
        }
        if (changed) {
            return success();
        }
        return failure();
    }
};

class BroadcastElementwiseBinaryOpPattern : public OpRewritePattern<linalg::GenericOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    static bool isConstScalar(Value input) {
        auto denseAttr = returnDenseElementAttr(input);
        if (isa_and_nonnull<arith::ConstantOp>(input.getDefiningOp()) && denseAttr &&
            denseAttr.getNumElements() == 1) {
            return true;
        }
        return false;
    }

    // `source`, when given, is set to the constant that the rescales were traced to, if any.
    static bool isConstScalarFromRecursiveRescale(const Value &v, Value *source = nullptr) {
        Value input = v;
        ScaleInfo scaleInfo;

        // if input is from tensor.expandshape, assign input to expandop's input
        if (auto expandOp = dyn_cast<tensor::ExpandShapeOp>(input.getDefiningOp())) {
            input = expandOp.getSrc();
        }

        bool foldedRescale = false;
        while (foldBackwardRescale(input, scaleInfo)) {
            foldedRescale = true;
        }

        // If foldBackwardRescale traced through rescale(s) to a scalar constant, done.
        if (foldedRescale) {
            if (auto constOp = dyn_cast_if_present<arith::ConstantOp>(input.getDefiningOp())) {
                auto tensorType = dyn_cast<RankedTensorType>(input.getType());
                if (tensorType && tensorType.getNumElements() == 1) {
                    if (source)
                        *source = input;
                    return true;
                }
            }
        }

        linalg::GenericOp rescaleOp = input.getDefiningOp<linalg::GenericOp>();

        if (!rescaleOp) {
            LLVM_DEBUG({ llvm::errs() << "Value input definingOp is not linalg.generic op\n"; });
            return false;
        }

        auto yieldOp = dyn_cast<linalg::YieldOp>(rescaleOp.getBody()->getTerminator());
        if (!yieldOp) {
            LLVM_DEBUG({ llvm::errs() << "There is no yield in linalg.generic body\n"; });
            return false;
        }

        auto yieldValues = yieldOp.getValues();
        if (yieldValues.size() != 1) {
            LLVM_DEBUG({ llvm::errs() << "Linalg.yield operand is not 1 \n"; });
            return false;
        }

        tosa::ApplyScaleOp applyScaleOp = yieldValues[0].getDefiningOp<tosa::ApplyScaleOp>();
        if (!applyScaleOp) {
            LLVM_DEBUG({ llvm::errs() << "apply scale op does not exist\n"; });
            return false;
        }

        Value value = applyScaleOp.getValue();
        if (!value) {
            LLVM_DEBUG({ llvm::errs() << "applyScaleOp cannot get value\n"; });
            return false;
        }

        if (auto constOp = dyn_cast_if_present<arith::ConstantOp>(value.getDefiningOp())) {
            int32_t data = 0;
            if (getIntegerConstantValue(constOp, &data))
                return true;
        }

        LLVM_DEBUG({ llvm::errs() << "apply_scale value is not from a scalar constant\n"; });
        return false;
    }

    LogicalResult
    matchAndRewrite(linalg::GenericOp srcOp, PatternRewriter &rewriter) const override {

        if (srcOp->getAttrOfType<BoolAttr>("broadcasted")) {
            return failure();
        }

        if (srcOp.getInputs().empty() || srcOp.getInputs().size() > 2) {
            return rewriter.notifyMatchFailure(
                srcOp, "elementwise binary op pattern expects generic op with 2 (or 1) inputs\n"
            );
        }

        if (srcOp.getNumResults() != 1) {
            return rewriter.notifyMatchFailure(
                srcOp, "elementwise binary op pattern expects generic op with 1 output\n"
            );
        }

        auto resultType = dyn_cast<RankedTensorType>(srcOp.getResultTypes().front());
        if (!resultType) {
            return rewriter.notifyMatchFailure(
                srcOp, "elementwise binary op pattern expects ranked tensor result type\n"
            );
        }
        auto resultElemType = resultType.getElementType();
        if (resultElemType.isF64()) {
            return rewriter.notifyMatchFailure(
                srcOp, "elementwise binary op pattern does not support f64\n"
            );
        }

        auto srcOpSize = srcOp.getNumDpsInputs();
        if (srcOpSize == 1) {
            return failure();
        }

        SmallVector<Value> inputs(srcOp.getInputs().begin(), srcOp.getInputs().end());
        Value &input1 = inputs[0];
        Value &input2 = inputs[1];

        auto input1Type = dyn_cast<RankedTensorType>(input1.getType());
        if (!input1Type) {
            return rewriter.notifyMatchFailure(
                srcOp, "elementwise binary op pattern expects ranked tensor input1 type\n"
            );
        }
        auto input2Type = dyn_cast<RankedTensorType>(input2.getType());
        if (!input2Type) {
            return rewriter.notifyMatchFailure(
                srcOp, "elementwise binary op pattern expects ranked tensor input2 type\n"
            );
        }

        if (input1Type == resultType && input2Type == resultType) {
            return failure();
        }

        Operation *eleOp = getElementwiseBinaryOp(srcOp, true);
        if (arith::ShRSIOp shrsiOp1; isRoundingRightShiftOp(srcOp, shrsiOp1)) {
            eleOp = shrsiOp1;
        }
        if (!eleOp) {
            return rewriter.notifyMatchFailure(srcOp, "not an elementwise binary op\n");
        }

        // Logical-not is a unary XOrIOp against a constant; broadcasting its (single)
        // tensor operand is pointless and would break the lowering of logical not
        if (std::string failReason; isLogicNotOp(eleOp, failReason)) {
            return rewriter.notifyMatchFailure(
                srcOp, "unary XOrIOp(logical not) op can't be considered as binary op"
            );
        }

        // By default explicitly broadcast only the innermost dimension since in most cases
        // the HW is not able to do that efficiently
        BroadcastMode mode = BroadcastMode::Innermost;
        if (isa<arith::CmpIOp, arith::CmpFOp, arith::MinSIOp, arith::MaxSIOp, arith::MinUIOp,
                arith::MaxUIOp, arith::MinimumFOp, arith::MaximumFOp, arith::MinNumFOp,
                arith::MaxNumFOp, arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp>(eleOp)) {
            // For these ops the HW doesn't support different strides between inputs
            // (required for implicit broadcast) so we need explicit broadcast on all dimensions
            mode = BroadcastMode::All;
        }
        if (isa<arith::MulIOp, arith::MulFOp>(eleOp)) {
            if (input1Type.getNumElements() == 1 || input2Type.getNumElements() == 1) {
                return rewriter.notifyMatchFailure(srcOp, "scalar broadcast handled in mul op\n");
            }
            mode = BroadcastMode::ReshapeOnly;
        }
        if (isa<arith::AddIOp, arith::AddFOp, arith::SubIOp, arith::SubFOp>(eleOp) &&
            (isConstScalar(input1) || isConstScalar(input2))) {
            return rewriter.notifyMatchFailure(srcOp, "scalar const broadcast handled in add op\n");
        }

        // TODO: add more recursive scalar input processing for elementwise binary ops
        // right now we only handle add/sub with recurive scalar input processing
        if (isa<arith::AddIOp, arith::SubIOp>(eleOp)) {
            // Visit both input operands and look for a scalar constant hidden behind a rescale
            for (OpOperand *operand : srcOp.getDpsInputOperands()) {
                Value source;
                if (!isConstScalarFromRecursiveRescale(operand->get(), &source))
                    continue;
                // The fused quantized add folds the rescales of an 8 or 16-bit constant into its
                // weights, but rejects a wider one, e.g. an i32 constant shifted and rescaled by
                // the TFLite converter, and only matches when a rescale follows the add. The
                // plain add then needs it as a constant: compute it.
                Value result = srcOp->getResult(0);
                if (source &&
                    (cast<RankedTensorType>(source.getType()).getElementTypeBitWidth() > 16 ||
                     !foldForwardScaleClamp(result, 1, 12, 12, true))) {
                    auto computed = computeArithConst(operand->get());
                    if (succeeded(computed)) {
                        auto type = cast<RankedTensorType>(operand->get().getType());
                        if (auto attr = returnDenseElementAttr(*computed)) {
                            auto constOp = arith::ConstantOp::create(
                                rewriter, srcOp.getLoc(), type, attr.reshape(type)
                            );
                            rewriter.modifyOpInPlace(srcOp, [&]() { operand->set(constOp); });
                            return success();
                        }
                    }
                }
                return rewriter.notifyMatchFailure(
                    srcOp, "one of input or both input is recurive scalar, no need broadcast\n"
                );
            }
        }

        SmallVector<AffineMap> inputMaps;
        if (failed(broadcastInputs(srcOp, inputs, inputMaps, rewriter, mode))) {
            return rewriter.notifyMatchFailure(
                srcOp, "failed to broadcast inputs for elementwise binary op\n"
            );
        }

        SmallVector<AffineMap> newIndexingMaps(inputMaps);
        newIndexingMaps.push_back(srcOp.getMatchingIndexingMap(srcOp.getDpsInitOperand(0)));

        // update the inputs and related attr of srcOp
        rewriter.modifyOpInPlace(srcOp, [&]() {
            for (auto it : llvm::enumerate(inputs)) {
                srcOp->setOperand(it.index(), it.value());
            }
            srcOp.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(newIndexingMaps));
        });

        srcOp->setAttr("broadcasted", BoolAttr::get(srcOp->getContext(), true));

        return success();
    }
};

void populateOptimizeElementwiseBinaryOpPatterns(
    MLIRContext *context, RewritePatternSet &patterns
) {
    patterns.add<FoldAddZeroSplatPattern>(context);
    patterns.add<RewriteIfScalarConstantPattern>(context);
    patterns.add<GenericConstantToFillPattern>(context);
}

void populateBroadcastElementwiseBinaryOpPatterns(
    MLIRContext *context, RewritePatternSet &patterns
) {
    patterns.add<BroadcastElementwiseBinaryOpPattern>(context);
}

} // namespace mlir::syna::torq
