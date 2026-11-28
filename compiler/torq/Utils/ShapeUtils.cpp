// Copyright 2024 SYNAPTICS inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Utils/ShapeUtils.h"
#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Utils/ConversionUtils.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"

#include <cassert>
#include <vector>

#define DEBUG_TYPE "torq-shape-utils"

namespace mlir::syna::torq {

// Materializes a reshape to the exact static shape expected by the broadcast path.
// Uses expand/collapse_shape, which the quantized chain matchers peel.
static Value
reshapeValueToShape(Value input, ArrayRef<int64_t> newShape, PatternRewriter &rewriter) {
    auto type = cast<RankedTensorType>(input.getType());
    auto outType = RankedTensorType::get(newShape, type.getElementType());
    return emitValuePreservingReshape(rewriter, input.getLoc(), input, type, outType);
}

// Rebuilds scalar constants directly at the broadcasted shape to avoid creating
// a reshape+broadcast chain for simple splat inputs.
static Value materializeBroadcastedConstant(
    Value input, ArrayRef<int64_t> outputShape, PatternRewriter &rewriter
) {
    // Look through reshape/expand/collapse chains to find the underlying constant.
    for (bool changed = true; changed;) {
        changed = false;
        if (auto op = input.getDefiningOp<tensor::ReshapeOp>()) {
            input = op.getSource();
            changed = true;
        }
        else if (auto op = input.getDefiningOp<tensor::ExpandShapeOp>()) {
            input = op.getSrc();
            changed = true;
        }
        else if (auto op = input.getDefiningOp<tensor::CollapseShapeOp>()) {
            input = op.getSrc();
            changed = true;
        }
    }

    auto constOp = input.getDefiningOp<arith::ConstantOp>();
    if (!constOp) {
        return {};
    }

    auto denseAttr = dyn_cast<DenseElementsAttr>(constOp.getValue());
    if (!denseAttr || (!denseAttr.isSplat() && denseAttr.getNumElements() != 1)) {
        return {};
    }

    Attribute scalarAttr = denseAttr.getValues<Attribute>()[0];
    auto outputType = RankedTensorType::get(outputShape, denseAttr.getElementType());
    auto splatAttr = SplatElementsAttr::get(outputType, scalarAttr);
    return arith::ConstantOp::create(rewriter, input.getLoc(), splatAttr).getResult();
}

// Broadcasts size-1 dims of `input` (rank equal to `outputShape`'s, or a
// single-element tensor of rank 0/1) to `outputShape`.
static FailureOr<Value> broadcastToShape(
    linalg::LinalgOp srcOp, Value input, ArrayRef<int64_t> outputShape, PatternRewriter &rewriter
) {
    auto type = cast<RankedTensorType>(input.getType());
    MLIRContext *ctx = rewriter.getContext();
    int64_t rank = outputShape.size();

    SmallVector<AffineExpr> inputResults;
    if (type.getRank() == rank) {
        for (int64_t dim = 0; dim < rank; ++dim) {
            int64_t inputSize = type.getDimSize(dim);
            if (inputSize != outputShape[dim] && inputSize != 1)
                return failure();
            inputResults.push_back(
                inputSize == 1 && outputShape[dim] != 1 ? getAffineConstantExpr(0, ctx)
                                                        : getAffineDimExpr(dim, ctx)
            );
        }
    }
    else if (type.getNumElements() == 1 && type.getRank() <= 1) {
        if (type.getRank() == 1)
            inputResults.push_back(getAffineConstantExpr(0, ctx));
    }
    else {
        return failure();
    }
    SmallVector<AffineMap> maps = {
        AffineMap::get(rank, 0, inputResults, ctx), AffineMap::getMultiDimIdentityMap(rank, ctx)
    };

    Value init =
        tensor::EmptyOp::create(rewriter, srcOp.getLoc(), outputShape, type.getElementType());
    return linalg::GenericOp::create(
               rewriter, srcOp.getLoc(), TypeRange{init.getType()}, ValueRange{input},
               ValueRange{init}, maps,
               SmallVector<utils::IteratorType>(rank, utils::IteratorType::parallel),
               [](OpBuilder &b, Location l, ValueRange args) {
                   linalg::YieldOp::create(b, l, ValueRange{args[0]});
               }
    ).getResult(0);
}

// Reshapes `input` to `inputNewShape` (if non-empty) and broadcasts to `outputShape`,
// looking through rescale ops.
static LogicalResult broadcastInput(
    linalg::LinalgOp srcOp, Value &input, ArrayRef<int64_t> inputNewShape,
    ArrayRef<int64_t> outputShape, PatternRewriter &rewriter
) {
    ScaleInfo scaleInfo;
    Value srcInput = input;
    while (foldBackwardRescale(input, scaleInfo)) {
    }

    // Collect the rescale GenericOps between srcOp and the current input
    SmallVector<linalg::GenericOp> rescaleOps;
    while (srcInput != input) {
        auto rescaleOp = srcInput.getDefiningOp<linalg::GenericOp>();
        rescaleOps.push_back(rescaleOp);
        srcInput = rescaleOp.getInputs()[0];
    }

    auto inputShape = cast<RankedTensorType>(input.getType()).getShape();
    bool needReshape = !inputNewShape.empty() && !llvm::equal(inputNewShape, inputShape);
    SmallVector<int64_t> preShape(needReshape ? inputNewShape : inputShape);
    bool needBroadcast = !llvm::equal(preShape, outputShape);
    MLIRContext *ctx = rewriter.getContext();
    int64_t rank = outputShape.size();

    // Rescale operands keep `preShape` and read size-1 dims at index 0, so no broadcast is needed.
    SmallVector<AffineExpr> preShapeResults;
    if (preShape.size() == outputShape.size()) {
        for (int64_t d = 0; d < rank; ++d) {
            preShapeResults.push_back(
                preShape[d] == 1 && outputShape[d] != 1 ? getAffineConstantExpr(0, ctx)
                                                        : getAffineDimExpr(d, ctx)
            );
        }
    }
    AffineMap preShapeMap =
        preShapeResults.empty() ? AffineMap() : AffineMap::get(rank, 0, preShapeResults, ctx);
    AffineMap identityMap = AffineMap::getMultiDimIdentityMap(rank, ctx);

    struct ExtraOperand {
        Value value;
        AffineMap map;
        SmallVector<int64_t> shape;
    };
    SmallVector<SmallVector<ExtraOperand>> extraOperands;
    for (linalg::GenericOp rescaleOp : llvm::reverse(rescaleOps)) {
        SmallVector<ExtraOperand> operands;
        for (unsigned i = 1; i < rescaleOp.getNumDpsInputs(); ++i) {
            Value extraInput = rescaleOp.getDpsInputs()[i];
            auto extraType = dyn_cast<RankedTensorType>(extraInput.getType());
            if (!extraType) {
                operands.push_back({extraInput, AffineMap::get(rank, 0, {}, ctx), {}});
                continue;
            }
            int64_t numElements = extraType.getNumElements();
            if (numElements == ShapedType::getNumElements(outputShape)) {
                operands.push_back({extraInput, identityMap, SmallVector<int64_t>(outputShape)});
                continue;
            }
            if (preShapeMap && numElements == ShapedType::getNumElements(preShape)) {
                operands.push_back({extraInput, preShapeMap, preShape});
                continue;
            }
            if (numElements == 1) {
                SmallVector<AffineExpr> zeros(rank, getAffineConstantExpr(0, ctx));
                operands.push_back(
                    {extraInput, AffineMap::get(rank, 0, zeros, ctx), SmallVector<int64_t>(rank, 1)}
                );
                continue;
            }
            return failure();
        }
        extraOperands.push_back(std::move(operands));
    }

    // For splat constants with no intervening rescale ops, replace
    // reshape+broadcast with a single splat of the target shape.
    Value splatConst;
    if (needBroadcast && rescaleOps.empty())
        splatConst = materializeBroadcastedConstant(input, outputShape, rewriter);

    if (splatConst) {
        input = splatConst;
    }
    else {
        if (needReshape)
            input = reshapeValueToShape(input, inputNewShape, rewriter);
        if (needBroadcast) {
            auto broadcasted = broadcastToShape(srcOp, input, outputShape, rewriter);
            if (failed(broadcasted))
                return failure();
            input = *broadcasted;
        }
    }

    // Propagate the reshape+broadcast through the rescale GenericOps
    for (auto [rescaleOp, operands] : llvm::zip(llvm::reverse(rescaleOps), extraOperands)) {
        auto elementType =
            cast<RankedTensorType>(rescaleOp.getOutputs()[0].getType()).getElementType();
        auto emptyOp =
            tensor::EmptyOp::create(rewriter, rescaleOp.getLoc(), outputShape, elementType);

        SmallVector<Value> allInputs = {input};
        SmallVector<AffineMap> opIndexingMaps = {identityMap};
        for (auto &extra : operands) {
            Value extraInput = extra.value;
            auto extraType = dyn_cast<RankedTensorType>(extraInput.getType());
            if (extraType && !llvm::equal(extraType.getShape(), extra.shape)) {
                extraInput = reshapeValueToShape(extraInput, extra.shape, rewriter);
            }
            allInputs.push_back(extraInput);
            opIndexingMaps.push_back(extra.map);
        }
        opIndexingMaps.push_back(identityMap);

        linalg::GenericOp newOp = linalg::GenericOp::create(
            rewriter, rescaleOp.getLoc(), TypeRange{emptyOp.getResult().getType()},
            ValueRange{allInputs}, ValueRange{emptyOp.getResult()}, opIndexingMaps,
            SmallVector<utils::IteratorType>(rank, utils::IteratorType::parallel)
        );

        IRMapping mapping;
        rescaleOp->getRegion(0).cloneInto(&newOp.getRegion(), newOp.getRegion().begin(), mapping);

        input = newOp->getResult(0);
    }
    return success();
}

LogicalResult broadcastInputs(
    linalg::LinalgOp srcOp, SmallVectorImpl<Value> &inputs, SmallVectorImpl<AffineMap> &inputMaps,
    PatternRewriter &rewriter, BroadcastMode mode
) {
    auto outputType = dyn_cast<RankedTensorType>(srcOp->getResult(0).getType());
    if (!outputType || !outputType.hasStaticShape()) {
        return failure();
    }
    auto outputShape = outputType.getShape();
    int64_t rank = outputShape.size();
    MLIRContext *ctx = rewriter.getContext();

    SmallVector<AffineMap> indexingMaps = srcOp.getIndexingMapsArray();
    AffineMap outputMap = indexingMaps.back();
    inputMaps.assign(indexingMaps.begin(), indexingMaps.begin() + inputs.size());

    SmallVector<SmallVector<int64_t>> reshapeShapes(inputs.size());
    SmallVector<SmallVector<int64_t>> targetShapes(inputs.size());
    SmallVector<bool> needsTransform(inputs.size(), false);

    for (auto [idx, input] : llvm::enumerate(inputs)) {
        auto type = dyn_cast<RankedTensorType>(input.getType());
        if (!type || !type.hasStaticShape() || type.getRank() > rank) {
            return failure();
        }

        llvm::SmallDenseSet<unsigned> usedDims;
        for (auto expr : indexingMaps[idx].getResults()) {
            if (auto dimExpr = dyn_cast<AffineDimExpr>(expr))
                usedDims.insert(dimExpr.getPosition());
        }

        // A fully constant map makes an all-unit tensor a scalar wrapped in singleton dims.
        bool isFullyConstantMap = llvm::all_of(indexingMaps[idx].getResults(), [](AffineExpr expr) {
            return isa<AffineConstantExpr>(expr);
        });
        if (isFullyConstantMap && type.getRank() > 0) {
            if (!llvm::all_of(type.getShape(), [](int64_t dim) { return dim == 1; }))
                return failure();
            input = tensor::CollapseShapeOp::create(
                rewriter, input.getLoc(), input, ArrayRef<ReassociationIndices>{}
            );
            inputs[idx] = input;
            type = cast<RankedTensorType>(input.getType());
        }

        // Missing output dims become size 1 before the requested expansion.
        SmallVector<int64_t> reshapeShape(outputShape.begin(), outputShape.end());
        SmallVector<AffineExpr> mapResults;
        bool anyMissing = false;
        bool innermostMissing = false;
        for (int64_t p = 0; p < rank; ++p) {
            auto dimExpr = dyn_cast<AffineDimExpr>(outputMap.getResult(p));
            if (!dimExpr) {
                return failure();
            }
            bool missing = !usedDims.contains(dimExpr.getPosition());
            if (missing) {
                anyMissing = true;
                reshapeShape[p] = 1;
                innermostMissing |=
                    mode == BroadcastMode::Innermost && p == rank - 1 && outputShape[p] != 1;
            }
            bool keepConstant = mode != BroadcastMode::All && missing && outputShape[p] != 1 &&
                                (p != rank - 1 || mode == BroadcastMode::ReshapeOnly);
            mapResults.push_back(keepConstant ? getAffineConstantExpr(0, ctx) : dimExpr);
        }
        if (!anyMissing) {
            continue;
        }

        int64_t numElements = type.getNumElements();
        // Torq HL ops accept single-element rank 0/1 operands as is.
        if (mode == BroadcastMode::ReshapeOnly && numElements == 1 && type.getRank() <= 1) {
            // The input may have been collapsed to rank 0 above: drop the constant map results.
            if (type.getRank() == 0) {
                inputMaps[idx] = AffineMap::get(outputMap.getNumDims(), 0, {}, ctx);
            }
            continue;
        }
        if (numElements != ShapedType::getNumElements(reshapeShape)) {
            return failure();
        }

        SmallVector<int64_t> targetShape(reshapeShape);
        if (mode == BroadcastMode::All) {
            targetShape.assign(outputShape.begin(), outputShape.end());
        }
        else if (innermostMissing) {
            targetShape.back() = outputShape.back();
        }
        bool needsBroadcast = !llvm::equal(reshapeShape, targetShape);

        // A single-element rank 0/1 input can be broadcast directly.
        // e.g. tensor<1xi32> mapped by (d0,d1,d2,d3)->(d3) becomes
        // tensor<i32> before it is broadcast to tensor<1x1x30x1xi32>.
        bool directScalar = needsBroadcast && numElements == 1 && type.getRank() <= 1;
        if (directScalar) {
            if (type.getRank() > 0) {
                input = tensor::CollapseShapeOp::create(
                    rewriter, input.getLoc(), input, ArrayRef<ReassociationIndices>{}
                );
                inputs[idx] = input;
                type = cast<RankedTensorType>(input.getType());
            }
            reshapeShape.clear();
        }

        bool needsReshape = !directScalar && !llvm::equal(reshapeShape, type.getShape());
        if (!needsReshape && !needsBroadcast &&
            indexingMaps[idx] == AffineMap::get(outputMap.getNumDims(), 0, mapResults, ctx)) {
            continue;
        }

        reshapeShapes[idx] = std::move(reshapeShape);
        targetShapes[idx] = std::move(targetShape);
        inputMaps[idx] = AffineMap::get(outputMap.getNumDims(), 0, mapResults, ctx);
        needsTransform[idx] = true;

        LLVM_DEBUG({
            llvm::dbgs() << "broadcastInputs: input " << idx << " reshape=[";
            llvm::interleaveComma(reshapeShapes[idx], llvm::dbgs());
            llvm::dbgs() << "] target=[";
            llvm::interleaveComma(targetShapes[idx], llvm::dbgs());
            llvm::dbgs() << "]\n";
        });
    }

    for (auto [idx, input] : llvm::enumerate(inputs)) {
        if (needsTransform[idx] &&
            failed(broadcastInput(srcOp, input, reshapeShapes[idx], targetShapes[idx], rewriter))) {
            return failure();
        }
    }

    return success();
}

SmallVector<mlir::Value> collectDynamicShapes(mlir::Region &region) {
    SmallVector<Value> dynamic;

    region.walk([&](Operation *op) {
        for (Value result : op->getResults()) {
            if (auto tensorType = mlir::dyn_cast<TensorType>(result.getType())) {
                if (!tensorType.hasStaticShape()) {
                    dynamic.push_back(result);
                }
            }
        }

        // TODO(SF): Do we also need to do this?
        // for (Region &region : op->getRegions()) {
        //     for (Block &block : region.getBlocks()) {
        //         for (BlockArgument arg : block.getArguments()) {
        //             if (auto tensorType = mlir::dyn_cast<TensorType>(arg.getType())) {
        //                 if (!tensorType.hasStaticShape()) {
        //                     dynamic.push_back(arg);
        //                 }
        //             }
        //         }
        //     }
        // }
    });

    return dynamic;
}

bool hasReachableDynamicShape(mlir::Value val, mlir::Operation *scopeOp) {
    SmallVector<Value> worklist;
    DenseSet<Value> visited;

    worklist.push_back(val);
    visited.insert(val);

    while (!worklist.empty()) {
        Value currentVal = worklist.pop_back_val();
        for (Operation *userOp : currentVal.getUsers()) {
            if (!scopeOp->isAncestor(userOp)) {
                continue;
            }

            for (Value result : userOp->getResults()) {
                if (auto tensorType = mlir::dyn_cast<TensorType>(result.getType())) {
                    if (!tensorType.hasStaticShape()) {
                        if (auto extractSliceOp = mlir::dyn_cast<tensor::ExtractSliceOp>(userOp)) {
                            if (llvm::is_contained(extractSliceOp.getSizes(), currentVal)) {
                                return true;
                            }
                        }
                        else {
                            return true;
                        }
                    }
                }
            }

            for (Value result : userOp->getResults()) {
                if (result.getType().isIntOrIndexOrFloat()) {
                    if (visited.insert(result).second) {
                        worklist.push_back(result);
                    }
                }
            }
        }
    }

    return false;
}

bool checkIdentityLikeMaps(linalg::GenericOp op) {
    for (auto [operandIdx, map] : llvm::enumerate(op.getIndexingMapsArray())) {
        if (map.isIdentity())
            continue;
        for (auto [idx, result] : llvm::enumerate(map.getResults())) {
            if (auto dim = dyn_cast<AffineDimExpr>(result)) {
                if (dim.getPosition() != idx)
                    return false;
            }
            else if (auto constExpr = dyn_cast<AffineConstantExpr>(result)) {
                if (constExpr.getValue() != 0)
                    return false;
                auto operandType = op.getOperand(operandIdx).getType();
                if (auto shapedType = dyn_cast<ShapedType>(operandType))
                    if (shapedType.getDimSize(idx) != 1)
                        return false;
            }
            else {
                return false;
            }
        }
    }
    return true;
}

namespace {

/// Non-unit dims of `shape`, in order (at least one entry, so an all-unit
/// shape reduces to [1]).
SmallVector<int64_t> reducedShape(ArrayRef<int64_t> shape) {
    SmallVector<int64_t> reduced;
    for (auto dim : shape)
        if (dim != 1)
            reduced.push_back(dim);
    if (reduced.empty())
        reduced.push_back(1);
    return reduced;
}

} // namespace

Value emitValuePreservingReshape(
    PatternRewriter &rewriter, Location loc, Value src, RankedTensorType srcTy,
    RankedTensorType dstTy
) {
    if (srcTy == dstTy)
        return src;
    if (auto direct = getReassociationIndicesForReshape(srcTy, dstTy)) {
        if (dstTy.getRank() < srcTy.getRank())
            return tensor::CollapseShapeOp::create(rewriter, loc, dstTy, src, *direct);
        return tensor::ExpandShapeOp::create(rewriter, loc, dstTy, src, *direct);
    }

    // Mid-shape: collapse to a common intermediate, then expand.
    int64_t numel = 1;
    for (auto dim : srcTy.getShape())
        numel *= dim;
    auto srcReduced = reducedShape(srcTy.getShape());
    auto dstReduced = reducedShape(dstTy.getShape());
    SmallVector<int64_t> midShape =
        (srcReduced == dstReduced) ? srcReduced : SmallVector<int64_t>{numel};
    auto midTy = RankedTensorType::get(midShape, srcTy.getElementType());
    auto collapseAssoc = getReassociationIndicesForCollapse(srcTy.getShape(), midShape);
    auto expandAssoc = getReassociationIndicesForCollapse(dstTy.getShape(), midShape);
    // Static same-numel shapes always admit both reassociations.
    assert(collapseAssoc && expandAssoc && "expected valid reassociations");
    Value mid = tensor::CollapseShapeOp::create(rewriter, loc, midTy, src, *collapseAssoc);
    return tensor::ExpandShapeOp::create(rewriter, loc, dstTy, mid, *expandAssoc);
}

LogicalResult splitKeepdimsOutputMap(
    AffineMap outMap, RankedTensorType outType, SmallVector<int64_t> &keptPos,
    SmallVector<AffineExpr> &keptExprs
) {
    for (int64_t i = 0; i < (int64_t)outMap.getNumResults(); ++i) {
        AffineExpr e = outMap.getResult(i);
        if (auto c = dyn_cast<AffineConstantExpr>(e)) {
            if (c.getValue() != 0 || outType.getDimSize(i) != 1)
                return failure();
        }
        else if (isa<AffineDimExpr>(e)) {
            keptPos.push_back(i);
            keptExprs.push_back(e);
        }
        else {
            return failure();
        }
    }
    if (keptExprs.empty() || (int64_t)keptExprs.size() == outType.getRank())
        return failure();
    return success();
}

SmallVector<ReassociationIndices> keepdimsReassociation(ArrayRef<int64_t> keptPos, int64_t rank) {
    SmallVector<ReassociationIndices> reassoc(keptPos.size());
    int64_t g = -1;
    for (int64_t i = 0; i < rank; ++i) {
        if (llvm::is_contained(keptPos, i))
            ++g;
        reassoc[g < 0 ? 0 : g].push_back(i);
    }
    return reassoc;
}

} // namespace mlir::syna::torq
