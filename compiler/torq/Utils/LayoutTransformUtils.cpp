// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Utils/LayoutTransformUtils.h"

#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/TorqUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"

namespace mlir::syna::torq {

//===----------------------------------------------------------------------===//
// Permutation Utilities
//===----------------------------------------------------------------------===//

SmallVector<int64_t> nhwcToNchwShape(ArrayRef<int64_t> shape) {
    auto size = shape.size();
    if (size == 4)
        return SmallVector<int64_t>{shape[0], shape[3], shape[1], shape[2]};
    if (size == 3)
        return SmallVector<int64_t>{shape[2], shape[0], shape[1]};
    return SmallVector<int64_t>(shape.begin(), shape.end());
}

SmallVector<int64_t> adaptPermToRank(ArrayRef<int64_t> perm4D, int64_t rank) {
    assert(perm4D.size() == 4 && "expected 4D permutation");
    int64_t nLeading = rank - 3;
    SmallVector<int64_t> result;
    for (int64_t i = 0; i < nLeading; ++i)
        result.push_back(i);
    for (int64_t i = 1; i < 4; ++i)
        result.push_back(perm4D[i] - 1 + nLeading);
    return result;
}

bool isLayoutConversionTranspose(linalg::TransposeOp transposeOp) {
    auto perm = transposeOp.getPermutation();
    return isNchwToNhwcTranspose(perm) || isNhwcToNchwTranspose(perm);
}

//===----------------------------------------------------------------------===//
// Tensor Utilities
//===----------------------------------------------------------------------===//

Value createZeroFilledTensor(
    OpBuilder &rewriter, Location loc, ArrayRef<int64_t> shape, Type elemType
) {
    Value zero = arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(elemType));
    auto init = tensor::EmptyOp::create(rewriter, loc, shape, elemType);
    return linalg::FillOp::create(rewriter, loc, ValueRange{zero}, ValueRange{init}).getResult(0);
}

Value createMinFilledTensor(
    OpBuilder &rewriter, Location loc, ArrayRef<int64_t> shape, Type elemType
) {
    TypedAttr attr;
    if (auto floatTy = dyn_cast<FloatType>(elemType)) {
        llvm::APFloat minFloat =
            llvm::APFloat::getInf(floatTy.getFloatSemantics(), /*isNegative=*/true);
        attr = FloatAttr::get(floatTy, minFloat);
    }
    else if (auto intTy = dyn_cast<IntegerType>(elemType)) {
        llvm::APInt minInt = intTy.isUnsignedInteger()
                                 ? llvm::APInt::getMinValue(intTy.getWidth())
                                 : llvm::APInt::getSignedMinValue(intTy.getWidth());
        attr = rewriter.getIntegerAttr(intTy, minInt);
    }
    else {
        llvm_unreachable("unsupported element type for min constant");
    }
    auto minConst = arith::ConstantOp::create(rewriter, loc, attr).getResult();
    auto init = tensor::EmptyOp::create(rewriter, loc, shape, elemType);
    return linalg::FillOp::create(rewriter, loc, ValueRange{minConst}, ValueRange{init})
        .getResult(0);
}

Value rebuildGenericWithNewLayout(
    OpBuilder &rewriter, linalg::GenericOp origOp, ValueRange newInputs, Value newOutputInit,
    ArrayRef<AffineMap> newMaps, ArrayRef<int64_t> oldLoopToNewLoop
) {
    Location loc = origOp.getLoc();
    Type newOutType = cast<RankedTensorType>(newOutputInit.getType());
    assert(
        (oldLoopToNewLoop.empty() || oldLoopToNewLoop.size() == origOp.getNumLoops()) &&
        "loop permutation must cover the generic's iteration domain"
    );
    assert(
        llvm::all_of(
            oldLoopToNewLoop, [&](int64_t dim) { return dim >= 0 && dim < origOp.getNumLoops(); }
        ) &&
        "loop permutation contains an invalid dimension"
    );

    auto newOp = linalg::GenericOp::create(
        rewriter, loc, TypeRange{newOutType}, newInputs, ValueRange{newOutputInit}, newMaps,
        origOp.getIteratorTypesArray(),
        [&](OpBuilder &b, Location bLoc, ValueRange bbArgs) {
            // Clone body: map old block args → new block args, then clone ops.
            IRMapping mapping;
            Block *origBlock = origOp.getBody();
            for (auto [oldArg, newArg] : llvm::zip(origBlock->getArguments(), bbArgs))
                mapping.map(oldArg, newArg);
            for (auto &bodyOp : origBlock->without_terminator()) {
                if (auto index = dyn_cast<linalg::IndexOp>(bodyOp);
                    index && !oldLoopToNewLoop.empty()) {
                    // Index queries name loops, not tensor axes. Rewriting
                    // indexing maps alone does not update their meaning.
                    auto remapped = linalg::IndexOp::create(
                        b, index.getLoc(), oldLoopToNewLoop[index.getDim()]
                    );
                    mapping.map(index.getResult(), remapped.getResult());
                }
                else {
                    b.clone(bodyOp, mapping);
                }
            }
            auto *yield = origBlock->getTerminator();
            SmallVector<Value> yieldVals;
            for (auto v : cast<linalg::YieldOp>(yield).getValues())
                yieldVals.push_back(mapping.lookupOrDefault(v));
            linalg::YieldOp::create(b, yield->getLoc(), yieldVals);
        }
    );
    return newOp.getResult(0);
}

//===----------------------------------------------------------------------===//
// SpaceToDepth Utility
//===----------------------------------------------------------------------===//

Value getSpaceToDepth(Value input, int64_t bH, int64_t bW, PatternRewriter &rewriter) {
    auto loc = input.getLoc();
    auto inputType = cast<RankedTensorType>(input.getType());
    auto elemType = inputType.getElementType();
    auto shape = inputType.getShape();
    assert(shape.size() == 4 && "getSpaceToDepth expects a 4-D tensor");

    int64_t n = shape[0], c = shape[1], h = shape[2], w = shape[3];
    assert(h % bH == 0 && w % bW == 0 && "spatial dims must be divisible by block");

    // Step 1: expand [n, c, h, w] -> [n, c, h/bH, bH, w/bW, bW]
    SmallVector<int64_t> expandedShape = {n, c, h / bH, bH, w / bW, bW};
    auto expandedType = RankedTensorType::get(expandedShape, elemType);
    Value expanded = tensor::ExpandShapeOp::create(
        rewriter, loc, expandedType, input, ArrayRef<ReassociationIndices>{{0}, {1}, {2, 3}, {4, 5}}
    );

    // Step 2: transpose [n, c, h/bH, bH, w/bW, bW]
    //                -> [n, c, bH, bW, h/bH, w/bW]  (perm: 0,1,3,5,2,4)
    // Channel packing order after collapse: c * bH * bW + bh * bW + bw
    SmallVector<int64_t> transpShape = {n, c, bH, bW, h / bH, w / bW};
    Value transpInit =
        tensor::EmptyOp::create(rewriter, loc, ArrayRef<int64_t>(transpShape), elemType);
    Value transposed = linalg::TransposeOp::create(
                           rewriter, loc, expanded, transpInit, ArrayRef<int64_t>{0, 1, 3, 5, 2, 4}
    )
                           ->getResult(0);

    // Step 3: collapse [n, c, bH, bW, h/bH, w/bW] -> [n, c*bH*bW, h/bH, w/bW]
    auto outType = RankedTensorType::get({n, c * bH * bW, h / bH, w / bW}, elemType);
    Value out = tensor::CollapseShapeOp::create(
        rewriter, loc, outType, transposed, ArrayRef<ReassociationIndices>{{0}, {1, 2, 3}, {4}, {5}}
    );

    return out;
}

Value weights_pad_with_zero(
    PatternRewriter &rewriter, Location loc, Value weights, int padDim, int padDimAlignment
) {
    auto wtRankedTy = dyn_cast<RankedTensorType>(weights.getType());
    SmallVector<int64_t> shape(wtRankedTy.getShape());
    const int rank = shape.size();
    assert(padDim < rank && "weight pad with zero: padDim exceeds rank\n");
    int paddedDimSize = align_ceil(shape[padDim], padDimAlignment);
    if (paddedDimSize == shape[padDim]) {
        return weights;
    }

    SmallVector<OpFoldResult> sizes = getAsIndexOpFoldResult(rewriter.getContext(), shape);
    auto paddedShape = shape;
    paddedShape[padDim] = paddedDimSize;
    SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
    Value paddedEmpty =
        tensor::EmptyOp::create(rewriter, loc, paddedShape, wtRankedTy.getElementType());
    auto zeroAttr = rewriter.getZeroAttr(wtRankedTy.getElementType());
    Value zeroVal = arith::ConstantOp::create(rewriter, loc, wtRankedTy.getElementType(), zeroAttr);
    paddedEmpty = linalg::FillOp::create(rewriter, loc, zeroVal, paddedEmpty).getResult(0);
    SmallVector<OpFoldResult> insOff(rank, rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> insSz = sizes;
    auto res =
        tensor::InsertSliceOp::create(rewriter, loc, weights, paddedEmpty, insOff, insSz, strides);
    return res.getResult();
}

} // namespace mlir::syna::torq
