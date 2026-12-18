// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A QDQ concat (DequantizeLinear of each input -> Concat in float -> QuantizeLinear) becomes a
// concat of one quantize per input: concat(quant(dequant_i(x_i))). Each dequant -> quant pair
// is a requantization of one i8 tensor: PreCalcI8TablePattern, later in this pass, makes it a
// table lookup, or the input itself for the same scale and zero point (also when the dequant has
// other readers, as the cell state of an LSTM that a Tanh reads too). The concat then moves i8
// data, not f32 data, and no f32 op is left for the host. A bf16 concat (--torq-convert-dtypes)
// is left as it is: the NPU runs it, and PreCalcI8TablePattern replays f32 only, so the push
// would only leave one quantize per input instead of one.

#include "torq/Conversions/LinalgToTorqHL/QuantPatternUtils.h"
#include "torq/Transforms/Linalg/Patterns.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torq-push-quantize-through-concat"

namespace mlir::syna::torq {

namespace {

// True if `op` is an elementwise generic with one input and identity maps whose body does not
// read its output.
bool isUnaryElementwiseGeneric(linalg::GenericOp op) {
    if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 || op.getNumReductionLoops() != 0)
        return false;
    for (AffineMap map : op.getIndexingMapsArray()) {
        if (!map.isIdentity())
            return false;
    }
    return op.getMatchingBlockArgument(op.getDpsInitOperand(0)).use_empty();
}

// True if `value` is the result of a dequant generic of an i8 tensor.
bool isI8Dequant(Value value) {
    auto op = value.getDefiningOp<linalg::GenericOp>();
    if (!op || !isUnaryElementwiseGeneric(op))
        return false;
    auto inType = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
    double scale;
    int32_t zp;
    return inType && inType.getElementType().isInteger(8) && matchDequantGeneric(op, scale, zp);
}

class PushQuantizeThroughConcat : public OpRewritePattern<linalg::GenericOp> {
  public:
    PushQuantizeThroughConcat(MLIRContext *context) : OpRewritePattern(context) {
        setDebugName("PushQuantizeThroughConcat");
    }

    LogicalResult
    matchAndRewrite(linalg::GenericOp quantOp, PatternRewriter &rewriter) const override {
        if (!isUnaryElementwiseGeneric(quantOp))
            return rewriter.notifyMatchFailure(quantOp, "not a unary elementwise generic");
        auto outType = dyn_cast<RankedTensorType>(quantOp.getResult(0).getType());
        if (!outType || !outType.getElementType().isInteger(8))
            return rewriter.notifyMatchFailure(quantOp, "not an i8 result");
        double scale, zp, min, max;
        if (!matchQuantGeneric(quantOp, scale, zp, min, max))
            return rewriter.notifyMatchFailure(quantOp, "not a quant generic");

        auto concat = quantOp.getDpsInputs()[0].getDefiningOp<tensor::ConcatOp>();
        if (!concat || !concat->hasOneUse())
            return rewriter.notifyMatchFailure(quantOp, "input is not a concat used only here");
        if (!concat.getResultType().getElementType().isF32())
            return rewriter.notifyMatchFailure(quantOp, "not an f32 concat");
        for (Value input : concat.getInputs()) {
            if (!isI8Dequant(input))
                return rewriter.notifyMatchFailure(quantOp, "a concat input is not an i8 dequant");
        }

        Location loc = quantOp.getLoc();
        SmallVector<Value> quantized;
        for (Value input : concat.getInputs()) {
            auto inType = cast<RankedTensorType>(input.getType());
            Value init = tensor::EmptyOp::create(
                rewriter, loc, tensor::getMixedSizes(rewriter, loc, input), outType.getElementType()
            );
            auto quant = linalg::GenericOp::create(
                rewriter, loc, TypeRange{inType.clone(outType.getElementType())}, ValueRange{input},
                ValueRange{init}, quantOp.getIndexingMapsArray(), quantOp.getIteratorTypesArray()
            );
            rewriter.cloneRegionBefore(
                quantOp.getRegion(), quant.getRegion(), quant.getRegion().end()
            );
            quantized.push_back(quant.getResult(0));
        }
        Value result = tensor::ConcatOp::create(rewriter, loc, concat.getDim(), quantized);
        LLVM_DEBUG(
            llvm::dbgs() << "[PushQuantizeThroughConcat] " << quantized.size() << " inputs\n"
        );
        rewriter.replaceOp(quantOp, result);
        return success();
    }
};

} // namespace

void populatePushQuantizeThroughConcatPatterns(MLIRContext *ctx, RewritePatternSet &patterns) {
    patterns.add<PushQuantizeThroughConcat>(ctx);
}

} // namespace mlir::syna::torq
