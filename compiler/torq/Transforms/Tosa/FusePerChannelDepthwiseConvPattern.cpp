// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Re-fuses the per-channel decomposition of a depthwise convolution that the
// TFLite->TOSA importer emits back into a single tosa.depthwise_conv2d.
//
// Converter 2026.2.0 lowers grouped Conv2D with one group per channel (as in
// ConvNeXt) into C single-channel tosa.conv2d ops, each reading one channel of
// the input/weight/bias through tosa.slice, followed by a per-channel tosa.rescale, and a final
// tosa.concat that recombines the C single-channel outputs. For a large C (e.g.
// 768) this is ~5C convs/slices/rescales plus a C-way concat -- a huge IR that
// makes every downstream pass (TOSA lowering, canonicalization, the dispatch
// IPO fixed-point loop, tiling) scale super-linearly. A single native
// tosa.depthwise_conv2d compiles in a fraction of a second instead. Converters
// that import this grouped convolution directly as a depthwise op need no rewrite.
//
// The rewrite is conservative: it only fires when every channel matches the
// exact structure (identical conv params, contiguous unit-channel slices of the
// same base tensors, a constant weight, consistent rescale zero points) and each
// intermediate op has no users other than the ones being removed.

#include "Patterns.h"

#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>

namespace mlir::syna::torq {

namespace {

// Read a !tosa.shape value (produced by tosa.const_shape) into an int64 vector.
static bool getShapeValues(Value shape, SmallVector<int64_t> &out) {
    auto constShape = shape.getDefiningOp<tosa::ConstShapeOp>();
    if (!constShape)
        return false;
    auto attr = constShape.getValues();
    out.clear();
    for (auto v : attr.getValues<int64_t>())
        out.push_back(v);
    return true;
}

// Verify `sliceVal` is a tosa.slice of a rank-`rank` base tensor that extracts the
// unit extent at position `index` along `channelDim` (full extent on all other
// dims). On success sets `base` to the sliced tensor.
static bool isUnitChannelSlice(Value sliceVal, int64_t index, int64_t channelDim, Value &base) {
    auto slice = sliceVal.getDefiningOp<tosa::SliceOp>();
    if (!slice)
        return false;
    base = slice.getInput1();
    auto baseType = dyn_cast<RankedTensorType>(base.getType());
    if (!baseType)
        return false;
    int64_t rank = baseType.getRank();
    SmallVector<int64_t> offset, size;
    if (!getShapeValues(slice.getStart(), offset) || !getShapeValues(slice.getSize(), size))
        return false;
    if (offset.size() != rank || size.size() != rank)
        return false;
    for (int64_t d = 0; d < rank; ++d) {
        int64_t expectedSize = (d == channelDim) ? 1 : baseType.getDimSize(d);
        int64_t expectedOffset = (d == channelDim) ? index : 0;
        if (size[d] != expectedSize || offset[d] != expectedOffset)
            return false;
    }
    return true;
}

// True when `op` has no uses outside `user`.
static bool onlyUsedBy(Operation *op, Operation *user) {
    return llvm::all_of(op->getUsers(), [user](Operation *candidate) { return candidate == user; });
}

struct FusePerChannelDepthwiseConvPattern : public OpRewritePattern<tosa::ConcatOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(tosa::ConcatOp concat, PatternRewriter &rewriter) const override {
        auto outType = dyn_cast<RankedTensorType>(concat.getResult().getType());
        if (!outType || outType.getRank() != 4)
            return failure();
        // Concatenate along the channel (last) axis.
        if (concat.getAxis() != 3)
            return failure();

        auto inputs = concat.getInput1();
        int64_t channels = inputs.size();
        // A genuine per-channel decomposition has more than one channel.
        if (channels < 2)
            return failure();

        // Per-channel conv params that must be identical across all channels.
        SmallVector<int64_t> pad, stride, dilation;
        Type accType = nullptr;
        Value inZp, weightZp, rescaleInZp, rescaleOutZp;
        tosa::RoundingMode roundingMode = tosa::RoundingMode::DOUBLE_ROUND;
        bool scale32 = false, inUnsigned = false, outUnsigned = false;
        bool haveParams = false;

        Value baseInput, baseWeight, baseBias;
        SmallVector<DenseIntElementsAttr> multipliers, shifts;
        SmallVector<Operation *> toErase;

        for (int64_t i = 0; i < channels; ++i) {
            // concat input i must be a per-channel rescale of a 1-channel conv2d.
            auto rescale = inputs[i].getDefiningOp<tosa::RescaleOp>();
            if (!rescale || !rescale.getPerChannel())
                return failure();
            // The rescale must feed only this concat.
            if (!onlyUsedBy(rescale, concat))
                return failure();

            auto conv = rescale.getInput().getDefiningOp<tosa::Conv2DOp>();
            if (!conv)
                return failure();
            // The conv must feed only this rescale.
            if (!onlyUsedBy(conv, rescale))
                return failure();

            // 1-channel conv: input [N,H,W,1], weight [1,KH,KW,1], bias [1].
            auto inType = dyn_cast<RankedTensorType>(conv.getInput().getType());
            auto wtType = dyn_cast<RankedTensorType>(conv.getWeight().getType());
            auto bsType = dyn_cast<RankedTensorType>(conv.getBias().getType());
            if (!inType || inType.getRank() != 4 || inType.getDimSize(3) != 1)
                return failure();
            if (!wtType || wtType.getRank() != 4 || wtType.getDimSize(0) != 1 ||
                wtType.getDimSize(3) != 1)
                return failure();
            if (!bsType || bsType.getRank() != 1 || bsType.getDimSize(0) != 1)
                return failure();

            // The rescale multiplier/shift must be constant 1-element vectors.
            auto multType = dyn_cast<RankedTensorType>(rescale.getMultiplier().getType());
            auto shiftType = dyn_cast<RankedTensorType>(rescale.getShift().getType());
            if (!multType || multType.getRank() != 1 || multType.getDimSize(0) != 1)
                return failure();
            if (!shiftType || shiftType.getRank() != 1 || shiftType.getDimSize(0) != 1)
                return failure();
            auto multConst = rescale.getMultiplier().getDefiningOp<tosa::ConstOp>();
            auto shiftConst = rescale.getShift().getDefiningOp<tosa::ConstOp>();
            if (!multConst || !shiftConst)
                return failure();
            auto mult = dyn_cast<DenseIntElementsAttr>(multConst.getValues());
            auto shift = dyn_cast<DenseIntElementsAttr>(shiftConst.getValues());
            if (!mult || !shift)
                return failure();

            // The conv inputs must be unit-channel slices of common base tensors.
            Value inBase, wtBase, bsBase;
            if (!isUnitChannelSlice(conv.getInput(), i, /*channelDim=*/3, inBase))
                return failure();
            if (!isUnitChannelSlice(conv.getWeight(), i, /*channelDim=*/0, wtBase))
                return failure();
            if (!isUnitChannelSlice(conv.getBias(), i, /*channelDim=*/0, bsBase))
                return failure();
            // Each slice must feed only its conv.
            if (!onlyUsedBy(conv.getInput().getDefiningOp(), conv) ||
                !onlyUsedBy(conv.getWeight().getDefiningOp(), conv) ||
                !onlyUsedBy(conv.getBias().getDefiningOp(), conv))
                return failure();

            if (!baseInput)
                baseInput = inBase;
            else if (baseInput != inBase)
                return failure();
            if (!baseWeight)
                baseWeight = wtBase;
            else if (baseWeight != wtBase)
                return failure();
            if (!baseBias)
                baseBias = bsBase;
            else if (baseBias != bsBase)
                return failure();

            // The conv params must be identical across channels.
            auto cPad = conv.getPad(), cStride = conv.getStride(), cDilation = conv.getDilation();
            if (!haveParams) {
                pad.assign(cPad.begin(), cPad.end());
                stride.assign(cStride.begin(), cStride.end());
                dilation.assign(cDilation.begin(), cDilation.end());
                accType = conv.getAccType();
                inZp = conv.getInputZp();
                weightZp = conv.getWeightZp();
                rescaleInZp = rescale.getInputZp();
                rescaleOutZp = rescale.getOutputZp();
                roundingMode = rescale.getRoundingMode();
                scale32 = rescale.getScale32();
                inUnsigned = rescale.getInputUnsigned();
                outUnsigned = rescale.getOutputUnsigned();
                haveParams = true;
            }
            else {
                if (!std::equal(pad.begin(), pad.end(), cPad.begin()) ||
                    !std::equal(stride.begin(), stride.end(), cStride.begin()) ||
                    !std::equal(dilation.begin(), dilation.end(), cDilation.begin()) ||
                    accType != conv.getAccType() || inZp != conv.getInputZp() ||
                    weightZp != conv.getWeightZp() || rescaleInZp != rescale.getInputZp() ||
                    rescaleOutZp != rescale.getOutputZp() ||
                    roundingMode != rescale.getRoundingMode() || scale32 != rescale.getScale32() ||
                    inUnsigned != rescale.getInputUnsigned() ||
                    outUnsigned != rescale.getOutputUnsigned())
                    return failure();
            }

            multipliers.push_back(mult);
            shifts.push_back(shift);
            toErase.push_back(rescale);
            toErase.push_back(conv);
            toErase.push_back(conv.getInput().getDefiningOp());
            toErase.push_back(conv.getWeight().getDefiningOp());
            toErase.push_back(conv.getBias().getDefiningOp());
        }

        // The weight must be a compile-time constant so it can be transposed.
        auto weightConst = baseWeight.getDefiningOp<tosa::ConstOp>();
        if (!weightConst)
            return failure();
        auto weightType = cast<RankedTensorType>(baseWeight.getType());
        auto inputType = cast<RankedTensorType>(baseInput.getType());
        auto biasType = cast<RankedTensorType>(baseBias.getType());
        if (inputType.getRank() != 4 || weightType.getRank() != 4 || biasType.getRank() != 1)
            return failure();
        int64_t C = weightType.getDimSize(0);
        if (C != channels || inputType.getDimSize(3) != C || biasType.getDimSize(0) != C)
            return failure();

        // Build the transposed weight: [C,KH,KW,1] (OHWI) -> [KH,KW,C,1] (HWIO).
        auto oldValues = dyn_cast<DenseIntElementsAttr>(weightConst.getValues());
        if (!oldValues)
            return failure();
        int64_t kh = weightType.getDimSize(1), kw = weightType.getDimSize(2);
        unsigned eltBits = weightType.getElementTypeBitWidth();
        SmallVector<APInt> oldFlat;
        oldFlat.reserve(oldValues.getNumElements());
        for (auto v : oldValues.getValues<APInt>())
            oldFlat.push_back(v);
        SmallVector<APInt> newValues(kh * kw * C, APInt(eltBits, 0));
        for (int64_t c = 0; c < C; ++c)
            for (int64_t h = 0; h < kh; ++h)
                for (int64_t w = 0; w < kw; ++w) {
                    int64_t oldIdx = (c * kh + h) * kw + w;
                    int64_t newIdx = (h * kw + w) * C + c;
                    newValues[newIdx] = oldFlat[oldIdx];
                }
        auto newWeightType = RankedTensorType::get({kh, kw, C, 1}, weightType.getElementType());
        auto newWeightAttr = DenseIntElementsAttr::get(newWeightType, newValues);
        rewriter.setInsertionPoint(concat);
        auto newWeight =
            tosa::ConstOp::create(rewriter, concat.getLoc(), newWeightType, newWeightAttr);

        // Build the per-channel multiplier/shift vectors from the 1-element consts.
        auto multVecType = RankedTensorType::get({C}, multipliers.front().getElementType());
        auto shiftVecType = RankedTensorType::get({C}, shifts.front().getElementType());
        SmallVector<APInt> multValues, shiftValues;
        multValues.reserve(C);
        shiftValues.reserve(C);
        for (int64_t c = 0; c < C; ++c) {
            multValues.push_back(*multipliers[c].getValues<APInt>().begin());
            shiftValues.push_back(*shifts[c].getValues<APInt>().begin());
        }
        auto newMult = tosa::ConstOp::create(
            rewriter, concat.getLoc(), multVecType,
            DenseIntElementsAttr::get(multVecType, multValues)
        );
        auto newShift = tosa::ConstOp::create(
            rewriter, concat.getLoc(), shiftVecType,
            DenseIntElementsAttr::get(shiftVecType, shiftValues)
        );

        // Build the single depthwise conv + per-channel rescale.
        auto convOutType = RankedTensorType::get(outType.getShape(), accType);
        auto depthwise = tosa::DepthwiseConv2DOp::create(
            rewriter, concat.getLoc(), convOutType, baseInput, newWeight, baseBias, inZp, weightZp,
            rewriter.getDenseI64ArrayAttr(pad), rewriter.getDenseI64ArrayAttr(stride),
            rewriter.getDenseI64ArrayAttr(dilation), TypeAttr::get(accType)
        );
        auto newRescale = tosa::RescaleOp::create(
            rewriter, concat.getLoc(), outType, depthwise, newMult, newShift, rescaleInZp,
            rescaleOutZp, scale32, roundingMode, /*per_channel=*/true, inUnsigned, outUnsigned
        );

        rewriter.replaceOp(concat, newRescale);

        // Erase the now-dead per-channel ops (verified single-usered above). The
        // per-channel multiplier/shift consts are left in place: they are a handful of
        // tiny dead ops that the canonicalize/DCE passes after this one remove, and
        // erasing them here (they are shared across channels) is not worth the risk.
        for (auto *op : toErase)
            rewriter.eraseOp(op);
        return success();
    }
};

} // namespace

void populateFusePerChannelDepthwiseConvPatterns(
    MLIRContext *context, RewritePatternSet &patterns
) {
    patterns.add<FusePerChannelDepthwiseConvPattern>(context);
}

} // namespace mlir::syna::torq
