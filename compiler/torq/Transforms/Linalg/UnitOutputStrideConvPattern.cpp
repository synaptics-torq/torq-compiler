// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Rewrites the stride of a depthwise conv axis that has one output
// (synaptics-torq/torq-compiler-dev#1789).
//
// Output 0 of an axis reads the image elements 0, d, ..., (K - 1) * d, for all strides. Thus the
// stride of an axis with one output has no effect. The NSS depthwise lowering accepts only the
// strides (1, 1), (2, 1) and (2, 2) (depthwiseStridesCapable in Conv2DPattern.cpp), so a stride
// (1, 2) depthwise conv runs on the CSS.
//
// The pattern handles two cases:
// 1. Every strided axis has one output: give the conv stride (1, 1) and remove the unread
//    elements at the end of the image so the stride-1 output keeps the same shape. A 1D depthwise
//    conv on a W of 1 with a "same" pad and a stride of 2 takes this path. This case also changes
//    stride (2, 2) and (2, 1) convs with one output on each strided axis; the result is the same.
// 2. Stride is (1, 2) and H has one output (while W has more than one): give the conv stride
//    (2, 2). Audio models use this shape to halve the frequency axis on a single-row input or on
//    an input as tall as the kernel without H padding. Convs whose kernel the stride (2, 2)
//    lowering handles wrong keep their stride.

#include "ConvStridePatternUtils.h"
#include "Patterns.h"

#include "torq/Utils/HwInfo.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"

#include <array>

namespace mlir::syna::torq {

namespace {

// For the H and the W axis: the number of elements at the end of the image that the conv does
// not read.
using UnreadElements = std::array<int64_t, 2>;

// Returns the size of a kernel axis with its dilation.
int64_t getDilatedKernelSize(int64_t kernelSize, int64_t dilation) {
    return (kernelSize - 1) * dilation + 1;
}

// Returns true when the stride (2, 2) depthwise lowering handles the dilated kernel of `conv`.
// The lowering folds the dilation into the kernel. Conv2DPattern accepts a one-row conv with a
// kernel wider than 7 (via its 1D depthwise check) or a dilated kernel wider than 7, and then
// fails to compile or gives wrong results (synaptics-torq/torq-compiler-dev#3282).
bool isKernelWithinStride2Limits(const StaticConvInfo &conv) {
    const int64_t kernelHeight = getDilatedKernelSize(conv.kernel[0], conv.dilations[0]);
    const int64_t kernelWidth = getDilatedKernelSize(conv.kernel[1], conv.dilations[1]);
    return kernelHeight <= HwInfo::nss_max_kernel_height &&
           kernelWidth <= HwInfo::nss_max_kernel_width;
}

// Returns true when `conv` has stride (1, 2), one output row, and a kernel within the HW limits
// of the stride (2, 2) depthwise lowering.
bool canRewriteOneRowToStride2(const StaticConvInfo &conv) {
    return conv.strides[0] == 1 && conv.strides[1] == 2 &&
           conv.initType.getDimSize(kFirstSpatialDim) == 1 && isKernelWithinStride2Limits(conv);
}

// Returns the unread elements of the image when each axis with a stride above 1 has one output.
// Then the conv with a stride of (1, 1) on the image without these elements has the same result
// and the same output shape. Returns std::nullopt in the other cases, which include a stride of
// (1, 1).
std::optional<UnreadElements> getUnreadElementsOfUnitOutputAxes(const StaticConvInfo &conv) {
    UnreadElements unread{0, 0};
    bool hasStride = false;
    for (int64_t axis = 0; axis < 2; ++axis) {
        if (conv.strides[axis] == 1) {
            continue;
        }
        const int64_t dim = kFirstSpatialDim + axis;
        if (conv.initType.getDimSize(dim) != 1) {
            return std::nullopt;
        }
        const int64_t window = getDilatedKernelSize(conv.kernel[axis], conv.dilations[axis]);
        unread[axis] = conv.imageType.getDimSize(dim) - window;
        hasStride = true;
    }
    if (!hasStride) {
        return std::nullopt;
    }
    return unread;
}

// Returns the shape of `type` without the unread elements.
SmallVector<int64_t> getShapeWithoutUnread(RankedTensorType type, const UnreadElements &unread) {
    SmallVector<int64_t> shape(type.getShape());
    for (int64_t axis = 0; axis < 2; ++axis) {
        shape[kFirstSpatialDim + axis] -= unread[axis];
    }
    return shape;
}

// Creates the slice of `source` without its unread elements.
Value createSliceWithoutUnread(
    PatternRewriter &rewriter, Location loc, Value source, const UnreadElements &unread
) {
    auto sourceType = cast<RankedTensorType>(source.getType());
    return createLeadingSlice(
        rewriter, loc, source, getShapeWithoutUnread(sourceType, unread),
        SmallVector<int64_t>(sourceType.getRank(), 1)
    );
}

// Returns the tensor.pad that gives `image` its border, when a smaller pad of the same source
// can give the image without its unread elements: the source has a static shape, the pad value
// is a constant, and the high pad is static. Returns null in the other cases.
tensor::PadOp getPadToShrink(Value image) {
    auto padOp = image.getDefiningOp<tensor::PadOp>();
    if (!padOp || !padOp.getSourceType().hasStaticShape() || !padOp.getConstantPaddingValue() ||
        !ShapedType::isStaticShape(padOp.getStaticHigh())) {
        return nullptr;
    }
    return padOp;
}

// Creates the result of `padOp` without its unread elements. The high border loses the unread
// elements first, and the source loses the remaining ones. The border stays a tensor.pad, so
// that the conv lowering can fold it into the kernel as before.
Value createPadWithoutUnread(
    PatternRewriter &rewriter, tensor::PadOp padOp, const UnreadElements &unread
) {
    SmallVector<int64_t> high(padOp.getStaticHigh());
    UnreadElements unreadOfSource;
    for (int64_t axis = 0; axis < 2; ++axis) {
        const int64_t dim = kFirstSpatialDim + axis;
        const int64_t unreadOfBorder = std::min(high[dim], unread[axis]);
        high[dim] -= unreadOfBorder;
        unreadOfSource[axis] = unread[axis] - unreadOfBorder;
    }

    Value source = padOp.getSource();
    if (unreadOfSource != UnreadElements{0, 0}) {
        source = createSliceWithoutUnread(rewriter, padOp.getLoc(), source, unreadOfSource);
    }
    // A pad without a border adds nothing.
    if (padOp.hasZeroLowPad() && llvm::all_of(high, [](int64_t size) { return size == 0; }) &&
        !padOp.getNofold()) {
        return source;
    }
    RankedTensorType imageType = padOp.getResultType();
    return tensor::PadOp::create(
        rewriter, padOp.getLoc(), imageType.clone(getShapeWithoutUnread(imageType, unread)), source,
        padOp.getMixedLowPad(), getAsIndexOpFoldResult(rewriter.getContext(), high),
        padOp.getConstantPaddingValue(), padOp.getNofold()
    );
}

// True when output 0 of a strided axis reads only the low border of the tensor.pad that gives
// `image` its border, for example with a low border of 4 for a 1x3 kernel. The image without
// its unread elements would then be a slice of the padded image on this axis, which the conv
// lowering does not fold.
bool readsOnlyLowBorder(Value image, const StaticConvInfo &conv) {
    auto padOp = image.getDefiningOp<tensor::PadOp>();
    if (!padOp) {
        return false;
    }
    ArrayRef<int64_t> low = padOp.getStaticLow();
    for (int64_t axis = 0; axis < 2; ++axis) {
        const int64_t dim = kFirstSpatialDim + axis;
        const int64_t window = getDilatedKernelSize(conv.kernel[axis], conv.dilations[axis]);
        if (conv.strides[axis] != 1 && !ShapedType::isDynamic(low[dim]) && low[dim] >= window) {
            return true;
        }
    }
    return false;
}

// Creates the image of the conv without its unread elements.
Value createImageWithoutUnread(
    PatternRewriter &rewriter, Location loc, Value image, const UnreadElements &unread
) {
    if (unread == UnreadElements{0, 0}) {
        return image;
    }
    if (tensor::PadOp padOp = getPadToShrink(image)) {
        return createPadWithoutUnread(rewriter, padOp, unread);
    }
    return createSliceWithoutUnread(rewriter, loc, image, unread);
}

// The thinning patterns of the same pass also match some of these convs. This pattern has a
// higher benefit, because a stride (1, 1) conv does not need the thinned slice of the image.
constexpr unsigned kUnitOutputStrideBenefit = 3;

class UnitOutputStrideDepthwisePattern : public OpRewritePattern<linalg::DepthwiseConv2DNchwChwOp> {
  public:
    explicit UnitOutputStrideDepthwisePattern(MLIRContext *ctx)
        : OpRewritePattern(ctx, kUnitOutputStrideBenefit) {}

    LogicalResult
    matchAndRewrite(linalg::DepthwiseConv2DNchwChwOp op, PatternRewriter &rewriter) const override {
        std::optional<StaticConvInfo> conv = getStaticConvInfo(op);
        if (!conv) {
            return rewriter.notifyMatchFailure(op, "shapes are not static");
        }
        // A new op, not a change of the strides in place: a linalg named op keeps its indexing
        // maps in an attribute after the first read, and these maps have the original strides.
        if (std::optional<UnreadElements> unread = getUnreadElementsOfUnitOutputAxes(*conv)) {
            if (readsOnlyLowBorder(op.getInputs()[0], *conv)) {
                return rewriter.notifyMatchFailure(op, "output 0 reads only the low border");
            }
            Value image =
                createImageWithoutUnread(rewriter, op.getLoc(), op.getInputs()[0], *unread);
            rewriter.replaceOpWithNewOp<linalg::DepthwiseConv2DNchwChwOp>(
                op, conv->initType, ValueRange{image, op.getInputs()[1]}, op.getOutputs(),
                rewriter.getI64TensorAttr({1, 1}), op.getDilations()
            );
            return success();
        }
        if (canRewriteOneRowToStride2(*conv)) {
            rewriter.replaceOpWithNewOp<linalg::DepthwiseConv2DNchwChwOp>(
                op, conv->initType, op.getInputs(), op.getOutputs(),
                rewriter.getI64TensorAttr({2, 2}), op.getDilations()
            );
            return success();
        }
        return rewriter.notifyMatchFailure(op, "the strides are (1, 1) or have an effect");
    }
};

} // namespace

void populateUnitOutputStrideConvPatterns(MLIRContext *ctx, RewritePatternSet &patterns) {
    patterns.add<UnitOutputStrideDepthwisePattern>(ctx);
}

} // namespace mlir::syna::torq
