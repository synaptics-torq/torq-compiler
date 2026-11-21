// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "mlir/IR/Types.h"
#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/TorqUtils.h"

#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Dialect/Tosa/Utils/ConversionUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <numeric>
#include <type_traits>

#define DEBUG_TYPE "tosa-to-linalg"

namespace mlir::syna::torq {

namespace {

struct ResizeNearestNeighborOpConversion : public OpConversionPattern<tosa::ResizeOp> {
    ResizeNearestNeighborOpConversion(MLIRContext *context) : OpConversionPattern(context) {}

    LogicalResult matchAndRewrite(
        tosa::ResizeOp srcOp, OpAdaptor adaptor, ConversionPatternRewriter &rewriter
    ) const override {

        // Require constant H/W numerator-denominator pairs.
        SmallVector<int64_t> scale;
        if (!tosa::getConstShapeValues(srcOp.getScale().getDefiningOp(), scale)) {
            return failure();
        }
        if (scale.size() != 4) {
            return rewriter.notifyMatchFailure(srcOp, "expected four resize scale values");
        }

        int64_t scaleHNumerator = scale[0];
        int64_t scaleHDenominator = scale[1];
        int64_t scaleWNumerator = scale[2];
        int64_t scaleWDenominator = scale[3];
        // Positive scales keep division and modulo checks valid.
        if (scaleHNumerator <= 0 || scaleWNumerator <= 0 || scaleHDenominator <= 0 ||
            scaleWDenominator <= 0) {
            return rewriter.notifyMatchFailure(srcOp, "expected positive resize scales");
        }
        bool downsample =
            scaleHNumerator < scaleHDenominator || scaleWNumerator < scaleWDenominator;
        // Both axes must have integer factors in the same direction.
        if (downsample ? (scaleHDenominator % scaleHNumerator != 0 ||
                          scaleWDenominator % scaleWNumerator != 0)
                       : (scaleHNumerator % scaleHDenominator != 0 ||
                          scaleWNumerator % scaleWDenominator != 0)) {
            return rewriter.notifyMatchFailure(
                srcOp, "expected integer resize factors in the same direction"
            );
        }

        int64_t scaleH =
            downsample ? scaleHDenominator / scaleHNumerator : scaleHNumerator / scaleHDenominator;
        int64_t scaleW =
            downsample ? scaleWDenominator / scaleWNumerator : scaleWNumerator / scaleWDenominator;
        if (downsample) {
            // Zero offsets allow direct indexing at output_index * factor.
            SmallVector<int64_t> offset;
            if (!tosa::getConstShapeValues(srcOp.getOffset().getDefiningOp(), offset) ||
                offset.size() != 2 || offset[0] != 0 || offset[1] != 0) {
                return rewriter.notifyMatchFailure(srcOp, "expected zero downsample offsets");
            }
            auto inputType = cast<RankedTensorType>(adaptor.getInput().getType());
            auto outputType = cast<RankedTensorType>(srcOp.getResult().getType());

            // Downsample validation requires known dimension sizes.
            if (!inputType.hasStaticShape() || !outputType.hasStaticShape()) {
                return rewriter.notifyMatchFailure(
                    srcOp, "expected static integer downsample shapes"
                );
            }

            // Preserve N/C and require the last sampled H/W coordinates in bounds.
            const bool batchMatches = inputType.getDimSize(0) == outputType.getDimSize(0);
            const bool channelsMatch = inputType.getDimSize(3) == outputType.getDimSize(3);
            const int64_t inputHeight = inputType.getDimSize(1);
            const int64_t inputWidth = inputType.getDimSize(2);
            const int64_t outputHeight = outputType.getDimSize(1);
            const int64_t outputWidth = outputType.getDimSize(2);
            const bool heightInBounds =
                outputHeight == 0 ||
                (inputHeight > 0 && outputHeight - 1 <= (inputHeight - 1) / scaleH);
            const bool widthInBounds =
                outputWidth == 0 ||
                (inputWidth > 0 && outputWidth - 1 <= (inputWidth - 1) / scaleW);
            if (!batchMatches || !channelsMatch || !heightInBounds || !widthInBounds) {
                return rewriter.notifyMatchFailure(
                    srcOp, "downsample samples exceed the input shape"
                );
            }
        }
        else {
            // The upsample reads row floor(oy / s). TOSA nearest computes y = oy * d + offset
            // and rounds y / n (iy = floor(y / n) + (2 * (y mod n) >= n)), which gives the same
            // row exactly when -n/2 <= offset < d - n/2, as long as no row past the input is
            // read (TOSA would clamp it). The TFLite converter emits offset 0 for
            // half_pixel_centers=false, where TOSA rounds but TFLite floors: keep floor indexing
            // for it when out == in * s, to match TFLite
            // (synaptics-torq/torq-compiler-dev#2881). Other offsets, e.g. from align_corners,
            // are left to the upstream TOSA lowering.
            SmallVector<int64_t> offset;
            if (!tosa::getConstShapeValues(srcOp.getOffset().getDefiningOp(), offset) ||
                offset.size() != 2) {
                return rewriter.notifyMatchFailure(srcOp, "expected constant upsample offsets");
            }
            auto inputType = cast<RankedTensorType>(adaptor.getInput().getType());
            auto outputType = cast<RankedTensorType>(srcOp.getResult().getType());
            auto matchesFloorIndexing = [&](int64_t n, int64_t d, int64_t off, int64_t factor,
                                            int dim) {
                if (inputType.isDynamicDim(dim) || outputType.isDynamicDim(dim)) {
                    return false;
                }
                int64_t input = inputType.getDimSize(dim);
                int64_t output = outputType.getDimSize(dim);
                bool offsetInFloorRange = 2 * off >= -n && 2 * off < 2 * d - n;
                return (offsetInFloorRange && output <= input * factor) ||
                       (off == 0 && output == input * factor);
            };
            if (!matchesFloorIndexing(
                    scaleHNumerator, scaleHDenominator, offset[0], scaleH, /*dim=*/1
                ) ||
                !matchesFloorIndexing(
                    scaleWNumerator, scaleWDenominator, offset[1], scaleW, /*dim=*/2
                )) {
                return rewriter.notifyMatchFailure(
                    srcOp, "upsample offset or shape doesn't match floor indexing"
                );
            }
        }
        auto mode = adaptor.getMode();
        if (mode != tosa::ResizeMode::NEAREST_NEIGHBOR) {
            return rewriter.notifyMatchFailure(
                srcOp, "expected NEAREST_NEIGHBOR mode with integer resize factors"
            );
        }

        // Transpose input NHWC -> NCHW, run the resize in NCHW, then transpose back.
        auto resultTypeNCHW = convertTypeNHWCtoNCHW(srcOp.getResult().getType());
        AffineExpr n, c, h, w;
        bindDims(rewriter.getContext(), n, c, h, w);

        auto inputMap = AffineMap::get(
            4, 0,
            {n, c, downsample ? h * scaleH : h.floorDiv(scaleH),
             downsample ? w * scaleW : w.floorDiv(scaleW)},
            rewriter.getContext()
        );
        auto outputMap = AffineMap::get(4, 0, {n, c, h, w}, rewriter.getContext());
        SmallVector<AffineMap, 4> indexingMaps = {inputMap, outputMap};
        SmallVector<mlir::utils::IteratorType, 4> iteratorTypes(
            4, mlir::utils::IteratorType::parallel
        );
        auto input = convertNHWCtoNCHW(adaptor.getInput(), srcOp.getLoc(), rewriter);
        auto output = linalg::GenericOp::create(
            rewriter, srcOp.getLoc(), resultTypeNCHW, input,
            createInitTensor(srcOp.getLoc(), resultTypeNCHW, rewriter), indexingMaps, iteratorTypes,
            [&](OpBuilder &nestedBuilder, Location nestedLoc, ValueRange args) {
                linalg::YieldOp::create(nestedBuilder, nestedLoc, args[0]);
            }
        );
        auto outputTransposed = convertNCHWtoNHWC(output.getResult(0), srcOp.getLoc(), rewriter);
        rewriter.replaceOp(srcOp, outputTransposed);

        return success();
    }
};

} // namespace

void populateTOSAToLinalgPatterns(MLIRContext *context, RewritePatternSet &patterns) {
    patterns.insert<ResizeNearestNeighborOpConversion>(context);
}

} // namespace mlir::syna::torq
