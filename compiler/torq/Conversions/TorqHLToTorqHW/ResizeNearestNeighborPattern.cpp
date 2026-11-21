
// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Patterns.h"
#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/Kernel.h"
#include "torq/Utils/TorqUtils.h"

#include "llvm/Support/Debug.h"
#include <numeric>

#define DEBUG_TYPE "torq-lower-torqhl-resizenn"

namespace mlir::syna::torq {

static void resizeNearestNeighborUpsampleNHWC(
    LData &input, LData &output, Slice &slice, int scaleH, int scaleW
) {
    struct In : NHWC, Vectorized {};
    int vectorSize = slice.act.width(input.elementType());
    input.vectorize(vectorSize);
    // Split W before H: splitting H first would move W to the next index.
    output.reshapeDim(In::W, {-1, scaleW});
    output.reshapeDim(In::H, {-1, scaleH});
    For(auto batch = slice.iterate(input.dim(In::N))) {
        For(auto h = slice.iterate(input.dim(In::H))) {
            For(auto hScale = slice.iterate(scaleH)) {
                For(auto w = slice.iterate(input.dim(In::W))) {
                    For(auto wScale = slice.iterate(scaleW)) {
                        For(auto iv = slice.iterate(input.dim(In::Vectors))) {
                            IData idata = slice.iram.load(input[batch][h][w][iv]);
                            PData pdata = slice.alu.load(idata);
                            QData res = slice.act.load(pdata);
                            slice.append(output[batch][h][hScale][w][wScale], res);
                        }
                    }
                }
            }
        }
    }
}

static void resizeNearestNeighborUpsampleNCHW(
    LData &input, LData &output, Slice &slice, int scaleH, int scaleW
) {
    struct In : NCHW, Vectorized {};
    bool canVectorRepeat = scaleW == 1 || scaleW == 2 || scaleW == 4;
    int iramVectorSize = canVectorRepeat ? slice.act.width(input.elementType()) / scaleW : 1;
    bool canRepeatWithIRam = input.elementType() == DType::int8 && canVectorRepeat;
    bool canUseWRam = input.elementType() == DType::int8 || input.elementType() == DType::int16 ||
                      input.elementType() == DType::bf16;
    int wramRepeatWidth = canUseWRam ? slice.act.width(DType::none, input.elementType()) : 0;
    int wramVectorSize = canVectorRepeat ? wramRepeatWidth / scaleW : 1;
    // A partial last vector reads past the row, which is legal; append() drops the extra outputs.
    bool canRepeatWithWRam =
        !canRepeatWithIRam && canUseWRam && canVectorRepeat && scaleW <= wramRepeatWidth;
    int vectorSize = canRepeatWithIRam ? iramVectorSize : canRepeatWithWRam ? wramVectorSize : 1;
    input.vectorize(vectorSize);
    if (!canRepeatWithIRam && !canRepeatWithWRam) {
        output.reshapeDim(NCHW::W, {-1, scaleW});
    }
    output.reshapeDim(NCHW::H, {-1, scaleH});
    For(auto batch = slice.iterate(input.dim(In::N))) {
        For(auto c = slice.iterate(input.dim(In::C))) {
            For(auto h = slice.iterate(input.dim(In::H))) {
                For(auto hScale = slice.iterate(scaleH)) {
                    For(auto iv = slice.iterate(input.dim(In::Vectors))) {
                        if (canRepeatWithIRam) {
                            IData idata = slice.iram.load(input[batch][c][h][iv]).repeat(scaleW);
                            PData pdata = slice.alu.load(idata);
                            QData res = slice.act.load(pdata);
                            slice.append(output[batch][c][h][hScale], res);
                        }
                        else if (canRepeatWithWRam) {
                            WData wdata = slice.wram.load(input[batch][c][h][iv]).repeat(scaleW);
                            PData pdata = slice.alu.load(wdata);
                            QData res = slice.act.load(pdata);
                            slice.append(output[batch][c][h][hScale], res);
                        }
                        else {
                            IData idata = slice.iram.load(input[batch][c][h][iv]);
                            For(auto wScale = slice.iterate(scaleW)) {
                                PData pdata = slice.alu.load(idata);
                                QData res = slice.act.load(pdata);
                                slice.append(output[batch][c][h][hScale][iv][wScale], res);
                            }
                        }
                    }
                }
            }
        }
    }
}

static void resizeNearestNeighborDownsampleNHWC(
    LData &input, LData &output, Slice &slice, int scaleH, int scaleW
) {
    struct In : NHWC, Vectorized {};
    int vectorSize = slice.act.width(input.elementType());
    input.vectorize(vectorSize);
    input.forceReshapeDim(In::W, {static_cast<int>(output.dim(In::W)), scaleW});
    input.forceReshapeDim(In::H, {static_cast<int>(output.dim(In::H)), scaleH});
    For(auto batch = slice.iterate(output.dim(In::N))) {
        For(auto h = slice.iterate(output.dim(In::H))) {
            For(auto w = slice.iterate(output.dim(In::W))) {
                For(auto iv = slice.iterate(input.dim(In::Vectors))) {
                    IData idata = slice.iram.load(input[batch][h][0][w][0][iv]);
                    PData pdata = slice.alu.load(idata);
                    QData res = slice.act.load(pdata);
                    slice.append(output[batch][h][w], res);
                }
            }
        }
    }
}

static void resizeNearestNeighborDownsampleNCHW(
    LData &input, LData &output, Slice &slice, int scaleH, int scaleW
) {
    // WRAM's transpose packs four strided scalar reads into one output vector.
    // A partial last group reads past the input row, which is legal; append() drops the extra
    // outputs.
    int gatherWidth = slice.wram.transposeHeight();
    bool canGather = input.elementType() == DType::int8 || input.elementType() == DType::int16 ||
                     input.elementType() == DType::bf16;
    int vectorSize = canGather ? gatherWidth : 1;
    int groups = div_ceil(output.dim(NCHW::W), vectorSize);
    input.forceReshapeDim(NCHW::W, {groups, vectorSize, scaleW});
    input.subviewDim(-1, 0, 1);
    input.forceReshapeDim(NCHW::H, {static_cast<int>(output.dim(NCHW::H)), scaleH});
    For(auto batch = slice.iterate(output.dim(NCHW::N))) {
        For(auto channel = slice.iterate(output.dim(NCHW::C))) {
            For(auto h = slice.iterate(output.dim(NCHW::H))) {
                For(auto w = slice.iterate(groups)) {
                    if (canGather) {
                        WData wdata = slice.wram.transpose(input[batch][channel][h][0][w]);
                        PData pdata = slice.alu.load(wdata);
                        QData res = slice.act.load(pdata);
                        slice.append(output[batch][channel][h], res);
                    }
                    else {
                        IData idata = slice.iram.load(input[batch][channel][h][0][w][0][0]);
                        PData pdata = slice.alu.load(idata);
                        QData res = slice.act.load(pdata);
                        slice.append(output[batch][channel][h], res);
                    }
                }
            }
        }
    }
}

template <>
LogicalResult ResizeNearestNeighborPattern::transform(
    torq_hl::ResizeNearestNeighborOp op, PatternRewriter &rewriter
) const {

    LData input(op.getInput());
    LData output(op.getInit());
    assert(input.shape().size() == 4 && output.shape().size() == 4);
    int scaleH = op.getScaleH();
    int scaleW = op.getScaleW();
    assert(scaleH > 0 && scaleW > 0 && "Expected positive resize scale factors");

    SmallVector<int64_t> inputShape{input.dim(0), input.dim(1), input.dim(2), input.dim(3)};
    SmallVector<int64_t> outputShape{output.dim(0), output.dim(1), output.dim(2), output.dim(3)};
    const bool isNHWC = op.getNhwc();
    const bool isDownsample =
        matchesResizeShape(inputShape, outputShape, scaleH, scaleW, isNHWC, /*downsample=*/true);
    LLVM_DEBUG({
        llvm::dbgs() << "ResizeNearestNeighbor: scaleH=" << scaleH << ", scaleW=" << scaleW
                     << ", layout=" << (isNHWC ? "NHWC" : "NCHW") << "\n";
        llvm::dbgs() << "  input=" << input << "\n";
        llvm::dbgs() << "  output=" << output << "\n";
    });

    Slice slice("ResizeNearestNeighbor");
    if (isDownsample) {
        if (isNHWC) {
            resizeNearestNeighborDownsampleNHWC(input, output, slice, scaleH, scaleW);
        }
        else {
            resizeNearestNeighborDownsampleNCHW(input, output, slice, scaleH, scaleW);
        }
    }
    else if (isNHWC) {
        resizeNearestNeighborUpsampleNHWC(input, output, slice, scaleH, scaleW);
    }
    else {
        resizeNearestNeighborUpsampleNCHW(input, output, slice, scaleH, scaleW);
    }

    rewriter.replaceOp(op, slice.createOp(rewriter, op.getLoc()));

    return success();
}

} // namespace mlir::syna::torq
