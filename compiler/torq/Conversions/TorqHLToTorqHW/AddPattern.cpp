// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Patterns.h"

#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/Kernel.h"
#include "torq/Utils/TorqUtils.h"

#define DEBUG_TYPE "torq-lower-torqhl-add"

namespace mlir::syna::torq {

// Input 1 is loaded from the data path, while Input 2, which is a scalar constant, is loaded
// once as bias/scale. The ALU multiplies Input 1 by the scalar weight (-1 for `c - x`).
static Operation *buildScalarTaskOp(torq_hl::AddOp op, PatternRewriter &rewriter) {
    const auto shift = op.getShiftFactor();
    const auto min = op.getOutputMin();
    const auto max = op.getOutputMax();
    const auto zp = op.getOutputZp();

    Slice slice("add-scalar");
    LData input(op.getInput1());
    LData output(op.getInit());
    LData weights(op.getWeights());
    LData biasScale(op.getScaleBias());

    // Make sure we have one single bias/scale
    assert(biasScale.dim(0) == biasScaleWidth(input.elementType()));

    // Dimensions of the input data for processing
    struct In : Vectorized {
        enum {
            NonDenseDims, // First (non-dense) data dimension if any
        };
    };
    int denseDims = std::min(input.denseDims(), output.denseDims());
    int vectorSize = slice.alu.iWidth(input.elementType(), weights.elementType());
    input.fuse(denseDims).vectorize(vectorSize);

    WData wdata = slice.wram.load(weights[0]);
    BData bdata = slice.bram.load(biasScale);
    For(auto ndd = slice.iterate(input.dims(In::NonDenseDims, In::Vectors))) {
        For(auto iv = slice.iterate(input.dim(In::Vectors))) {
            IData idata = slice.iram.load(input[ndd][iv]);
            PData pdata = slice.alu.scalarProductAccumulate(idata, wdata);
            For(auto av = slice.iterate(pdata.dim(PData::Vectors))) {
                QData res = slice.act.rescaleClamp(pdata[av], bdata, shift, zp, min, max);
                slice.append(output[ndd], res);
            }
        }
    }

    return slice.createOp(rewriter, op.getLoc());
}

// Segmented output may pad H by one row (e.g., in: 1x64x33x64xi8, out: 1x64x34x64xi8)
// Match the input height in a temporary so broadcastAs still validates the other axes.
static void broadcastInputAs(LData &input, LData &output, bool segmented) {
    LData broadcastTarget = output;
    bool paddedSegmentHeight = segmented && input.shape().size() == output.shape().size() &&
                               input.shape().size() > 2 && input.dim(2) + 1 == output.dim(2);
    if (paddedSegmentHeight) {
        broadcastTarget.getShape()[2].count = input.dim(2);
    }
    input.broadcastAs(broadcastTarget);
}

// The 2 inputs are loaded from 2 different addresses.
static Operation *buildNonScalarTaskOp(torq_hl::AddOp op, PatternRewriter &rewriter) {
    const auto shift = op.getShiftFactor();
    const auto min = op.getOutputMin();
    const auto max = op.getOutputMax();
    const auto zp = op.getOutputZp();

    // Define data tensors
    LData input1(op.getInput1());
    LData input2(op.getInput2());
    LData output(op.getInit());
    LData weights(op.getWeights());
    LData biasScale(op.getScaleBias());
    assert(weights.dim(0) == 2);
    assert(biasScale.dims().size() == 1);
    assert(biasScale.dim(0) == biasScaleWidth(input1.elementType()));

    broadcastInputAs(input1, output, op.getSegmentOutput());
    broadcastInputAs(input2, output, op.getSegmentOutput());

    // fp32 data cannot use the MUL mode so it is added with the accumulate mode instead.
    // This mode cannot apply a -1.0 (SACC alternates sign within a single data load).
    // AddOpPattern (createBf16Add) rejects any non-unit-weight f32 tensor-tensor op before the
    // torq_hl.add is created, so those fall back to the host. At this stage the
    // weights are not inspectable, so just assert the op name instead.
    const bool isFp32 = input1.elementType() == DType::fp32;
    assert((!isFp32 || op.getName() == "add") && "f32 elementwise only supports add");

    // Dimensions of the input data for processing
    struct In : Vectorized {
        enum {
            InputTensors, // Selects between the two input tensors
            NonDenseDims, // First (non-dense) data dimension if any
        };
    };

    // Take care of output segmentation if requested
    int denseInDims = std::min(input1.denseDims(), input2.denseDims());
    int denseOutDims = output.denseDims();
    int denseDims = std::min(denseInDims, denseOutDims);
    if (op.getSegmentOutput()) {
        // In this case vectorize on H & W dimensions only, so the output can be segmented
        assert(denseOutDims >= 2 && "Output must have at least 2 dense dims for segmentation");
        denseDims = 2;
        output.partitionByIndexParity2D();
    }

    // Vectorize the input tensors and stack them
    Slice slice("add");
    int vectorSize = isFp32
                         ? slice.alu.iWidthForAccumulateClamp(input1.elementType(), Alu::Mode::acc)
                         : slice.alu.iWidth(input1.elementType(), weights.elementType());
    input1.fuse(denseDims).vectorize(vectorSize);
    input2.fuse(denseDims).vectorize(vectorSize);
    auto input = stack(rewriter, input1, input2);

    WData wdata = isFp32 ? WData({}, DType::none) : slice.wram.load(weights);
    BData bdata = slice.bram.load(biasScale);
    For(auto ndd = slice.iterate(input.dims(In::NonDenseDims, In::Vectors))) {
        For(auto iv = slice.iterate(input.dim(In::Vectors))) {
            PData pdata;
            For(auto it = slice.iterate(input.dim(In::InputTensors))) {
                IData idata = slice.iram.load(input[it][ndd][iv]);
                if (isFp32) {
                    pdata = slice.alu.accumulate(idata);
                }
                else {
                    pdata = slice.alu.scalarProductAccumulate(idata, wdata[it]);
                }
            }
            For(auto av = slice.iterate(pdata.dim(PData::Vectors))) {
                QData res = slice.act.rescaleClamp(pdata[av], bdata, shift, zp, min, max);
                slice.append(output[ndd], res);
            }
        }
    }

    return slice.createOp(rewriter, op.getLoc());
}

template <>
LogicalResult AddPattern::transform(torq_hl::AddOp addOp, PatternRewriter &rewriter) const {
    auto sliceTaskOp = addOp.getRhsIsScalar() ? buildScalarTaskOp(addOp, rewriter)
                                              : buildNonScalarTaskOp(addOp, rewriter);
    rewriter.replaceOp(addOp, sliceTaskOp);
    return success();
}

} // namespace mlir::syna::torq
