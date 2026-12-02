// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Patterns.h"

#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/Kernel.h"
#include "torq/Utils/TorqUtils.h"

#define DEBUG_TYPE "torq-lower-torqhl-mul"

using namespace std;
namespace mlir::syna::torq {

// input1 * input2: both operands are vectorized and the second is loaded per vector into WRAM,
// so each pair is multiplied with elementwiseProductAccumulate.
static Operation *lowerElementwiseMul(torq_hl::MulOp op, PatternRewriter &rewriter) {
    struct In : Vectorized {
        enum { NonDenseDims };
    };

    Slice slice("mul");
    LData input1(op.getInput1());
    LData input2(op.getInput2());
    LData biasScale(op.getScaleBias());
    LData output(op.getInit());

    // A single-element operand is a scalar multiplier which can be applied to a whole input vector.
    // The scalar has to be the weight operand, so swap if it arrives as input1 (product commutes).
    // Same for broadcasted input1 which can be computed more efficiently as input2
    if ((elementCount(input1.shape()) == 1 || input1.broadcastAs(output).broadcastDims() > 0) &&
        elementCount(input2.shape()) > 1) {
        // Move scalar or broadcast to input2
        swap(input1, input2);
    }

    const bool in2Scalar = elementCount(input2.shape()) == 1;
    input1.broadcastAs(output);
    input2.broadcastAs(output);
    int denseOrBroadcastIn2Dims = max(input2.denseDims(), input2.broadcastDims());
    int inDenseDims = min(input1.denseDims(), denseOrBroadcastIn2Dims);
    int denseDims = min(inDenseDims, output.denseDims());

    // Multiple bias/scale records form a per-last-dimension table. For a rank-2 multiply, each
    // record belongs to one output column and the sequence is reused for every row. The ACT
    // applies one record per item, so this dimension cannot be fused and BRAM reloads per vector.
    const int recordWidth = biasScaleWidth(biasScale.elementType());
    const bool perLastDimBias = elementCount(biasScale.shape()) > recordWidth;
    if (perLastDimBias)
        denseDims = min(denseDims, 1);

    int vectorSize = slice.act.width(input1.elementType(), input2.elementType(), perLastDimBias);
    input1.fuse(denseDims).vectorize(vectorSize);
    input2.fuse(denseDims).vectorize(vectorSize);
    output.fuse(denseDims);

    auto rhsScalar =
        in2Scalar ? make_optional(slice.wram.load(input2[Indexes(input2.shape().size() - 1, 0)]))
                  : nullopt;

    optional<BData> bdata;
    if (perLastDimBias) {
        const int recordCount = elementCount(biasScale.shape()) / recordWidth;
        assert(recordCount == output.dim(-1) && "bias table must match the output's last dim");
        biasScale.forceReshapeDim(
            -1, {(int)div_ceil(recordCount, vectorSize), vectorSize, recordWidth}
        );
    }
    else {
        bdata = slice.bram.load(biasScale);
    }

    For(auto ndd = slice.iterate(input1.dims(In::NonDenseDims, In::Vectors))) {
        For(auto i = slice.iterate(input1.dim(In::Vectors))) {
            IData data1 = slice.iram.load(input1[ndd][i]);
            WData data2 = rhsScalar ? *rhsScalar : slice.wram.load(input2[ndd][i]);
            PData pdata = slice.alu.elementwiseProductAccumulate(data1, data2);
            // BRAM holds at most the current vector's records, so a per-last-dimension table is
            // reloaded every iteration; a single {bias,scale} pair was loaded once outside.
            BData bias = bdata ? *bdata : slice.bram.load(biasScale[i]);
            QData res = slice.act.rescaleClamp(
                pdata, bias, op.getShift(), op.getOutputZp(), op.getOutputMin(), op.getOutputMax()
            );
            slice.append(output[ndd], res);
        }
    }

    return slice.createOp(rewriter, op.getLoc());
}

// A view of the input1 offset vector with the dims of the vectorized input1. Each vector reads the
// first elements of the offset and all outer dims have stride 0, so the offset does not stop the
// fusion of the input1 dims.
static LData offsetViewLike(LData offset, const LData &input1) {
    offset.subviewDim(0, 0, input1.dim(-1));
    for (int i = input1.shape().size() - 2; i >= 0; --i)
        offset.insertDim(0, ShapeItem(input1.dim(i), Stride(0)));
    return offset;
}

// (input1 + offset) * input2 is input1 * input2 + offset * input2: input1 and the offset vector are
// stacked in IRAM and both products accumulate on one WRAM vector of input2. This takes two ALU
// steps per vector, so the vectors use the ALU width and the ACT processes each product in several
// steps: the ALU steps then run in parallel with the ACT steps and the offset costs no time.
// The offset comes from a per-tensor zero point, so the scale_bias is a single record.
static Operation *
lowerElementwiseMulWithInput1Offset(torq_hl::MulOp op, PatternRewriter &rewriter) {
    struct In : Vectorized {
        enum {
            InputTensors, // Selects between input1 and the offset
            NonDenseDims,
        };
    };

    Slice slice("mul-with-offs");
    LData input1(op.getInput1());
    LData input2(op.getInput2());
    LData input1Offset(op.getInput1Offset());
    LData biasScale(op.getScaleBias());
    LData output(op.getInit());
    assert(elementCount(biasScale.shape()) == biasScaleWidth(biasScale.elementType()));

    input1.broadcastAs(output);
    input2.broadcastAs(output);
    int denseOrBroadcastIn2Dims = max(input2.denseDims(), input2.broadcastDims());
    int denseDims = min({input1.denseDims(), denseOrBroadcastIn2Dims, output.denseDims()});

    // elementwiseProductAccumulate takes at most wWidth items
    int vectorSize =
        min(slice.alu.iWidth(input1.elementType(), input2.elementType()),
            slice.alu.wWidth(input2.elementType()));
    input1.fuse(denseDims).vectorize(vectorSize);
    input2.fuse(denseDims).vectorize(vectorSize);
    output.fuse(denseDims);
    LData offset = offsetViewLike(input1Offset, input1);
    GLData input = stack(rewriter, input1, offset);

    BData bdata = slice.bram.load(biasScale);
    For(auto ndd = slice.iterate(input.dims(In::NonDenseDims, In::Vectors))) {
        For(auto iv = slice.iterate(input.dim(In::Vectors))) {
            WData wdata = slice.wram.load(input2[ndd][iv]);
            PData pdata;
            For(auto it = slice.iterate(input.dim(In::InputTensors))) {
                IData idata = slice.iram.load(input[it][ndd][iv]);
                pdata = slice.alu.elementwiseProductAccumulate(idata, wdata);
            }
            For(auto av = slice.iterate(pdata.dim(PData::Vectors))) {
                QData res = slice.act.rescaleClamp(
                    pdata[av], bdata, op.getShift(), op.getOutputZp(), op.getOutputMin(),
                    op.getOutputMax()
                );
                slice.append(output[ndd], res);
            }
        }
    }

    return slice.createOp(rewriter, op.getLoc());
}

template <>
LogicalResult MulPattern::transform(torq_hl::MulOp op, PatternRewriter &rewriter) const {
    auto sliceTaskOp = op.getInput1Offset() ? lowerElementwiseMulWithInput1Offset(op, rewriter)
                                            : lowerElementwiseMul(op, rewriter);
    rewriter.replaceOp(op, sliceTaskOp);
    return success();
}

} // namespace mlir::syna::torq
