// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Patterns.h"
#include "torq/Utils/Kernel.h"
#include "torq/Utils/TorqUtils.h"

#define DEBUG_TYPE "torq-lower-torqhl"

namespace mlir::syna::torq {

static Act::ShiftMode toShiftMode(torq_hl::ShiftModeEnum opType) {
    switch (opType) {
    case torq_hl::ShiftModeEnum::LSR:
        return Act::ShiftMode::lsr;
    case torq_hl::ShiftModeEnum::LSL:
        return Act::ShiftMode::lsl;
    case torq_hl::ShiftModeEnum::ASR:
        return Act::ShiftMode::asr;
    case torq_hl::ShiftModeEnum::ASL:
        break;
    }
    assert(false && "Unsupported shift mode");
}

// The ALU loads the two inputs side by side as int32 words
// The ACT shifts the values in the first half of the partials by the amounts in the second half
template <>
LogicalResult ElementWiseShiftPattern::transform(
    torq_hl::ElementWiseShiftOp op, PatternRewriter &rewriter
) const {
    // Define data tensors
    LData input1(op.getInput1());
    LData input2(op.getInput2());
    LData output(op.getInit());
    const DType elementType = input1.elementType();
    assert(isInt(elementType) && "Element type must be an integer");

    // Dimensions of the input data for processing
    struct In : Vectorized {
        enum {
            InputTensors, // Selects between the two input tensors
            NonDenseDims, // First (non-dense) data dimension if any
        };
    };

    input1.broadcastAs(output);
    input2.broadcastAs(output);

    int denseInDims = std::min(input1.denseDims(), input2.denseDims());
    int denseOutDims = output.denseDims();
    int denseDims = std::min(denseInDims, denseOutDims);

    // First half of the partials are the values to be shifted, the 2nd half are the shift amounts
    // Input vector must fit the act and twice the alu to be computed in one go
    Slice slice(stringifyShiftModeEnum(op.getOpType()).str());
    int vectorSize = std::min(slice.alu.iWidth(elementType) / 2, slice.act.width(elementType));
    input1.fuse(denseDims).vectorize(vectorSize);
    input2.fuse(denseDims).vectorize(vectorSize);
    LData input = LData::stack(rewriter, input1, input2, In::InputTensors);
    output.fuse(denseDims);

    slice.act.setRoundingMode(op.getRound() ? Act::Rounding::nearestUp : Act::Rounding::off);
    const int packFactor = sizeofType(getPackedType(elementType)) / sizeofType(elementType);

    For(auto ndd = slice.iterate(input.dims(In::NonDenseDims, In::Vectors))) {
        For(auto iv = slice.iterate(input.dim(In::Vectors))) {
            LData ldata = input[":"][ndd][iv];
            ldata.forceReshapeDim(-1, {(int)align_ceil(ldata.dim(-1), packFactor)});
            IData idata = slice.iram.load(ldata).bitCast(getPackedType(elementType));
            PData pdata = slice.alu.load(idata);
            QData res = slice.act.shift(pdata, toShiftMode(op.getOpType()));
            slice.append(output[ndd], res);
        }
    }

    rewriter.replaceOp(op, slice.createOp(rewriter, op.getLoc()));
    return success();
}

} // namespace mlir::syna::torq
