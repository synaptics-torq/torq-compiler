// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Patterns.h"
#include "torq/Utils/Kernel.h"
#include "torq/Utils/TorqUtils.h"

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torq-lower-torqhl"

namespace mlir::syna::torq {

static Alu::Mode opTypeToAluOpMode(torq_hl::ElementwiseOpEnum opType) {
    switch (opType) {
    case torq_hl::ElementwiseOpEnum::BITWISE_NOT:
        return Alu::Mode::bitNot;
    case torq_hl::ElementwiseOpEnum::LOGICAL_NOT:
        return Alu::Mode::logicalNot;
    default:
        break;
    }
    llvm::errs() << "Unsupported elementwise unary op: " << opType << "\n";
    assert(false && "Unsupported elementwise unary op");
    return {};
}

template <>
LogicalResult ElementWiseUnaryPattern::transform(
    torq_hl::ElementWiseUnaryOp op, PatternRewriter &rewriter
) const {
    struct In : Vectorized {
        enum { NonDenseDims };
    };

    LData input(op.getInput());
    LData output(op.getInit());

    Slice slice(std::string("Eltwise-") + std::string(stringifyElementwiseOpEnum(op.getOpType())));
    int vectorSize = slice.act.width(input.elementType());
    input.fuse(std::min(input.denseDims(), output.denseDims())).vectorize(vectorSize);

    For(auto ndd = slice.iterate(input.dims(In::NonDenseDims, In::Vectors))) {
        For(auto iv = slice.iterate(input.dim(In::Vectors))) {
            IData idata = slice.iram.load(input[ndd][iv]);
            PData pdata = slice.alu.accumulate(idata, opTypeToAluOpMode(op.getOpType()));
            QData res = slice.act.load(pdata);
            slice.append(output[ndd], res);
        }
    }

    rewriter.replaceOp(op, slice.createOp(rewriter, op.getLoc()));

    return success();
}

} // namespace mlir::syna::torq
