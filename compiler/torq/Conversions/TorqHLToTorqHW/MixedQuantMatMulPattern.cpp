// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for the language governing use and
// distribution.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Y[1,N] = x[1,K] . dequant(wq[K,N]): int weights stream LRAM and are cast to
// bf16 on the WRAM load (never materialized). zp mode: scratch is
// partf | xrows | stage8, with xrows = (zp_sign * xsum) * zp = -xsum*zp.

#include "Patterns.h"

#include "torq/Utils/Kernel.h"
#include "torq/Utils/TorqUtils.h"

#include "torq/Utils/HwInfo.h"

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torq-lower-torqhl"

namespace mlir::syna::torq {

namespace {

// View dims: Blocked = x/weights per block, Rows = scale table / partials.
struct Blocked {
    enum { Block, Row, Vectors, Lanes };
};
struct Rows {
    enum { Row, Vectors, Lanes };
};

// x[k] x 8 weight columns; PRAM pair layout the ACT drain requires.
void buildMacPartialsTask(
    PatternRewriter &rewriter, Location loc, Slice &mac, Value x, Value wq, int wqRank, LData partf,
    int nB, int B, int wW, DType et, int32_t cMin, int32_t cMax
) {
    Slice &slice = mac;
    LData xD(x); // [K, wW]: x replicated across lanes by the raise
    xD.reshapeDim(0, {nB, B});
    LData wqD(wq); // [K, N] or already [nB, B, N]
    if (wqRank == 2)
        wqD.reshapeDim(0, {nB, B});
    wqD.vectorize(wW); // [nB, B, vectors, wW]
    For(auto g = slice.iterate(wqD.dim(Blocked::Block))) {
        For(auto jt = slice.iterate(wqD.dim(Blocked::Vectors))) {
            PData pdata;
            For(auto kk = slice.iterate(wqD.dim(Blocked::Row))) {
                IData xk = slice.iram.load(xD[g][kk]);         // 8 lanes
                WData w = slice.wram.load(wqD[g][kk][jt], et); // cast on load
                pdata = slice.alu.elementwiseProductAccumulate(xk, w);
            }
            For(auto av = slice.iterate(pdata.dim(PData::Vectors))) {
                QData res = slice.act.clamp(pdata[av], cMin, cMax);
                slice.append(partf[g], res);
            }
        }
    }
    slice.createOp(rewriter, loc);
}

// The zp correction, in two tasks: sum_k x[g*B+k] * zp_sign drained 8-wide
// into stage8, then multiplied by zp (cast on load) into the N-wide xrows.
void buildXsumCorrectionTasks(
    PatternRewriter &rewriter, Location loc, Value x, Value zp, Value zpSign, Value scratch, int nB,
    int B, int wW, int N, DType et, int32_t cMin, int32_t cMax
) {
    LData partfxr(scratch);
    partfxr.setShape({2, nB, N});
    LData stage8(scratch);
    stage8.setShape({nB, wW});
    stage8.setOffset(2 * nB * N);

    Slice xsumSlice("mqmm_xsum");
    LData xD(x);
    xD.reshapeDim(0, {nB, B});
    WData signW = xsumSlice.wram.load(LData(zpSign));
    For(auto g = xsumSlice.iterate(xD.dim(Blocked::Block))) {
        PData pdata;
        For(auto kk = xsumSlice.iterate(xD.dim(Blocked::Row))) {
            IData xk = xsumSlice.iram.load(xD[g][kk]);
            pdata = xsumSlice.alu.elementwiseProductAccumulate(xk, signW);
        }
        For(auto av = xsumSlice.iterate(pdata.dim(PData::Vectors))) {
            QData res = xsumSlice.act.clamp(pdata[av], cMin, cMax);
            xsumSlice.append(stage8[g], res);
        }
    }
    xsumSlice.createOp(rewriter, loc);

    Slice bcastSlice("mqmm_bcast");
    LData zpD(zp); // [nB, 1, N] or [nB, N]
    if (zpD.shape().size() == 3)
        zpD.eraseDim(1);
    zpD.vectorize(wW);        // [nB, vectors, wW]
    LData xrows = partfxr[1]; // appended to a row at a time
    For(auto g = bcastSlice.iterate(zpD.dim(Rows::Row))) {
        For(auto jt = bcastSlice.iterate(zpD.dim(Rows::Vectors))) {
            IData s = bcastSlice.iram.load(stage8[g]);
            WData z = bcastSlice.wram.load(zpD[g][jt], et); // cast on load
            PData pdata = bcastSlice.alu.elementwiseProductAccumulate(s, z);
            For(auto av = bcastSlice.iterate(pdata.dim(PData::Vectors))) {
                QData res = bcastSlice.act.clamp(pdata[av], cMin, cMax);
                bcastSlice.append(xrows[g], res);
            }
        }
    }
    bcastSlice.createOp(rewriter, loc);
}

// Y[j] = sum_h sum_g D[h,g,j]*scale[g,j] over the nH halves of the scratch
// (partf, and in zp mode xrows -- the correction is just extra blocks in the
// same stream, against the same scale rows).
void buildFinalAccumulateTask(
    PatternRewriter &rewriter, Location loc, torq_hl::MixedQuantMatMulOp op, Value scale,
    Value scratch, Value y, int nH, int nB, int wW, int N, int32_t cMin, int32_t cMax
) {
    Slice slice("mqmm_final");
    LData partf(scratch); // partf(|xrows) as one [nH, nB, N] stream
    partf.setShape({nH, nB, N});
    partf.vectorize(wW);
    LData ws(scale); // [nB, 1, N]
    ws.eraseDim(1);
    ws.vectorize(wW);
    // The op's result is [1, 1, N]; drain it as one run of N values.
    LData yD(y);
    while (yD.shape().size() > 1)
        yD.eraseDim(0);
    For(auto jt = slice.iterate(ws.dim(Rows::Vectors))) {
        PData pdata;
        For(auto h = slice.iterate(partf.dim(0))) {
            For(auto g = slice.iterate(ws.dim(Rows::Row))) {
                IData i = slice.iram.load(partf[h][g][jt]);
                WData w = slice.wram.load(ws[g][jt]);
                pdata = slice.alu.elementwiseProductAccumulate(i, w);
            }
        }
        For(auto av = slice.iterate(pdata.dim(PData::Vectors))) {
            QData res = slice.act.clamp(pdata[av], cMin, cMax);
            slice.append(yD, res);
        }
    }
    auto taskOp = slice.createOp(rewriter, loc);
    rewriter.replaceOp(op, taskOp);
}

} // namespace

template <>
LogicalResult MixedQuantMatMulPattern::transform(
    torq_hl::MixedQuantMatMulOp op, PatternRewriter &rewriter
) const {
    Location loc = op.getLoc();
    constexpr DType kElemType = DType::bf16; // bf16 end to end
    const int32_t cMin = minVal(kElemType), cMax = maxVal(kElemType);

    Value y = op.getInit();
    Value x = op.getX();
    Value wq = op.getWq();
    Value scale = op.getScale();
    Value zp = op.getZp();
    Value scratch = op.getScratch();

    LData wqL(wq);
    const int wqRank = wqL.shape().size();
    if (wqRank != 2 && wqRank != 3)
        return op.emitError() << "wq must be rank 2 [K,N] or rank 3 [nB,B,N]";
    const int N = wqL.dim(wqRank - 1);
    const int K = wqRank == 3 ? wqL.dim(0) * wqL.dim(1) : wqL.dim(0);
    const int B = static_cast<int>(op.getBlockSize());
    if (B <= 0 || K % B != 0)
        return op.emitError() << "K=" << K << " must be a multiple of block_size=" << B;
    const int nB = K / B;

    const bool hasZp = zp != nullptr;
    if (hasZp != (op.getZpSign() != nullptr))
        return op.emitError() << "zp and zp_sign must be given together";

    // Drain width (8 on SL2610); must match the raise's kMqmmDrain.
    Slice macSlice("mqmm_mac");
    const int wW = macSlice.act.width(kElemType, kElemType);
    assert(
        wW == HwInfo::act_width / 2 && "MQMM kernel drain width must match the raise's kMqmmDrain"
    );
    // The scale and zp rows are read in whole drain groups.
    if (N % wW != 0)
        return op.emitError() << "N=" << N << " must be a multiple of the drain width " << wW;

    // scratch = partf[nB,N] | (zp) xrows[nB,N] | stage8[nB,wW]
    LData partfxr(scratch);
    partfxr.setShape({hasZp ? 2 : 1, nB, N});

    buildMacPartialsTask(
        rewriter, loc, macSlice, x, wq, wqRank, partfxr[0], nB, B, wW, kElemType, cMin, cMax
    );
    if (hasZp)
        buildXsumCorrectionTasks(
            rewriter, loc, x, zp, op.getZpSign(), scratch, nB, B, wW, N, kElemType, cMin, cMax
        );
    buildFinalAccumulateTask(
        rewriter, loc, op, scale, scratch, y, hasZp ? 2 : 1, nB, wW, N, cMin, cMax
    );
    return success();
}

} // namespace mlir::syna::torq
