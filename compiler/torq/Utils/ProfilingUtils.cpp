// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Utils/ProfilingUtils.h"

#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/TorqHw.h"
#include "torq/Utils/TorqUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

namespace mlir::syna::torq {

/// Compute MTU (Maximum Transfer Unit) efficiency for AXI burst transfers.
///
/// Each AXI burst transfers (1 << mtu) beats of 16 bytes each. Every burst
/// incurs a fixed setup overhead on the AXI bus:
///
///   Cycle 1:   ARVALID  – master sends the address
///   Cycle 2:   ARREADY  – interconnect / DDR controller accepts the request
///   Cycle 3-6: DDR latency – row open / column access / data fetch
///   Cycle 7:   first 16 B data beat arrives
///   Cycle 8+:  continuous 16 B per cycle
///
/// As MTU increases, the setup overhead is amortised over more data beats:
///
///   MTU 2  (4 beats)  => [setup] 16B 16B 16B 16B              [setup] ...
///   MTU 3  (8 beats)  => [setup] 16B 16B 16B 16B 16B 16B 16B 16B  [setup] ...
///   MTU 4  (16 beats) => [setup] 16B x16                          [setup] ...
///
/// MTU efficiency captures this overhead:
///
///   mtu_efficiency = 2^mtu / (2^mtu + setupBeats)
///
/// where setupBeats models the per-burst setup penalty in beat-equivalent cycles
/// (address phase + DDR latency). setupBeats is typically in the range [1, 3];
/// we use 1.5.
static double mtuEfficiency(unsigned mtu) {
    constexpr double setupBeats = 1.5;
    double beats = static_cast<double>(1u << mtu);
    return beats / (beats + setupBeats);
}

double dmaThroughputBytesPerCycle(unsigned mtu) {
    return TorqHw::get().getDmaThroughputBytesPerCycle() * mtuEfficiency(mtu);
}

uint64_t transferBytes(llvm::ArrayRef<int64_t> shape, int64_t elementSizeBytes) {
    uint64_t count = 1;
    for (auto dim : shape) {
        count *= static_cast<uint64_t>(dim);
    }
    return count * static_cast<uint64_t>(elementSizeBytes);
}

uint64_t estimateDmaCycles(uint64_t bytes, double throughputBytesPerCycle) {
    if (throughputBytesPerCycle <= 0.0) {
        return 0;
    }
    return static_cast<uint64_t>(std::ceil(static_cast<double>(bytes) / throughputBytesPerCycle));
}

uint64_t dmaNdlTransferBytes(mlir::syna::torq_hw::DmaNdlAttr ndl) {
    if (!ndl) {
        return 0;
    }

    uint64_t bytes = 1;
    for (auto dim : ndl.getDims()) {
        bytes *= static_cast<uint64_t>(dim.getCount());
    }
    return bytes;
}

// CDMA throughput factor depends on the CSS/NSS hardware configuration.
static double cdmaThroughputFactor() {
    auto hw = TorqHw::get();
    if (hw.getCSSConfigName() == "coral_v1" && hw.getNSSConfigName() == "nss_v1") {
        return 0.36;
    }
    return 0.8;
}

uint64_t cdmaTransferBytes(mlir::Value src) {
    auto shapedSrcType = mlir::dyn_cast<mlir::ShapedType>(src.getType());
    return shapedSrcType ? static_cast<uint64_t>(getEncodedDataSizeElements(shapedSrcType)) : 0;
}

uint64_t estimateCdmaCycles(uint64_t bytes) {
    return std::max<uint64_t>(
        1, static_cast<uint64_t>(std::ceil(bytes / (16.0 * cdmaThroughputFactor())))
    );
}

static size_t ndlCycle(torq_hw::RegNdlAttr attr) {
    size_t cycle = 1;
    for (auto dim : attr.getDims()) {
        if (dim.getType() == torq_hw::DimType::H) {
            cycle *= dim.getCount();
        }
    }
    return cycle;
}

static size_t ndlCycle(torq_hw::MemNdlAttr attr) {
    size_t cycle = 1;
    size_t aCycle = 1;
    uint32_t lWriteSize = 1;
    uint32_t xLineSize = 1;
    size_t yLines = 1;
    bool usingSdims = false;
    for (auto dim : attr.getDims()) {
        switch (dim.getType()) {
        case torq_hw::DimType::H:
            cycle *= dim.getCount();
            if (dim.getTag() == torq_hw::MemDimTag::A) {
                aCycle *= dim.getCount();
            }
            break;
        case torq_hw::DimType::L:
            lWriteSize *= dim.getCount();
            break;
        case torq_hw::DimType::S:
            if (dim.getTag() == torq_hw::MemDimTag::B || dim.getTag() == torq_hw::MemDimTag::X) {
                xLineSize *= dim.getCount();
                usingSdims = true;
            }
            if (dim.getTag() == torq_hw::MemDimTag::Y) {
                yLines *= dim.getCount();
            }
            break;
        }
    }

    // Use of SDIMs (DEQW) with small line-size (X-dim) can add overhead to the cycle count.
    // Use an approximation to account for this overhead which is normally negligible
    // except for very small line sizes.
    if (usingSdims) {
        if (xLineSize < lWriteSize) {
            // Each low-level write is split into multiple cycles
            cycle *= div_ceil(lWriteSize, xLineSize);
        }
        else {
            // Line ends inside the view, except those where a write ends, add one extra cycle each.
            // Note: the last line end is the end of the view, bytes after that point are dropped
            // so any partial write there doesn't add any extra cycle
            size_t g = std::gcd(lWriteSize, xLineSize);
            size_t innerLineEnds = std::min(yLines - 1, (aCycle * lWriteSize - 1) / xLineSize);
            size_t crossingWrites = innerLineEnds - innerLineEnds / (lWriteSize / g);
            cycle += crossingWrites * (cycle / aCycle);
        }
    }

    return cycle;
}

SliceTaskCycleCounts getSliceTaskCycleCounts(torq_hw::SliceTaskOp sliceTaskOp) {
    using torq_hw::NdlType;
    std::map<NdlType, size_t> memNdlCycles;
    for (auto &ndl : sliceTaskOp.getMemNdls())
        memNdlCycles[ndl.getType()] += ndlCycle(ndl);
    std::map<NdlType, size_t> regNdlCycles;
    for (auto &ndl : sliceTaskOp.getRegNdls())
        regNdlCycles[ndl.getType()] = ndlCycle(ndl);

    return {
        memNdlCycles[NdlType::DEDR], memNdlCycles[NdlType::DEWR], memNdlCycles[NdlType::DEBR],
        memNdlCycles[NdlType::DEQW], regNdlCycles[NdlType::CEDW], regNdlCycles[NdlType::CEDR],
        regNdlCycles[NdlType::CEWW], regNdlCycles[NdlType::CEWR], regNdlCycles[NdlType::CEPR],
        regNdlCycles[NdlType::ACBW], regNdlCycles[NdlType::ACBR], regNdlCycles[NdlType::ACPR],
    };
}

uint64_t SliceTaskCycleCounts::estimateTotal() const {
    size_t d_bus_cycle = std::max({dedr, cedw, cedr});
    size_t w_bus_cycle = std::max({dewr, ceww, cewr});
    size_t parallel_d_w_cycle = std::max(d_bus_cycle, w_bus_cycle);

    size_t b_bus_cycle = std::max({debr, acbw, acbr});
    size_t q_bus_cycle = std::max(deqw, acpr);
    size_t parallel_b_q_cycle = std::max(b_bus_cycle, q_bus_cycle);

    size_t p_bus_cycle = cepr;

    return std::max({parallel_d_w_cycle, parallel_b_q_cycle, p_bus_cycle});
}

uint64_t estimateSliceTaskCycles(torq_hw::SliceTaskOp sliceTaskOp) {
    return getSliceTaskCycleCounts(sliceTaskOp).estimateTotal();
}

} // namespace mlir::syna::torq
