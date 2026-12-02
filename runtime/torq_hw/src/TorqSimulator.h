// Copyright 2024 Synaptics
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "TorqHw.h"
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace synaptics {

class TorqSimulator: public TorqHw {
  public:
    // Contiguous mode: XRAM is one contiguous host allocation of xram_size,
    // filled with the 0x77 canary. MappedRegions mode: xram_size is a virtual
    // span reserved PROT_NONE and committed per mapDeviceBufferAt(); the
    // cmodel still sees one fixed base pointer. We use 0x77 which is visually
    // visible and a big value as both an int and a float exponent so it is
    // more likely to show up in the results if used by mistake.
    TorqSimulator(
        uint32_t xram_start_addr, size_t xram_size,
        TorqHwXramMode xramMode = TorqHwXramMode::Contiguous)
        : TorqHw(Type::SIMULATOR), _xramStartAddr(xram_start_addr), _xramSize(xram_size),
          _xramMode(xramMode) {}

    ~TorqSimulator() override;

    bool open() override;
    bool close() override;
    Timer::Duration waitTimeout() override;

    bool writeXram(uint32_t addr, size_t size, const void *dataIn) override;
    bool readXram(uint32_t addr, size_t size, void *dataOut) const override;
    const void * startXramReadAccess(uint32_t xramAddr) const override;
    bool endXramReadAccess() override;
    void * startXramWriteAccess(uint32_t xramAddr) override;
    bool endXramWriteAccess() override;

    std::optional<TorqDeviceBuffer> mapDeviceBufferAt(uint32_t xramAddr, size_t size) override;
    void unmapDeviceBuffer(uint32_t xramAddr, TorqDeviceBuffer &buffer) override;

    void setDumpDirectory(std::string dump_dir) override;

  private:
    /// CModel handle
    void * cm{};

    /// XRAM start address
    const uint32_t _xramStartAddr;
    /// XRAM size (bytes); a virtual span in MappedRegions mode
    const size_t _xramSize;
    const TorqHwXramMode _xramMode;
    /// XRAM content: one mmap'ed region. Contiguous mode commits the whole
    /// span at open(); MappedRegions mode reserves PROT_NONE and commits at
    /// mapDeviceBufferAt().
    uint8_t* _xram{nullptr};
    size_t _xramMapped{0};
    /// MappedRegions mode: how many mapped buffers use each host page, by
    /// offset in the span. Buffers are 4 KB aligned in XRAM, so with larger
    /// host pages (16 KB on macOS arm64) two buffers can share a page, which
    /// must stay committed until both are unmapped.
    std::unordered_map<size_t, uint32_t> _pageRefs;
    std::mutex _pageRefsMutex;
    /// directory where to dump the CModel data
    std::string _dump_dir{};

    /// how many times start has been called
    int job_id{0};

    bool wfi() override;
    bool cli() override;
    bool writeReg32(uint32_t addr, uint32_t data) override;
    bool readReg32(uint32_t addr, uint32_t & data) const override;
    bool writeLram32(uint32_t addr, uint32_t data) override;
    bool readLram32(uint32_t addr, uint32_t & data) const override;
};

} // namespace synaptics

