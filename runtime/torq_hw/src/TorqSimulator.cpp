// Copyright 2024 Synaptics
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TorqSimulator.h"
#include "MpactCSSSimulation.h"

#include "torq_cm.h"
#include "css_sw/common/css_sw_reg_inc.h"
#include "reg/torq_css_regs.h"
#include "reg/torq_nss_regs.h"
#include "reg/torq_regs_host_view.h"

#include "iree/hal/local/executable_library.h"
#include "iree/base/tooling/flags.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <iostream>

#ifndef RT_BUILD
IREE_FLAG(int32_t, torq_sim_timeout_seconds, 300,
          "Maximum wait per NSS job in seconds; not a whole-model timeout (must be positive)");
#else
static constexpr int32_t FLAG_torq_sim_timeout_seconds = 300;
#endif

// mprotect works on whole host pages: 4 KB on x86-64 and most arm64 Linux
// kernels, 16 KB on macOS arm64.
static size_t hostPageSize() {
    static const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    return page;
}

using namespace std;

namespace synaptics {

typedef void (*simulator_fun)(void *);

bool TorqSimulator::open() {
    if (FLAG_torq_sim_timeout_seconds <= 0) {
        cerr << "torq_sim_timeout_seconds must be positive" << endl;
        return false;
    }

    // One fixed host mapping for the whole XRAM span: the cmodel indexes it
    // directly by address, so the base pointer must never move. In
    // MappedRegions mode the span is reserved PROT_NONE and committed per
    // mapDeviceBufferAt(); in Contiguous mode it is committed up front.
    int prot = PROT_NONE;
    if (_xramMode == TorqHwXramMode::Contiguous) {
        prot = PROT_READ | PROT_WRITE;
    }
    void *p = mmap(nullptr, _xramSize, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        cerr << "Failed to reserve XRAM span of " << _xramSize << " bytes" << endl;
        return false;
    }
    _xram = static_cast<uint8_t *>(p);
    _xramMapped = _xramSize;
    if (_xramMode == TorqHwXramMode::Contiguous) {
        memset(_xram, 0x77, _xramSize);
    }

    cm = torq_cm_open(_xram, _xramStartAddr, _xramSize);

    torq_cm__set_css_cpu_code(cm, &run_cpu_mpact_binary);

    if (!cm) {
        cerr << "Failed to open CModel" << endl;
        return false;
    }

    _open_timer.start();
    return true;
}

void TorqSimulator::setDumpDirectory(std::string dump_dir) {
    _dump_dir = dump_dir;
    if (cm) {        
        torq_cm_set_dump(cm, _dump_dir.c_str());
    }
}

bool TorqSimulator::close() {
    int rc = cm ? torq_cm_close(cm) : 0;
    cm = nullptr;
    if (_xram) {
        munmap(_xram, _xramMapped);
        _xram = nullptr;
        _xramMapped = 0;
    }
    return rc >= 0;
}

TorqSimulator::~TorqSimulator() {
    if (_xram) {
        munmap(_xram, _xramMapped);
        _xram = nullptr;
    }
}

Timer::Duration TorqSimulator::waitTimeout() {
    return Timer::Duration(FLAG_torq_sim_timeout_seconds) * 1000000;
}

bool TorqSimulator::wfi() { return true; }

bool TorqSimulator::cli() { return true; }

bool TorqSimulator::writeReg32(uint32_t addr, uint32_t data) {
    return torq_cm_write32(cm, addr, &data) >= 0;
}

bool TorqSimulator::readReg32(uint32_t addr, uint32_t &data) const {
    return torq_cm_read32(cm, addr, &data) >= 0;
}

bool TorqSimulator::writeLram32(uint32_t addr, uint32_t data) {
    return torq_cm_write32(cm, addr, &data) >= 0;
}

bool TorqSimulator::readLram32(uint32_t addr, uint32_t &data) const {
    return torq_cm_read32(cm, addr, &data) >= 0;
}

bool TorqSimulator::writeXram(uint32_t addr, size_t size, const void *dataIn) {
    if (addr < _xramStartAddr || addr + size > _xramSize + _xramStartAddr) {
        cerr << "Out of range write" << " addr " << addr << " size " << size << " _xramSize "
             << _xramSize << " _xramStartAddr " << _xramStartAddr << endl;
        return false;
    }
    uint8_t *p = _xram + (size_t)addr - _xramStartAddr;
    memcpy(p, dataIn, size);
    return true;
}

bool TorqSimulator::readXram(uint32_t addr, size_t size, void *dataOut) const {
    if (addr < _xramStartAddr || addr + size > _xramSize + _xramStartAddr) {
        cerr << "Out of range read " << " addr " << addr << " size " << size << " _xramSize "
             << _xramSize << " _xramStartAddr " << _xramStartAddr << endl;
        return false;
    }
    const uint8_t *p = _xram + addr - _xramStartAddr;
    memcpy(dataOut, p, size);
    return true;
}


const void * TorqSimulator::startXramReadAccess(uint32_t addr) const {
    return _xram + addr - _xramStartAddr;
}

bool TorqSimulator::endXramReadAccess() {
    return true;
}

void * TorqSimulator::startXramWriteAccess(uint32_t addr) {
    return _xram + addr - _xramStartAddr;
}

bool TorqSimulator::endXramWriteAccess() {
    return true;
}

std::optional<TorqDeviceBuffer> TorqSimulator::mapDeviceBufferAt(uint32_t xramAddr, size_t size) {
    if (_xramMode != TorqHwXramMode::MappedRegions) {
        return std::nullopt;
    }
    // Commit the host pages backing [xramAddr, xramAddr+size). The whole span
    // is reserved, so this is mprotect + the 0x77 canary fill. Callers map all
    // of an executable's regions before writing any data, and the fill covers
    // only this buffer, so it never clobbers live contents, even in a host page
    // shared with another buffer.
    const size_t page = hostPageSize();
    size_t begin = (size_t)xramAddr - _xramStartAddr;
    size_t alignedBegin = begin & ~(page - 1);
    size_t alignedEnd = (begin + size + page - 1) & ~(page - 1);
    if (alignedEnd > _xramSize) {
        cerr << "mapDeviceBufferAt out of span: addr " << xramAddr << " size " << size << endl;
        return std::nullopt;
    }
    {
        std::lock_guard<std::mutex> lock(_pageRefsMutex);
        if (mprotect(_xram + alignedBegin, alignedEnd - alignedBegin, PROT_READ | PROT_WRITE) !=
            0) {
            cerr << "mapDeviceBufferAt mprotect failed: " << strerror(errno) << endl;
            return std::nullopt;
        }
        for (size_t offset = alignedBegin; offset < alignedEnd; offset += page) {
            _pageRefs[offset]++;
        }
    }
    memset(_xram + begin, 0x77, size);
    TorqDeviceBuffer buffer{};
    buffer.handle = TORQ_HW_INVALID_FD;
    buffer.mapped = _xram + begin;
    buffer.requestedSize = size;
    buffer.allocatedSize = alignedEnd - alignedBegin;
    buffer.mode = TORQ_HW_DEVICE_BUFFER_MODE_MALLOC;
    return buffer;
}

void TorqSimulator::unmapDeviceBuffer(uint32_t xramAddr, TorqDeviceBuffer &buffer) {
    // The pages belong to the shared span; decommit them instead of freeing,
    // except the ones another mapped buffer still uses.
    if (buffer.mapped) {
        const size_t page = hostPageSize();
        size_t alignedBegin = ((size_t)xramAddr - _xramStartAddr) & ~(page - 1);
        size_t alignedEnd = alignedBegin + buffer.allocatedSize;
        std::lock_guard<std::mutex> lock(_pageRefsMutex);
        for (size_t offset = alignedBegin; offset < alignedEnd; offset += page) {
            auto it = _pageRefs.find(offset);
            if (it != _pageRefs.end() && --it->second > 0) {
                continue;
            }
            if (it != _pageRefs.end()) {
                _pageRefs.erase(it);
            }
            mprotect(_xram + offset, page, PROT_NONE);
        }
    }
    buffer.mapped = nullptr;
}

} // namespace synaptics
