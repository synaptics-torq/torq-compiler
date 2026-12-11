// Copyright 2026 Synaptics
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TorqAstraMachina.h"
#include "TorqAstraMachinaRTOS.h"
#include "TorqUtils.h"
#include "torq_regs.h"

/* Forward declarations for driver-level functions (torq.c, C linkage).
 * Declared here directly to avoid a build-time dependency on torq.h. */
extern "C" {
    int      torq_get_hw_id(uint32_t *hw_id);
    void     torq_write_reg(uint32_t addr, uint32_t val);
    uint32_t torq_read_reg(uint32_t addr);
    void     torq_open(void);
    void     torq_close(void);
    void     torq_load(void);
    void     torq_release(void);
    void     torq_start(uint32_t lram_addr);
    int      torq_wait(int nss_cfg, int xr_cfg, int xw_cfg, int slc0_cfg, int slc1_cfg);
    void     torq_write_xram(uint32_t addr, size_t size, const void *data);
    void     torq_read_xram(uint32_t addr, size_t size, void *data);
    void     torq_write_lram(uint32_t addr, size_t size, const void *data);
    void     torq_read_lram(uint32_t addr, size_t size, void *data);
}

using namespace std;

namespace synaptics {

std::unique_ptr<TorqHw> getAstraMachina(uint32_t xramStartAddr, size_t xramSize, TorqHwXramMode xramMode) {
    if (xramMode != TorqHwXramMode::Contiguous) {
        LOGE << "TorqAstraMachinaRTOS: MappedRegions XRAM mode is not supported on RTOS";
        return nullptr;
    }
    return std::make_unique<TorqAstraMachinaRTOS>(xramStartAddr, xramSize);
}

TorqAstraMachinaRTOS::~TorqAstraMachinaRTOS() {
    for (auto &window : _windows) {
        freeDeviceBuffer(window.second);
    }
    _windows.clear();
}

TorqAstraMachinaRTOS::TorqAstraMachinaRTOS(uint32_t xramStartAddr, size_t xramSize)
    : TorqHw(Type::ASTRA_MACHINA), _xramStartAddr(xramStartAddr), _xramSize(xramSize)
{
    LOGD << "TorqAstraMachinaRTOS Constructor: xramStartAddr: 0x" << xramStartAddr << " xramSize: " << xramSize;
}

bool TorqAstraMachinaRTOS::open() {
    LOGD << "TorqAstraMachinaRTOS::open";
    ::torq_open();
    return true;
}

bool TorqAstraMachinaRTOS::close() {
    ::torq_close();
    return true;
}

bool TorqAstraMachinaRTOS::acquire() {
    LOGD << "TorqAstraMachinaRTOS::acquire";
    if (!TorqHw::acquire()) {
        return false;
    }
    ::torq_load();
    return true;
}

bool TorqAstraMachinaRTOS::start(uint32_t lramAddr) {
    LOGD << "TorqAstraMachinaRTOS::start lramAddr=0x" << lramAddr;
    ::torq_start(lramAddr);
    return true;
}

bool TorqAstraMachinaRTOS::wait(bool nssCfg, bool slice1Cfg, bool slice2Cfg, bool dmaInCfg, bool dmaOutCfg) {
    int done = ::torq_wait(nssCfg, dmaInCfg, dmaOutCfg, slice1Cfg, slice2Cfg);
    if (!done) {
        LOGE << "TorqAstraMachinaRTOS::wait timeout";
        return false;
    }
    LOGD << "TorqAstraMachinaRTOS::wait completed";
    return true;
}

bool TorqAstraMachinaRTOS::end() {
    return true;
}

bool TorqAstraMachinaRTOS::wfi() {
    return true;
}

bool TorqAstraMachinaRTOS::cli() {
    return true;
}

bool TorqAstraMachinaRTOS::writeReg32(uint32_t addr, uint32_t data) {
    ::torq_write_reg(TORQ_BASE_ADDR + addr, data);
    return true;
}

bool TorqAstraMachinaRTOS::readReg32(uint32_t addr, uint32_t & data) const {
    data = ::torq_read_reg(TORQ_BASE_ADDR + addr);
    return true;
}

bool TorqAstraMachinaRTOS::writeLram32(uint32_t addr, uint32_t data) {
    ::torq_write_lram(addr, sizeof(data), &data);
    return true;
}

bool TorqAstraMachinaRTOS::readLram32(uint32_t addr, uint32_t & data) const {
    ::torq_read_lram(addr, sizeof(data), &data);
    return true;
}

bool TorqAstraMachinaRTOS::writeXram(uint32_t addr, size_t size, const void *dataIn) {
    ::torq_write_xram(addr, size, dataIn);
    return true;
}

bool TorqAstraMachinaRTOS::readXram(uint32_t addr, size_t size, void *dataOut) const {
    ::torq_read_xram(addr, size, dataOut);
    return true;
}

bool TorqAstraMachinaRTOS::writeLram(uint32_t addr, size_t size, const void *dataIn) {
    ::torq_write_lram(addr, size, dataIn);
    return true;
}

bool TorqAstraMachinaRTOS::readLram(uint32_t addr, size_t size, void *dataOut) const {
    ::torq_read_lram(addr, size, dataOut);
    return true;
}

// Direct XRAM access hands the caller a raw pointer and no size, so the cache
// is maintained over the whole executable window that holds the address (the
// window is the executable's footprint). Flushing before invalidating writes
// back CPU-dirty lines first, so the invalidate never discards data. Writes
// are flushed again when the access ends so the NPU sees them. Addresses
// outside any window are returned unchanged, as before. The Zephyr driver's
// torq_read_xram()/torq_write_xram() do their own cache maintenance; this path
// bypasses them, so it is done here.
static void syncWindowCache(TorqDeviceBuffer window, bool invalidate) {
    const size_t length = window.requestedSize;
    iree_status_t status = torq_hw_device_buffer_flush_range(&window, 0, length);
    if (iree_status_is_ok(status) && invalidate) {
        status = torq_hw_device_buffer_invalidate_range(&window, 0, length);
    }
    if (!iree_status_is_ok(status)) {
        LOGE << "TorqAstraMachinaRTOS: XRAM window cache maintenance failed: "
             << iree_status_code_string(iree_status_code(status));
        iree_status_ignore(status);
    }
}

bool TorqAstraMachinaRTOS::findWindow(uint32_t xramAddr, TorqDeviceBuffer &window) const {
    auto it = _windows.upper_bound(xramAddr);
    if (it == _windows.begin()) {
        return false;
    }
    --it;
    if (static_cast<uint64_t>(xramAddr) >= static_cast<uint64_t>(it->first) + it->second.requestedSize) {
        return false;
    }
    window = it->second;
    return true;
}

const void * TorqAstraMachinaRTOS::startXramReadAccess(uint32_t xramAddr) const {
    TorqDeviceBuffer window{};
    if (findWindow(xramAddr, window)) {
        syncWindowCache(window, /*invalidate=*/true);
    }
    return (const void *)(uintptr_t)xramAddr;
}

bool TorqAstraMachinaRTOS::endXramReadAccess() {
    return true;
}

void * TorqAstraMachinaRTOS::startXramWriteAccess(uint32_t xramAddr) {
    TorqDeviceBuffer window{};
    if (findWindow(xramAddr, window)) {
        syncWindowCache(window, /*invalidate=*/true);
        _writeWindow = window;
        _writeWindowActive = true;
    }
    return (void *)(uintptr_t)xramAddr;
}

bool TorqAstraMachinaRTOS::endXramWriteAccess() {
    if (_writeWindowActive) {
        syncWindowCache(_writeWindow, /*invalidate=*/false);
        _writeWindowActive = false;
    }
    return true;
}

bool TorqAstraMachinaRTOS::release() {
    if (!TorqHw::release()) {
        return false;
    }
    ::torq_release();
    return true;
}

bool TorqAstraMachinaRTOS::isHwCompatible(int32_t hwId) const {
    uint32_t currentHwId = 0;
    if (::torq_get_hw_id(&currentHwId) != 0) {
        LOGE << "Cannot verify hardware compatibility - hardware ID query failed";
        return false;
    }

    bool isCompatible = (currentHwId == static_cast<uint32_t>(hwId));
    if (!isCompatible) {
        LOGE << "Hardware mismatch: executable requires hw_id=" << hwId
             << ", but current hardware has hw_id=" << currentHwId;
    }
    return isCompatible;
}

std::optional<TorqDeviceBuffer> TorqAstraMachinaRTOS::allocateDeviceBuffer(size_t size) {
    TorqDeviceBuffer buffer{};
    iree_status_t status =
        torq_hw_device_buffer_allocate(TORQ_HW_DEVICE_BUFFER_MODE_RTOS_CACHED, size, &buffer);
    if (!iree_status_is_ok(status)) {
        LOGE << "Failed to allocate device buffer: "
             << iree_status_code_string(iree_status_code(status));
        iree_status_ignore(status);
        return std::nullopt;
    }
    return buffer;
}

void TorqAstraMachinaRTOS::freeDeviceBuffer(TorqDeviceBuffer &buffer) {
    iree_status_t status = torq_hw_device_buffer_free(&buffer);
    if (!iree_status_is_ok(status)) {
        LOGE << "Failed to free device buffer: "
             << iree_status_code_string(iree_status_code(status));
        iree_status_ignore(status);
    }
}

std::optional<TorqDeviceBuffer> TorqAstraMachinaRTOS::mapDeviceBufferAt(uint32_t xramAddr, size_t size) {
    auto it = _windows.upper_bound(xramAddr);
    if (it == _windows.begin()) {
        LOGE << "TorqAstraMachinaRTOS: no reserved window covers XRAM address 0x" << std::hex << xramAddr << std::dec;
        return std::nullopt;
    }
    --it;
    const uint64_t windowEnd = static_cast<uint64_t>(it->first) + it->second.requestedSize;
    if (static_cast<uint64_t>(xramAddr) + size > windowEnd) {
        LOGE << "TorqAstraMachinaRTOS: range at 0x" << std::hex << xramAddr << std::dec
             << " size " << size << " is outside the reserved window";
        return std::nullopt;
    }
    TorqDeviceBuffer view = it->second;
    view.dataOffset += xramAddr - it->first;
    view.requestedSize = size;
    return view;
}

void TorqAstraMachinaRTOS::unmapDeviceBuffer(uint32_t xramAddr, TorqDeviceBuffer &buffer) {
}

// Windows are cached APSRAM. Cache maintenance for the driver's torq_write_xram()/
// torq_read_xram() is done in the driver; direct window access is maintained in
// startXram*Access()/endXramWriteAccess() (see syncWindowCache()).
std::optional<uint32_t> TorqAstraMachinaRTOS::reserveWindow(size_t size) {
    auto buffer = allocateDeviceBuffer(size);
    if (!buffer) {
        return std::nullopt;
    }
    const uint32_t placed = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(torq_hw_device_buffer_data(&*buffer)));
    _windows.emplace(placed, *buffer);
    return placed;
}

void TorqAstraMachinaRTOS::releaseWindow(uint32_t xramAddr) {
    auto it = _windows.find(xramAddr);
    if (it == _windows.end()) {
        return;
    }
    freeDeviceBuffer(it->second);
    _windows.erase(it);
}

} // namespace synaptics
