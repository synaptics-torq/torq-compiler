// Copyright 2025 Synaptics
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TorqAstraMachina.h"
#include "TorqAstraMachinaLinux.h"
#include "TorqUtils.h"
#include "reg/torq_regs_host_view.h"
#include "reg/torq_nss_regs.h"
#include "reg/torq_css_regs.h"
#include <linux/dma-buf.h>

#include <algorithm>
#include <iostream>
#include <cerrno>
#include <cstring>
#include <vector>

extern "C" {
  #include <sys/types.h>
  #include <sys/stat.h>
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <unistd.h>
}

using namespace std;


#define TORQ_NODE "/dev/torq"

#define DMABUF_USE_UNCACHED

namespace synaptics {

std::unique_ptr<TorqHw> getAstraMachina(uint32_t xramStartAddr, size_t xramSize, TorqHwXramMode xramMode) {
    return std::make_unique<TorqAstraMachinaLinux>(xramStartAddr, xramSize, xramMode);
}

TorqAstraMachinaLinux::~TorqAstraMachinaLinux() {
    // Clean up network if still active
    if (_networkActive) {
        stopNetwork();
        destroyNetwork();
    }
    close();
}

TorqAstraMachinaLinux::TorqAstraMachinaLinux(uint32_t xramStartAddr, size_t xramSize, TorqHwXramMode xramMode)
    : TorqHw(Type::ASTRA_MACHINA), _xramStartAddr(xramStartAddr), _xramSize(xramSize), _xramMode(xramMode) {
    _xramVBase = NULL;
    alignXram();
}

void TorqAstraMachinaLinux::alignXram() {
    /* align xram start to 4K for mapping IOVA region */
    _xramStartAligned = _xramStartAddr;
    _xramSizeAligned = _xramSize;
    _alignOffset = _xramStartAddr%ALIGN_4K;

    if (_alignOffset) {
       _xramSizeAligned += _alignOffset;
    }
    _xramStartAligned -= _alignOffset;
    LOGD << "incoming xramstart " << _xramStartAddr << " size " << _xramSize << " adjusted: "
         << _xramStartAligned << " size " << _xramSizeAligned << " alignOffset " << _alignOffset << "\n";
}

bool TorqAstraMachinaLinux::open() {
    _torqDevNode = ::open(TORQ_NODE, O_RDWR | O_SYNC);
    if (_torqDevNode == kInvalidFd) {
        cerr << "torq node not available" << endl;
        close();
        return false;
    }

    iree_status_t node_status = torq_hw_dma_heap_node_acquire();
    if (!iree_status_is_ok(node_status)) {
        cerr << "failed to acquire dma heap nodes: "
             << iree_status_code_string(iree_status_code(node_status)) << endl;
        iree_status_ignore(node_status);
        close();
        return false;
    }
    _dmaHeapNodeAcquired = true;

    // In MappedRegions mode the address space starts empty: the network is
    // created lazily when the first buffer is mapped (mapDeviceBufferAt).
    if (_xramMode == TorqHwXramMode::MappedRegions) {
        _open_timer.start();
        return true;
    }

    if (!setupXramSpace()) {
        cerr << "Failed to configure xram memory" << endl;
        close();
        return false;
    }

    if (!createNetwork()) {
        cerr << "Failed to create network during initialization" << endl;
        close();
        return false;
    }

    _open_timer.start();
    LOGD << "Network " << _networkId << " created on open()";
    return true;
}

bool TorqAstraMachinaLinux::close() {
    // Clean up network if still active
    if (_networkActive) {
        stopNetwork();
    }
    if (_networkId != kInvalidNetworkId) {
        destroyNetwork();
    }
    for (auto &region : _regions) {
        TorqHw::freeDeviceBuffer(region.buffer);
    }
    _regions.clear();
    if (_xramMode == TorqHwXramMode::Contiguous) {
        TorqHw::freeDeviceBuffer(_xramBuffer);
    }
    _dmabufHandle = kInvalidFd;
    _xramVBase = nullptr;
    if (_dmaHeapNodeAcquired) {
        torq_hw_dma_heap_node_release();
        _dmaHeapNodeAcquired = false;
    }
    if (_torqDevNode != kInvalidFd) {
        ::close(_torqDevNode);
        _torqDevNode = kInvalidFd;
    }
    return true;
}

bool TorqAstraMachinaLinux::wfi() {
    return true;
}

bool TorqAstraMachinaLinux::cli() {
    return true;
}

static void write32(uint8_t *base, uint32_t addr, uint32_t data)
{
    volatile uint32_t *p = (volatile uint32_t *)(base + addr);
    *p = data;
}

static uint32_t read32(const uint8_t *base, uint32_t addr)
{
    volatile uint32_t *p = (volatile uint32_t *)(base + addr);
    return *p;
}

bool TorqAstraMachinaLinux::writeReg32(uint32_t addr, uint32_t data) {
    /* register access should go via kernel module */
    return false;
}

bool TorqAstraMachinaLinux::readReg32(uint32_t addr, uint32_t & data) const {
    /* register access should go via kernel module */
    return false;
}

bool TorqAstraMachinaLinux::writeLram32(uint32_t addr, uint32_t data) {
    /* LRAM access should go via kernel module */
    return false;
}

bool TorqAstraMachinaLinux::readLram32(uint32_t addr, uint32_t & data) const {
    /* LRAM access should go via kernel module */
    return false;
}

bool TorqAstraMachinaLinux::startXramAccess() const {
#if defined (DMABUF_USE_UNCACHED)
    return true;
#else
    if (_xramAccessActive) {
        return true;
    }

    struct dma_buf_sync sync = {0};
    sync.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW;
    if (ioctl(_dmabufHandle, DMA_BUF_IOCTL_SYNC, &sync)) {
        cerr << "error in dmabuf start sync ioctl\n";
        return false;
    }
    _xramAccessActive = true;
    return true;
#endif
}

bool TorqAstraMachinaLinux::endXramAccess() const {
#if defined (DMABUF_USE_UNCACHED)
    return true;
#else
    if (!_xramAccessActive) {
        return true;
    }
    struct dma_buf_sync sync = {0};
    sync.flags = DMA_BUF_SYNC_END  | DMA_BUF_SYNC_RW;
    if (ioctl(_dmabufHandle, DMA_BUF_IOCTL_SYNC, &sync)) {
        cerr << "error in dmabuf end sync ioctl\n";
        return false;
    }
    _xramAccessActive = false;
    return true;
#endif
}

const void * TorqAstraMachinaLinux::startXramReadAccess(uint32_t addr) const {
    // TODO check bounds with size and use DMA_BUF_SYNC_READ for read only access
    if (!startXramAccess()) {
        return nullptr;
    }
    if (_xramMode == TorqHwXramMode::MappedRegions) {
        return regionHostPtr(addr, 1);
    }
    return reinterpret_cast<const void*>(_xramVBase + _alignOffset + (addr - _xramStartAddr));
}

bool TorqAstraMachinaLinux::endXramReadAccess() {
    // TODO use DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ for read only access
    return endXramAccess();
}

void * TorqAstraMachinaLinux::startXramWriteAccess(uint32_t addr) {
    // TODO check bounds and use DMA_BUF_SYNC_WRITE for write access
    if (!startXramAccess()) {
        return nullptr;
    }
    if (_xramMode == TorqHwXramMode::MappedRegions) {
        return regionHostPtr(addr, 1);
    }
    return reinterpret_cast<void*>(_xramVBase + _alignOffset + (addr - _xramStartAddr));
}

bool TorqAstraMachinaLinux::endXramWriteAccess() {
    // TODO use DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE for write access
    return endXramAccess();
}


bool TorqAstraMachinaLinux::writeXram(uint32_t addr, size_t size, const void *dataIn) {
    uint8_t *p;
    if (_xramMode == TorqHwXramMode::MappedRegions) {
        p = regionHostPtr(addr, size);
        if (!p) {
            cerr << "xram_write: no mapped region covers addr 0x" << std::hex << addr
                 << " size " << std::dec << size << "\n";
            return false;
        }
    } else {
        p = _xramVBase + _alignOffset + (addr - _xramStartAddr);
        if ((p < _xramVBase) || (p + size) > (_xramVBase + _xramSizeAligned)) {
            cerr << "xram_write:acessing memory out of bounds\n";
            return false;
        }
    }

    if (!startXramAccess()) {
        return false;
    }
    memcpy((void*)p, dataIn, size);
    return endXramAccess();
}

bool TorqAstraMachinaLinux::readXram(uint32_t addr, size_t size, void *dataOut) const {
    const uint8_t *p;
    if (_xramMode == TorqHwXramMode::MappedRegions) {
        p = regionHostPtr(addr, size);
        if (!p) {
            cerr << "xram_read: no mapped region covers addr 0x" << std::hex << addr
                 << " size " << std::dec << size << "\n";
            return false;
        }
    } else {
        p = _xramVBase + _alignOffset + (addr - _xramStartAddr);
        if ((p < _xramVBase) || (p + size) > (_xramVBase + _xramSizeAligned)) {
            cerr << "xram_read:acessing memory out of bounds\n";
            return false;
        }
    }

    if (!startXramAccess()) {
         return false;
    }
    memcpy(dataOut, p, size);
    return endXramAccess();
}

bool TorqAstraMachinaLinux::writeLram(uint32_t addr, size_t size, const void *dataIn) {
    if (!_networkActive) {
        cerr << "Network not active, cannot write LRAM" << endl;
        return false;
    }

    struct torq_write_lram_req req;
    req.network_id = _networkId;
    req.addr = addr;
    req.size = size;
    req.data = (void *)dataIn;

    if (ioctl(_torqDevNode, TORQ_IOCTL_WRITE_LRAM, &req) < 0) {
        cerr << "LRAM write IOCTL failed: " << strerror(errno) << endl;
        return false;
    }

    return true;
}

bool TorqAstraMachinaLinux::readLram(uint32_t addr, size_t size, void *dataOut) const {
    if (!_networkActive) {
        cerr << "Network not active, cannot read LRAM" << endl;
        return false;
    }

    struct torq_read_lram_req req;
    req.network_id = _networkId;
    req.addr = addr;
    req.size = size;
    req.data = dataOut;

    if (ioctl(_torqDevNode, TORQ_IOCTL_READ_LRAM, &req) < 0) {
        cerr << "LRAM read IOCTL failed: " << strerror(errno) << endl;
        return false;
    }

    return true;
}

void TorqAstraMachinaLinux::consumeCssDebugBuffer() {

    if (!_networkActive || !isCssDebugBufferCallbackEnabled()) {
        return;
    }

    uint8_t payload[256];

    // the driver returns at most one contiguous chunk per call, loop until the ring is drained
    while (true) {
        struct torq_read_css_debug_buffer_req req {};
        req.network_id = _networkId;
        req.size = sizeof(payload);
        req.data = payload;

        if (ioctl(_torqDevNode, TORQ_IOCTL_READ_CSS_DEBUG_BUFFER, &req) < 0) {
            cerr << "CSS debug buffer read IOCTL failed: " << strerror(errno) << endl;
            return;
        }        

        if (req.size == 0) {
            return;
        }

        logCssMessage(reinterpret_cast<const char *>(payload), req.size);
    }

}

bool TorqAstraMachinaLinux::setupXramSpace() {
    // don't *need* a temp copy, defensive move in-case `torq_hw_device_buffer_allocate() fails
    TorqDeviceBuffer xramBuffer{};
    iree_status_t status = torq_hw_device_buffer_allocate(
        TORQ_HW_DEVICE_BUFFER_MODE_DMA_HEAP_UNCACHED, _xramSizeAligned, &xramBuffer
    );
    if (!iree_status_is_ok(status)) {
        cerr << "error allocating buffer from heap " << DMABUF_NODE_UNCACHED
             << ", check kernel config\n";
        iree_status_ignore(status);
        return false;
    }
    _xramBuffer = xramBuffer;
    _dmabufHandle = _xramBuffer.handle;
    _xramVBase = (uint8_t *)_xramBuffer.mapped;
    LOGD << "(xram) dmabuf fd " << _dmabufHandle << ": size " << _xramSize << "\n";
    return true;
}

std::optional<TorqDeviceBuffer> TorqAstraMachinaLinux::allocateDeviceBuffer(size_t size) {
    TorqDeviceBuffer buffer{};
    iree_status_t status = torq_hw_device_buffer_allocate(
        TORQ_HW_DEVICE_BUFFER_MODE_DMA_HEAP_UNCACHED, size, &buffer);
    if (!iree_status_is_ok(status)) {
        LOGE << "Failed to allocate device buffer: "
             << iree_status_code_string(iree_status_code(status));
        iree_status_ignore(status);
        return std::nullopt;
    }
    return buffer;
}

bool TorqAstraMachinaLinux::mapsAttachedBinding(const TorqDeviceBuffer &buffer) const {
    // attachBinding maps a dmabuf by ioctl whenever a network exists, starting it if needed
    return buffer.handle != kInvalidFd && _networkId != kInvalidNetworkId;
}

bool TorqAstraMachinaLinux::attachBinding(
    const TorqDeviceBuffer &buffer, uint32_t xramAddr, size_t dataOffset, size_t size
) {
    if (buffer.handle == kInvalidFd) {
        return TorqHw::attachBinding(buffer, xramAddr, dataOffset, size);
    }

    struct stat bufferStat = {};
    if (fstat(buffer.handle, &bufferStat) != 0) {
        fprintf(stderr, "dmabuf fstat failed: errno=%d (%s) fd=%d\n", errno,
                strerror(errno), buffer.handle);
        return false;
    }

    // An fd number can be reused after its dmabuf is closed. Include the
    // kernel file identity so a new dmabuf cannot inherit the old buffer's
    // attachment just because it received the same fd.
    for (const auto &e : _attachments) {
        bool overlaps = xramAddr < e.addr + e.size && e.addr < xramAddr + size;
        if (overlaps && e.handle == buffer.handle && e.device == bufferStat.st_dev &&
            e.inode == bufferStat.st_ino && e.addr == xramAddr && e.offset == dataOffset &&
            e.size == size) {
            return true;
        }
    }

    if (_networkId == kInvalidNetworkId) {
        return TorqHw::attachBinding(buffer, xramAddr, dataOffset, size);
    }

    // The kernel requires a started network for the attach/detach ioctls;
    // mappings persist across stop/start, so wrap in a temporary start/stop
    // when no dispatch is in flight.
    const bool startedHere = !_networkActive;
    if (startedHere && !startNetwork()) {
        return false;
    }

    bool ok = true;
    // evict conflicting overlapping mappings (the kernel rejects overlapping
    // attaches with EBUSY)
    for (size_t i = 0; ok && i < _attachments.size();) {
        const auto &e = _attachments[i];
        bool overlaps = xramAddr < e.addr + e.size && e.addr < xramAddr + size;
        if (!overlaps) {
            ++i;
            continue;
        }
        struct torq_detach_binding_req req = {};
        req.network_id = _networkId;
        req.xram_addr = e.addr;
        req.data_offset = e.offset;
        req.binding_size = e.size;
        if (ioctl(_torqDevNode, TORQ_IOCTL_DETACH_BINDING, &req) != 0) {
            fprintf(stderr, "eviction detach failed: errno=%d (%s) addr=0x%x\n",
                    errno, strerror(errno), e.addr);
            ok = false;
            break;
        }
        _attachments.erase(_attachments.begin() + i);
    }

    if (ok) {
        struct torq_attach_binding_req req = {};
        req.network_id = _networkId;
        req.dmabuf_fd = buffer.handle;
        req.xram_addr = xramAddr;
        req.data_offset = dataOffset;
        req.binding_size = size;
        if (ioctl(_torqDevNode, TORQ_IOCTL_ATTACH_BINDING, &req) != 0) {
            fprintf(stderr, "attach ioctl failed: errno=%d (%s) addr=0x%x off=%zu size=%zu\n",
                    errno, strerror(errno), xramAddr, dataOffset, size);
            ok = false;
        } else {
            _attachments.push_back(
                {buffer.handle, bufferStat.st_dev, bufferStat.st_ino, xramAddr, dataOffset, size}
            );
        }
    }

    if (startedHere) {
        stopNetwork();
    }
    return ok;
}

bool TorqAstraMachinaLinux::detachBinding(
    const TorqDeviceBuffer &buffer, uint32_t xramAddr, size_t dataOffset, size_t size
) {
    if (!mapsAttachedBinding(buffer)) {
        return TorqHw::detachBinding(buffer, xramAddr, dataOffset, size);
    }

    // Detach for real: the kernel's unmap of the attachment is what makes the
    // CPU see what the NPU wrote to a cached dma-buf (the runtime doesn't sync
    // these bindings itself unless --torq_explicit_dmabuf_sync is set). Without
    // it the CPU can read stale cache lines of the outputs.
    auto it = std::find_if(_attachments.begin(), _attachments.end(), [&](const auto &e) {
        return e.handle == buffer.handle && e.addr == xramAddr && e.offset == dataOffset &&
               e.size == size;
    });
    if (it == _attachments.end()) {
        // already detached, e.g. the same range bound twice in one dispatch
        return true;
    }

    // the kernel requires a started network for the detach ioctl
    const bool startedHere = !_networkActive;
    if (startedHere && !startNetwork()) {
        return false;
    }
    struct torq_detach_binding_req req = {};
    req.network_id = _networkId;
    req.xram_addr = xramAddr;
    req.data_offset = dataOffset;
    req.binding_size = size;
    const bool ok = ioctl(_torqDevNode, TORQ_IOCTL_DETACH_BINDING, &req) == 0;
    if (ok) {
        _attachments.erase(it);
    } else {
        fprintf(stderr, "detach ioctl failed: errno=%d (%s) addr=0x%x off=%zu size=%zu\n", errno,
                strerror(errno), xramAddr, dataOffset, size);
    }
    if (startedHere) {
        stopNetwork();
    }
    return ok;
}

uint8_t *TorqAstraMachinaLinux::regionHostPtr(uint32_t addr, size_t size) const {
    for (const auto &region : _regions) {
        if (addr >= region.addr && addr + size <= region.addr + region.size) {
            return static_cast<uint8_t *>(region.buffer.mapped) + (addr - region.addr);
        }
    }
    return nullptr;
}

std::optional<TorqDeviceBuffer> TorqAstraMachinaLinux::mapDeviceBufferAt(uint32_t xramAddr, size_t size) {
    if (_xramMode != TorqHwXramMode::MappedRegions) {
        return std::nullopt;
    }

    auto buffer = allocateDeviceBuffer(size);
    if (!buffer) {
        return std::nullopt;
    }

    if (_networkId == kInvalidNetworkId) {
        // First mapped buffer becomes the network's primary dmabuf.
        if (!createNetworkWithPrimary(buffer->handle, xramAddr)) {
            TorqHw::freeDeviceBuffer(*buffer);
            return std::nullopt;
        }
    } else {
        // The kernel requires a started network to attach; mappings persist
        // across stop/start, so wrap the attach in a temporary start/stop
        // when no dispatch is in flight.
        const bool startedHere = !_networkActive;
        if (startedHere && !startNetwork()) {
            TorqHw::freeDeviceBuffer(*buffer);
            return std::nullopt;
        }
        bool ok = attachBinding(*buffer, xramAddr, 0, size);
        if (startedHere) {
            stopNetwork();
        }
        if (!ok) {
            TorqHw::freeDeviceBuffer(*buffer);
            return std::nullopt;
        }
    }

    _regions.push_back({xramAddr, size, *buffer});
    return buffer;
}

void TorqAstraMachinaLinux::unmapDeviceBuffer(uint32_t xramAddr, TorqDeviceBuffer &buffer) {
    for (auto it = _regions.begin(); it != _regions.end(); ++it) {
        if (it->addr == xramAddr && it->buffer.handle == buffer.handle) {
            if (it != _regions.begin() && _networkId != kInvalidNetworkId) {
                // Primary regions are torn down with the network itself.
                const bool startedHere = !_networkActive;
                if (startedHere && startNetwork()) {
                    detachBinding(it->buffer, it->addr, 0, it->size);
                    stopNetwork();
                    _networkActive = false;
                } else if (!startedHere) {
                    detachBinding(it->buffer, it->addr, 0, it->size);
                }
            }
            _regions.erase(it);
            break;
        }
    }
    TorqHw::freeDeviceBuffer(buffer);
}

bool TorqAstraMachinaLinux::createNetwork() {
    return createNetworkWithPrimary(_dmabufHandle, _xramStartAddr);
}

bool TorqAstraMachinaLinux::createNetworkWithPrimary(int dmabufFd, uint32_t xramAddr) {
    torq_create_network_req createReq;
    createReq.xram_start = xramAddr;
    createReq.dmabuf_fd = dmabufFd;
    createReq.network_id = kInvalidNetworkId;

    int ret = ioctl(_torqDevNode, TORQ_IOCTL_CREATE_NETWORK, &createReq);
    if (ret < 0) {
        LOGD << "Failed to create network via IOCTL: " << ret;
        return false;
    }

    _networkId = createReq.network_id;
    return true;
}

bool TorqAstraMachinaLinux::startNetwork() {
    torq_start_network_req startReq;
    startReq.network_id = _networkId;

    LOGD << "Starting network " << _networkId;

    // A back-to-back runner can find the device still busy while a previous
    // process's network teardown drains (slow under emulation). Retry with a
    // capped exponential backoff: 20ms doubling to 1280ms, about 2.5s in total.
    int kMaxRetries = 8;
    int kRetryDelayMs = 20;
    int ret = -1;
    for (int i = 0; i < kMaxRetries; ++i) {
        ret = ioctl(_torqDevNode, TORQ_IOCTL_START_NETWORK, &startReq);
        if (ret == 0) {
            break;
        }
        if (errno != EBUSY) {
            cerr << "Failed to start network via IOCTL: " << strerror(errno) << endl;
            return false;
        }
        if (i == kMaxRetries - 1) {
            cerr << "Failed to start network, device busy after " << kMaxRetries << " retries." << endl;
            return false;
        }
        LOGD << "device busy, retrying in " << kRetryDelayMs << "ms...";
        usleep(kRetryDelayMs * 1000);
        if (kRetryDelayMs < 1280) {
            kRetryDelayMs *= 2;
        }
    }

    LOGD << "Network " << _networkId << " started successfully";
    _networkActive = true;
    return true;
}

bool TorqAstraMachinaLinux::runNetwork(uint32_t codeEntry) {
    torq_run_network_req runReq;
    runReq.network_id = _networkId;
    runReq.code_entry = codeEntry;

    LOGD << "Running job on network " << _networkId << " with code entry 0x" << hex << codeEntry << dec;

    int ret = ioctl(_torqDevNode, TORQ_IOCTL_RUN_NETWORK, &runReq);
    if (ret < 0) {
        cerr << "Failed to run network job via IOCTL: " << ret << endl;
        return false;
    }

    LOGD << "Job started on network " << _networkId;
    return true;
}

bool TorqAstraMachinaLinux::waitNetwork(uint32_t waitBits) {
    torq_wait_network_req waitReq;
    waitReq.network_id = _networkId;
    waitReq.wait_bits = waitBits;

    LOGD << "Waiting for job completion on network " << _networkId << " with wait bits 0x" << hex << waitBits << dec;

    int ret = ioctl(_torqDevNode, TORQ_IOCTL_WAIT_NETWORK, &waitReq);
    if (ret < 0) {
        cerr << "Failed to wait for network job via IOCTL: ret=" << ret
             << ", errno=" << errno << " (" << strerror(errno) << ")"
             << ", network_id=" << _networkId
             << ", wait_bits=0x" << hex << waitBits << dec << endl;
        return false;
    }

    LOGD << "Job completed on network " << _networkId;
    return true;
}

bool TorqAstraMachinaLinux::stopNetwork() {
    if (_networkId == kInvalidNetworkId) {
        return true;
    }

    torq_stop_network_req stopReq;
    stopReq.network_id = _networkId;

    int ret = ioctl(_torqDevNode, TORQ_IOCTL_STOP_NETWORK, &stopReq);
    if (ret < 0) {
        LOGD << "Failed to stop network " << _networkId << " via IOCTL: " << ret;
        return false;
    }

    LOGD << "Network " << _networkId << " stopped successfully";
    _networkActive = false;
    return true;
}

bool TorqAstraMachinaLinux::destroyNetwork() {
    if (_networkId == kInvalidNetworkId) {
        return true;
    }

    torq_destroy_network_req destroyReq;
    destroyReq.network_id = _networkId;

    int ret = ioctl(_torqDevNode, TORQ_IOCTL_DESTROY_NETWORK, &destroyReq);
    if (ret < 0) {
        LOGD << "Failed to destroy network " << _networkId << " via IOCTL: " << ret;
        return false;
    }

    LOGD << "Network " << _networkId << " destroyed successfully";
    _networkId = kInvalidNetworkId;
    _networkActive = false;
    _attachments.clear();
    return true;
}

bool TorqAstraMachinaLinux::acquire() {
    if (_networkId == kInvalidNetworkId) {
        cerr << "unable to load, network not setup yet\n";
        return false;
    }

    if (!TorqHw::acquire()) {
        return false;
    }

    // Started lazily on the first acquire and stopped at each release:
    // several TorqHw instances share one device and the kernel admits only
    // one started network at a time, so the network must not be held across
    // releases. Attachments stay valid across stop/start.
    if (_networkActive) {
        return true;
    }

    if (!startNetwork()) {
        cerr << "Failed to start network for ExecutionContext\n";
        return false;
    }
    _networkActive = true;

    return true;
}

bool TorqAstraMachinaLinux::release() {

    if (!TorqHw::release()) {
        return false;
    }

    // Stop the network at each release: a process can hold several TorqHw
    // instances (the device memory map plus one per executable), each with
    // its own kernel network, and the kernel admits only one started network
    // at a time — a network kept started blocks every other instance's
    // start. Attachments survive stop/start until they are detached.
    if (_networkActive) {
        if (!stopNetwork()) {
            return false;
        }
        _networkActive = false;
    }
    return true;
}

bool TorqAstraMachinaLinux::start(uint32_t lramAddr) {
    if (!_networkActive) {
        LOGD << " network is not active yet\n";
        return false;
    }

    if (!runNetwork(lramAddr)) {
        cerr << "Failed to run network job" << endl;
        return false;
    }

    _start_timer.start();
    return true;
}

bool TorqAstraMachinaLinux::wait(bool nssCfg, bool slice1Cfg, bool slice2Cfg, bool dmaInCfg, bool dmaOutCfg) {
    uint32_t waitBits = 0;
    if (nssCfg) waitBits |= (1 << TORQ_IOCTL_WAIT_BITMASK_NSS);
    if (dmaInCfg) waitBits |= (1 << TORQ_IOCTL_WAIT_BITMASK_DMA_IN);
    if (dmaOutCfg) waitBits |= (1 << TORQ_IOCTL_WAIT_BITMASK_DMA_OUT);
    if (slice1Cfg) waitBits |= (1 << TORQ_IOCTL_WAIT_BITMASK_SLC_0);
    if (slice2Cfg) waitBits |= (1 << TORQ_IOCTL_WAIT_BITMASK_SLC_1);

    startCssDebugBufferPolling();

    bool result = waitNetwork(waitBits);

    stopCssDebugBufferPolling();

    if (!result) {
        cerr << "Failed to wait for network job completion" << endl;
        return false;
    }

    return true;
}

bool TorqAstraMachinaLinux::end() {
    //  wait() already clears interrupt status
    return true;
}

bool TorqAstraMachinaLinux::isHwCompatible(int32_t hwId) const {
    // Query current hardware ID from kernel driver
    int fd = ::open(TORQ_NODE, O_RDWR | O_SYNC);
    if (fd == kInvalidFd) {
        LOGD << "Warning: Cannot verify hardware compatibility - cannot open " << TORQ_NODE;
        return false;
    }

    struct torq_get_hw_info_req hw_info = {};
    int ioctl_result = ::ioctl(fd, TORQ_IOCTL_GET_HW_INFO, &hw_info);
    ::close(fd);

    if (ioctl_result < 0) {
        // Kernel driver does not support hardware compatibility checking
        LOGE << "Warning: Hardware compatibility check not supported by kernel driver "
             << "(errno: " << errno << ")";
        return false;
    }

    bool is_compatible = (hw_info.hw_id == (unsigned int)hwId);
    if (!is_compatible) {
        LOGE << "Hardware mismatch: executable requires hw_id=" << hwId
             << ", but current hardware has hw_id=" << hw_info.hw_id;
    }

    return is_compatible;
}

}// synaptics namespace
