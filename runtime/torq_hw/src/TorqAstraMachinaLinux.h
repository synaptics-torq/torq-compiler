// Copyright 2025 Synaptics
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <sys/types.h>
#include <vector>

#include "TorqHw.h"
#include "torq_kernel_uapi.h"

namespace synaptics {

#define ALIGN_4K 4096

#define TORQ_IOCTL_WAIT_BITMASK_NSS 0
#define TORQ_IOCTL_WAIT_BITMASK_DMA_IN 1
#define TORQ_IOCTL_WAIT_BITMASK_DMA_OUT 2
#define TORQ_IOCTL_WAIT_BITMASK_SLC_0 3
#define TORQ_IOCTL_WAIT_BITMASK_SLC_1 4

class TorqAstraMachinaLinux: public TorqHw {
  public:
    // Contiguous mode: one dmabuf backing the whole region; MappedRegions
    // mode: buffers are mapped with mapDeviceBufferAt() and xramSize is a
    // virtual span for bounds checks.
    TorqAstraMachinaLinux(
        uint32_t xramStartAddr, size_t xramSize,
        TorqHwXramMode xramMode = TorqHwXramMode::Contiguous);
    ~TorqAstraMachinaLinux();

    bool open() override;
    bool close() override;
    Timer::Duration waitTimeout() override { return Timer::Duration(10000000); }
    bool writeXram(uint32_t addr, size_t size, const void *dataIn) override;
    bool readXram(uint32_t addr, size_t size, void *dataOut) const override;
    bool writeLram(uint32_t addr, size_t size, const void *dataIn) override;
    bool readLram(uint32_t addr, size_t size, void *dataOut) const override;
    const void * startXramReadAccess(uint32_t xramAddr) const override;
    bool endXramReadAccess() override;
    void * startXramWriteAccess(uint32_t xramAddr) override;
    bool endXramWriteAccess() override;

    bool acquire() override;
    bool release() override;
    bool start(uint32_t lramAddr) override;
    bool wait(bool nssCfg = true, bool slice1Cfg = false, bool slice2Cfg = false, bool dmaInCfg = false, bool dmaOutCfg = false) override;
    bool end() override;

    std::optional<TorqDeviceBuffer> allocateDeviceBuffer(size_t size) override;
    bool attachBinding(
        const TorqDeviceBuffer &buffer, uint32_t xramAddr, size_t dataOffset, size_t size
    ) override;
    bool detachBinding(
        const TorqDeviceBuffer &buffer, uint32_t xramAddr, size_t dataOffset, size_t size
    ) override;
    bool mapsAttachedBinding(const TorqDeviceBuffer &buffer) const override;

    std::optional<TorqDeviceBuffer> mapDeviceBufferAt(uint32_t xramAddr, size_t size) override;
    void unmapDeviceBuffer(uint32_t xramAddr, TorqDeviceBuffer &buffer) override;

    bool isHwCompatible(int32_t hwId) const override;

  private:
    static constexpr int kInvalidFd = TORQ_HW_INVALID_FD;
    static constexpr uint32_t kInvalidNetworkId = 0;

    int _torqDevNode{kInvalidFd};
    bool _dmaHeapNodeAcquired{false};
    mutable bool _xramAccessActive{false};
    const uint32_t _xramStartAddr;
    const size_t _xramSize;

    uint32_t _alignOffset;
    uint32_t _xramStartAligned;
    size_t _xramSizeAligned;
    int _dmabufHandle{kInvalidFd};
    uint8_t *_xramVBase{};
    TorqDeviceBuffer _xramBuffer{};

    uint32_t _networkId{kInvalidNetworkId};
    bool _networkActive{false};

    const TorqHwXramMode _xramMode;
    struct XramRegion { uint32_t addr; size_t size; TorqDeviceBuffer buffer; };
    std::vector<XramRegion> _regions;

    // Attachment registry: the kernel attachments mapped now, from attachBinding
    // until detachBinding. An identical live mapping is a no-op, a conflicting
    // overlap is evicted before attaching. Device and inode distinguish a live
    // dmabuf from a later buffer that reuses its fd number.
    struct PersistentAttachment {
        int handle;
        dev_t device;
        ino_t inode;
        uint32_t addr;
        size_t offset;
        size_t size;
    };
    std::vector<PersistentAttachment> _attachments;

    // Host pointer for [addr, addr+size) in MappedRegions mode, or nullptr.
    uint8_t *regionHostPtr(uint32_t addr, size_t size) const;

    bool wfi() override;
    bool cli() override;
    bool writeReg32(uint32_t addr, uint32_t data) override;
    bool readReg32(uint32_t addr, uint32_t & data) const override;
    bool writeLram32(uint32_t addr, uint32_t data) override;
    bool readLram32(uint32_t addr, uint32_t & data) const override;
    void consumeCssDebugBuffer() override;
    void alignXram();

    bool createNetwork();
    bool createNetworkWithPrimary(int dmabufFd, uint32_t xramAddr);
    bool startNetwork();
    bool runNetwork(uint32_t codeEntry);
    bool waitNetwork(uint32_t waitBits);
    bool stopNetwork();
    bool destroyNetwork();

    bool setupXramSpace();
    bool startXramAccess() const;
    bool endXramAccess() const;

};

} // namespace synaptics
