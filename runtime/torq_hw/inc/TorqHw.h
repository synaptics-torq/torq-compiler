// Copyright 2024 Synaptics
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "Timer.h"
#include "TorqDeviceBufferAPI.h"

#include <cstddef>
#include <cstdint>
#include <atomic>
#include <memory>
#include <optional>
#include <string>
#if TORQ_OS_LINUX
#include <thread>
#endif

#ifdef ENABLE_ASTRA_MACHINA
#define DEF_HW_TYPE "astra_machina"
#else
#define DEF_HW_TYPE "sim"
#endif

namespace synaptics {

using TorqDeviceBuffer = torq_hw_device_buffer_t;

typedef void (*CssDebugBufferCallback)(const char *logMessage, int logMessageSize, void *userData);

/// Virtual interface to lowest-level Torq driver
class TorqHw {
  public:
    enum class Type {
        UNDEFINED,
        SIMULATOR,
        AWS_FPGA,
        SOC_FPGA,
        ASTRA_MACHINA
    };

    virtual ~TorqHw() {}
    TorqHw(Type type);

    Type getType() const { return _type; }

    /// open the device
    virtual bool open() = 0;
    /// close the device
    virtual bool close() = 0;
    /// wait time-out
    virtual Timer::Duration waitTimeout() = 0;

    /// acquire control of the hardware
    virtual bool acquire() {
      _isAcquired = true;
      return true;
    }

    /// release the hardware
    virtual bool release() {
      
      if (!_isAcquired) {
        return false;
      }

      _isAcquired = false;
      return true;
    }
    
    /// returns true if the hardware is currently acquired
    virtual bool isAcquired() const { return _isAcquired; }

    virtual bool isHwCompatible(int32_t hwId) const { return true; }

    /// start device execution
    virtual bool start(uint32_t lramAddr);
    /// wait device to complete
    virtual bool wait(bool nssCfg = true, bool slice1Cfg = false, bool slice2Cfg = false, bool dmaInCfg = false, bool dmaOutCfg = false);
    /// end for the device execution to complete
    virtual bool end();
    /// write dataIn to LRAM, only for debugging purpose
    virtual bool writeLram(uint32_t addr, size_t size, const void *dataIn);
    /// read data from LRAM, only for debugging purpose
    virtual bool readLram(uint32_t addr, size_t size, void *dataOut) const;    
    /// write data to DTCM, only for debugging purpose
    bool writeDtcm(uint32_t addr, size_t size, const void *dataIn);
    /// read data from DTCM, only for debugging purpose
    bool readDtcm(uint32_t addr, size_t size, void *dataOut) const;
    /// write data to ITCM, only for debugging purpose
    bool writeItcm(uint32_t addr, size_t size, const void *dataIn);
    /// read data from ITCM, only for debugging purpose
    bool readItcm(uint32_t addr, size_t size, void *dataOut) const;
    /// set the directory for dumping trace data, only for debugging purpose and not always implemented by all hardware types
    virtual void setDumpDirectory(std::string dump_dir) {};

    /// start XRAM read access
    virtual const void * startXramReadAccess(uint32_t xramAddr) const = 0;
    /// end XRAM read access
    virtual bool endXramReadAccess() = 0;
    /// start XRAM write access
    virtual void * startXramWriteAccess(uint32_t xramAddr) = 0;
    /// end XRAM write access
    virtual bool endXramWriteAccess() = 0;

    /// write data to XRAM
    virtual bool writeXram(uint32_t addr, size_t size, const void *dataIn) = 0;
    /// read data from XRAM
    virtual bool readXram(uint32_t addr, size_t size, void *dataOut) const = 0;

    /// allocate a device buffer of the given size, must be freed with freeDeviceBuffer()
    /// @return allocated device buffer struct or ``std::nullopt`` on failure
    virtual std::optional<TorqDeviceBuffer> allocateDeviceBuffer(size_t size);
    /// free allocated device buffer
    virtual void freeDeviceBuffer(TorqDeviceBuffer &buffer);
    /// attach a device buffer binding into the active XRAM address space
    virtual bool attachBinding(
        const TorqDeviceBuffer &buffer, uint32_t xramAddr, size_t dataOffset, size_t size
    );
    /// detach a previously attached binding from the active XRAM address space
    virtual bool detachBinding(
        const TorqDeviceBuffer &buffer, uint32_t xramAddr, size_t dataOffset, size_t size
    );
    /// true if attachBinding maps the buffer itself into the XRAM address space, false if it
    /// copies the buffer into XRAM and detachBinding copies it back
    virtual bool mapsAttachedBinding(const TorqDeviceBuffer &buffer) const { return false; }

    /// allocate a device buffer and map it into the XRAM address space at
    /// xramAddr (permanently, until unmapDeviceBuffer). Used by the shared
    /// address-space path, where every executable's sections live in their
    /// own buffers instead of one pre-sized contiguous region. The default
    /// implementation fails: hardware types without mapping support only
    /// accept executables with baked addresses.
    virtual std::optional<TorqDeviceBuffer> mapDeviceBufferAt(uint32_t xramAddr, size_t size);
    /// unmap and free a buffer previously mapped with mapDeviceBufferAt
    virtual void unmapDeviceBuffer(uint32_t xramAddr, TorqDeviceBuffer &buffer);

    /// Reserve a device-placed window of the XRAM address space and return its
    /// XRAM address. Returns nullopt if the hardware has no device-placed windows.
    virtual std::optional<uint32_t> reserveWindow(size_t size) { (void)size; return std::nullopt; }
    /// Release a window returned by reserveWindow.
    virtual void releaseWindow(uint32_t xramAddr) { (void)xramAddr; }

    // Get elapsed time since last start()
    /// @return duration in microseconds
    Timer::Duration getTimeSinceStart() const { return _start_timer.get(); }

    // Get elapsed time since last open()
    /// @return duration in microseconds
    Timer::Duration getTimeSinceOpen() const { return _open_timer.get(); }

    // Get elapsed time since last wait() to read register
    /// @return duration in microseconds
    Timer::Duration getTimeSinceWait() const { return _wait_timer.get(); }

    void printNssRegs();

    void setCssDebugBufferCallback(CssDebugBufferCallback callback, void *userData) {
        _css_debug_buffer_callback = callback;
        _css_debug_buffer_callback_user_data = userData;
    }

    bool isCssDebugBufferCallbackEnabled() const {
        return _css_debug_buffer_callback != nullptr;
    }

  private:
    /// wait for interrupt
    virtual bool wfi() = 0;
    /// clear interrupt
    virtual bool cli() = 0;
    /// write 32-bit data to the register
    virtual bool writeReg32(uint32_t addr, uint32_t data) = 0;
    /// write 32-bit data to the register
    virtual bool readReg32(uint32_t addr, uint32_t &data) const = 0;
    /// write data to LRAM
    virtual bool writeLram32(uint32_t addr, uint32_t data) = 0;
    /// read data from XRAM
    virtual bool readLram32(uint32_t addr, uint32_t &data) const = 0;
    /// check and clear CSS fault mailbox interrupt, logging decoded fault details
    bool checkCssFault();

    CssDebugBufferCallback _css_debug_buffer_callback{nullptr};
    void *_css_debug_buffer_callback_user_data{nullptr};
    uint32_t _css_debug_buffer_read_count{0};
#if TORQ_OS_LINUX
    std::thread _css_debug_buffer_thread;
#endif
    std::atomic<bool> _css_debug_buffer_polling{false};

  protected:
    /// Torq hardware type
    const Type _type{Type::UNDEFINED};
  
    /// Job Timer reset at each start() call.
    Timer _start_timer;
    /// Job Timer reset at each open() call.
    Timer _open_timer;
    /// Job Timer reset at each wait() call.
    Timer _wait_timer;

    bool _isAcquired{false};

    void logCssMessage(const char *logMessage, int logMessageSize) {
        if (_css_debug_buffer_callback) {
            _css_debug_buffer_callback(logMessage, logMessageSize, _css_debug_buffer_callback_user_data);
        }
    }

    /// poll the debug buffer in DTCM for new messages and call the log callback if set
    virtual void consumeCssDebugBuffer();

    /// start polling the debug buffer in the background, does nothing if no callback is set
    void startCssDebugBufferPolling();

    /// stop the background polling and consume any remaining messages
    void stopCssDebugBufferPolling();

    /// setup the debug buffer in DTCM
    void setupCssDebugBuffer();
};

/// XRAM backing model selected at construction.
///   Contiguous: one pre-sized contiguous XRAM region (legacy per-executable path).
///   MappedRegions: an initially empty address space; memory is mapped with
///   mapDeviceBufferAt() as executables load (shared per-device address space).
enum class TorqHwXramMode { Contiguous, MappedRegions };

std::unique_ptr<TorqHw> newTorqHw(
    std::string hw_type, uint32_t xram_start_addr, size_t xram_size,
    TorqHwXramMode xramMode = TorqHwXramMode::Contiguous);

} // namespace synaptics
