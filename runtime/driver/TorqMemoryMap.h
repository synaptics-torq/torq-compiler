// Copyright 2026 Synaptics Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "TorqHw.h"
#include "TorqIO.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "iree/base/api.h"

typedef struct iree_hal_device_t iree_hal_device_t;

namespace synaptics {

class TorqHw;

// The device's map of the single XRAM address space.
//
// Every address the hardware sees is unique across the device: all executables
// loaded on it share one XRAM address space. The memory map tracks which ranges
// of that space are occupied. An executable reserves a window at load and maps
// its section buffers into it, then hands the window back at destruction so a
// later load can reuse the hole. On Linux the window is the first fit over the
// free ranges. On RTOS the heap places the window instead.
//
// Load-time setup costs (mapping, fill and relocation) land at load time, so
// the first dispatch does no extra work.
//
// RTOS has no MMU, so each window is one heap allocation holding the
// executable's whole XRAM footprint, gaps included. The executable's delta is
// its placed address minus the baked base.
//
// The device owns the memory map: torq_device.c creates it at device creation
// and destroys it with the device (see TorqMemoryMapBridge.h for the C
// boundary).
class TorqMemoryMap {
public:
  TorqMemoryMap(iree_hal_device_t* device, std::string hwType)
      : device_(device), hwType_(std::move(hwType)) {}

  // Closes the shared hardware object opened by the first reservation.
  ~TorqMemoryMap();

  // Reserves a window of the address space for one executable's baked layout
  // [base, base+size) and returns the translation delta to add to every baked
  // address. On Linux this is the first fit over the free ranges, so windows
  // handed back through release() are reused; on RTOS the heap places the
  // window. Creates the shared TorqHw lazily at the first reservation; the free
  // ranges start at that executable's baked base, so the first executable keeps
  // identity placement (--torq_rebase shifts the initial range).
  iree_status_t reserve(uint32_t base, size_t size, uint32_t* outDelta);

  // Hands a reserved window back; the range becomes available to later
  // reservations.
  void release(uint32_t addr, size_t size);

  // The shared hardware object. Valid from the first successful reservation
  // until the device is destroyed.
  TorqHw* hw() const { return hw_.get(); }

  // The shared hardware is one resource for the whole device: the network id,
  // the active flag, the mapped regions and their attachments all live in it.
  // Every path that touches it -- a dispatch, an executable's load, its
  // destruction -- holds this lock. An executable's own mutex_ stays the inner
  // lock, so the order is always hardware lock, then executable lock.
  io::TorqMutex& hardwareMutex() { return hardwareMutex_; }

private:
  iree_hal_device_t* device_;
  std::string hwType_;
  std::unique_ptr<TorqHw> hw_;  // owned by the memory map, outlives executables

  // Free [start, end) ranges of the address space, sorted and disjoint.
  std::vector<std::pair<uint64_t, uint64_t>> freeRanges_;

  // io::TorqMutex is the portable lock: a real std::mutex on the host build
  // and a k_mutex on the Zephyr firmware build (TORQ_OS_RTOS).
  io::TorqMutex hardwareMutex_;  // serializes hw_, freeRanges_ and windows
#if TORQ_OS_RTOS
  // The hardware owns the windows and frees them; the map only counts them,
  // to know when the last one is released.
  size_t windowCount_ = 0;
#endif
};

}  // namespace synaptics
