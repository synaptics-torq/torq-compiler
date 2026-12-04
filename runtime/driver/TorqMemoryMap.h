// Copyright 2026 Synaptics Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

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
// Every address the hardware sees is unique across the device: all
// executables loaded on it share one XRAM address space, and one patch rule
// covers every address word the compiler emitted. The memory map tracks which
// ranges of that space are occupied: an executable reserves a window at load
// (first fit over the free ranges) and maps its own section buffers into it,
// and hands the window back at destruction so a later load can reuse the
// hole. The single address space is a property of the device, backed by as
// many buffers as are mapped into it -- executables' constant and program
// buffers now, attached bindings, external weights, duplicated program images
// later.
//
// Because each executable's buffers are allocated when the executable loads
// (there is no shared allocation to size up front), all setup cost lands at
// load time and the first dispatch does no extra work.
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
  // address. First fit over the free ranges, so windows handed back through
  // release() are reused. Creates the shared TorqHw lazily at the first
  // reservation; the free ranges start at that executable's baked base, so
  // the first executable keeps identity placement (--torq_rebase shifts the
  // initial range).
  iree_status_t reserve(uint32_t base, size_t size, uint32_t* outDelta);

  // Hands a reserved window back; the range becomes available to later
  // reservations.
  void release(uint32_t addr, size_t size);

  // The shared hardware object; valid once at least one reservation
  // succeeded.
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

  // io::TorqMutex is the portable lock: a real std::mutex on the host build,
  // empty on the Zephyr firmware build (TORQ_OS_RTOS), which has no <mutex>.
  io::TorqMutex hardwareMutex_;  // serializes hw_ and freeRanges_; see hardwareMutex()
};

}  // namespace synaptics
