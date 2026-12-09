// Copyright 2026 Synaptics Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TorqMemoryMap.h"

#include "TorqMemoryMapBridge.h"
#include "TorqHw.h"
#include "TorqIO.h"
#include "TorqUtils.h"

#include "iree/hal/api.h"

#include <algorithm>

namespace synaptics {

// The address space is the chip's full 32-bit XRAM address map above the
// base: virtual room is never the constraint (physical memory is mapped per
// buffer as executables load), so reservations are just range bookkeeping.
static constexpr uint64_t kAddressSpaceTop = 0x100000000ull;

static uint64_t alignUp4k(uint64_t v) { return (v + 0xFFF) & ~uint64_t(0xFFF); }

iree_status_t TorqMemoryMap::reserve(uint32_t base, size_t size, uint32_t* outDelta) {
  // The window's pages are what mapSectionsIntoAddressSpace maps and fills, and
  // it rounds each box down to a page boundary. An unaligned baked base would
  // therefore let the first box's page reach one page into the previous
  // executable's window -- on the simulator the fill byte would overwrite its
  // data before it runs. The compiler always starts a layout on a page, so this
  // is a contract check, not a case to handle.
  if ((base & 0xFFFu) != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "baked XRAM base 0x%x is not 4 KB aligned: its mapped pages would overlap the "
        "previous executable's window",
        base
    );
  }

  if (!hw_) {
    // The first reservation anchors the address space at this executable's
    // baked base and creates the shared hardware object. The free ranges
    // start at that baked base, so the first executable keeps identity
    // placement; --torq_rebase shifts the initial range so every executable
    // runs translated, exercising the relocation path instead of luck.
    hw_ = newTorqHw(hwType_, base, kAddressSpaceTop - base, TorqHwXramMode::MappedRegions);
    if (!hw_) {
      return iree_make_status(IREE_STATUS_INTERNAL, "failed to instantiate TorqHw");
    }
    if (!hw_->open()) {
      hw_.reset();
      return iree_make_status(IREE_STATUS_INTERNAL, "failed to open TorqHw");
    }
    freeRanges_.push_back({base + (uint64_t)io::FLAG_torq_rebase, kAddressSpaceTop});
  }

  const uint64_t windowSize = alignUp4k(size);
  for (auto it = freeRanges_.begin(); it != freeRanges_.end(); ++it) {
    if (it->second - it->first < windowSize) {
      continue;
    }
    uint64_t addr = it->first;
    it->first += windowSize;
    if (it->first == it->second) {
      freeRanges_.erase(it);
    }
    // The relocation arithmetic is 32-bit and modular (rebaseXram() adds the
    // delta to a uint32_t, and every patched word is a 32-bit address), so a
    // later executable whose baked base sits above the free head is a negative
    // shift that wraps to the right value. Rejecting it as an overflow used to
    // fail such a load for no reason. The placement still lies inside the
    // device window: the free ranges start at the first executable's base, which
    // is where the hardware object's window starts.
    *outDelta = (uint32_t)(addr - base);

    LOGD << "TorqMemoryMap: reserved [" << std::hex << addr << ", " << addr + windowSize
         << ") for baked base " << base << " size " << size << std::dec;
    return iree_ok_status();
  }

  return iree_make_status(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      "executable footprint of %zu bytes does not fit the address space", size
  );
}

TorqMemoryMap::~TorqMemoryMap() {
  // reserve() opened the hardware; close it here, since not every backend
  // closes itself on destruction (the FPGA backends release their
  // process-wide lock only in close()).
  if (hw_) {
    hw_->close();
  }
}

void TorqMemoryMap::release(uint32_t addr, size_t size) {
  uint64_t lo = addr;
  uint64_t hi = lo + alignUp4k(size);

  // insert sorted by start address
  auto it = freeRanges_.begin();
  while (it != freeRanges_.end() && it->first < lo) {
    ++it;
  }
  it = freeRanges_.insert(it, {lo, hi});

  // coalesce with the previous range
  if (it != freeRanges_.begin()) {
    auto prev = it - 1;
    if (prev->second >= it->first) {
      prev->second = std::max(prev->second, it->second);
      it = freeRanges_.erase(it);
      it = prev;
    }
  }
  // coalesce with the next range
  auto next = it + 1;
  if (next != freeRanges_.end() && it->second >= next->first) {
    it->second = std::max(it->second, next->second);
    freeRanges_.erase(next);
  }

  LOGD << "TorqMemoryMap: released [" << std::hex << lo << ", " << hi << ")" << std::dec;
}

}  // namespace synaptics

extern "C" TorqMemoryMapC* torq_memory_map_create(iree_hal_device_t* device) {
  iree_string_view_t hwType = iree_make_cstring_view(synaptics::io::FLAG_torq_hw_type);
  return new synaptics::TorqMemoryMap(device, std::string(hwType.data, hwType.size));
}

extern "C" void torq_memory_map_destroy(TorqMemoryMapC* memoryMap) {
  delete memoryMap;
}

extern "C" void torq_memory_map_lock_hardware(TorqMemoryMapC* memoryMap) {
  memoryMap->hardwareMutex().lock();
}

extern "C" void torq_memory_map_unlock_hardware(TorqMemoryMapC* memoryMap) {
  memoryMap->hardwareMutex().unlock();
}
