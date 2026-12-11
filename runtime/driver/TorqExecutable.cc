#include "TorqExecutable.h"
#include "TorqUtils.h"
#include "TorqEventLog.h"
#include "TorqIO.h"
#if TORQ_OS_LINUX
#include "TorqDump.h"
#endif
#include "torq_allocator.h"
#include "torq_device.h"

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <functional>
#include <optional>
#include <map>
#include <utility>

using synaptics::io::FLAG_torq_hw_type;
using synaptics::io::FLAG_torq_step_by_step;
using synaptics::io::FLAG_torq_fill_memory;
#if TORQ_OS_LINUX
using synaptics::dump::FLAG_torq_dump_bus_logs;
#endif
using synaptics::io::FLAG_torq_explicit_dmabuf_sync;
using synaptics::io::FLAG_torq_enable_css_logs;
using synaptics::io::FLAG_torq_skip_hardware_compatibility_check;
using synaptics::io::FLAG_torq_rebase;


namespace synaptics {

static synaptics::TorqExecutable* get_torq_executable(iree_hal_torq_native_executable_t* executable) {  
  return (synaptics::TorqExecutable*)executable->torq_executable;
}

static EventType toEventType(ns(HostActionParams_union_type_t) paramsType) {

  switch (paramsType) {
    case ns(HostActionParams_HostCopyParams):
      return EventType::HOST_COPY;
    case ns(HostActionParams_StartNSSParams):
      return EventType::NSS_START;
    case ns(HostActionParams_WaitNSSParams):
      return EventType::NSS_WAIT;
    case ns(HostActionParams_AllocParams):
      return EventType::ALLOC;
    case ns(HostActionParams_DeallocParams):
      return EventType::DEALLOC;
    case ns(HostActionParams_StartHostParams):
      return EventType::HOST_START;
    case ns(HostActionParams_WaitHostParams):
      return EventType::HOST_WAIT;
    default:
      assert(false && "unknown host action type");
  }
}

// Returns in fill the byte given by --torq_fill_memory, or -1 when the flag is not set.
static iree_status_t getMemoryFill(int* fill) {
  *fill = -1;
  if (FLAG_torq_fill_memory[0] == '\0') {
    return iree_ok_status();
  }
  char* end = nullptr;
  unsigned long value = strtoul(FLAG_torq_fill_memory, &end, 0);
  if (*end != '\0' || value > 0xff) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--torq_fill_memory must be a byte value such as 0 or 0xff, got '%s'",
                            FLAG_torq_fill_memory);
  }
  *fill = static_cast<int>(value);
  return iree_ok_status();
}




// The end of a binding's XRAM window, including the dynamic addend range:
// a dynamic (arena) window spans [address, address + max_index * unit +
// size) across the executable's dispatch sites, and the reservation and
// mapped range must cover that whole span so the window can never land on
// a neighbor executable's sections.
static uint64_t bindingXramWindowEnd(iree_hal_torq_Binding_table_t binding) {
  uint64_t end = (uint64_t)ns(Binding_address(binding)) + ns(Binding_size(binding));
  if (ns(Binding_address_constant_index(binding)) >= 0) {
    end = (uint64_t)ns(Binding_address(binding)) +
          (uint64_t)ns(Binding_address_index_max(binding)) *
              ns(Binding_address_index_unit_bytes(binding)) +
          ns(Binding_size(binding));
  }
  return end;
}

static iree_status_t compute_xram_footprint(ns(ExecutableDef_table_t) executable_def, const std::vector<TorqExecutable::EntryPoint>& entryPoints, bool attaches_bindings, uint32_t* xram_base, uint32_t* xram_size) {

  int xram_start = UINT32_MAX;
  int xram_end = 0;

  LOGD << "XRAM memory map:";

  // iterate over all the segments and compute the xram start and end address of each to find the xram base and size
  iree_hal_torq_Segment_vec_t segments = ns(ExecutableDef_code_get(executable_def));
  size_t segments_count = ns(Segment_vec_len(segments));
  
  for (size_t i = 0; i < segments_count; i++) {
    iree_hal_torq_Segment_table_t segment = ns(Segment_vec_at(segments, i));
    
    uint32_t xram_address = ns(Segment_xram_address(segment));
    auto xram_segment_size = ns(Segment_size(segment));
    auto initialized = ns(Segment_data_is_present(segment));

    if (xram_address < xram_start) {
      xram_start = xram_address;
    }

    if (xram_address + xram_segment_size > xram_end) {
      xram_end = xram_address + xram_segment_size;      
      // FIXME: we add 640 because the compiler always reads 640 bytes for each segment
      // while the segment size is stricly only the code. We should fix the compiler
      // to read only what is necessary.
      xram_end += 640;
    }

    LOGD << "Segment " << i << ": xram_address=" << xram_address 
         << ", xram_segment_size=" << xram_segment_size 
         << ", xram_start=" << xram_start 
         << ", xram_end=" << xram_end
         << ", initialized=" << initialized;
  
  }

  for (const auto& entryPoint : entryPoints) {
    if (!attaches_bindings) {
      iree_hal_torq_Binding_vec_t bindings = entryPoint.bindings;
      size_t bindings_count = ns(Binding_vec_len(bindings));

      for (size_t i = 0; i < bindings_count; i++) {
        iree_hal_torq_Binding_table_t binding =
            ns(Binding_vec_at(bindings, i));

        uint32_t xram_address = ns(Binding_address(binding));
        uint32_t xram_size_binding = ns(Binding_size(binding));

        if (xram_address < xram_start) {
          xram_start = xram_address;
        }

        if (bindingXramWindowEnd(binding) > (uint64_t)xram_end) {
          xram_end = bindingXramWindowEnd(binding);
        }

        LOGD << "Binding " << i << ": xram_address=" << xram_address
             << ", xram_size_binding=" << xram_size_binding
             << ", xram_start=" << xram_start
             << ", xram_end=" << xram_end;
      }
    } else {
      LOGD << "Skipping binding ranges in XRAM footprint for dmabuf mode";
    }

    // iterate over all actions and find the xram start and end address of each alloc operation
    iree_hal_torq_HostAction_vec_t actions = entryPoint.actions;
    size_t actions_count = ns(HostAction_vec_len(actions));

    for (size_t i = 0; i < actions_count; i++) {
      iree_hal_torq_HostAction_table_t action = ns(HostAction_vec_at(actions, i));

      if (ns(HostAction_params_type(action)) == ns(HostActionParams_AllocParams)) {

        auto params = (ns(AllocParams_table_t)) ns(HostAction_params_get(action));

        if (ns(AllocParams_buffer_type(params)) != ns(BufferType_XRAM)) {
          continue;
        }

        uint32_t xram_address = ns(AllocParams_address(params));
        uint32_t xram_size_alloc = ns(AllocParams_size(params));

        if (xram_address < xram_start) {
          xram_start = xram_address;
        }

        if (xram_address + xram_size_alloc > xram_end) {
          xram_end = xram_address + xram_size_alloc;
        }

        LOGD << "Alloc Action " << i << ": xram_address=" << xram_address 
             << ", xram_size_alloc=" << xram_size_alloc 
             << ", xram_start=" << xram_start 
             << ", xram_end=" << xram_end;

      }
    }
  }

  if (xram_start == UINT32_MAX || xram_end == 0) {
    *xram_base = 0;
    *xram_size = 0;
  }
  else {
    *xram_base = xram_start;
    *xram_size = xram_end - xram_start;
  }

  return iree_ok_status();

}


typedef struct fake_npu_top_t
{
    void*    *torq_nss_regs;
    uint8_t*            lram;
    uint8_t*            xram;
} fake_npu_top_t;

static bool isZeroCopyDebugModeEnabled() {
#if TORQ_OS_LINUX
  return dump::FLAG_torq_dump_io_data_dir[0] || dump::FLAG_torq_dump_test_vectors_dir[0];
#else
  return false;
#endif
}

// adding helper in case strategy complexity exceeds a single flag
static bool shouldExplicitlySyncZeroCopyDmaBufs() {
    return FLAG_torq_explicit_dmabuf_sync;
}

static const torq_hw_device_buffer_t* getZeroCopyDeviceBuffer(
    const iree_hal_torq_dispatch_state_v0_t* torqState,
    iree_hal_torq_Binding_table_t binding, size_t* effectiveOffset) {
    if (isZeroCopyDebugModeEnabled()) {
      return nullptr;
    }
    auto bindingId = ns(Binding_id(binding));
    if (bindingId >= torqState->dispatch_state.binding_count) {
      return nullptr;
    }
    if (!(torqState->binding_flags_storage[bindingId] &
          IREE_HAL_TORQ_BINDING_FLAG_ZERO_COPY_ELIGIBLE)) {
      return nullptr;
    }
    auto* rawBuffer = torqState->binding_buffer_storage[bindingId];
    if (!rawBuffer) {
      return nullptr;
    }
    auto* deviceBuffer =
        iree_hal_torq_buffer_device_buffer(iree_hal_buffer_allocated_buffer(rawBuffer));
    if (!deviceBuffer) {
      return nullptr;
    }
    *effectiveOffset = torqState->binding_offset_storage[bindingId] + ns(Binding_offset(binding));
    return deviceBuffer;
}

static iree_hal_buffer_t* getBindingBuffer(
    const iree_hal_torq_dispatch_state_v0_t* torqState,
    iree_hal_torq_Binding_table_t binding) {
  auto bindingId = ns(Binding_id(binding));
  if (bindingId >= torqState->dispatch_state.binding_count) {
    return nullptr;
  }
  return torqState->binding_buffer_storage[bindingId];
}

// The XRAM base of a binding for this dispatch: the rebased static address,
// plus the push-constant window addend when the binding carries one (a
// dynamic-offset window inside a shared arena, selected per invocation).
static iree_status_t resolveBindingBase(
    iree_hal_torq_Binding_table_t binding,
    const iree_hal_executable_dispatch_state_v0_t* state, uint32_t rebaseDelta,
    uint32_t* outBase) {
  uint32_t base = ns(Binding_address(binding)) + rebaseDelta;
  int32_t constantIndex = ns(Binding_address_constant_index(binding));
  if (constantIndex < 0) {
    *outBase = base;
    return iree_ok_status();
  }
  if (!state || constantIndex >= (int32_t)state->constant_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "binding address constant index %d out of range [0, %u)", constantIndex,
        state ? state->constant_count : 0);
  }
  *outBase = base + state->constants[constantIndex] *
                        ns(Binding_address_index_unit_bytes(binding));
  return iree_ok_status();
}

static iree_device_size_t getBindingEffectiveOffset(
    const iree_hal_torq_dispatch_state_v0_t* torqState,
    iree_hal_torq_Binding_table_t binding) {
  auto bindingId = ns(Binding_id(binding));
  return torqState->binding_offset_storage[bindingId] + ns(Binding_offset(binding));
}

static uint64_t saturatedRangeEnd(uint64_t address, uint64_t size) {
  if (size > std::numeric_limits<uint64_t>::max() - address) {
    return std::numeric_limits<uint64_t>::max();
  }
  return address + size;
}

static bool xramRangesOverlap(
    uint64_t lhsAddress, uint64_t lhsSize, uint64_t rhsAddress, uint64_t rhsSize) {
  if (lhsSize == 0 || rhsSize == 0) {
    return false;
  }
  return lhsAddress < saturatedRangeEnd(rhsAddress, rhsSize) &&
         rhsAddress < saturatedRangeEnd(lhsAddress, lhsSize);
}

static bool isImmutableInputBinding(
    const iree_hal_torq_dispatch_state_v0_t* torqState,
    iree_hal_torq_Binding_table_t binding) {
  if (!ns(Binding_is_read_only(binding)) || ns(Binding_is_write_only(binding))) {
    return false;
  }
  iree_hal_buffer_t* buffer = getBindingBuffer(torqState, binding);
  if (!buffer) {
    return false;
  }
  return iree_all_bits_set(
      iree_hal_buffer_allowed_usage(buffer), IREE_HAL_BUFFER_USAGE_SHARING_IMMUTABLE);
}

static bool torqDeviceBufferNeedsWholeBufferSync(
    const torq_hw_device_buffer_t* deviceBuffer) {
  return deviceBuffer && deviceBuffer->handle != TORQ_HW_INVALID_FD &&
         deviceBuffer->hostCached;
}

static bool hasSyncedDeviceBufferFd(
    const std::vector<int>& syncedFds,
    const torq_hw_device_buffer_t* deviceBuffer) {
  // Key by the live fd owned by the dispatch buffer. Distinct fds may alias the
  // same dmabuf; in that case we only miss a coalescing opportunity.
  return torqDeviceBufferNeedsWholeBufferSync(deviceBuffer) &&
         std::find(syncedFds.begin(), syncedFds.end(), deviceBuffer->handle) !=
             syncedFds.end();
}

static void markSyncedDeviceBufferFd(
    std::vector<int>& syncedFds, const torq_hw_device_buffer_t* deviceBuffer) {
  if (torqDeviceBufferNeedsWholeBufferSync(deviceBuffer) &&
      !hasSyncedDeviceBufferFd(syncedFds, deviceBuffer)) {
    syncedFds.push_back(deviceBuffer->handle);
  }
}

static iree_status_t cleanupZeroCopyBindings(
    TorqHw* torq, ns(Binding_vec_t) bindings,
    iree_hal_executable_dispatch_state_v0_t* state,
    std::vector<uint8_t>& zeroCopyAttached, uint32_t rebaseDelta) {
  auto* torqState = iree_hal_torq_dispatch_state_cast(state);
  auto bindings_count = iree_hal_torq_Binding_vec_len(bindings);
  std::vector<int> invalidatedFds;
  for (size_t i = 0; i < bindings_count; ++i) {
    auto binding = iree_hal_torq_Binding_vec_at(bindings, i);
    auto bindingId = ns(Binding_id(binding));
    if (i >= zeroCopyAttached.size() || !zeroCopyAttached[i]) {
      continue;
    }

    size_t effectiveOffset = 0;
    const torq_hw_device_buffer_t* deviceBuffer =
          getZeroCopyDeviceBuffer(torqState, binding, &effectiveOffset);
    if (!deviceBuffer) {
      zeroCopyAttached[i] = 0;
      continue;
    }

    uint32_t bindingAddress;
    IREE_RETURN_IF_ERROR(resolveBindingBase(binding, state, rebaseDelta, &bindingAddress));
    auto bindingSize = ns(Binding_size(binding));
    if (!torq->detachBinding(*deviceBuffer, bindingAddress, effectiveOffset, bindingSize)) {
      return iree_make_status(
          IREE_STATUS_INTERNAL, "failed to detach zero-copy binding %d", bindingId);
    }
    zeroCopyAttached[i] = 0;
    if (shouldExplicitlySyncZeroCopyDmaBufs() && !ns(Binding_is_read_only(binding))) {
      iree_status_t invalidateStatus = iree_ok_status();
      const bool syncAlreadyDone =
          hasSyncedDeviceBufferFd(invalidatedFds, deviceBuffer);
      if (!syncAlreadyDone) {
        invalidateStatus = torq_hw_device_buffer_invalidate_range(
            const_cast<torq_hw_device_buffer_t*>(deviceBuffer), effectiveOffset, bindingSize);
        if (iree_status_is_ok(invalidateStatus)) {
          markSyncedDeviceBufferFd(invalidatedFds, deviceBuffer);
        }
      }
      IREE_RETURN_IF_ERROR(invalidateStatus);
    }
  }

  return iree_ok_status();
}

// Only an NSS/CSS job or an LRAM access has to go through the driver, and both
// need a started network. Everything else an executable can do reaches XRAM
// through the mapping that open() set up, which does not depend on the network.
static bool actionsNeedNpuNetwork(ns(HostAction_vec_t) actions) {
  size_t actionsCount = ns(HostAction_vec_len(actions));

  for (size_t i = 0; i < actionsCount; i++) {
    auto action = ns(HostAction_vec_at(actions, i));

    switch (ns(HostAction_params_type(action))) {
      case ns(HostActionParams_StartNSSParams):
      case ns(HostActionParams_WaitNSSParams):
        return true;

      case ns(HostActionParams_HostCopyParams): {
        // BufferType defaults to LRAM, so a copy that leaves the field out is
        // treated as needing the network.
        auto params = (ns(HostCopyParams_table_t))ns(HostAction_params_get(action));
        if (ns(HostCopyParams_input_buffer_type(params)) == ns(BufferType_LRAM) ||
            ns(HostCopyParams_output_buffer_type(params)) == ns(BufferType_LRAM)) {
          return true;
        }
        break;
      }

      default:
        break;
    }
  }

  return false;
}

void TorqExecutable::clearPersistentInputCopies() {
  for (auto& copy : persistentInputCopies_) {
    if (copy.buffer) {
      iree_hal_buffer_release(copy.buffer);
      copy.buffer = nullptr;
    }
    copy.valid = false;
  }
  persistentInputCopies_.clear();
  persistentInputCopiesByXramAddress_.clear();
}

void TorqExecutable::refreshPersistentInputCopyXramIndexPrefix(size_t firstEntry) {
  if (firstEntry >= persistentInputCopiesByXramAddress_.size()) {
    return;
  }

  uint64_t prefixMaxEnd =
      firstEntry == 0
          ? 0
          : persistentInputCopiesByXramAddress_[firstEntry - 1].prefixMaxEnd;
  for (size_t i = firstEntry; i < persistentInputCopiesByXramAddress_.size(); ++i) {
    prefixMaxEnd =
        std::max(prefixMaxEnd, persistentInputCopiesByXramAddress_[i].xramEnd);
    persistentInputCopiesByXramAddress_[i].prefixMaxEnd = prefixMaxEnd;
  }
}

void TorqExecutable::addPersistentInputCopyToXramIndex(size_t copyIndex) {
  if (copyIndex >= persistentInputCopies_.size()) {
    return;
  }

  const auto& copy = persistentInputCopies_[copyIndex];
  if (!copy.valid) {
    return;
  }

  PersistentInputCopyXramIndexEntry entry;
  entry.xramAddress = copy.xramAddress;
  entry.xramEnd = saturatedRangeEnd(copy.xramAddress, copy.bindingSize);
  entry.copyIndex = copyIndex;

  auto entryIt = std::lower_bound(
      persistentInputCopiesByXramAddress_.begin(),
      persistentInputCopiesByXramAddress_.end(),
      std::make_pair(entry.xramAddress, entry.copyIndex),
      [](const PersistentInputCopyXramIndexEntry& lhs,
         const std::pair<uint32_t, size_t>& rhs) {
        return lhs.xramAddress < rhs.first ||
               (lhs.xramAddress == rhs.first && lhs.copyIndex < rhs.second);
      });
  size_t entryPosition =
      static_cast<size_t>(entryIt - persistentInputCopiesByXramAddress_.begin());
  persistentInputCopiesByXramAddress_.insert(entryIt, entry);
  refreshPersistentInputCopyXramIndexPrefix(entryPosition);
}

void TorqExecutable::removePersistentInputCopyFromXramIndex(size_t copyIndex) {
  if (copyIndex >= persistentInputCopies_.size()) {
    return;
  }

  const auto& copy = persistentInputCopies_[copyIndex];
  if (!copy.valid) {
    return;
  }

  auto entryIt = std::lower_bound(
      persistentInputCopiesByXramAddress_.begin(),
      persistentInputCopiesByXramAddress_.end(),
      std::make_pair(copy.xramAddress, copyIndex),
      [](const PersistentInputCopyXramIndexEntry& lhs,
         const std::pair<uint32_t, size_t>& rhs) {
        return lhs.xramAddress < rhs.first ||
               (lhs.xramAddress == rhs.first && lhs.copyIndex < rhs.second);
      });
  if (entryIt == persistentInputCopiesByXramAddress_.end() ||
      entryIt->xramAddress != copy.xramAddress ||
      entryIt->copyIndex != copyIndex) {
    return;
  }

  size_t entryPosition =
      static_cast<size_t>(entryIt - persistentInputCopiesByXramAddress_.begin());
  persistentInputCopiesByXramAddress_.erase(entryIt);
  refreshPersistentInputCopyXramIndexPrefix(entryPosition);
}

void TorqExecutable::invalidatePersistentInputCopy(size_t copyIndex) {
  if (copyIndex >= persistentInputCopies_.size()) {
    return;
  }

  auto& copy = persistentInputCopies_[copyIndex];
  if (!copy.valid) {
    return;
  }

  removePersistentInputCopyFromXramIndex(copyIndex);
  if (copy.buffer) {
    iree_hal_buffer_release(copy.buffer);
    copy.buffer = nullptr;
  }
  copy.valid = false;
  copy.effectiveOffset = 0;
  copy.bindingRange = 0;
  copy.xramAddress = 0;
  copy.bindingSize = 0;
}

void TorqExecutable::invalidatePersistentInputCopiesForXramRange(
    uint32_t xramAddress, uint64_t size) {
  if (size == 0 || persistentInputCopiesByXramAddress_.empty()) {
    return;
  }

  const uint64_t xramEnd = saturatedRangeEnd(xramAddress, size);
  auto endIt = std::lower_bound(
      persistentInputCopiesByXramAddress_.begin(),
      persistentInputCopiesByXramAddress_.end(), xramEnd,
      [](const PersistentInputCopyXramIndexEntry& lhs, uint64_t rhs) {
        return lhs.xramAddress < rhs;
      });

  std::vector<size_t> copiesToInvalidate;
  auto entryIt = endIt;
  while (entryIt != persistentInputCopiesByXramAddress_.begin()) {
    --entryIt;
    if (entryIt->prefixMaxEnd <= xramAddress) {
      break;
    }

    if (entryIt->xramEnd <= xramAddress) {
      continue;
    }

    size_t copyIndex = entryIt->copyIndex;
    if (copyIndex >= persistentInputCopies_.size()) {
      continue;
    }

    const auto& copy = persistentInputCopies_[copyIndex];
    if (copy.valid &&
        xramRangesOverlap(xramAddress, size, copy.xramAddress, copy.bindingSize)) {
      copiesToInvalidate.push_back(copyIndex);
    }
  }

  for (size_t copyIndex : copiesToInvalidate) {
    invalidatePersistentInputCopy(copyIndex);
  }
}


iree_status_t TorqExecutable::syncBinding(int binding_id, iree_hal_torq_Binding_table_t binding, iree_hal_executable_dispatch_state_v0_t *state, bool from_host) {
    auto *torqState = iree_hal_torq_dispatch_state_cast(state);

    auto isReadOnly = ns(Binding_is_read_only(binding));

    if (isReadOnly && !from_host) {     
      return iree_ok_status();
    }

    auto isWriteOnly = ns(Binding_is_write_only(binding));

    if (isWriteOnly && from_host) {     
      return iree_ok_status();
    }

    auto bindingId = ns(Binding_id(binding));

    if (bindingId >= torqState->dispatch_state.binding_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "binding id %d out of range [0, %d)", bindingId, torqState->dispatch_state.binding_count);
    }

    auto bindingOffset = ns(Binding_offset(binding));
    auto bindingSize = ns(Binding_size(binding));

    if (bindingOffset >= torqState->binding_range_storage[bindingId]) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "binding offset %d out of range [0, %zu)", bindingOffset, torqState->binding_range_storage[bindingId]);
    }

    if (bindingOffset + bindingSize > torqState->binding_range_storage[bindingId]) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "binding size %d with offset %d out of range [0, %zu)", bindingSize, bindingOffset, torqState->binding_range_storage[bindingId]);
    }

    uint32_t bindingAddress;
    IREE_RETURN_IF_ERROR(resolveBindingBase(binding, state, rebaseDelta_, &bindingAddress));

    if (!torqState->binding_ptr_storage[bindingId]) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION, "binding %d has no mapped host pointer", bindingId);
    }

    uint8_t *hostAddress = (uint8_t *)torqState->binding_ptr_storage[bindingId] + bindingOffset;

    if (from_host) {

      invalidatePersistentInputCopiesForXramRange(bindingAddress, bindingSize);
      if (!torq_->writeXram(bindingAddress, bindingSize, hostAddress)) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to writeXram()");
      }

    } else {

      if (!torq_->readXram(bindingAddress, bindingSize, hostAddress)) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to readXram()");
      }

    }

    // dump the whole binding data (input or output)
#if TORQ_OS_LINUX
    if (from_host && !isWriteOnly) {
      dump::dumpBinding(executableName(), bindingId, hostAddress, bindingSize, true);
    } else if (!from_host && !isReadOnly) {
      dump::dumpBinding(executableName(), bindingId, hostAddress, bindingSize, false);
    }
#endif
    
#if TORQ_OS_LINUX
    if (testVectorWriter_) {
      if (from_host) {
        testVectorWriter_->loadXram(0, bindingAddress, hostAddress, bindingSize, 4, "hex", "binding.in." + std::to_string(bindingId) + ".hex");
      } else {                
        testVectorWriter_->saveXram(nextJobId_ == 0 ? 0: nextJobId_ - 1, bindingAddress, hostAddress, bindingSize, 4, "hex", "binding.out." + std::to_string(bindingId) + ".hex");        
      }
    }
#endif

    return iree_ok_status();
}



static iree_status_t torq_execute_step_by_step(TorqHw *torq, int32_t code_entry, int32_t job_id) {

  // TODO: we reserve 640byte in lram for the code data,
  // to get this reserved value from somewhere
  static uint32_t const constexpr MAX_CODE_SIZE = 640;

  LOGD << "Reading code data from LRAM at entry point " << code_entry;

  std::vector<uint8_t> code_data_vec(MAX_CODE_SIZE);
  torq->readLram(code_entry, code_data_vec.size(), code_data_vec.data());

  LOGV << "Beginning to parse code data";

  auto cmds = parseCommandsUntilUnknown(code_data_vec);
  if (cmds.empty()) {
    return iree_make_status(IREE_STATUS_INTERNAL, "failed to parse code data");
  }

  uint32_t byte_offset = code_entry;

  std::vector<uint32_t> cmd_offsets;

  // patch the program to insert software breakpoints and collect the command offsets
  for (auto &cmd : cmds) {

    auto wasLastCommand = cmd->isLastCmd;

    cmd->isLastCmd = 1;
    cmd_offsets.push_back(byte_offset);
    byte_offset += cmd->serializedSize();

    // ignore other commands that would not be executed
    if (wasLastCommand) {
      break;
    }
  }

  auto patched_code = serializeCommands(cmds);
  auto patched_cmds = parseCommandsUntilUnknown(patched_code);

  if (patched_cmds.size() != cmds.size()) {
    LOGD << "Failed to patch code data, expected " << cmds.size() << " commands, but got " << patched_cmds.size();
    printCommands(patched_cmds);    

    return iree_make_status(IREE_STATUS_INTERNAL, "failed to parse patched code data");
  }

  // write back code with the sw breakpoints inserted
  torq->writeLram(code_entry, patched_code.size(), patched_code.data());

  // run each command and resume after each breakpoint
  for (int i = 0 ; i < cmd_offsets.size(); i++) {

    LOGV << "--------------";
    LOGV << "Stepping NPU at address " << cmd_offsets[i] << " command:";

    LOGV << "Registers before:";
    torq->printNssRegs();

    LOGV << "Executing instruction:";
    if (TorqLogger::request_log_level == TORQ_LOG_VERBOSE) {
      patched_cmds.at(i)->print();
    }

    if (!torq->start(cmd_offsets[i])) {
      LOGD << "Failed to start NPU at address " << cmd_offsets[i];
      return iree_make_status(IREE_STATUS_INTERNAL, "failed to start NPU");
    }
    
    if (!torq->wait()) {
      LOGD << "Failed to wait for NPU at address " << cmd_offsets[i];
      return iree_make_status(IREE_STATUS_INTERNAL, "failed to wait for NPU");
    }

    LOGV << "Registers after:\n";
    torq->printNssRegs();

  }

  return iree_ok_status();
}



iree_status_t TorqExecutable::initialize() {  
  
  uint32_t xram_base, xram_size;
  iree_status_t ret = iree_ok_status();
  std::unique_ptr<TorqDispatchEventLog> eventLog{nullptr};

  auto executableDef = this->executableDef();
  
  auto runtimeVersion = ns(ExecutableDef_runtime_version_get(executableDef));

  if (runtimeVersion > 4) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE, "executable runtime version %d does not match expected version %d", runtimeVersion, 4);
  }

  ret = parseEntryPoints();

  if (!iree_status_is_ok(ret)) {
    return ret;
  }

  // --torq_rebase (testing aid): uniformly translate every XRAM address by a
  // page-aligned delta; only meaningful on relocation-enabled executables.
  // The memory map's first executable and the legacy path otherwise run at
  // identity placement, where a consumer reading a baked address instead of
  // the patched one would go unnoticed; forcing a shift makes any bypass of
  // the relocation path fail loudly.
  if (FLAG_torq_rebase != 0) {
    if (runtimeVersion < 3) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "--torq_rebase requires a relocation-enabled vmfb (compile with --torq-emit-relocations)"
      );
    }
    if (FLAG_torq_rebase & 0xFFF) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT, "--torq_rebase must be 4096-byte aligned"
      );
    }
    rebaseDelta_ = FLAG_torq_rebase;
  }

  ret = parseRelocations();

  if (!iree_status_is_ok(ret)) {
    return ret;
  }

  if (TorqEventLog::isProfilingEnabled()) {
    eventLog.reset(TorqEventLog::get().startDispatch(executableName(), EventType::INIT));
  }

  bool is_dmabuf_mode =
    iree_hal_torq_device_is_dmabuf_mode(nativeExecutable_->device);

  // In dmabuf mode the binding ranges are left out of the XRAM footprint and
  // reach XRAM only through the driver's attach ioctl, which needs the network.
  needsNpuNetwork_ = is_dmabuf_mode;
  for (const auto& entryPoint : entryPoints_) {
    needsNpuNetwork_ = needsNpuNetwork_ || actionsNeedNpuNetwork(entryPoint.actions);
  }

  // Bindings can be attached only when the device allocator handed us dma-buf
  // memory and no host program addresses them at their compiler-assigned XRAM
  // addresses; a host program has no network to attach to. Debug dumps force
  // explicit binding copies, so they also need bindings in the XRAM footprint.
  // Do not gate this on FLAG_torq_hw_type: the simulator still takes the attach
  // path, but attachBinding copies into the same XRAM vector, so the footprint
  // (not this flag) includes bindings when hw_type is sim.
  bool has_host_code = false;
  for (const auto& entryPoint : entryPoints_) {
    has_host_code = has_host_code || flatbuffers_uint8_vec_len(entryPoint.hostCode) != 0;
  }
  attachesBindings_ =
      is_dmabuf_mode && !has_host_code && !isZeroCopyDebugModeEnabled();
  const bool hw_copies_bindings =
      !FLAG_torq_hw_type ||
      iree_string_view_equal(iree_make_cstring_view(FLAG_torq_hw_type), IREE_SVL("sim"));
  const bool attaches_bindings = attachesBindings_ && !hw_copies_bindings;

  TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::INIT_COMPUTE_XRAM_FOOTPRINT);

  // Shared-address-space path: one address space per device. The window
  // reservation must cover binding slots as IOVA ranges even when their
  // storage is attached, hence attaches_bindings = false here. Relocating an
  // executable's sections within the address space requires the relocation
  // table, so the shared path needs a version 3 executable; version 2 keeps
  // the per-executable address space.
  const bool useAddressSpace = runtimeVersion >= 3;

  ret = compute_xram_footprint(
    executableDef, entryPoints_, useAddressSpace ? false : attaches_bindings, &xram_base, &xram_size);

  TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::INIT_COMPUTE_XRAM_FOOTPRINT);

  if (!iree_status_is_ok(ret)) {
    return ret;
  }

  LOGD << "xram_base " << xram_base << " xram_end " << (xram_base + xram_size)  << " xram_size " << xram_size;
  LOGD << "Running executable " << executableName();

  // Skip hardware initialization entirely for executables with no XRAM footprint.
  if (xram_size == 0) {
    LOGD << "No XRAM footprint, skipping hardware initialization";
    return iree_ok_status();
  }

  if (useAddressSpace) {
    // Shared per-device address space: reserve this executable's window and
    // do all hardware setup now -- each executable's sections are copied and
    // patched into their own buffers at load, so the first dispatch does no
    // extra work.
    memoryMap_ = iree_hal_torq_device_memory_map(nativeExecutable_->device);
    // Reserving and mapping touch the shared hardware (the window list, the
    // network, the regions and their attachments); a dispatch of another
    // executable must not interleave with that.
    std::optional<io::TorqMutex::ScopedLock> hardwareLock;
    hardwareLock.emplace(memoryMap_->hardwareMutex());
    uint32_t placementDelta = 0;
    ret = memoryMap_->reserve(xram_base, xram_size, &placementDelta);
    if (!iree_status_is_ok(ret)) {
      return ret;
    }
    torq_ = memoryMap_->hw();
    rebaseDelta_ = placementDelta;
    reservedWindowBase_ = xram_base + placementDelta;
    reservedWindowSize_ = xram_size;

    auto hwId = ns(ExecutableDef_hw_id_get(executableDef));
    if (!FLAG_torq_skip_hardware_compatibility_check) {
        if (!torq_->isHwCompatible(hwId)) {
            return iree_make_status(IREE_STATUS_UNAVAILABLE, "incompatible hardware, executable requires hw id %d", hwId);
        }
    }

    if (FLAG_torq_enable_css_logs) {
      torq_->setCssDebugBufferCallback([](const char *logMessage, int logMessageSize, void *userData) {
        fwrite(logMessage, 1, logMessageSize, stdout);
      }, nullptr);
    }

    ret = mapSectionsIntoAddressSpace();
    if (!iree_status_is_ok(ret)) {
      return ret;
    }
    hardwareLock.reset();

#if TORQ_OS_LINUX
    createTestVectorWriters();
#endif

    TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::INIT_LOAD_HOST_CODE);
    ret = loadHostCode();
    TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::INIT_LOAD_HOST_CODE);

    eventLog.reset();
    return ret;
  }

  // the rebase shift moves the whole window: add it to the base once
  // (footprint addresses stay compiler-baked; the delta is uniform)
  torqOwned_ = newTorqHw(FLAG_torq_hw_type, xram_base + rebaseDelta_, xram_size);
  torq_ = torqOwned_.get();

  if (FLAG_torq_enable_css_logs) {
    torq_->setCssDebugBufferCallback([](const char *logMessage, int logMessageSize, void *userData) {
      fwrite(logMessage, 1, logMessageSize, stdout);
    }, nullptr);
  }

  auto hwId = ns(ExecutableDef_hw_id_get(executableDef));

  if (!FLAG_torq_skip_hardware_compatibility_check) {
    if (!torq_->isHwCompatible(hwId)) {
        return iree_make_status(IREE_STATUS_UNAVAILABLE, "incompatible hardware, executable requires hw id %d", hwId);
    }
  }

  TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::INIT_HW_OPEN);
  bool opened = torq_->open();
  TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::INIT_HW_OPEN);

  if (!opened) {
      return iree_make_status(IREE_STATUS_INTERNAL, "failed to open TorqHw");
  }

  // Fill LRAM and the XRAM of the executable with a byte, so that a read of memory that no task
  // writes gives a visible error (for example 0xff, a NaN in bf16 and f32) instead of the zeros of
  // the simulator.
  int fill;
  IREE_RETURN_IF_ERROR(getMemoryFill(&fill));
  if (fill >= 0) {
    uint32_t lramSize = ns(ExecutableDef_lram_size_get(executableDef));
    if (lramSize == 0) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "--torq_fill_memory needs the LRAM size, which this executable does "
                              "not have: compile it again");
    }
    TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::INIT_CLEAR_MEMORY);
    std::vector<uint8_t> lramData(lramSize, static_cast<uint8_t>(fill));
    if (!torq_->acquire()) {
      TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::INIT_CLEAR_MEMORY);
      return iree_make_status(IREE_STATUS_INTERNAL, "failed to acquire hardware to fill memory");
    }
    bool written = torq_->writeLram(0, lramData.size(), lramData.data());
    std::vector<uint8_t> xramData(xram_size, static_cast<uint8_t>(fill));
    if (written) {
      written = torq_->writeXram(xram_base, xramData.size(), xramData.data());
    }
    bool released = torq_->release();
    TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::INIT_CLEAR_MEMORY);
    if (!written && !released) {
      return iree_make_status(
          IREE_STATUS_INTERNAL, "failed to fill LRAM and XRAM and release hardware");
    }
    if (!written) {
      return iree_make_status(IREE_STATUS_INTERNAL, "failed to fill LRAM and XRAM");
    }
    if (!released) {
      return iree_make_status(IREE_STATUS_INTERNAL, "failed to release hardware after filling memory");
    }
  }

#if TORQ_OS_LINUX
  createTestVectorWriters();
#endif

  {
    TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::INIT_LOAD_CODE_SEGMENTS);
    ret = loadNpuCode();
    TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::INIT_LOAD_CODE_SEGMENTS);
  }

  if (!iree_status_is_ok(ret)) {
    return ret;
  }

  {
    TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::INIT_LOAD_HOST_CODE);
    ret = loadHostCode();
    TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::INIT_LOAD_HOST_CODE);
  }

  if (!iree_status_is_ok(ret)) {
    return ret;
  }

  // Avoid attributing this setup delay to any profiled phase.
  eventLog.reset();

  return iree_ok_status();

}


iree_status_t TorqExecutable::writeInputs(
    iree_hal_executable_dispatch_state_v0_t* state,
    std::vector<uint8_t>& zeroCopyAttached) {
  auto *torqState = iree_hal_torq_dispatch_state_cast(state);

  auto bindings = entry().bindings;
  if (!bindings) {
    if (!hasHardware()) {
      return iree_ok_status();
    }
    return iree_make_status(IREE_STATUS_INTERNAL, "bindings are missing");
  }

  auto bindings_count = iree_hal_torq_Binding_vec_len(bindings);
  if (persistentInputCopies_.size() < bindings_count) {
    persistentInputCopies_.resize(bindings_count);
  }
  std::vector<int> flushedFds;

  // simulate mapping bindings in the IO MMU of the NPU by copying the buffers in the cmodel
  for (size_t i = 0; i < bindings_count; i++) {
    iree_hal_torq_Binding_table_t binding = iree_hal_torq_Binding_vec_at(bindings, i);
    uint32_t binding_id = ns(Binding_id(binding));

    LOGD << "Loading binding " << binding_id << " index " << i;

    size_t effectiveOffset = 0;
    const torq_hw_device_buffer_t *deviceBuffer =
        attachesBindings_
            ? getZeroCopyDeviceBuffer(torqState, binding, &effectiveOffset)
            : nullptr;
    if (hasHardware() && deviceBuffer) {
      uint32_t bindingAddress;
      IREE_RETURN_IF_ERROR(resolveBindingBase(binding, state, rebaseDelta_, &bindingAddress));
      auto bindingSize = ns(Binding_size(binding));
      iree_status_t cacheStatus = iree_ok_status();
      const bool syncAlreadyDone =
          hasSyncedDeviceBufferFd(flushedFds, deviceBuffer);
      if (shouldExplicitlySyncZeroCopyDmaBufs() &&
          !ns(Binding_is_write_only(binding)) && !syncAlreadyDone) {
        cacheStatus = torq_hw_device_buffer_flush_range(
            const_cast<torq_hw_device_buffer_t *>(deviceBuffer), effectiveOffset, bindingSize);
        if (iree_status_is_ok(cacheStatus)) {
          markSyncedDeviceBufferFd(flushedFds, deviceBuffer);
        }
      }
      const bool attachOk =
          iree_status_is_ok(cacheStatus) &&
          torq_->attachBinding(*deviceBuffer, bindingAddress, effectiveOffset, bindingSize);
      if (attachOk) {
        if (i >= zeroCopyAttached.size()) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "zero-copy attach table index %zu out of range [0, %zu)",
              i, zeroCopyAttached.size());
        }
        zeroCopyAttached[i] = 1;
        // dynamic-offset window: re-point this invocation's references
        // (relocation-covered words) to the window's dispatch-time base
        if (ns(Binding_address_constant_index(binding)) >= 0) {
          IREE_RETURN_IF_ERROR(forwardBinding(currentEntryPoint_, i, bindingAddress));
        }
        continue;
      }
      iree_status_ignore(cacheStatus);
    }

    const bool immutableInput = isImmutableInputBinding(torqState, binding);
    if (immutableInput && i < persistentInputCopies_.size()) {
      auto* buffer = getBindingBuffer(torqState, binding);
      auto effectiveOffset = getBindingEffectiveOffset(torqState, binding);
      uint32_t bindingAddress;
      IREE_RETURN_IF_ERROR(resolveBindingBase(binding, state, rebaseDelta_, &bindingAddress));
      auto bindingSize = ns(Binding_size(binding));
      auto bindingRange = torqState->binding_range_storage[binding_id];
      const auto& cachedCopy = persistentInputCopies_[i];
      if (cachedCopy.valid && cachedCopy.buffer == buffer &&
          cachedCopy.effectiveOffset == effectiveOffset &&
          cachedCopy.bindingRange == bindingRange &&
          cachedCopy.xramAddress == bindingAddress &&
          cachedCopy.bindingSize == bindingSize) {
        continue;
      }
    }

    iree_status_t ret = syncBinding(i, binding, state, true);

    if (!iree_status_is_ok(ret)) {
      return ret;
    }

    // dynamic-offset window on the copy path: the input was just synced to
    // the window's dispatch-time base, so re-point this invocation's
    // references (relocation-covered words) to the same base; otherwise the
    // program would address the static window while the data sits at the
    // dynamic one.
    if (ns(Binding_address_constant_index(binding)) >= 0) {
      uint32_t bindingAddress;
      IREE_RETURN_IF_ERROR(resolveBindingBase(binding, state, rebaseDelta_, &bindingAddress));
      IREE_RETURN_IF_ERROR(forwardBinding(currentEntryPoint_, i, bindingAddress));
    }

    if (immutableInput && i < persistentInputCopies_.size()) {
      auto* buffer = getBindingBuffer(torqState, binding);
      auto& cachedCopy = persistentInputCopies_[i];
      removePersistentInputCopyFromXramIndex(i);
      if (cachedCopy.buffer != buffer) {
        if (cachedCopy.buffer) {
          iree_hal_buffer_release(cachedCopy.buffer);
        }
        cachedCopy.buffer = buffer;
        iree_hal_buffer_retain(buffer);
      }
      cachedCopy.valid = true;
      cachedCopy.effectiveOffset = getBindingEffectiveOffset(torqState, binding);
      cachedCopy.bindingRange = torqState->binding_range_storage[binding_id];
      IREE_RETURN_IF_ERROR(
          resolveBindingBase(binding, state, rebaseDelta_, &cachedCopy.xramAddress));
      cachedCopy.bindingSize = ns(Binding_size(binding));
      addPersistentInputCopyToXramIndex(i);
    }
  }

  return iree_ok_status();

}

// reads the outputs from XRAM to the user buffers
iree_status_t TorqExecutable::readOutputs(
    iree_hal_executable_dispatch_state_v0_t* state,
    std::vector<uint8_t>& zeroCopyAttached, size_t ordinal) {
  auto *torqState = iree_hal_torq_dispatch_state_cast(state);
  auto bindings = bindingsAt(ordinal);
  auto bindings_count = iree_hal_torq_Binding_vec_len(bindings);

  iree_status_t ret = iree_ok_status();
  std::vector<int> invalidatedFds;

  // simulate mapping bindings in the IO MMU of the NPU by copying back the binding buffers from the cmodel
  for (size_t i = 0; i < bindings_count; i++) {

    iree_hal_torq_Binding_table_t binding = iree_hal_torq_Binding_vec_at(bindings, i);
    uint32_t binding_id = ns(Binding_id(binding));

    LOGD << "Reading binding " << binding_id << " index " << i;

    size_t effectiveOffset = 0;
    const torq_hw_device_buffer_t *deviceBuffer =
        getZeroCopyDeviceBuffer(torqState, binding, &effectiveOffset);
    if (deviceBuffer && !ns(Binding_is_read_only(binding)) &&
        i < zeroCopyAttached.size() && zeroCopyAttached[i]) {
      uint32_t bindingAddress;
      IREE_RETURN_IF_ERROR(resolveBindingBase(binding, state, rebaseDelta_, &bindingAddress));
      auto bindingSize = ns(Binding_size(binding));
      if (!torq_->detachBinding(*deviceBuffer, bindingAddress, effectiveOffset, bindingSize)) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to detach zero-copy binding %d", binding_id);
      }
      zeroCopyAttached[i] = 0;
      iree_status_t invalidateStatus = iree_ok_status();
      const bool syncAlreadyDone =
          hasSyncedDeviceBufferFd(invalidatedFds, deviceBuffer);
      if (shouldExplicitlySyncZeroCopyDmaBufs() && !syncAlreadyDone) {
        invalidateStatus = torq_hw_device_buffer_invalidate_range(
            const_cast<torq_hw_device_buffer_t *>(deviceBuffer), effectiveOffset, bindingSize);
        if (iree_status_is_ok(invalidateStatus)) {
          markSyncedDeviceBufferFd(invalidatedFds, deviceBuffer);
        }
      }
      IREE_RETURN_IF_ERROR(invalidateStatus);
      continue;
    }

    ret = syncBinding(i, binding, state, false);

    if (!iree_status_is_ok(ret)) {
      return ret;
    }

  }

  return iree_ok_status();

}

ns(ExecutableDef_table_t) TorqExecutable::executableDef() const {
  return ns(ExecutableDef_as_root(nativeExecutable_->program));
}

std::string TorqExecutable::executableName() {
  return entry().name;
}

iree_status_t TorqExecutable::parseEntryPoints() {

  auto executableDef = this->executableDef();
  entryPoints_.clear();

  // version 2 and 3 executables have one entry point, in the image fields
  if (ns(ExecutableDef_runtime_version_get(executableDef)) < 4) {
    EntryPoint entryPoint;
    const char* name = ns(ExecutableDef_executable_name(executableDef));
    entryPoint.name = name ? name : "";
    entryPoint.bindings = ns(ExecutableDef_bindings(executableDef));
    entryPoint.actions = ns(ExecutableDef_actions(executableDef));
    entryPoint.buffersDebugInfo = ns(ExecutableDef_buffers_debug_info(executableDef));
    entryPoint.hostCode = ns(ExecutableDef_host_code(executableDef));
    entryPoint.relocations = ns(ExecutableDef_relocations(executableDef));
    entryPoint.chainBoundariesDef = ns(ExecutableDef_chain_boundaries(executableDef));
    entryPoints_.push_back(std::move(entryPoint));
  } else {
    auto table = ns(ExecutableDef_entry_points(executableDef));
    size_t count = ns(EntryPoint_vec_len(table));
    if (count == 0) {
      return iree_make_status(IREE_STATUS_DATA_LOSS, "executable version 4 without entry points");
    }
    entryPoints_.resize(count);
    for (size_t i = 0; i < count; i++) {
      auto def = ns(EntryPoint_vec_at(table, i));
      if (ns(EntryPoint_ordinal(def)) != i) {
        return iree_make_status(IREE_STATUS_DATA_LOSS, "entry point %zu has ordinal %u", i,
                                ns(EntryPoint_ordinal(def)));
      }
      auto& entryPoint = entryPoints_[i];
      entryPoint.name = ns(EntryPoint_name(def));
      entryPoint.bindings = ns(EntryPoint_bindings(def));
      entryPoint.actions = ns(EntryPoint_actions(def));
      entryPoint.buffersDebugInfo = ns(EntryPoint_buffers_debug_info(def));
      entryPoint.hostCode = ns(EntryPoint_host_code(def));
      entryPoint.relocations = ns(EntryPoint_relocations(def));
      entryPoint.chainBoundariesDef = ns(EntryPoint_chain_boundaries(def));
    }
  }

  // the host copies read byte offsets out of the dispatch constants
  for (auto& entryPoint : entryPoints_) {
    for (size_t i = 0; i < ns(HostAction_vec_len(entryPoint.actions)); i++) {
      auto action = ns(HostAction_vec_at(entryPoint.actions, i));
      if (ns(HostAction_params_type(action)) != ns(HostActionParams_HostCopyParams)) {
        continue;
      }
      auto params = (ns(HostCopyParams_table_t))ns(HostAction_params(action));
      int32_t index = ns(HostCopyParams_input_byte_offset_constant_index(params));
      if (index >= 0) {
        entryPoint.constantCount =
            std::max(entryPoint.constantCount, static_cast<iree_host_size_t>(index) + 1);
      }
    }
  }

  // deferred attachment marks are kept per entry point
  deferredZeroCopyAttached_.resize(entryPoints_.size());

  return iree_ok_status();
}

#if TORQ_OS_LINUX
void TorqExecutable::createTestVectorWriters() {
  for (auto& entryPoint : entryPoints_) {
    entryPoint.testVectorWriter = dump::createTestVectorWriter(entryPoint.name);
  }
  testVectorWriter_ = entry().testVectorWriter.get();
}
#endif

iree_status_t TorqExecutable::lookupEntryPoint(iree_string_view_t name, uint32_t* ordinal) const {
  for (size_t i = 0; i < entryPoints_.size(); i++) {
    if (iree_string_view_equal(name, iree_make_string_view(entryPoints_[i].name.data(),
                                                           entryPoints_[i].name.size()))) {
      *ordinal = i;
      return iree_ok_status();
    }
  }
  return iree_make_status(IREE_STATUS_NOT_FOUND, "no function '%.*s' in torq executable '%s'",
                          (int)name.size, name.data,
                          ns(ExecutableDef_executable_name(
                              ns(ExecutableDef_as_root(nativeExecutable_->program)))));
}

iree_status_t TorqExecutable::validateDispatch(uint32_t ordinal, iree_hal_buffer_ref_list_t bindings,
                                               iree_host_size_t constantCount) const {
  if (ordinal >= entryPoints_.size()) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "entry point %u out of range [0, %zu)",
                            ordinal, entryPoints_.size());
  }
  const auto& entryPoint = entryPoints_[ordinal];

  if (constantCount < entryPoint.constantCount) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "entry point '%s' reads %zu constants, the dispatch has %zu",
                            entryPoint.name.c_str(), entryPoint.constantCount, constantCount);
  }

  for (size_t i = 0; i < ns(Binding_vec_len(entryPoint.bindings)); i++) {
    auto binding = ns(Binding_vec_at(entryPoint.bindings, i));
    uint32_t id = ns(Binding_id(binding));
    if (id >= bindings.count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "entry point '%s' uses binding %u, the dispatch has %zu",
                              entryPoint.name.c_str(), id, bindings.count);
    }
    // The compiler sizes a binding as its dense byte size: map_binding types carry no encoding,
    // padding or strides, and i2/i4 are bit-packed as IREE packs them, so a valid dispatch always
    // passes. A shorter range means the host and the entry point disagree on the shape.
    uint64_t end = (uint64_t)ns(Binding_offset(binding)) + ns(Binding_size(binding));
    if (end > bindings.values[id].length) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "entry point '%s' needs %" PRIu64 " bytes of binding %u, the dispatch has %" PRIu64,
                              entryPoint.name.c_str(), end, id, (uint64_t)bindings.values[id].length);
    }
  }

  return iree_ok_status();
}

bool TorqExecutable::isZeroCopyBinding(uint32_t ordinal, size_t bindingId,
                                       iree_device_size_t effectiveOffset) const {
  if (ordinal >= entryPoints_.size()) {
    return false;
  }
  auto bindings = entryPoints_[ordinal].bindings;
  // The executable can omit unused HAL bindings, so IDs are not table indices.
  for (size_t i = 0; i < ns(Binding_vec_len(bindings)); ++i) {
    auto binding = ns(Binding_vec_at(bindings, i));
    if (ns(Binding_id(binding)) != bindingId) {
      continue;
    }
    uint32_t xramAddr = ns(Binding_address(binding));
    iree_device_size_t finalOffset = effectiveOffset + ns(Binding_offset(binding));
    return ((xramAddr & 0xFFFu) == 0) && ((finalOffset & 0xFFFu) == 0);
  }
  return false;
}

// runs all the host actions in the executable, one after the other
iree_status_t TorqExecutable::executeActions(TorqDispatchEventLog* eventLog, const iree_hal_executable_dispatch_state_v0_t* state) {

  // Record the action list once, replay it per dispatch
  if (replayUsable()) {
    if (!entry().replayListBuilt) {
      IREE_RETURN_IF_ERROR(buildReplayList());
    }
    return replayActions(eventLog, state);
  }

  actionIndex_ = 0;
  nextJobId_ = 0;
  // cross-dispatch chained actions to skip (set by the deferred command
  // buffer; null on the normal path)
  const int32_t* skipActions =
      state ? iree_hal_torq_dispatch_state_const_cast(state)->chain_skip_actions : nullptr;

  auto actions = entry().actions;
  size_t actionsCount = ns(HostAction_vec_len(actions));

  while(actionIndex_ < actionsCount) {

    if (skipActions &&
        (actionIndex_ == skipActions[0] || actionIndex_ == skipActions[1] ||
         actionIndex_ == skipActions[2])) {
      actionIndex_++;
      continue;
    }

    auto action = ns(HostAction_vec_at(actions, actionIndex_));
    auto paramsType = ns(HostAction_params_type(action));

    LOGD << "Starting action " << actionIndex_;

    auto eventType = toEventType(paramsType);
    if (eventLog) {
        eventLog->addEvent(eventType, Event::BEGIN, actionIndex_);
    }

    auto status = processAction(action, state);

    if (eventLog) {
        eventLog->addEvent(eventType, Event::END, actionIndex_);
    }

    if (!iree_status_is_ok(status)) {
      return status;
    }
    
    LOGD << "Completed action " << actionIndex_;

#if TORQ_OS_LINUX
    dump::dumpBuffers(torq_, actionIndex_, nativeExecutable_, entry().name,
                      entry().buffersDebugInfo, entry().actions);
#endif

    actionIndex_++;
  }

  return iree_ok_status();

}

// Record the action list once into replay entries.
// An entry folds only what the replay loop needs to decide: the action kind, so
// an action can be no-op'd (Alloc/Dealloc) without inspecting the flatbuffer.
// Everything else -- params, the NSS entry point, the host symbol -- is read
// when the action runs, through the same processAction body as the walk, so the
// execution cannot diverge from it.
iree_status_t TorqExecutable::buildReplayList() {

  auto actions = entry().actions;
  size_t actionsCount = ns(HostAction_vec_len(actions));

  auto& replayList = entry().replayList;
  replayList.clear();
  replayList.reserve(actionsCount);

  for (size_t i = 0; i < actionsCount; i++) {
    auto action = ns(HostAction_vec_at(actions, i));
    auto paramsType = ns(HostAction_params_type(action));

    ReplayEntry entry{};
    entry.actionIndex = i;
    entry.action = action;

    switch (paramsType) {
      case ns(HostActionParams_StartNSSParams):
        entry.kind = ReplayEntry::Kind::NssStart;
        break;
      case ns(HostActionParams_WaitNSSParams):
        entry.kind = ReplayEntry::Kind::NssWait;
        break;
      case ns(HostActionParams_HostCopyParams):
        entry.kind = ReplayEntry::Kind::HostCopy;
        break;
      case ns(HostActionParams_StartHostParams):
        entry.kind = ReplayEntry::Kind::HostStart;
        break;
      case ns(HostActionParams_WaitHostParams):
        entry.kind = ReplayEntry::Kind::HostWait;
        break;
      case ns(HostActionParams_AllocParams):
      case ns(HostActionParams_DeallocParams):
        // fixed slots: no work at replay time
        entry.kind = ReplayEntry::Kind::Noop;
        break;
      default:
        // match processAction: an action type a dispatch cannot run is an
        // error, not something to skip silently
        return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "unknown host action type %d", paramsType);
    }

    replayList.push_back(entry);
  }

  this->entry().replayListBuilt = true;
  return iree_ok_status();
}

bool TorqExecutable::replayUsable() const {
  // Debug flows observe the walk per action; keep them on the legacy path.
  if (testVectorWriter_ || FLAG_torq_step_by_step || FLAG_torq_fill_memory[0] != '\0') {
    return false;
  }
  // Replay is part of the version-3 contract: v3 executables always replay;
  // version 2 executables keep the exact legacy per-dispatch walk, so
  // already-compiled models never change behavior.
  return requiresRelocation_;
}

iree_status_t TorqExecutable::replayActions(TorqDispatchEventLog* eventLog, const iree_hal_executable_dispatch_state_v0_t* state) {

  actionIndex_ = 0;
  nextJobId_ = 0;

  // cross-dispatch chained actions to skip (set by the deferred command
  // buffer; null on the normal path)
  const int32_t* skipActions =
      state ? iree_hal_torq_dispatch_state_const_cast(state)->chain_skip_actions : nullptr;

  for (const ReplayEntry& entry : this->entry().replayList) {

    actionIndex_ = entry.actionIndex;

    if (skipActions &&
        (actionIndex_ == skipActions[0] || actionIndex_ == skipActions[1] ||
         actionIndex_ == skipActions[2])) {
      continue;
    }

    auto eventType = toEventType(ns(HostAction_params_type(entry.action)));
    if (eventLog) {
      eventLog->addEvent(eventType, Event::BEGIN, actionIndex_);
    }

    // Alloc/Dealloc are no-ops at replay; everything else runs through the
    // same processAction body as the walk, so behaviour cannot diverge.
    iree_status_t status = iree_ok_status();
    if (entry.kind != ReplayEntry::Kind::Noop) {
      status = processAction(entry.action, state);
    }

    if (eventLog) {
      eventLog->addEvent(eventType, Event::END, actionIndex_);
    }

    if (!iree_status_is_ok(status)) {
      return status;
    }

#if TORQ_OS_LINUX
    dump::dumpBuffers(torq_, actionIndex_, nativeExecutable_, this->entry().name,
                      this->entry().buffersDebugInfo, this->entry().actions);
#endif
  }

  actionIndex_ = entry().replayList.size();
  return iree_ok_status();

}

// The cross-dispatch tail is usable only on the replay path of a
// relocation-enabled executable.
bool TorqExecutable::xdispTailInfo(size_t ordinal, XdispTailInfo& out) const {
  if (!requiresRelocation_ || !replayUsable() || ordinal >= xdispTails_.size() ||
      !xdispTailPresent_[ordinal]) {
    return false;
  }
  const XdispTail& tail = xdispTails_[ordinal];
  out.waitActionIndex = tail.waitActionIndex;
  out.freeSlot = tail.freeSlot; // LRAM placement is identity
  // the preload DMA length sits in the tail's DMA_XR CFG word 4 (xlen)
  auto segments = ns(ExecutableDef_code_get(executableDef()));
  auto segment = ns(Segment_vec_at(segments, tail.terminatorSection));
  auto data = ns(Segment_data_get(segment));
  size_t xlenOffset = tail.terminatorOffset + 0x18;
  if (xlenOffset + 4 > flatbuffers_uint8_vec_len(data)) {
    return false;
  }
  uint32_t xlenWord;
  memcpy(&xlenWord, data + xlenOffset, 4);
  out.preloadBytes = xlenWord & 0xFFFFFF;
  // nothing hardware-touching may follow the final WaitNSS (it would race
  // with the chained successor's execution)
  out.pureAfterWait = true;
  auto actions = actionsAt(ordinal);
  size_t actionsCount = ns(HostAction_vec_len(actions));
  for (size_t i = tail.waitActionIndex + 1; i < actionsCount; i++) {
    auto paramsType = ns(HostAction_params_type(ns(HostAction_vec_at(actions, i))));
    if (paramsType != ns(HostActionParams_AllocParams) &&
        paramsType != ns(HostActionParams_DeallocParams)) {
      out.pureAfterWait = false;
      break;
    }
  }
  return true;
}

// The successor's head must be exactly [bookkeeping] HostCopy(first block,
// XRAM -> LRAM descriptor slot) StartNSS — the pair the chain replaces.
bool TorqExecutable::xdispHeadInfo(size_t ordinal, XdispHeadInfo& out) const {
  if (!requiresRelocation_ || !replayUsable() || ordinal >= entryPoints_.size()) {
    return false;
  }
  auto actions = actionsAt(ordinal);
  size_t actionsCount = ns(HostAction_vec_len(actions));

  auto nextHardwareAction = [&](size_t& i) -> ns(HostAction_table_t) {
    while (i < actionsCount) {
      auto action = ns(HostAction_vec_at(actions, i));
      auto paramsType = ns(HostAction_params_type(action));
      if (paramsType != ns(HostActionParams_AllocParams) &&
          paramsType != ns(HostActionParams_DeallocParams)) {
        return action;
      }
      i++;
    }
    return nullptr;
  };

  size_t i = 0;
  auto copyAction = nextHardwareAction(i);
  if (!copyAction ||
      ns(HostAction_params_type(copyAction)) != ns(HostActionParams_HostCopyParams)) {
    return false;
  }
  auto params = (ns(HostCopyParams_table_t))ns(HostAction_params_get(copyAction));
  if (ns(HostCopyParams_input_buffer_type(params)) != ns(BufferType_XRAM) ||
      ns(HostCopyParams_output_buffer_type(params)) != ns(BufferType_LRAM)) {
    return false;
  }
  out.hostCopyAction = (uint32_t)i;
  out.blockSource = ns(HostCopyParams_input_address(params));
  uint32_t total = ns(HostCopyParams_element_size_bytes(params));
  auto shape = ns(HostCopyParams_shape(params));
  for (size_t d = 0; d < flatbuffers_uint32_vec_len(shape); d++) {
    total *= flatbuffers_uint32_vec_at(shape, d);
  }
  out.blockBytes = total;
  uint32_t copyDest = ns(HostCopyParams_output_address(params));

  i++;
  auto startAction = nextHardwareAction(i);
  if (!startAction ||
      ns(HostAction_params_type(startAction)) != ns(HostActionParams_StartNSSParams)) {
    return false;
  }
  auto startParams = (ns(StartNSSParams_table_t))ns(HostAction_params_get(startAction));
  uint32_t entry = ns(StartNSSParams_start_address(startParams));
  // the block load must land where the engine starts
  if (copyDest != entry) {
    return false;
  }
  out.startAction = (uint32_t)i;
  out.entrySlot = entry; // LRAM placement is identity
  return true;
}

iree_status_t TorqExecutable::ensureLoaded() {
  // loading is eager at initialize(); nothing to defer
  return iree_ok_status();
}

bool TorqExecutable::releaseNpu() {
  if (!torq_) {
    return false;
  }
  // TorqHw::release() is false when the hardware is not acquired, so this is
  // a no-op after a dispatch that already released it.
  return torq_->release();
}

iree_status_t TorqExecutable::stitchCrossDispatch(size_t ordinal, TorqExecutable* successor,
                                                  size_t successorOrdinal) {
  if (!successor) {
    // restore the terminator's last_cmd; the preload source stays patched but
    // is dead code while last_cmd is set. An executable without a tail (or
    // without relocation records) was never stitched: nothing to undo.
    if (ordinal >= xdispTailPresent_.size() || !xdispTailPresent_[ordinal] ||
        !xdispStitched_[ordinal]) {
      return iree_ok_status();
    }
    const XdispTail& tail = xdispTails_[ordinal];
    auto segments = ns(ExecutableDef_code_get(executableDef()));
    auto segment = ns(Segment_vec_at(segments, tail.terminatorSection));
    auto data = ns(Segment_data_get(segment));
    uint32_t word;
    memcpy(&word, data + tail.terminatorOffset, 4);
    word |= 0x80000000u;
    uint32_t addr =
        rebaseXram(ns(Segment_xram_address_get(segment))) + tail.terminatorOffset;
    if (!torq_->writeXram(addr, 4, &word)) {
      return iree_make_status(IREE_STATUS_INTERNAL, "failed to restore last_cmd");
    }
    xdispStitched_[ordinal] = false;
    return iree_ok_status();
  }

  if (ordinal >= xdispTails_.size()) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "entry point %zu out of range", ordinal);
  }
  const XdispTail& tail = xdispTails_[ordinal];

  if (!xdispTailPresent_[ordinal]) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION, "no cross-dispatch tail to stitch"
    );
  }
  if (!torq_) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION, "executable not loaded (stitch before load)"
    );
  }

  XdispHeadInfo head;
  if (!successor->xdispHeadInfo(successorOrdinal, head)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION, "successor has no pure cross-dispatch head"
    );
  }
  uint32_t src = successor->rebaseXram(head.blockSource);
  if (xdispStitched_[ordinal] && xdispStitchedSrc_[ordinal] == src) {
    return iree_ok_status(); // already stitched to this successor
  }

  auto segments = ns(ExecutableDef_code_get(executableDef()));

  // clear the terminator's last_cmd so the engine walks the tail
  auto termSegment = ns(Segment_vec_at(segments, tail.terminatorSection));
  auto termData = ns(Segment_data_get(termSegment));
  uint32_t word;
  memcpy(&word, termData + tail.terminatorOffset, 4);
  if (!(word & 0x80000000u)) {
    return iree_make_status(
        IREE_STATUS_DATA_LOSS, "cross-dispatch terminator has no last_cmd bit: vmfb skew"
    );
  }
  word &= ~0x80000000u;
  uint32_t termAddr =
      rebaseXram(ns(Segment_xram_address_get(termSegment))) + tail.terminatorOffset;
  if (!torq_->writeXram(termAddr, 4, &word)) {
    return iree_make_status(IREE_STATUS_INTERNAL, "failed to clear last_cmd");
  }

  // point the preload DMA's source at the successor's first block
  auto srcSegment = ns(Segment_vec_at(segments, tail.preloadSrcSection));
  uint32_t srcAddr =
      rebaseXram(ns(Segment_xram_address_get(srcSegment))) + tail.preloadSrcOffset;
  if (!torq_->writeXram(srcAddr, 4, &src)) {
    return iree_make_status(IREE_STATUS_INTERNAL, "failed to patch the preload source");
  }

  xdispStitched_[ordinal] = true;
  xdispStitchedSrc_[ordinal] = src;
  return iree_ok_status();
}

// Shift every descriptor word of `ordinal` by `delta` (one NSS slot). The
// words are the LramDescriptor relocations the compiler recorded for the two
// reserved slots; they were resolved to their baked address at load, so this
// replaces the 24-bit field with base + delta, wrapped inside the two-slot
// window. The non-address bits stay as loaded.
iree_status_t TorqExecutable::patchSlotWords(size_t ordinal, int32_t delta) {
  if (!requiresRelocation_ || !torq_ || ordinal >= entryPoints_.size()) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION, "entry point %zu cannot be slot-shifted", ordinal
    );
  }
  uint32_t stride = (uint32_t)(delta < 0 ? -delta : delta);
  uint32_t window = stride * 2;
  auto segments = ns(ExecutableDef_code_get(executableDef()));
  for (size_t sectionIndex = 0; sectionIndex < relocationsBySection_.size(); sectionIndex++) {
    for (const auto& relocEntry : relocationsBySection_[sectionIndex]) {
      if (relocEntry.second != ordinal) {
        continue;
      }
      ns(Relocation_table_t) reloc = relocEntry.first;
      if (ns(Relocation_target_get(reloc)) != iree_hal_torq_RelocTarget_LramDescriptor) {
        continue;
      }
      uint32_t offset = ns(Relocation_byte_offset_get(reloc));
      uint32_t mask = ns(Relocation_mask_get(reloc));
      auto segment = ns(Segment_vec_at(segments, sectionIndex));
      uint32_t addr = rebaseXram(ns(Segment_xram_address_get(segment))) + offset;
      uint32_t word;
      if (!torq_->readXram(addr, 4, &word)) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to read slot word");
      }
      // relative to the word currently in XRAM, so forward and undo are
      // exact inverses even inside a chunk (address = slot base + offset)
      uint32_t current = word & mask;
      uint32_t shifted = (current + (uint32_t)delta + window) % window;
      uint32_t newWord = (word & ~mask) | (shifted & mask);
      if (!torq_->writeXram(addr, 4, &newWord)) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to shift slot word");
      }
    }
  }
  return iree_ok_status();
}

uint32_t TorqExecutable::shiftSlotAddress(uint32_t address) const {
  if (currentEntryPoint_ >= slotShift_.size() || slotShift_[currentEntryPoint_] == 0) {
    return address;
  }
  int32_t delta = slotShift_[currentEntryPoint_];
  uint32_t stride = (uint32_t)(delta < 0 ? -delta : delta);
  uint32_t window = stride * 2;
  // only the two slot bases move; everything else keeps its address
  if (address != 0 && address != stride) {
    return address;
  }
  return (address + (uint32_t)delta + window) % window;
}

iree_status_t TorqExecutable::applySlotShift(size_t ordinal, int32_t delta) {
  if (delta == 0) {
    return iree_ok_status();
  }
  if (ordinal >= slotShift_.size()) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "entry point %zu out of range", ordinal);
  }
  if (slotShift_[ordinal] != 0) {
    // one loaded image cannot serve two slots at once; the chain decision
    // rejects a shared image before it gets here
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION, "entry point %zu already slot-shifted", ordinal
    );
  }
  IREE_RETURN_IF_ERROR(patchSlotWords(ordinal, delta));
  slotShift_[ordinal] = delta;
  return iree_ok_status();
}

iree_status_t TorqExecutable::restoreSlotShift(size_t ordinal) {
  if (ordinal >= slotShift_.size() || slotShift_[ordinal] == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(patchSlotWords(ordinal, -slotShift_[ordinal]));
  slotShift_[ordinal] = 0;
  return iree_ok_status();
}

iree_status_t TorqExecutable::finishDeferredOutputs(
    size_t ordinal, iree_hal_executable_dispatch_state_v0_t* state) {
  // A chained successor's writeInputs is skipped and the chain setup attached
  // every one of its bindings (attachChainedOutputBindings is all-or-nothing),
  // so the deferred readback detaches them all. The per-executable mark vector
  // cannot be used here: a deduplicated executable that appears in a chain
  // more than once (double-buffered arena windows) would consume and clear the
  // shared marks at the first finish, leaving the later instances none.
  std::vector<uint8_t> allAttached(iree_hal_torq_Binding_vec_len(bindingsAt(ordinal)), 1);
  iree_status_t status = readOutputs(state, allAttached, ordinal);
  iree_status_t cleanupStatus =
      cleanupZeroCopyBindings(torq_, bindingsAt(ordinal), state, allAttached, rebaseDelta_);
  deferredZeroCopyAttached_[ordinal].clear();
  if (!iree_status_is_ok(status)) {
    return iree_status_join(status, cleanupStatus);
  }
  return cleanupStatus;
}

iree_status_t TorqExecutable::detachChainedAttachments(
    size_t ordinal, iree_hal_executable_dispatch_state_v0_t* state) {
  auto& marks = deferredZeroCopyAttached_[ordinal];
  if (marks.empty()) {
    return iree_ok_status();
  }
  iree_status_t status =
      cleanupZeroCopyBindings(torq_, bindingsAt(ordinal), state, marks, rebaseDelta_);
  marks.clear();
  return status;
}

iree_status_t TorqExecutable::attachChainedOutputBindings(
    size_t ordinal, iree_hal_executable_dispatch_state_v0_t* state) {
  auto *torqState = iree_hal_torq_dispatch_state_cast(state);

  auto bindings = bindingsAt(ordinal);
  size_t bindingsCount = iree_hal_torq_Binding_vec_len(bindings);
  deferredZeroCopyAttached_[ordinal].assign(bindingsCount, 0);

  // A chained successor's writeInputs is skipped, so every binding -- reads
  // included -- reaches XRAM only through these attachments. Read bindings see
  // the content their producer left in the shared pages through the producer's
  // own attachment, whatever dispatch produced it.
  for (size_t i = 0; i < bindingsCount; i++) {
    iree_hal_torq_Binding_table_t binding = iree_hal_torq_Binding_vec_at(bindings, i);
    size_t effectiveOffset = 0;
    const torq_hw_device_buffer_t *deviceBuffer =
        attachesBindings_ ? getZeroCopyDeviceBuffer(torqState, binding, &effectiveOffset) : nullptr;
    if (!deviceBuffer) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "chained successor's binding %zu is not zero-copy attachable", i
      );
    }
    uint32_t bindingAddress;
    IREE_RETURN_IF_ERROR(resolveBindingBase(binding, state, rebaseDelta_, &bindingAddress));
    auto bindingSize = ns(Binding_size(binding));
    if (!torq_->attachBinding(*deviceBuffer, bindingAddress, effectiveOffset, bindingSize)) {
      return iree_make_status(
          IREE_STATUS_INTERNAL, "failed to attach chained output binding %d",
          ns(Binding_id(binding))
      );
    }
    deferredZeroCopyAttached_[ordinal][i] = 1;
  }
  return iree_ok_status();
}

static uint64_t forwardedBindingKey(size_t ordinal, uint32_t bindingVecPos) {
  return ((uint64_t)ordinal << 32) | bindingVecPos;
}

iree_status_t TorqExecutable::forwardBinding(size_t ordinal, uint32_t bindingVecPos,
                                             uint32_t newBase) {
  const uint64_t key = forwardedBindingKey(ordinal, bindingVecPos);
  auto it = forwardedBindings_.find(key);
  if (it != forwardedBindings_.end() && it->second == newBase) {
    return iree_ok_status();
  }
  if (!torq_) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION, "executable not loaded (forward before load)"
    );
  }
  auto bindings = bindingsAt(ordinal);
  if (bindingVecPos >= ns(Binding_vec_len(bindings))) {
    return iree_make_status(
        IREE_STATUS_DATA_LOSS, "forward binding %d out of range", (int)bindingVecPos
    );
  }
  auto segments = ns(ExecutableDef_code_get(executableDef()));
  bool patched = false;
  for (uint32_t sectionIndex = 0; sectionIndex < relocationsBySection_.size(); sectionIndex++) {
    for (const auto& relocEntry : relocationsBySection_[sectionIndex]) {
      ns(Relocation_table_t) reloc = relocEntry.first;
      if (ns(Relocation_target_get(reloc)) != iree_hal_torq_RelocTarget_Binding ||
          ns(Relocation_target_index_get(reloc)) != bindingVecPos) {
        continue;
      }
      auto segment = ns(Segment_vec_at(segments, sectionIndex));
      uint32_t addr = rebaseXram(ns(Segment_xram_address_get(segment))) +
                      ns(Relocation_byte_offset_get(reloc));
      uint32_t mask = ns(Relocation_mask_get(reloc));
      uint32_t word;
      if (!torq_->readXram(addr, 4, &word)) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to read a binding word");
      }
      uint32_t patchedWord =
          (word & ~mask) | ((newBase + ns(Relocation_addend_get(reloc))) & mask);
      if (!torq_->writeXram(addr, 4, &patchedWord)) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to forward a binding word");
      }
      patched = true;
    }
  }
  uint32_t own = rebaseXram(ns(Binding_address_get(
      ns(Binding_vec_at(bindings, bindingVecPos)))));
  if (!patched) {
    // the binding is not referenced by any section word; forwarding is a
    // no-op only when the target is the binding's own address
    if (newBase != own) {
      return iree_make_status(
          IREE_STATUS_DATA_LOSS, "binding %d has no section words to forward", (int)bindingVecPos
      );
    }
  }
  if (newBase == own) {
    forwardedBindings_.erase(key);
  }
  else {
    forwardedBindings_[key] = newBase;
  }
  return iree_ok_status();
}

bool TorqExecutable::bindingForwardedBase(size_t ordinal, uint32_t bindingVecPos,
                                          uint32_t& outBase) const {
  auto it = forwardedBindings_.find(forwardedBindingKey(ordinal, bindingVecPos));
  if (it == forwardedBindings_.end()) {
    return false;
  }
  outBase = it->second;
  return true;
}

#if TORQ_OS_LINUX
iree_status_t TorqExecutable::setupDumpDirectories() {
  iree_status_t status = dump::setupIODumpDirs(executableName());
  if (!iree_status_is_ok(status)) return status;

  return dump::createJobDirectory(executableName(), 0);
}

void TorqExecutable::writeInitialStateToTestVector() {

  testVectorWriter_->beginInvocation(nextInvocationId_ - 1);

  auto segments = ns(ExecutableDef_code_get(executableDef()));
  auto segments_count = iree_hal_torq_Segment_vec_len(segments);

  for (size_t i = 0; i < segments_count; i++) {
    iree_hal_torq_Segment_table_t segment = iree_hal_torq_Segment_vec_at(segments, i);

    // skip segments that are uninitialized
    if (!iree_hal_torq_Segment_data_is_present(segment)) {
      continue;
    }

    flatbuffers_uint8_vec_t code = iree_hal_torq_Segment_data_get(segment);
    size_t code_len = flatbuffers_uint8_vec_len(code);

    if (code_len != ns(Segment_size(segment))) {
      LOGD << "Invalid buffer size for segment " << i;
      continue;
    }

    uint32_t xram_code_address = iree_hal_torq_Segment_xram_address_get(segment);

    // relocation-covered segments must be dumped patched (like loadNpuCode
    // writes them), at their final (possibly rebased) address — the raw
    // vmfb bytes hold poison placeholders
    if (!relocationsBySection_.empty() && !relocationsBySection_[i].empty()) {
      std::vector<uint8_t> patched(code, code + code_len);
      if (!iree_status_is_ok(applyRelocations(i, patched))) {
        LOGD << "Failed to apply relocations for segment " << i << " in test vector dump";
        continue;
      }
      testVectorWriter_->loadXram(0, rebaseXram(xram_code_address), patched.data(), code_len, 4, "hex", "segment_" + std::to_string(i) + ".txt");
      continue;
    }

    testVectorWriter_->loadXram(0, rebaseXram(xram_code_address), code, code_len, 4, "hex", "segment_" + std::to_string(i) + ".txt");
  }

  // For the moment we don't expect to have 1:1 correspondence between bus dumps from this execution and test vector
  // execution because we don't initialize the memory to the same state, and even a full XRAM/LRAM dump would not
  // help since we can't initialize DTCM/ITCM. We focus on ensuring outputs (described by the save operations in
  // the test vector) match.

}
#endif


// Maps this executable's sections into the shared device address space at
// load time: one buffer per contiguous run of same-class ranges (read-only
// sections separately so they can stay pristine and be shared later),
// scratch and relocatable sections together. Every word the relocation
// table covers is patched here; at dispatch time only binding contents move.
iree_status_t TorqExecutable::mapSectionsIntoAddressSpace() {

  auto executableDef = this->executableDef();
  iree_hal_torq_Segment_vec_t segments = iree_hal_torq_ExecutableDef_code_get(executableDef);
  size_t segmentsCount = iree_hal_torq_Segment_vec_len(segments);

  // The footprint computation adds 640 bytes of read-ahead per segment; the
  // mapped ranges must cover it too.
  constexpr uint32_t kReadAhead = 640;

  struct Box {
    uint64_t lo = UINT64_MAX;
    uint64_t hi = 0;
    bool empty() const { return lo >= hi; }
    void extend(uint64_t a, uint64_t b) {
      lo = std::min(lo, a);
      hi = std::max(hi, b);
    }
  };
  Box readOnlyBox, mutableBox;

  for (size_t i = 0; i < segmentsCount; i++) {
    iree_hal_torq_Segment_table_t segment = iree_hal_torq_Segment_vec_at(segments, i);
    uint32_t addr = iree_hal_torq_Segment_xram_address_get(segment);
    if (addr == 1) {  // sentinel used for host-only segments
      continue;
    }
    uint64_t end = (uint64_t)addr + iree_hal_torq_Segment_size_get(segment) + kReadAhead;
    if (iree_hal_torq_Segment_kind_get(segment) == iree_hal_torq_SectionKind_ReadOnly) {
      readOnlyBox.extend(addr, end);
    } else {
      mutableBox.extend(addr, end);
    }
  }

  // scratch allocations are mutable ranges looked up from the action lists
  for (const auto& entryPoint : entryPoints_) {
    iree_hal_torq_HostAction_vec_t actions = entryPoint.actions;
    size_t actionsCount = iree_hal_torq_HostAction_vec_len(actions);
    for (size_t a = 0; a < actionsCount; a++) {
      iree_hal_torq_HostAction_table_t action = iree_hal_torq_HostAction_vec_at(actions, a);
      if (iree_hal_torq_HostAction_params_type(action) != iree_hal_torq_HostActionParams_AllocParams) {
        continue;
      }
      auto params = (iree_hal_torq_AllocParams_table_t)iree_hal_torq_HostAction_params_get(action);
      uint64_t addr = iree_hal_torq_AllocParams_address_get(params);
      mutableBox.extend(addr, addr + iree_hal_torq_AllocParams_size_get(params));
    }
  }

  // Binding slots whose baked address cannot be attached (not page-aligned)
  // still need backing pages; fold just those into the load-time mapping.
  // Attachable slots deliberately stay unmapped here: they attach per
  // dispatch (or at chain setup for chained successors), and a load-time
  // mapping would collide with the attach (EBUSY) and silently force the
  // memcpy fallback. They still get their IOVA reservation from the
  // footprint claim. On the copy path bindings are mapped separately by the
  // bindingBox below; folding them in here as well would map the same range
  // twice, and the kernel attach of the inner box would silently remap it
  // away from the outer one. Keep the section-only boxes too, so the overlap
  // check below can distinguish a real section conflict from the binding's
  // own deliberate addition to mutableBox.
  Box readOnlySectionsBox = readOnlyBox;
  Box mutableSectionsBox = mutableBox;
  if (attachesBindings_) {
    for (const auto& entryPoint : entryPoints_) {
      iree_hal_torq_Binding_vec_t bindings = entryPoint.bindings;
      size_t bindingsCount = iree_hal_torq_Binding_vec_len(bindings);
      for (size_t b = 0; b < bindingsCount; b++) {
        iree_hal_torq_Binding_table_t binding = iree_hal_torq_Binding_vec_at(bindings, b);
        uint64_t addr = iree_hal_torq_Binding_address_get(binding);
        if ((addr & 0xFFFu) == 0) {
          continue;  // page-aligned: attaches per dispatch, must stay unmapped
        }
        mutableBox.extend(addr, bindingXramWindowEnd(binding));
      }
    }
  }

  // Page-align the boxes before the overlap check: alignment can pull a
  // box's low edge onto its neighbour's page, and mapping that page twice
  // makes the second buffer's attach collide with the first buffer's kernel
  // mapping.
  const uint64_t pageMask = ~uint64_t(0xFFF);
  auto alignToPages = [&](Box& box) {
    if (!box.empty()) {
      box.lo &= pageMask;
      box.hi = (box.hi + 0xFFF) & pageMask;
    }
  };
  alignToPages(readOnlyBox);
  alignToPages(mutableBox);
  alignToPages(readOnlySectionsBox);
  alignToPages(mutableSectionsBox);

  // If the two bounding boxes overlap (interleaved layout), fall back to one
  // merged buffer rather than mapping twice over the same pages.
  if (!readOnlyBox.empty() && !mutableBox.empty() && readOnlyBox.lo < mutableBox.hi &&
      mutableBox.lo < readOnlyBox.hi) {
    mutableBox.extend(readOnlyBox.lo, readOnlyBox.hi);
    readOnlyBox = Box{};
  }

  // Binding slots must stay outside the ranges mapped for the executable's own
  // sections and scratch. Both paths map the boxes and then touch the binding
  // IOVAs -- the per-dispatch attach in dmabuf mode, the bindingBox below on the
  // copy path -- and a second mapping over pages that are already mapped either
  // fails with EBUSY or silently replaces the first, leaving the section words
  // that share those pages pointing at the binding's storage. Check it here so
  // the failure names the binding and the range instead of surfacing later as a
  // stalled job or a wrong result.
  //
  // bindingBox is built here as well: the copy path maps the slots as one span,
  // so the span itself must clear the section boxes even when every individual
  // binding does.
  Box bindingBox;
  for (const auto& entryPoint : entryPoints_) {
    iree_hal_torq_Binding_vec_t bindings = entryPoint.bindings;
    size_t bindingsCount = iree_hal_torq_Binding_vec_len(bindings);
    for (size_t b = 0; b < bindingsCount; b++) {
      iree_hal_torq_Binding_table_t binding = iree_hal_torq_Binding_vec_at(bindings, b);
      uint32_t addr = iree_hal_torq_Binding_address_get(binding);
      uint32_t size = iree_hal_torq_Binding_size_get(binding);
      bindingBox.extend(addr, (uint64_t)addr + size);
      // page-granular, like the attach and the mappings themselves
      uint64_t lo = (uint64_t)addr & pageMask;
      uint64_t hi = ((uint64_t)addr + size + 0xFFF) & pageMask;
      auto conflicts = [&](const Box& box) {
        return !box.empty() && lo < box.hi && box.lo < hi;
      };
      const bool foldedIntoMutable = attachesBindings_ && (addr & 0xFFFu) != 0;
      const Box& readOnlyCheckBox = foldedIntoMutable ? readOnlySectionsBox : readOnlyBox;
      const Box& mutableCheckBox = foldedIntoMutable ? mutableSectionsBox : mutableBox;
      const Box* hit = conflicts(readOnlyCheckBox) ? &readOnlyCheckBox
                      : conflicts(mutableCheckBox) ? &mutableCheckBox
                                                   : nullptr;
      if (hit) {
        return iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "binding %d of entry point '%s' at 0x%x (size %u, pages 0x%llx..0x%llx) overlaps "
            "the range 0x%llx..0x%llx mapped for the executable's sections or scratch: the "
            "binding would be mapped twice (EBUSY, or a silent remap of the section's pages); "
            "the compiler must place binding slots outside that range",
            ns(Binding_id(binding)), entryPoint.name.c_str(), addr, size,
            (unsigned long long)lo, (unsigned long long)hi,
            (unsigned long long)hit->lo, (unsigned long long)hit->hi
        );
      }
    }
  }

  // On the copy path the binding slots are not attached one at a time: they are
  // mapped as the single span from the lowest to the highest slot. With one slot
  // below the sections and one above, every slot passes the check above while
  // the span still covers the section and scratch boxes and maps them twice.
  if (!attachesBindings_ && !bindingBox.empty()) {
    uint64_t lo = bindingBox.lo & pageMask;
    uint64_t hi = (bindingBox.hi + 0xFFF) & pageMask;
    auto conflicts = [&](const Box& box) {
      return !box.empty() && lo < box.hi && box.lo < hi;
    };
    const Box* hit = conflicts(readOnlyBox) ? &readOnlyBox
                    : conflicts(mutableBox) ? &mutableBox
                                           : nullptr;
    if (hit) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "binding slots span 0x%llx..0x%llx (mapped as one range on the copy path) overlaps "
          "the range 0x%llx..0x%llx mapped for the executable's sections or scratch: the "
          "slots would be mapped twice (EBUSY, or a silent remap of the section's pages); "
          "the compiler must place binding slots outside that range",
          (unsigned long long)lo, (unsigned long long)hi,
          (unsigned long long)hit->lo, (unsigned long long)hit->hi
      );
    }
  }

  auto mapBox = [&](Box& box) -> iree_status_t {
    if (box.empty()) {
      return iree_ok_status();
    }
    uint64_t lo = box.lo & pageMask;
    uint64_t hi = (box.hi + 0xFFF) & pageMask;
    uint32_t finalAddr = (uint32_t)(lo + rebaseDelta_);
    auto buffer = torq_->mapDeviceBufferAt(finalAddr, hi - lo);
    if (!buffer) {
      return iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED, "failed to map %llu bytes at 0x%x",
          (unsigned long long)(hi - lo), finalAddr
      );
    }
    mappedBuffers_.push_back({finalAddr, *buffer});
    int fill;
    IREE_RETURN_IF_ERROR(getMemoryFill(&fill));
    if (fill >= 0) {
      if (!torq_->writeXram(
              finalAddr, hi - lo, std::vector<uint8_t>(hi - lo, static_cast<uint8_t>(fill)).data()
          )) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to write to xram");
      }
    }
    return iree_ok_status();
  };

  IREE_RETURN_IF_ERROR(mapBox(readOnlyBox));
  IREE_RETURN_IF_ERROR(mapBox(mutableBox));

  // When bindings reach XRAM by copy (simulator, or non-dmabuf device
  // memory), their slots need backing pages; in dmabuf mode they attach per
  // dispatch and need only the IOVA reservation the claim already made.
  // bindingBox was built above, where its span is checked against the boxes.
  if (!attachesBindings_) {
    IREE_RETURN_IF_ERROR(mapBox(bindingBox));
  }

  // Copy section contents into the mapped buffers, patching the words the
  // relocation table covers.
  for (size_t i = 0; i < segmentsCount; i++) {
    iree_hal_torq_Segment_table_t segment = iree_hal_torq_Segment_vec_at(segments, i);
    if (!iree_hal_torq_Segment_data_is_present(segment)) {
      continue;
    }
    flatbuffers_uint8_vec_t data = iree_hal_torq_Segment_data_get(segment);
    size_t dataLen = flatbuffers_uint8_vec_len(data);
    if (dataLen != iree_hal_torq_Segment_size_get(segment)) {
      return iree_make_status(IREE_STATUS_INTERNAL, "invalid buffer size");
    }
    uint32_t addr = iree_hal_torq_Segment_xram_address_get(segment);
    if (addr == 1) {
      continue;
    }
    uint32_t finalAddr = addr + rebaseDelta_;
    if (!relocationsBySection_.empty() && !relocationsBySection_[i].empty()) {
      std::vector<uint8_t> patched(data, data + dataLen);
      IREE_RETURN_IF_ERROR(applyRelocations(i, patched));
      LOGD << "Loading relocated model segment at XRAM address " << finalAddr << ", len " << dataLen;
      if (!torq_->writeXram(finalAddr, dataLen, patched.data())) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to writeXram()");
      }
      continue;
    }
    LOGD << "Loading model segment at XRAM address " << finalAddr << ", len " << dataLen;
    if (!torq_->writeXram(finalAddr, dataLen, data)) {
      return iree_make_status(IREE_STATUS_INTERNAL, "failed to writeXram()");
    }
  }

  return iree_ok_status();
}


iree_status_t TorqExecutable::executeDispatch(uint32_t ordinal, iree_hal_executable_dispatch_state_v0_t* state) {

  iree_status_t status;
  std::unique_ptr<TorqDispatchEventLog> eventLog{nullptr};

  if (ordinal >= entryPoints_.size()) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "entry point %u out of range [0, %zu)",
                            ordinal, entryPoints_.size());
  }

  // cross-dispatch chain controls from the deferred command buffer (all
  // clear on the normal path)
  auto* torqState = iree_hal_torq_dispatch_state_cast(state);
  const bool chainSkipAcquire = torqState->chain_skip_acquire != 0;
  const bool chainSkipWriteInputs = torqState->chain_skip_write_inputs != 0;
  const bool chainDeferOutputs = torqState->chain_defer_outputs != 0;
  const bool chainSkipRelease = torqState->chain_skip_release != 0;
  const bool chainSkipDeviceLock = torqState->chain_skip_device_lock != 0;

  if (TorqEventLog::isProfilingEnabled()) {
    eventLog.reset(TorqEventLog::get().startDispatch(entryPoints_[ordinal].name, EventType::DISPATCH));
  }

  // The hardware is shared with every other executable on the device: the
  // network id, the active flag and the mapped regions live in one TorqHw. Hold
  // the device-wide lock for the whole dispatch, with this executable's own
  // mutex_ as the inner lock. A deferred command buffer holds the outer lock
  // across all of its dispatches, stitching and cleanup instead.
  std::optional<io::TorqMutex::ScopedLock> hardwareLock;
  if (memoryMap_ && !chainSkipDeviceLock) {
    hardwareLock.emplace(memoryMap_->hardwareMutex());
  }

  // acquire the mutex to ensure only one execution is running, we will be changing
  // the XRAM contents with the inputs
  io::TorqMutex::ScopedLock lock(mutex_);

  // entry points share XRAM ranges, so the inputs another entry point
  // copied in may have been overwritten
  currentEntryPoint_ = ordinal;
  testVectorWriter_ = entry().testVectorWriter.get();
  if (currentEntryPoint_ != previousEntryPoint_) {
    clearPersistentInputCopies();
    previousEntryPoint_ = currentEntryPoint_;
  }

  // setup dump directories before execution if necessary
#if TORQ_OS_LINUX
  TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::INIT_PREPARE_OUTPUT_DIRS);
  status = setupDumpDirectories();
  TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::INIT_PREPARE_OUTPUT_DIRS);

  if (!iree_status_is_ok(status)) {
    return status;
  }
#endif

  // increment the invocation count id  
  nextInvocationId_++;

#if TORQ_OS_LINUX
  if (testVectorWriter_) {
    writeInitialStateToTestVector();
  }
#endif
  
  if (hasHardware()) {
    // acquire the hardware, this won't start execution on it yet
    if (needsNpuNetwork_ && !chainSkipAcquire) {
      TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::DISPATCH_ACQUIRE_HW_RESOURCES);
      const bool ressourceAcquired = torq_->acquire();
      TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::DISPATCH_ACQUIRE_HW_RESOURCES);
      if (!ressourceAcquired) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to acquire hardware");
      }
    }

    // A chained successor was attached at chain setup. Operate on those
    // marks in place: the detach below then leaves the executable's record of
    // what is still attached accurate for the chain-end cleanup and for the
    // command buffer's error path.
    std::vector<uint8_t> zeroCopyScratch;
    std::vector<uint8_t>* zeroCopyAttachedPtr = &zeroCopyScratch;
    if (chainSkipWriteInputs && !deferredZeroCopyAttached_[ordinal].empty()) {
      zeroCopyAttachedPtr = &deferredZeroCopyAttached_[ordinal];
    }
    zeroCopyAttachedPtr->resize(iree_hal_torq_Binding_vec_len(entry().bindings), 0);
    std::vector<uint8_t>& zeroCopyAttached = *zeroCopyAttachedPtr;

    TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::DISPATCH_SYNC_BINDINGS_IN);
    status = chainSkipWriteInputs ? iree_ok_status() : writeInputs(state, zeroCopyAttached);
    TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::DISPATCH_SYNC_BINDINGS_IN);

    if (!iree_status_is_ok(status)) {
      iree_status_t cleanupStatus =
          cleanupZeroCopyBindings(torq_, entry().bindings, state, zeroCopyAttached, rebaseDelta_);
      if (needsNpuNetwork_ && !chainSkipRelease) {
        torq_->release();
      }
      return iree_status_join(status, cleanupStatus);
    }

    // mid-chain dispatch: the output readback (+ zero-copy cleanup) runs at
    // the chain's final halt via finishDeferredOutputs
    if (chainDeferOutputs) {
      deferredZeroCopyAttached_[ordinal] = zeroCopyAttached;
    }

    // run all host actions using the hardware if necessary; their host copies
    // read which bindings are attached from zeroCopyAttached_
    zeroCopyAttached_ = &zeroCopyAttached;
    TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::DISPATCH_EXECUTE_ACTIONS);
    status = executeActions(eventLog.get(), state);
    TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::DISPATCH_EXECUTE_ACTIONS);
    zeroCopyAttached_ = nullptr;

    if (iree_status_is_ok(status)) {
      TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::DISPATCH_SYNC_BINDINGS_OUT);
      status = chainDeferOutputs ? iree_ok_status() : readOutputs(state, zeroCopyAttached, ordinal);
      TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::DISPATCH_SYNC_BINDINGS_OUT);
    }

    // deferred outputs keep their zero-copy attachments until the chain tail
    // finishes them (the finalize check refuses zero-copy outputs on chained
    // dispatches, so there is nothing to clean up here)
    iree_status_t cleanupStatus =
        chainDeferOutputs
            ? iree_ok_status()
            : cleanupZeroCopyBindings(torq_, entry().bindings, state, zeroCopyAttached, rebaseDelta_);

    // release the hardware so that it can be used by another user
    if (needsNpuNetwork_ && !chainSkipRelease) {
      TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::DISPATCH_RELEASE_HW_RESOURCES);
      torq_->release();
      TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::DISPATCH_RELEASE_HW_RESOURCES);
    }

    if (!iree_status_is_ok(status) || !iree_status_is_ok(cleanupStatus)) {
      return iree_status_join(status, cleanupStatus);
    }
  } else {
    std::vector<uint8_t> zeroCopyAttached(iree_hal_torq_Binding_vec_len(entry().bindings), 0);
    TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::DISPATCH_SYNC_BINDINGS_IN);
    status = chainSkipWriteInputs ? iree_ok_status() : writeInputs(state, zeroCopyAttached);
    TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::DISPATCH_SYNC_BINDINGS_IN);

    if (!iree_status_is_ok(status)) {
      return status;
    }
    TORQ_ADD_PROFILING_EVENT_BEGIN(eventLog, EventType::DISPATCH_SYNC_BINDINGS_OUT);
    status = chainDeferOutputs ? iree_ok_status() : readOutputs(state, zeroCopyAttached, ordinal);
    TORQ_ADD_PROFILING_EVENT_END(eventLog, EventType::DISPATCH_SYNC_BINDINGS_OUT);
    return status;
  }

  return iree_ok_status();

}

TorqExecutable::~TorqExecutable() {
  clearPersistentInputCopies();

  for (auto& entryPoint : entryPoints_) {
    io::unloadLibrary(entryPoint.hostCodeLibHandle);
  }

  // unmap this executable's buffers from the shared address space and hand
  // the reserved window back; the hardware itself is owned by the memory map.
  // Both touch the shared hardware, so they run under its lock: an unload
  // must not interleave with another dispatch. On Linux the hardware stays
  // open until device teardown; the memory map releases its window and keeps
  // the hardware open for the next load.
  std::optional<io::TorqMutex::ScopedLock> hardwareLock;
  if (memoryMap_) {
    hardwareLock.emplace(memoryMap_->hardwareMutex());
  }
  if (memoryMap_ && memoryMap_->hw()) {
    for (auto& [addr, buffer] : mappedBuffers_) {
      memoryMap_->hw()->unmapDeviceBuffer(addr, buffer);
    }
    mappedBuffers_.clear();
  }
  if (memoryMap_ && reservedWindowSize_ != 0) {
    memoryMap_->release(reservedWindowBase_, reservedWindowSize_);
  }

  // the memory map owns the shared hardware and closes it at device teardown
  // (see ~TorqMemoryMap); only the legacy per-executable instance is closed here
  if (torqOwned_) {
    torqOwned_->close();
  }

}

iree_status_t TorqExecutable::parseRelocations() {

  auto executableDef = this->executableDef();

  // relocation mode is a property of the file version: version 3 files carry
  // the relocation table (possibly empty), version 2 files have baked
  // addresses
  requiresRelocation_ =
      iree_hal_torq_ExecutableDef_runtime_version_get(executableDef) >= 3;

  relocationsBySection_.clear();

  if (!requiresRelocation_) {
    return iree_ok_status();
  }

  iree_hal_torq_Segment_vec_t segments =
      iree_hal_torq_ExecutableDef_code_get(executableDef);
  size_t segmentCount = iree_hal_torq_Segment_vec_len(segments);

  relocationsBySection_.resize(segmentCount);

  for (size_t e = 0; e < entryPoints_.size(); e++) {
    iree_hal_torq_Relocation_vec_t relocs = entryPoints_[e].relocations;
    if (!relocs) {
      return iree_make_status(
          IREE_STATUS_DATA_LOSS, "entry point '%s' requires relocations but has no relocation table",
          entryPoints_[e].name.c_str()
      );
    }
    size_t count = iree_hal_torq_Relocation_vec_len(relocs);

    for (size_t i = 0; i < count; i++) {
      iree_hal_torq_Relocation_table_t reloc = iree_hal_torq_Relocation_vec_at(relocs, i);

      uint32_t sectionIndex = iree_hal_torq_Relocation_section_index_get(reloc);
      if (sectionIndex >= segmentCount) {
        return iree_make_status(
            IREE_STATUS_DATA_LOSS, "relocation %d references missing section %d", (int)i,
            (int)sectionIndex
        );
      }

      relocationsBySection_[sectionIndex].push_back({reloc, e});
    }
  }

  // index alloc ids by address once: an Alloc relocation resolves through
  // this map instead of rescanning the action list for every record
  for (auto& entryPoint : entryPoints_) {
    entryPoint.allocAddressById.clear();
    iree_hal_torq_HostAction_vec_t actions = entryPoint.actions;
    size_t actionsCount = iree_hal_torq_HostAction_vec_len(actions);
    for (size_t a = 0; a < actionsCount; a++) {
      iree_hal_torq_HostAction_table_t action = iree_hal_torq_HostAction_vec_at(actions, a);
      if (iree_hal_torq_HostAction_params_type(action) !=
          iree_hal_torq_HostActionParams_AllocParams) {
        continue;
      }
      auto params = (iree_hal_torq_AllocParams_table_t)iree_hal_torq_HostAction_params_get(action);
      // emplace keeps the first action for a repeated id, like the scan did
      entryPoint.allocAddressById.emplace(
          iree_hal_torq_AllocParams_id_get(params),
          iree_hal_torq_AllocParams_address_get(params)
      );
    }
  }

  // chainable NSS program boundaries of each entry point (present only on
  // relocation-enabled executables whose programs carry chain stubs)
  for (auto& entryPoint : entryPoints_) {
    entryPoint.chainBoundaries.clear();
    iree_hal_torq_ChainBoundary_vec_t boundaries = entryPoint.chainBoundariesDef;
    size_t boundaryCount = iree_hal_torq_ChainBoundary_vec_len(boundaries);
    entryPoint.chainBoundaries.reserve(boundaryCount);
    for (size_t i = 0; i < boundaryCount; i++) {
      iree_hal_torq_ChainBoundary_table_t b = iree_hal_torq_ChainBoundary_vec_at(boundaries, i);
      ChainBoundary boundary;
      boundary.waitActionIndex = iree_hal_torq_ChainBoundary_wait_action_index_get(b);
      boundary.terminatorSection = iree_hal_torq_ChainBoundary_terminator_section_get(b);
      boundary.terminatorOffset = iree_hal_torq_ChainBoundary_terminator_offset_get(b);
      boundary.crossDispatch = iree_hal_torq_ChainBoundary_cross_dispatch_get(b);
      if (boundary.terminatorSection >= segmentCount) {
        return iree_make_status(
            IREE_STATUS_DATA_LOSS, "chain boundary %d references missing section %d", (int)i,
            (int)boundary.terminatorSection
        );
      }
      // a chainable program always carries its chain-link stub's relocation,
      // so its section must be on the patched path
      if (relocationsBySection_[boundary.terminatorSection].empty()) {
        return iree_make_status(
            IREE_STATUS_DATA_LOSS, "chain boundary %d terminator section %d has no relocations",
            (int)i, (int)boundary.terminatorSection
        );
      }
      entryPoint.chainBoundaries.push_back(boundary);
    }
  }

  // resolve the cross-dispatch tail (if any), per entry point. The boundary
  // gives the terminator word; the tail relocations behind it give the
  // preload source word (NextExecutable) and the free-slot base (the tail's
  // LramDescriptor addends: the preload destination and the link target, both
  // baked to the free slot).
  const size_t entryPointCount = entryPoints_.size();
  xdispTailPresent_.assign(entryPointCount, 0);
  xdispTails_.assign(entryPointCount, XdispTail{});
  xdispStitched_.assign(entryPointCount, 0);
  xdispStitchedSrc_.assign(entryPointCount, 0);
  slotShift_.assign(entryPointCount, 0);
  for (size_t ordinal = 0; ordinal < entryPointCount; ordinal++) {
    for (const ChainBoundary& boundary : entryPoints_[ordinal].chainBoundaries) {
      if (!boundary.crossDispatch) {
        continue;
      }
      int64_t preloadSrcOffset = -1;
      int64_t freeSlot = -1;
      for (const auto& relocEntry : relocationsBySection_[boundary.terminatorSection]) {
        ns(Relocation_table_t) reloc = relocEntry.first;
        uint32_t byteOffset = ns(Relocation_byte_offset_get(reloc));
        if (byteOffset <= boundary.terminatorOffset) {
          continue; // the tail sits behind the terminator
        }
        uint8_t target = ns(Relocation_target_get(reloc));
        if (target == iree_hal_torq_RelocTarget_NextExecutable) {
          preloadSrcOffset = (int64_t)byteOffset;
        }
        else if (target == iree_hal_torq_RelocTarget_LramDescriptor) {
          freeSlot = (int64_t)ns(Relocation_addend_get(reloc));
        }
      }
      if (preloadSrcOffset >= 0 && freeSlot >= 0) {
        XdispTail& tail = xdispTails_[ordinal];
        tail.waitActionIndex = boundary.waitActionIndex;
        tail.terminatorSection = boundary.terminatorSection;
        tail.terminatorOffset = boundary.terminatorOffset;
        tail.preloadSrcSection = boundary.terminatorSection;
        tail.preloadSrcOffset = (uint32_t)preloadSrcOffset;
        tail.freeSlot = (uint32_t)freeSlot;
        xdispTailPresent_[ordinal] = 1;
      }
    }
  }

  return iree_ok_status();
}

iree_status_t TorqExecutable::applyRelocations(uint32_t sectionIndex, std::vector<uint8_t>& data) {

  auto executableDef = this->executableDef();

  iree_hal_torq_Segment_vec_t segments = iree_hal_torq_ExecutableDef_code_get(executableDef);

  for (auto [reloc, entryIndex] : relocationsBySection_[sectionIndex]) {

    // binding and alloc targets belong to the entry point of the relocation
    iree_hal_torq_Binding_vec_t bindings = entryPoints_[entryIndex].bindings;

    const uint32_t byteOffset = ns(Relocation_byte_offset_get(reloc));
    const uint32_t mask = ns(Relocation_mask_get(reloc));
    const uint8_t target = ns(Relocation_target_get(reloc));
    const uint32_t targetIndex = ns(Relocation_target_index_get(reloc));
    const uint32_t addend = ns(Relocation_addend_get(reloc));

    if (byteOffset + 4 > data.size()) {
      return iree_make_status(
          IREE_STATUS_DATA_LOSS, "relocation offset past section %d data", (int)sectionIndex
      );
    }

    // the serialized word must still carry its poison placeholder
    uint32_t word;
    memcpy(&word, data.data() + byteOffset, 4);
    uint32_t poisonPattern =
        target == iree_hal_torq_RelocTarget_LramDescriptor
            ? (0xDEAD00 | (byteOffset & 0xFF))       // 24-bit LRAM field
            : (0xDEAD0000 | (byteOffset & 0xFFFF));   // full word
    uint32_t expectedPoison = (word & ~mask) | (poisonPattern & mask);
    if (word != expectedPoison) {
      return iree_make_status(
          IREE_STATUS_DATA_LOSS,
          "relocation target word is not poisoned in section %d at offset %d "
          "(found 0x%08x, expected 0x%08x): vmfb skew",
          (int)sectionIndex, (int)byteOffset, word, expectedPoison
      );
    }

    // identity resolution: the compiler-assigned address, uniformly
    // translated when --torq_rebase is active
    uint32_t targetBase = 0;

    switch (target) {
    case iree_hal_torq_RelocTarget_Section: {
      if (targetIndex >= iree_hal_torq_Segment_vec_len(segments)) {
        return iree_make_status(IREE_STATUS_DATA_LOSS, "relocation section target out of range");
      }
      targetBase = rebaseXram(iree_hal_torq_Segment_xram_address_get(
          iree_hal_torq_Segment_vec_at(segments, targetIndex)));
      break;
    }
    case iree_hal_torq_RelocTarget_Binding: {
      if (!bindings || targetIndex >= iree_hal_torq_Binding_vec_len(bindings)) {
        return iree_make_status(IREE_STATUS_DATA_LOSS, "relocation binding target out of range");
      }
      targetBase = rebaseXram(iree_hal_torq_Binding_address_get(
          iree_hal_torq_Binding_vec_at(bindings, targetIndex)));
      break;
    }
    case iree_hal_torq_RelocTarget_Alloc: {
      // allocs were indexed by id when the relocation table was parsed
      auto allocIt = entryPoints_[entryIndex].allocAddressById.find(targetIndex);
      if (allocIt == entryPoints_[entryIndex].allocAddressById.end()) {
        return iree_make_status(
            IREE_STATUS_DATA_LOSS, "relocation alloc target %d not found", (int)targetIndex
        );
      }
      targetBase = rebaseXram(allocIt->second);
      break;
    }
    case iree_hal_torq_RelocTarget_LramDescriptor: {
      // addend carries the baked LRAM address; placement is identity here
      // (the descriptor region stays where the compiler put it)
      break;
    }
    case iree_hal_torq_RelocTarget_NextExecutable: {
      // cross-dispatch preload source: only the command buffer can resolve
      // it (it knows the successor executable). The word stays poisoned —
      // dead code behind the terminator's last_cmd until stitched.
      continue;
    }
    default:
      return iree_make_status(
          IREE_STATUS_DATA_LOSS, "unknown relocation target kind %d", (int)target
      );
    }

    uint32_t resolved = targetBase + addend;
    uint32_t patched = (word & ~mask) | (resolved & mask);
    memcpy(data.data() + byteOffset, &patched, 4);
  }

  return iree_ok_status();
}

iree_status_t TorqExecutable::loadNpuCode() {

  if (!iree_hal_torq_ExecutableDef_code_is_present(executableDef())) {
    return iree_make_status(IREE_STATUS_INTERNAL, "code is missing");
  }

  iree_hal_torq_Segment_vec_t segments = iree_hal_torq_ExecutableDef_code_get(executableDef());
  size_t segments_count = iree_hal_torq_Segment_vec_len(segments);

  // Version 3 and later executables are mapped and patched by
  // mapSectionsIntoAddressSpace (shared address space); this path loads the
  // version 2 image as baked, which has no relocations.

  for (size_t i = 0; i < segments_count; i++) {
    iree_hal_torq_Segment_table_t segment = iree_hal_torq_Segment_vec_at(segments, i);

    // skip segments that are uninitialized
    if (!iree_hal_torq_Segment_data_is_present(segment)) {
      continue;
    }

    flatbuffers_uint8_vec_t code = iree_hal_torq_Segment_data_get(segment);
    size_t code_len = flatbuffers_uint8_vec_len(code);

    if (code_len != ns(Segment_size(segment))) {
      return iree_make_status(IREE_STATUS_INTERNAL, "invalid buffer size");
    }

    uint32_t xram_code_address = iree_hal_torq_Segment_xram_address_get(segment);

    if (xram_code_address != 1 ) {

      LOGD << "Loading model segment at XRAM address " << rebaseXram(xram_code_address) << ", len " << code_len;

        invalidatePersistentInputCopiesForXramRange(rebaseXram(xram_code_address), code_len);
        if (!torq_->writeXram(rebaseXram(xram_code_address), code_len, code)) {
          return iree_make_status(IREE_STATUS_INTERNAL, "failed to writeXram()");
        }
    }
  }

  return iree_ok_status();

}

bool TorqExecutable::hasEntryPointHostCode() const {
  for (const auto& entryPoint : entryPoints_) {
    if (flatbuffers_uint8_vec_len(entryPoint.hostCode) > 0) {
      return true;
    }
  }
  return false;
}

// each entry point has its own library: the host programs of different
// dispatches may use the same symbol names
iree_status_t TorqExecutable::loadHostCode() {

  for (auto& entryPoint : entryPoints_) {
    auto hostCodeLen = flatbuffers_uint8_vec_len(entryPoint.hostCode);

    // host code not present, no need to load it
    if (hostCodeLen == 0) {
      continue;
    }

    IREE_RETURN_IF_ERROR(io::loadLibraryFromMemory(
        reinterpret_cast<const uint8_t*>(entryPoint.hostCode), hostCodeLen,
        &entryPoint.hostCodeLibHandle));
  }

  return iree_ok_status();
}

// dlsym walks the symbol table on every call, so resolve each host function
// once and keep the result, a null one included: the library never changes.
iree_status_t TorqExecutable::resolveHostFunction(const char* functionName, void** hostFunction) {
  auto [cached, inserted] = entry().hostFunctions.try_emplace(functionName, nullptr);
  if (inserted) {
    cached->second = io::resolveSymbol(entry().hostCodeLibHandle, functionName);
  }
  *hostFunction = cached->second;
  if (!*hostFunction) {
    return iree_make_status(IREE_STATUS_INTERNAL, "Failed to find host function %s", functionName);
  }
  return iree_ok_status();
}

// Compute the dense (contiguous) strides in bytes from shape and element size.
static std::vector<uint64_t> computeDenseStridesBytes(
    const uint32_t* shape, int ndim, uint64_t elementSize) {
  std::vector<uint64_t> dense(ndim);
  if (ndim == 0) return dense;
  dense[ndim - 1] = elementSize;
  for (int i = ndim - 2; i >= 0; i--) {
    dense[i] = dense[i + 1] * shape[i + 1];
  }
  return dense;
}

// Index past the outermost dim whose XRAM stride differs from the dense one:
// the dims from there on are contiguous and can be copied as a single chunk.
// The stride of a unit dim is never used, so it never breaks contiguity.
static int contiguousSplitDim(const uint32_t* xramStrides,
                              const std::vector<uint64_t>& denseStrides,
                              const uint32_t* shape, int ndim) {
  for (int i = ndim - 1; i >= 0; i--) {
    if (shape[i] != 1 && xramStrides[i] != denseStrides[i]) {
      return i + 1;
    }
  }
  return 0;
}

// Check if any XRAM stride differs from the expected dense stride.
static bool hasNonTrivialStrides(
    const uint32_t* xramStrides, const uint32_t* shape, int ndim,
    uint64_t elementSize) {
  auto dense = computeDenseStridesBytes(shape, ndim, elementSize);
  return contiguousSplitDim(xramStrides, dense, shape, ndim) != 0;
}

static uint64_t computeStridedXramSpanBytes(
    const uint32_t* xramStrides, const uint32_t* shape, int ndim,
    uint64_t elementSize) {
  if (ndim <= 0) {
    return 0;
  }

  uint64_t span = elementSize;
  for (int i = 0; i < ndim; ++i) {
    if (shape[i] == 0) {
      return 0;
    }
    const uint64_t contribution = static_cast<uint64_t>(shape[i] - 1) * xramStrides[i];
    span = saturatedRangeEnd(span, contribution);
  }
  return span;
}

// Copy data from XRAM (with given strides) into a contiguous dense buffer.
// Finds the largest contiguous inner chunk to minimize the number of reads.
static void stridedXramRead(const TorqHw* torq, uint64_t baseAddress,
                            uint8_t* denseBuffer,
                            const uint32_t* xramStrides,
                            const uint32_t* shape, int ndim,
                            uint64_t elementSize) {
  auto denseStrides = computeDenseStridesBytes(shape, ndim, elementSize);
  int splitDim = contiguousSplitDim(xramStrides, denseStrides, shape, ndim);

  // Size of each contiguous chunk (product of inner dims * element size)
  uint64_t chunkSize = elementSize;
  for (int i = splitDim; i < ndim; i++) {
    chunkSize *= shape[i];
  }

  // Number of chunks (product of outer dims)
  uint64_t numChunks = 1;
  for (int i = 0; i < splitDim; i++) {
    numChunks *= shape[i];
  }

  std::vector<uint64_t> indices(splitDim, 0);
  for (uint64_t c = 0; c < numChunks; c++) {
    uint64_t xramOffset = 0;
    uint64_t denseOffset = 0;
    for (int i = 0; i < splitDim; i++) {
      xramOffset += indices[i] * xramStrides[i];
      denseOffset += indices[i] * denseStrides[i];
    }

    torq->readXram(static_cast<uint32_t>(baseAddress + xramOffset),
                   chunkSize, denseBuffer + denseOffset);

    for (int i = splitDim - 1; i >= 0; i--) {
      indices[i]++;
      if (indices[i] < shape[i]) break;
      indices[i] = 0;
    }
  }
}

// Copy data from a contiguous dense buffer back to XRAM with given strides.
static void stridedXramWrite(TorqHw* torq, uint64_t baseAddress,
                             const uint8_t* denseBuffer,
                             const uint32_t* xramStrides,
                             const uint32_t* shape, int ndim,
                             uint64_t elementSize) {
  auto denseStrides = computeDenseStridesBytes(shape, ndim, elementSize);
  int splitDim = contiguousSplitDim(xramStrides, denseStrides, shape, ndim);

  // Size of each contiguous chunk (product of inner dims * element size)
  uint64_t chunkSize = elementSize;
  for (int i = splitDim; i < ndim; i++) {
    chunkSize *= shape[i];
  }

  // Number of chunks (product of outer dims)
  uint64_t numChunks = 1;
  for (int i = 0; i < splitDim; i++) {
    numChunks *= shape[i];
  }

  std::vector<uint64_t> indices(splitDim, 0);
  for (uint64_t c = 0; c < numChunks; c++) {
    uint64_t xramOffset = 0;
    uint64_t denseOffset = 0;
    for (int i = 0; i < splitDim; i++) {
      xramOffset += indices[i] * xramStrides[i];
      denseOffset += indices[i] * denseStrides[i];
    }

    torq->writeXram(static_cast<uint32_t>(baseAddress + xramOffset),
                    chunkSize, denseBuffer + denseOffset);

    for (int i = splitDim - 1; i >= 0; i--) {
      indices[i]++;
      if (indices[i] < shape[i]) break;
      indices[i] = 0;
    }
  }
}

iree_status_t TorqExecutable::processStartHostAction(ns(HostAction_table_t) action, ns(StartHostParams_table_t) params) {

  const char* functionName = ns(StartHostParams_function_name(params));

  LOGD << "action: Starting host with function " << functionName;

  using HostFn = void(*)(iree_hal_executable_environment_v0_t*,
                         iree_hal_executable_dispatch_state_v0_t*,
                         iree_hal_executable_workgroup_state_v0_t*);

  void* resolved = nullptr;
  IREE_RETURN_IF_ERROR(resolveHostFunction(functionName, &resolved));
  auto hostFunction = reinterpret_cast<HostFn>(resolved);

  auto args = ns(StartHostParams_args(params));
  auto sizes = ns(StartHostParams_sizes(params));

  if (flatbuffers_uint64_vec_len(args) != flatbuffers_uint64_vec_len(sizes)) {
    return iree_make_status(IREE_STATUS_INTERNAL, "Mismatched argument and size counts");
  }

#if TORQ_OS_LINUX
  assert(sizeof(uintptr_t) == sizeof(uint64_t) && "Host pointer size not compatible");
#else
  static_assert(sizeof(uintptr_t) == sizeof(uint32_t), "Host pointer size not compatible");
#endif

  // Read optional stride metadata for strided XRAM access
  auto strides_fb = ns(StartHostParams_strides(params));
  auto shapes_fb = ns(StartHostParams_shapes(params));
  auto ndims_fb = ns(StartHostParams_ndims(params));
  bool hasStrideInfo = strides_fb && shapes_fb && ndims_fb;

  int numArgs = flatbuffers_uint64_vec_len(args);

  // Read optional per-arg access metadata. Executables built before the field
  // existed carry none, and a vector that does not cover every argument cannot be
  // matched to one, so both keep the original behaviour of reading every arg in
  // and writing every arg back.
  auto argAccesses_fb = ns(StartHostParams_arg_accesses(params));
  bool hasArgAccesses =
      argAccesses_fb && (int)ns(ArgAccess_vec_len(argAccesses_fb)) == numArgs;

  auto argAccessAt = [&](int i) -> ns(ArgAccess_enum_t) {
    auto access = hasArgAccesses ? ns(ArgAccess_vec_at(argAccesses_fb, i))
                                 : (ns(ArgAccess_enum_t))0;
    // no bit set records nothing about the argument, so assume the widest access
    if (access == 0) {
      access = (ns(ArgAccess_enum_t))(ns(ArgAccess_Read) | ns(ArgAccess_Write));
    }
    return access;
  };

  // Read optional per-arg element sizes. Executables built before the field
  // existed carry none: infer the size from the innermost stride, as before.
  auto elementSizes_fb = ns(StartHostParams_element_sizes(params));
  bool hasElementSizes =
      elementSizes_fb && (int)flatbuffers_uint32_vec_len(elementSizes_fb) == numArgs;

  auto elementSizeAt = [&](int i, const uint32_t* argStrides, int ndim) -> uint64_t {
    return hasElementSizes ? flatbuffers_uint32_vec_at(elementSizes_fb, i)
                           : argStrides[ndim - 1];
  };

  // Precompute per-arg offsets into the flattened strides/shapes arrays
  std::vector<int> argStrideOffsets(numArgs, 0);
  std::vector<int> argNdims(numArgs, 0);
  if (hasStrideInfo) {
    int offset = 0;
    for (int i = 0; i < numArgs; i++) {
      argStrideOffsets[i] = offset;
      argNdims[i] = flatbuffers_uint32_vec_at(ndims_fb, i);
      offset += argNdims[i];
    }
  }

  // read the arguments from XRAM (strided copy when strides differ from dense)
  if (hostArgumentBuffers_.size() < static_cast<size_t>(numArgs)) {
    hostArgumentBuffers_.resize(numArgs);
  }
  hostArgumentAddresses_.resize(numArgs);

  for (int i = 0; i < numArgs; i++) {
    auto xramAddress = rebaseXram(flatbuffers_uint64_vec_at(args, i));
    auto size = flatbuffers_uint64_vec_at(sizes, i);
    auto& staging = hostArgumentBuffers_[i];
    if (staging.size() < size) {
      staging.resize(size);
    }
    uint8_t* xramBuffer = staging.data();

    // an argument the program never reads needs no copy in. Zero it anyway: the
    // staging buffers are reused across dispatches, so a program that writes
    // only part of its output would otherwise send the previous dispatch's bytes
    // back to XRAM. The test vector dump below records what the program saw in
    // XRAM, so keep the read while it is active.
    bool writeOnly = !testVectorWriter_ && !(argAccessAt(i) & ns(ArgAccess_Read));

    if (writeOnly) {
      memset(xramBuffer, 0, size);
    }
    else {
      bool strided = false;
      if (hasStrideInfo && argNdims[i] > 0) {
        const uint32_t* argStrides = strides_fb + argStrideOffsets[i];
        const uint32_t* argShape = shapes_fb + argStrideOffsets[i];
        uint64_t elementSize = elementSizeAt(i, argStrides, argNdims[i]);
        if (hasNonTrivialStrides(argStrides, argShape, argNdims[i], elementSize)) {
          strided = true;
          // a strided read only fills the referenced bytes, so the gaps between
          // them must keep looking like the zero-filled buffer they used to be
          memset(xramBuffer, 0, size);
          stridedXramRead(torq_, xramAddress, xramBuffer,
                          argStrides, argShape, argNdims[i], elementSize);
        }
      }
      if (!strided && !torq_->readXram(xramAddress, size, xramBuffer)) {
        // a failed read used to hand the program a zeroed buffer, keep doing that
        // rather than exposing what the previous dispatch left in the staging buffer
        memset(xramBuffer, 0, size);
      }
    }

    hostArgumentAddresses_[i] = xramBuffer;

#if TORQ_OS_LINUX
    if (testVectorWriter_) {

      // dump the inputs of the host program to the last job so that they can be checked when they are generated
      if (nextJobId_ > 0) {
        testVectorWriter_->saveXram(nextJobId_ - 1, xramAddress, xramBuffer, size, 4, "hex",
          "host_program." + std::to_string(actionIndex_) + ".arg." + std::to_string(i) + ".txt");
      }

    }
#endif

  }

  // create the arguments for calling the code
  iree_hal_executable_environment_v0_t environment;
  iree_hal_executable_dispatch_state_v0_t dispatch_state;
  iree_hal_executable_workgroup_state_v0_t workgroup_state;

  memset(&environment, 0, sizeof(environment));
  memset(&dispatch_state, 0, sizeof(dispatch_state));
  memset(&workgroup_state, 0, sizeof(workgroup_state));

  dispatch_state.binding_count = numArgs;
  dispatch_state.binding_ptrs = hostArgumentAddresses_.data();

  for (int i = 0; i < dispatch_state.binding_count; i++) {
      LOGD << "Argument " << i << ": 0x" << (uintptr_t)dispatch_state.binding_ptrs[i]
           << " xram: 0x" << flatbuffers_uint64_vec_at(args, i)
           << " size: " << flatbuffers_uint64_vec_at(sizes, i);
  }

  // call the code
  hostFunction(&environment, &dispatch_state, &workgroup_state);

  // read back the results to XRAM (strided write when strides differ from dense)
  for (int i = 0; i < numArgs; i++) {

    auto xramAddress = rebaseXram(flatbuffers_uint64_vec_at(args, i));
    uint8_t* xramBuffer = hostArgumentBuffers_[i].data();
    const uint64_t argumentSize = flatbuffers_uint64_vec_at(sizes, i);
    uint64_t xramWriteSize = argumentSize;

    // an argument the program only reads still holds its original XRAM contents
    bool readOnly = !(argAccessAt(i) & ns(ArgAccess_Write));

    bool strided = false;
    if (!readOnly && hasStrideInfo && argNdims[i] > 0) {
      const uint32_t* argStrides = strides_fb + argStrideOffsets[i];
      const uint32_t* argShape = shapes_fb + argStrideOffsets[i];
      uint64_t elementSize = elementSizeAt(i, argStrides, argNdims[i]);
      if (hasNonTrivialStrides(argStrides, argShape, argNdims[i], elementSize)) {
        strided = true;
        xramWriteSize =
            computeStridedXramSpanBytes(argStrides, argShape, argNdims[i], elementSize);
        invalidatePersistentInputCopiesForXramRange(
            static_cast<uint32_t>(xramAddress), xramWriteSize);
        stridedXramWrite(torq_, xramAddress, xramBuffer,
                         argStrides, argShape, argNdims[i], elementSize);
      }
    }
    if (!readOnly && !strided) {
      invalidatePersistentInputCopiesForXramRange(
          static_cast<uint32_t>(xramAddress), xramWriteSize);
      torq_->writeXram(xramAddress, argumentSize, xramBuffer);
    }

#if TORQ_OS_LINUX
    if (testVectorWriter_) {

      // make sure the next job will be able to see the results of the host program in XRAM
      testVectorWriter_->loadXram(nextJobId_, xramAddress, xramBuffer, argumentSize, 4, "hex",
        "host_program." + std::to_string(actionIndex_) + ".result." + std::to_string(i) + ".txt");

    }
#endif

  }
  
  return iree_ok_status();

}

  iree_status_t TorqExecutable::processWaitHostAction(ns(HostAction_table_t) action, ns(WaitHostParams_table_t) params) {
    // host execution is synchronous for the moment so we don't need to do anything to wait
    return iree_ok_status();
  }

  iree_status_t TorqExecutable::processStartNSSAction(ns(HostAction_table_t) action, ns(StartNSSParams_table_t) params) {

      uint32_t code_entry = shiftSlotAddress(ns(StartNSSParams_start_address(params)));

      LOGD << "action: Starting NPU with entry point at " << code_entry;

#if TORQ_OS_LINUX
      if (nextJobId_ > 0) {
        auto status = dump::createJobDirectory(executableName(), nextJobId_);

        if (status != iree_ok_status()) {
          return status;
        }
      }
#endif

      if (FLAG_torq_step_by_step) {
        return torq_execute_step_by_step(torq_, code_entry, actionIndex_);
      }

      LOGD << "Starting NSS job " << nextJobId_ << " with code entry " << code_entry;

#if TORQ_OS_LINUX
      if (testVectorWriter_) {
        testVectorWriter_->writeCdescAddr(nextJobId_, code_entry);

        if (FLAG_torq_dump_bus_logs) {
          torq_->setDumpDirectory(testVectorWriter_->getJobDir(nextJobId_));
        }
      }
#endif

      if (!torq_->start(code_entry)) {
          return iree_make_status(IREE_STATUS_INTERNAL, "torq failed to start with code entry %d", code_entry);
      }
      
      nextJobId_++;
      
      return iree_ok_status();

  }

  iree_status_t TorqExecutable::processWaitNSSAction(ns(HostAction_table_t) action, ns(WaitNSSParams_table_t) params) {

    LOGD << "action: Waiting for NSS job " << (nextJobId_ - 1);

    if (!torq_->wait()) {
        return iree_make_status(IREE_STATUS_INTERNAL, "torq failed to wait");
    }

    if (!torq_->end()) {
        return iree_make_status(IREE_STATUS_INTERNAL, "torq failed to end");
    }

    return iree_ok_status();
  }

#if TORQ_OS_LINUX
  iree_status_t TorqExecutable::writeHostCopyDataToTestVector(const std::vector<uint8_t> & data, uint32_t outputAddress, uint32_t inputOffset, uint32_t outputOffset, ns(BufferType_enum_t) inputType, ns(BufferType_enum_t) outputType) {

      const std::string fileName = "host_copy." + std::to_string(actionIndex_) + ".output.offset" + std::to_string(outputOffset) + ".txt";

      // load the output buffer in the next job id so that it will see it
      if (outputType == ns(BufferType_LRAM)) {
        testVectorWriter_->loadLram(nextJobId_, outputAddress + outputOffset, data.data(), data.size(), 4, "hex", fileName);
      } else if (outputType == ns(BufferType_XRAM)) {
        testVectorWriter_->loadXram(nextJobId_, outputAddress + outputOffset, data.data(), data.size(), 4, "hex", fileName);        
      } else {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "unsupported output memory type when dumping descriptors");
      }

      // if the copy happens after the NPU ran we also add a save to check the data in the previous job was correctly computed
      if (nextJobId_ > 0) {

        const std::string fileName = "host_copy." + std::to_string(actionIndex_) + ".input.offset" + std::to_string(inputOffset) + ".txt";

        if (inputType == ns(BufferType_LRAM)) {
          testVectorWriter_->saveLram(nextJobId_ - 1, inputOffset, data.data(), data.size(), 4, "hex", fileName);
        } else if (inputType == ns(BufferType_XRAM)) {
          testVectorWriter_->saveXram(nextJobId_ - 1, inputOffset, data.data(), data.size(), 4, "hex", fileName);        
        } else {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "unsupported input memory type when dumping descriptors");
        }

      }

      return iree_ok_status();

  }
#endif

  iree_status_t TorqExecutable::resolveDynamicByteOffset(
      ns(HostCopyParams_table_t) params,
      const iree_hal_executable_dispatch_state_v0_t* state,
      uint32_t* byteOffset) {
    *byteOffset = 0;
    int32_t constIdx = ns(HostCopyParams_input_byte_offset_constant_index(params));
    int32_t bindingIdx = ns(HostCopyParams_input_byte_offset_binding_index(params));
    if (constIdx >= 0 && bindingIdx >= 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
        "HostCopyParams has both constant-index and binding-index set");
    }
    // byteOffset = index * indexUnitBytes.
    uint32_t indexUnitBytes = ns(HostCopyParams_index_unit_bytes(params));
    if (constIdx >= 0) {
      if (!state || constIdx >= (int32_t)state->constant_count) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
          "input_byte_offset_constant_index %d out of range [0, %u)",
          constIdx, state ? state->constant_count : 0);
      }
      *byteOffset = state->constants[constIdx] * indexUnitBytes;
      return iree_ok_status();
    }
    if (bindingIdx >= 0) {
      if (!state) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
          "input_byte_offset_binding_index requires a dispatch state");
      }
      if (bindingIdx >= (int32_t)state->binding_count) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
          "input_byte_offset_binding_index %d out of range [0, %u)",
          bindingIdx, state->binding_count);
      }
      const void* hostPtr = state->binding_ptrs[bindingIdx];
      if (!hostPtr) {
        return iree_make_status(IREE_STATUS_INTERNAL,
          "binding %d has no host pointer", bindingIdx);
      }
      int32_t indexValue;
      std::memcpy(&indexValue, hostPtr, sizeof(int32_t));
      *byteOffset = static_cast<uint32_t>(indexValue) * indexUnitBytes;
    }
    return iree_ok_status();
  }

  iree_status_t TorqExecutable::copyElement(int inputOffset, int outputOffset, int size, ns(HostCopyParams_table_t) params, const iree_hal_executable_dispatch_state_v0_t* state) {
    std::vector<uint8_t> data(size);

    uint32_t inputAddress = ns(HostCopyParams_input_address(params));
    uint32_t outputAddress = ns(HostCopyParams_output_address(params));

    if (ns(HostCopyParams_input_buffer_type(params)) == ns(BufferType_XRAM)) {
      inputAddress = rebaseXram(inputAddress);
    }
    if (ns(HostCopyParams_output_buffer_type(params)) == ns(BufferType_XRAM)) {
      outputAddress = rebaseXram(outputAddress);
    }
    uint32_t dynamicByteOffset = 0;
    IREE_RETURN_IF_ERROR(resolveDynamicByteOffset(params, state, &dynamicByteOffset));
    auto direction = ns(HostCopyParams_direction(params));
    if (dynamicByteOffset != 0) {
      if (direction == ns(ByteCopyDirection_PreDispatchRead)) {
        inputAddress += dynamicByteOffset;
      } else {
        outputAddress += dynamicByteOffset;
      }
    }

    ns(BufferType_enum_t) inputType = ns(HostCopyParams_input_buffer_type(params));
    ns(BufferType_enum_t) outputType = ns(HostCopyParams_output_buffer_type(params));

    if (inputType == ns(BufferType_XRAM) && outputType == ns(BufferType_LRAM)) {
      if (!torq_->readXram(inputAddress + inputOffset, size, data.data())) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to read from xram");
      }
      if (!torq_->writeLram(outputAddress + outputOffset, size, data.data())) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to write to lram");
      }
    }
    else if (inputType == ns(BufferType_LRAM) && outputType == ns(BufferType_XRAM)) {
      if (!torq_->readLram(inputAddress + inputOffset, size, data.data())) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to read from lram");
      }
      if (!torq_->writeXram(outputAddress + outputOffset, size, data.data())) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to write to xram");
      }  
    }
    else if (inputType == ns(BufferType_XRAM) && outputType == ns(BufferType_XRAM)) {
      if (!torq_->readXram(inputAddress + inputOffset, size, data.data())) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to read from xram");
      }
      if (!torq_->writeXram(outputAddress + outputOffset, size, data.data())) {
        return iree_make_status(IREE_STATUS_INTERNAL, "failed to write to xram");
      }  
    }
    else {
      // XRAM to XRAM is handled by optimized path in processHostCopyAction
      // LRAM to LRAM should not happen (we must use NSS based copy for that) 
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "unsupported output memory type");
    }
    
#if TORQ_OS_LINUX
    if (testVectorWriter_) {
      auto status = writeHostCopyDataToTestVector(data, outputAddress, inputOffset, outputOffset, inputType, outputType);
      if (!iree_status_is_ok(status)) {
        return status;
      }      
    }
#endif

    return iree_ok_status();
  };

  iree_status_t TorqExecutable::copyDimension(int dim, int inputOffset, int outputOffset, ns(HostCopyParams_table_t) params, const iree_hal_executable_dispatch_state_v0_t* state) {
    auto inputStridesBytes = ns(HostCopyParams_input_strides_bytes(params));
    auto outputStridesBytes = ns(HostCopyParams_output_strides_bytes(params));
    auto shape = ns(HostCopyParams_shape(params));
    auto rank = flatbuffers_uint32_vec_len(shape);

    //cout << "dim " << dim << " rank " << rank << " Copying element: inputOffset=" << inputOffset << " outputOffset=" << outputOffset << endl;

    if (dim == rank) {
      //cout << "****** last dim == rank, copying element, dim=" << dim << " rank=" << rank << endl;
      auto elementSize = ns(HostCopyParams_element_size_bytes(params));
      auto ret = copyElement(inputOffset, outputOffset, elementSize, params, state);

      if (!iree_status_is_ok(ret)) {
        return ret;
      }
    } else {
      for (int i = 0; i < flatbuffers_uint32_vec_at(shape, dim); i++) {
        auto ret = copyDimension(dim + 1, inputOffset + i * flatbuffers_uint32_vec_at(inputStridesBytes, dim),
                                outputOffset + i * flatbuffers_uint32_vec_at(outputStridesBytes, dim), params, state);
        if (!iree_status_is_ok(ret)) {
          return ret;
        }
      }
    }
    return iree_ok_status();
  };

  iree_status_t TorqExecutable::processHostCopyAction(ns(HostAction_table_t) action, ns(HostCopyParams_table_t) params, const iree_hal_executable_dispatch_state_v0_t* state) {

    uint32_t inputAddress = ns(HostCopyParams_input_address(params));
    uint32_t outputAddress = ns(HostCopyParams_output_address(params));

    if (ns(HostCopyParams_input_buffer_type(params)) == ns(BufferType_XRAM)) {
      inputAddress = rebaseXram(inputAddress);
    }
    if (ns(HostCopyParams_output_buffer_type(params)) == ns(BufferType_XRAM)) {
      outputAddress = rebaseXram(outputAddress);
    }
    uint32_t dynamicByteOffset = 0;
    IREE_RETURN_IF_ERROR(resolveDynamicByteOffset(params, state, &dynamicByteOffset));
    auto direction = ns(HostCopyParams_direction(params));
    if (dynamicByteOffset != 0) {
      // PreDispatchRead = input side snapshot. PostDispatchWrite = output side commit.
      if (direction == ns(ByteCopyDirection_PreDispatchRead)) {
        inputAddress += dynamicByteOffset;
      } else {
        outputAddress += dynamicByteOffset;
      }
    }

    ns(BufferType_enum_t) inputType = ns(HostCopyParams_input_buffer_type(params));
    ns(BufferType_enum_t) outputType = ns(HostCopyParams_output_buffer_type(params));  

    auto inputStridesBytes = ns(HostCopyParams_input_strides_bytes(params));
    auto outputStridesBytes = ns(HostCopyParams_output_strides_bytes(params));

    auto shape = ns(HostCopyParams_shape(params));

    auto rank = flatbuffers_uint32_vec_len(shape);

    if (flatbuffers_uint32_vec_len(outputStridesBytes) != rank) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "incorrect output strides rank");
    }

    if (flatbuffers_uint32_vec_len(inputStridesBytes) != rank) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "incorrect input strides rank");
    }

    LOGD << "action: Copying " << ns(BufferType_name(inputType)) << "[" << inputAddress << 
              "] to " << ns(BufferType_name(outputType)) << "[" << outputAddress << "]";

    iree_status_t ret = iree_ok_status();
    if (outputType == ns(BufferType_XRAM)) {
      const uint64_t outputSpan =
          rank == 0 ? ns(HostCopyParams_element_size_bytes(params))
                    : computeStridedXramSpanBytes(outputStridesBytes, shape, rank,
                                                  outputStridesBytes[rank - 1]);
      invalidatePersistentInputCopiesForXramRange(outputAddress, outputSpan);
    }

    // Optimized copy for XRAM to XRAM using direct memory access and linear iteration without.
    // recursion
    bool memcpySupported = torq_->getType() == TorqHw::Type::SIMULATOR || torq_->getType() == TorqHw::Type::ASTRA_MACHINA;
    if (memcpySupported && inputType == ns(BufferType_XRAM) && outputType == ns(BufferType_XRAM)) {
      auto inputStridesBytes = ns(HostCopyParams_input_strides_bytes(params));
      auto outputStridesBytes = ns(HostCopyParams_output_strides_bytes(params));
      auto shape = ns(HostCopyParams_shape(params));
      auto rank = flatbuffers_uint32_vec_len(shape);
      auto elementSize = ns(HostCopyParams_element_size_bytes(params));
      auto inputSpan =
          computeStridedXramSpanBytes(inputStridesBytes, shape, rank, elementSize);

      // Resolve the binding-side address of a copy to its mapped host
      // pointer. baseAddress is the copy's binding-side address with the
      // dynamic byte offset removed: it is the static slice base the compiler
      // declared in the bindings table (rebased here, like every other
      // bindings-table read, so relocation-enabled executables resolve too).
      auto findBindingHostAddress = [&](uint64_t baseAddress, uint64_t address, uint64_t span,
                                        bool forWrite, uint8_t** hostAddress) -> iree_status_t {
        *hostAddress = nullptr;
        auto bindings = entry().bindings;
        auto* torqState = state ? iree_hal_torq_dispatch_state_const_cast(state) : nullptr;
        for (size_t i = 0; i < ns(Binding_vec_len(bindings)); ++i) {
          auto binding = ns(Binding_vec_at(bindings, i));
          uint64_t bindingAddress = rebaseXram(ns(Binding_address(binding)));
          uint64_t bindingEnd = bindingAddress + ns(Binding_size(binding));
          if (baseAddress < bindingAddress || baseAddress >= bindingEnd) {
            continue;
          }
          if (forWrite) {
            // A binding the hardware copies into XRAM is copied back from XRAM
            // after the actions (readOutputs), so a write to it has to go to
            // XRAM: one through the host pointer would be overwritten.
            size_t effectiveOffset = 0;
            assert(zeroCopyAttached_ && i < zeroCopyAttached_->size() &&
                   "host copy outside a dispatch");
            const bool attached = zeroCopyAttached_ && i < zeroCopyAttached_->size() &&
                                  (*zeroCopyAttached_)[i];
            auto* deviceBuffer =
                torqState && attached
                    ? getZeroCopyDeviceBuffer(torqState, binding, &effectiveOffset)
                    : nullptr;
            if (!deviceBuffer || !torq_->mapsAttachedBinding(*deviceBuffer)) {
              return iree_ok_status();
            }
          }
          // A binding slice declares only [base, base + static extent), but a
          // copy carrying a dynamic byte offset can legitimately run past it:
          // a push constant picks the window per invocation inside a shared
          // arena. Let the host-mapped-range check below guard the span in
          // that case (it is the ground truth for what is actually mapped);
          // static copies must still fit inside the declaring slice.
          if (address < bindingAddress ||
              (dynamicByteOffset == 0 && address + span > bindingEnd)) {
            return iree_make_status(
                IREE_STATUS_OUT_OF_RANGE,
                "XRAM copy exceeds binding %u range", ns(Binding_id(binding)));
          }

          auto bindingId = ns(Binding_id(binding));
          if (!torqState || bindingId >= torqState->dispatch_state.binding_count) {
            return iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "XRAM copy binding id %u is not present in the dispatch state",
                bindingId);
          }
          if (!torqState->binding_ptr_storage[bindingId]) {
            return iree_make_status(
                IREE_STATUS_FAILED_PRECONDITION,
                "XRAM copy binding %u has no mapped host pointer", bindingId);
          }

          uint64_t pointerOffset =
              getBindingEffectiveOffset(torqState, binding) + address - bindingAddress;
          if (pointerOffset > torqState->binding_range_storage[bindingId] ||
              span > torqState->binding_range_storage[bindingId] - pointerOffset) {
            return iree_make_status(
                IREE_STATUS_OUT_OF_RANGE,
                "XRAM copy exceeds binding %u host range", bindingId);
          }
          *hostAddress = static_cast<uint8_t*>(
                             torqState->binding_ptr_storage[bindingId]) +
                         pointerOffset;
          return iree_ok_status();
        }
        return iree_ok_status();
      };

      // The binding side is the input for pre-dispatch reads and the output
      // for post-dispatch writes; the other side is an internal buffer that
      // goes through the direct XRAM access.
      uint8_t* inputBindingAddress = nullptr;
      if (direction == ns(ByteCopyDirection_PreDispatchRead)) {
        IREE_RETURN_IF_ERROR(findBindingHostAddress(
            inputAddress - dynamicByteOffset, inputAddress, inputSpan, /*forWrite=*/false,
            &inputBindingAddress));
      }
      auto outputSpan =
          computeStridedXramSpanBytes(outputStridesBytes, shape, rank, elementSize);
      uint8_t* outputBindingAddress = nullptr;
      if (direction == ns(ByteCopyDirection_PostDispatchWrite)) {
        IREE_RETURN_IF_ERROR(findBindingHostAddress(
            outputAddress - dynamicByteOffset, outputAddress, outputSpan, /*forWrite=*/true,
            &outputBindingAddress));
      }

      bool inputXramAccess = inputBindingAddress == nullptr;
      bool outputXramAccess = outputBindingAddress == nullptr;
      auto inputBuf = inputBindingAddress
                          ? inputBindingAddress
                          : static_cast<const uint8_t*>(
                                torq_->startXramReadAccess(inputAddress));
      auto outputBuf = outputBindingAddress
                           ? outputBindingAddress
                           : static_cast<uint8_t*>(
                                 torq_->startXramWriteAccess(outputAddress));
      if (!inputBuf || !outputBuf) {
        if (inputXramAccess) {
          torq_->endXramReadAccess();
        }
        if (outputXramAccess) {
          torq_->endXramWriteAccess();
        }
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "XRAM access issue");
      }

      LOGD << "Doing optimized host copy for xram to xram, rank=" << rank;
      LOGD << "Input strides bytes: " <<  inputStridesBytes;
      LOGD << "Output strides bytes: " << outputStridesBytes;
      LOGD << "Input Address: " << static_cast<const void*>(inputBuf);
      LOGD << "Output Address: " << static_cast<void*>(outputBuf);
      LOGD << "Element size bytes: " << elementSize;
      
      // Calculate total number of elements
      uint32_t totalElements = 1;
      for (int dim = 0; dim < rank; dim++) {
        totalElements *= flatbuffers_uint32_vec_at(shape, dim);
      }
      
      // Iterate through all elements sequentially
      for (uint32_t elemIdx = 0; elemIdx < totalElements; elemIdx++) {
        uint32_t inputOffset = 0;
        uint32_t outputOffset = 0;
        uint32_t remaining = elemIdx;
        
        // Convert linear index to multi-dimensional offsets
        for (int dim = rank - 1; dim >= 0; dim--) {
          uint32_t dimSize = flatbuffers_uint32_vec_at(shape, dim);
          uint32_t idx = remaining % dimSize;
          remaining /= dimSize;
          
          inputOffset += idx * flatbuffers_uint32_vec_at(inputStridesBytes, dim);
          outputOffset += idx * flatbuffers_uint32_vec_at(outputStridesBytes, dim);
        }
        
        auto src = inputBuf + inputOffset;
        auto dst = outputBuf + outputOffset;
        switch (elementSize)
        {
        case 1:
          *dst = *src;
          break;
        case 2:
          *(uint16_t*)dst = *(uint16_t*)src;
          break;
        case 4:
          *(uint32_t*)dst = *(uint32_t*)src;
          break;
        default:
          memcpy(dst, src, elementSize);
          break;
        }
      }
      bool inputAccessEnded = !inputXramAccess || torq_->endXramReadAccess();
      bool outputAccessEnded = !outputXramAccess || torq_->endXramWriteAccess();
      if (!inputAccessEnded || !outputAccessEnded) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "XRAM access issue");
      }
    }
    else {
      ret = copyDimension(0, 0, 0, params, state);
    }

    return ret;
  }

  iree_status_t TorqExecutable::processAllocAction(ns(HostAction_table_t) action, ns(AllocParams_table_t) params) {

    uint32_t id = ns(AllocParams_id(params));
    uint32_t address = rebaseXram(ns(AllocParams_address(params)));
    uint32_t size = ns(AllocParams_size(params));
    ns(BufferType_enum_t) bufferType = ns(AllocParams_buffer_type(params));

    LOGD << "action: Allocating buffer #" << id << ": " << ns(BufferType_name(bufferType)) << "[" << address << "] of size " << size;

    int fill;
    IREE_RETURN_IF_ERROR(getMemoryFill(&fill));
    if (fill >= 0) {
      std::vector<uint8_t> bufferData(size, static_cast<uint8_t>(fill));

      if (ns(BufferType_XRAM) == bufferType) {

        invalidatePersistentInputCopiesForXramRange(address, size);
        if (!torq_->writeXram(address, size, bufferData.data())) {
          return iree_make_status(IREE_STATUS_INTERNAL, "failed to write to xram");
        }

      }
    }

    return iree_ok_status();

  }

  iree_status_t TorqExecutable::processDeallocAction(ns(HostAction_table_t) action, ns(DeallocParams_table_t) params) {
    
    uint32_t id = ns(DeallocParams_id(params));

    LOGD << "action: Deallocating buffer #" << id;

    return iree_ok_status();

  }


iree_status_t TorqExecutable::processAction(ns(HostAction_table_t) action, const iree_hal_executable_dispatch_state_v0_t* state) {

    auto params = ns(HostAction_params_get(action));
    auto paramsType = ns(HostAction_params_type(action));

    iree_status_t result = iree_ok_status();

    switch (paramsType) {

      case ns(HostActionParams_HostCopyParams):
        result = processHostCopyAction(action, (ns(HostCopyParams_table_t)) params, state);
        break;

      case ns(HostActionParams_StartNSSParams):
        result = processStartNSSAction(action, (ns(StartNSSParams_table_t)) params);
        break;

      case ns(HostActionParams_WaitNSSParams):
        result = processWaitNSSAction(action, (ns(WaitNSSParams_table_t)) params);
        break;
      
      case ns(HostActionParams_AllocParams):
        result = processAllocAction(action, (ns(AllocParams_table_t)) params);
        break;

      case ns(HostActionParams_DeallocParams):
        result = processDeallocAction(action, (ns(DeallocParams_table_t)) params);
        break;

      case ns(HostActionParams_StartHostParams):
        result = processStartHostAction(action, (ns(StartHostParams_table_t)) params);
        break;

      case ns(HostActionParams_WaitHostParams):
        result = processWaitHostAction(action, (ns(WaitHostParams_table_t)) params);
        break;

      default:
        return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "unknown host action type %d", paramsType);
    }

    return result;

}

}  // namespace synaptics
