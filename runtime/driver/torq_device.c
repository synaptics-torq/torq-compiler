// Copyright 2024 Synaptics
// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq_device.h"
#include "nop_executable_cache.h"
#include "torq_profile_scope.h"
#include "torq_command_buffer.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "iree/async/frontier_tracker.h"
#include "iree/async/semaphore.h"
#include "iree/base/internal/arena.h"
#include "iree/base/internal/cpu.h"
#if TORQ_OS_LINUX
#include "iree/async/util/proactor_pool.h"
#include "iree/hal/drivers/local_task/task_semaphore.h"
#endif
#include "torq_event.h"
#include "iree/hal/local/executable_environment.h"
#include "iree/hal/local/inline_command_buffer.h"
#include "iree/hal/utils/deferred_command_buffer.h"
#include "iree/hal/utils/file_transfer.h"
#if TORQ_OS_LINUX
#include "iree/hal/utils/memory_file.h"
#endif
#include "iree/hal/utils/queue_emulation.h"
#if TORQ_OS_RTOS
#include "torq_semaphore_rtos.h"
#endif

typedef struct iree_hal_torq_device_t {
  iree_hal_resource_t resource;
  iree_string_view_t identifier;

  iree_allocator_t host_allocator;
  iree_hal_allocator_t* device_allocator;
  bool is_dmabuf_mode;

  // The device's map of the shared XRAM address space, used by
  // relocation-enabled executables. Owned by the device.
  TorqMemoryMapC* memoryMap;

  // Optional provider used for creating/configuring collective channels.
  iree_hal_channel_provider_t* channel_provider;

  // Block pool used for command buffers with a larger block size (as command
  // buffers can contain inlined data uploads).
  iree_arena_block_pool_t large_block_pool;

#if TORQ_OS_LINUX
  // Proactor pool (single inline proactor) backing task semaphores; the pool
  // must outlive all semaphores created from it.
  iree_async_proactor_pool_t* proactor_pool;
  iree_async_proactor_t* proactor;
#endif

  // Topology info assigned by the device group (3.12). Standalone torq devices
  // only ever see the trivial single-device topology.
  iree_hal_device_topology_info_t topology_info;

  iree_host_size_t loader_count;
  iree_hal_executable_loader_t* loaders[];
} iree_hal_torq_device_t;

static const iree_hal_device_vtable_t iree_hal_torq_device_vtable;
static void iree_hal_torq_device_clear_topology_info(iree_hal_torq_device_t* device);

static iree_hal_torq_device_t* iree_hal_torq_device_cast(
    iree_hal_device_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_torq_device_vtable);
  return (iree_hal_torq_device_t*)base_value;
}

bool iree_hal_torq_device_is_dmabuf_mode(iree_hal_device_t* base_device) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  return device->is_dmabuf_mode;
}

TorqMemoryMapC* iree_hal_torq_device_memory_map(iree_hal_device_t* base_device) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  return device->memoryMap;
}

void iree_hal_torq_device_params_initialize(
    iree_hal_torq_device_params_t* out_params) {
  memset(out_params, 0, sizeof(*out_params));
  out_params->arena_block_size = 32 * 1024;
  out_params->is_dmabuf_mode = false;
}

static iree_status_t iree_hal_torq_device_check_params(
    const iree_hal_torq_device_params_t* params) {
  if (params->arena_block_size < 4096) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "arena block size too small (< 4096 bytes)");
  }
  return iree_ok_status();
}

iree_status_t iree_hal_torq_device_create(
    iree_string_view_t identifier, const iree_hal_torq_device_params_t* params,
    iree_host_size_t loader_count, iree_hal_executable_loader_t** loaders,
    iree_hal_allocator_t* device_allocator, iree_allocator_t host_allocator,
    iree_hal_device_t** out_device) {
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(!loader_count || loaders);
  IREE_ASSERT_ARGUMENT(device_allocator);
  IREE_ASSERT_ARGUMENT(out_device);
  *out_device = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0,
                                    iree_hal_torq_device_check_params(params));

  iree_hal_torq_device_t* device = NULL;
  iree_host_size_t struct_size =
      sizeof(*device) + loader_count * sizeof(*device->loaders);
  iree_host_size_t total_size = struct_size + identifier.size;
  iree_status_t status =
      iree_allocator_malloc(host_allocator, total_size, (void**)&device);
  if (iree_status_is_ok(status)) {
    memset(device, 0, total_size);
    iree_hal_resource_initialize(&iree_hal_torq_device_vtable,
                                 &device->resource);
    iree_string_view_append_to_buffer(identifier, &device->identifier,
                                      (char*)device + struct_size);
    device->host_allocator = host_allocator;
    device->device_allocator = device_allocator;
    device->is_dmabuf_mode = params->is_dmabuf_mode;
    iree_hal_allocator_retain(device_allocator);
    iree_arena_block_pool_initialize(params->arena_block_size, host_allocator,
                                     &device->large_block_pool);
#if TORQ_OS_LINUX
    status = iree_async_proactor_pool_create(
        /*node_count=*/1, /*node_ids=*/NULL,
        iree_async_proactor_pool_options_default(), host_allocator,
        &device->proactor_pool);
    if (iree_status_is_ok(status)) {
      status = iree_async_proactor_pool_get(device->proactor_pool,
                                            /*index=*/0, &device->proactor);
    }
#endif

    if (iree_status_is_ok(status)) {
      device->loader_count = loader_count;
      for (iree_host_size_t i = 0; i < device->loader_count; ++i) {
        device->loaders[i] = loaders[i];
        iree_hal_executable_loader_retain(device->loaders[i]);
      }
      device->memoryMap = torq_memory_map_create((iree_hal_device_t*)device);
    }
  }

  if (iree_status_is_ok(status)) {
    *out_device = (iree_hal_device_t*)device;
  } else {
    iree_hal_device_release((iree_hal_device_t*)device);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_torq_device_destroy(iree_hal_device_t* base_device) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  iree_allocator_t host_allocator = iree_hal_device_host_allocator(base_device);
  IREE_TRACE_ZONE_BEGIN(z0);

  // The memory map owns the hardware context the executables ran on; every
  // executable is gone by the time the device is destroyed.
  torq_memory_map_destroy(device->memoryMap);

  for (iree_host_size_t i = 0; i < device->loader_count; ++i) {
    iree_hal_executable_loader_release(device->loaders[i]);
  }

  iree_hal_allocator_release(device->device_allocator);
  iree_hal_channel_provider_release(device->channel_provider);

  iree_arena_block_pool_deinitialize(&device->large_block_pool);

  // The pool owns the proactor and must be released only after every resource
  // that could reference it (semaphores) is gone.
  iree_hal_torq_device_clear_topology_info(device);
#if TORQ_OS_LINUX
  if (device->proactor_pool) {
    iree_async_proactor_pool_release(device->proactor_pool);
  }
#endif

  iree_allocator_free(host_allocator, device);

  IREE_TRACE_ZONE_END(z0);
}

static iree_string_view_t iree_hal_torq_device_id(
    iree_hal_device_t* base_device) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  return device->identifier;
}

static iree_allocator_t iree_hal_torq_device_host_allocator(
    iree_hal_device_t* base_device) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  return device->host_allocator;
}

static iree_hal_allocator_t* iree_hal_torq_device_allocator(
    iree_hal_device_t* base_device) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  return device->device_allocator;
}

static void iree_hal_torq_replace_device_allocator(
    iree_hal_device_t* base_device, iree_hal_allocator_t* new_allocator) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  iree_hal_allocator_retain(new_allocator);
  iree_hal_allocator_release(device->device_allocator);
  device->device_allocator = new_allocator;
}

static void iree_hal_torq_replace_channel_provider(
    iree_hal_device_t* base_device, iree_hal_channel_provider_t* new_provider) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  iree_hal_channel_provider_retain(new_provider);
  iree_hal_channel_provider_release(device->channel_provider);
  device->channel_provider = new_provider;
}

static iree_status_t iree_hal_torq_device_trim(iree_hal_device_t* base_device) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  return iree_hal_allocator_trim(device->device_allocator);
}

static iree_status_t iree_hal_torq_device_query_i64(
    iree_hal_device_t* base_device, iree_string_view_t category,
    iree_string_view_t key, int64_t* out_value) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  *out_value = 0;

  if (iree_string_view_equal(category, IREE_SV("hal.device.id"))) {
    *out_value =
        iree_string_view_match_pattern(device->identifier, key) ? 1 : 0;
    return iree_ok_status();
  }

  if (iree_string_view_equal(category, IREE_SV("hal.executable.format"))) {

    if (iree_string_view_equal(key, IREE_SV("torq-fb"))) {
      *out_value = 1;
    }

    return iree_ok_status();
  }

  if (iree_string_view_equal(category, IREE_SV("hal.device"))) {
    if (iree_string_view_equal(key, IREE_SV("concurrency"))) {
      *out_value = 1;
      return iree_ok_status();
    }
  } else if (iree_string_view_equal(category, IREE_SV("hal.dispatch"))) {
    if (iree_string_view_equal(key, IREE_SV("concurrency"))) {
      *out_value = 1;
      return iree_ok_status();
    }
  } else if (iree_string_view_equal(category, IREE_SV("hal.cpu"))) {
    return iree_cpu_lookup_data_by_key(key, out_value);
  }

  return iree_make_status(
      IREE_STATUS_NOT_FOUND,
      "unknown device configuration key value '%.*s :: %.*s'",
      (int)category.size, category.data, (int)key.size, key.data);
}

// 3.12: the HAL device group builder queries capabilities and assigns topology
// for every device. Torq devices run standalone, so a zeroed capabilities
// struct and a stored-but-unused topology are sufficient.
static iree_status_t iree_hal_torq_device_query_capabilities(
    iree_hal_device_t* base_device,
    iree_hal_device_capabilities_t* out_capabilities) {
  memset(out_capabilities, 0, sizeof(*out_capabilities));
  return iree_ok_status();
}

static const iree_hal_device_topology_info_t* iree_hal_torq_device_topology_info(
    iree_hal_device_t* base_device) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  return &device->topology_info;
}

static iree_status_t iree_hal_torq_device_refine_topology_edge(
    iree_hal_device_t* src_device, iree_hal_device_t* dst_device,
    iree_hal_topology_edge_t* edge) {
  return iree_ok_status();
}

static void iree_hal_torq_device_clear_topology_info(iree_hal_torq_device_t* device) {
  if (device->topology_info.frontier.tracker) {
    iree_async_frontier_tracker_release(device->topology_info.frontier.tracker);
  }
  memset(&device->topology_info, 0, sizeof(device->topology_info));
}

static iree_status_t iree_hal_torq_device_assign_topology_info(
    iree_hal_device_t* base_device,
    const iree_hal_device_topology_info_t* topology_info) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  iree_hal_torq_device_clear_topology_info(device);
  if (!topology_info) {
    return iree_ok_status();
  }
  device->topology_info = *topology_info;
  if (device->topology_info.frontier.tracker) {
    iree_async_frontier_tracker_retain(device->topology_info.frontier.tracker);
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_torq_device_create_channel(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    iree_hal_channel_params_t params, iree_hal_channel_t** out_channel) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "collectives not implemented");
}

static iree_status_t iree_hal_torq_device_create_command_buffer(
    iree_hal_device_t* base_device, iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_hal_queue_affinity_t queue_affinity, iree_host_size_t binding_capacity,
    iree_hal_command_buffer_t** out_command_buffer) {
  void* profile_scope =
      iree_hal_torq_profile_scope_begin("__HAL_DEVICE_CREATE_COMMAND_BUFFER__");
  iree_status_t status;
  if (iree_all_bits_set(mode,
                        IREE_HAL_COMMAND_BUFFER_MODE_ALLOW_INLINE_EXECUTION)) {
    status = iree_hal_torq_command_buffer_create(
        iree_hal_device_allocator(base_device), mode, command_categories,
        queue_affinity, binding_capacity,
        iree_hal_device_host_allocator(base_device), out_command_buffer);
  } else {
    iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
    status = iree_hal_deferred_command_buffer_create(
        iree_hal_device_allocator(base_device), mode, command_categories,
        queue_affinity, binding_capacity, &device->large_block_pool,
        device->host_allocator, out_command_buffer);
  }
  iree_hal_torq_profile_scope_end(profile_scope);
  return status;
}

static iree_status_t iree_hal_torq_device_create_event(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    iree_hal_event_flags_t flags, iree_hal_event_t** out_event) {
  return iree_hal_torq_event_create(queue_affinity, flags,
                                    iree_hal_device_host_allocator(base_device),
                                    out_event);
}

static iree_status_t iree_hal_torq_device_create_executable_cache(
    iree_hal_device_t* base_device, iree_string_view_t identifier,
    iree_hal_executable_cache_t** out_executable_cache) {
  return iree_hal_torq_nop_executable_cache_create(base_device,
      identifier, iree_hal_device_host_allocator(base_device), out_executable_cache);
}

static iree_status_t iree_hal_torq_device_import_file(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    iree_hal_memory_access_t access, iree_io_file_handle_t* handle,
    iree_hal_external_file_flags_t flags, iree_hal_file_t** out_file) {
#if TORQ_OS_LINUX
  if (iree_io_file_handle_type(handle) !=
      IREE_IO_FILE_HANDLE_TYPE_HOST_ALLOCATION) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "implementation does not support the external file type");
  }
  return iree_hal_memory_file_wrap(
      iree_hal_device_allocator(base_device), queue_affinity, access, handle, 
      iree_hal_device_host_allocator(base_device), out_file);
#else
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "file import is not supported on this platform");
#endif
}

static iree_status_t iree_hal_torq_device_create_semaphore(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_hal_semaphore_t** out_semaphore) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
#if TORQ_OS_LINUX
  return iree_hal_task_semaphore_create(device->proactor, initial_value,
                                        device->host_allocator, out_semaphore);
#else
  return iree_hal_torq_rtos_semaphore_create(
      initial_value, device->host_allocator, out_semaphore);
#endif
}

static iree_hal_semaphore_compatibility_t
iree_hal_torq_device_query_semaphore_compatibility(
    iree_hal_device_t* base_device, iree_hal_semaphore_t* semaphore) {
#if TORQ_OS_LINUX
  if (iree_hal_task_semaphore_isa(semaphore)) {
    return IREE_HAL_SEMAPHORE_COMPATIBILITY_ALL;
  }
#endif
  // The synchronous submission queue handles all semaphores as if host-side.
  return IREE_HAL_SEMAPHORE_COMPATIBILITY_HOST_ONLY;
}

static iree_status_t iree_hal_torq_device_queue_alloca(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_pool_t* pool, iree_hal_buffer_params_t params,
    iree_device_size_t allocation_size, iree_hal_alloca_flags_t flags,
    iree_hal_buffer_t** IREE_RESTRICT out_buffer) {
  void* profile_scope = iree_hal_torq_profile_scope_begin("__HAL_QUEUE_ALLOCA__");
  iree_status_t status = iree_ok_status();
  // TODO(benvanik): queue-ordered allocations.
  IREE_HAL_TORQ_PROFILE_STAGE_IF_OK(
      profile_scope, status, IREE_HAL_TORQ_PROFILE_EVENT_HAL_QUEUE_WAIT,
      iree_hal_semaphore_list_wait(wait_semaphore_list, iree_infinite_timeout(),
                                   IREE_ASYNC_WAIT_FLAG_NONE));
  if (iree_status_is_ok(status)) {
    status = iree_hal_allocator_allocate_buffer(
        iree_hal_device_allocator(base_device), params, allocation_size,
        out_buffer);
  }
  IREE_HAL_TORQ_PROFILE_STAGE_IF_OK(
      profile_scope, status, IREE_HAL_TORQ_PROFILE_EVENT_HAL_QUEUE_SIGNAL,
      iree_hal_semaphore_list_signal(signal_semaphore_list, /*frontier=*/NULL));
  iree_hal_torq_profile_scope_end(profile_scope);
  return status;
}

static iree_status_t iree_hal_torq_device_queue_dealloca(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* buffer, iree_hal_dealloca_flags_t flags) {
  void* profile_scope = iree_hal_torq_profile_scope_begin("__HAL_QUEUE_DEALLOCA__");
  // TODO(benvanik): queue-ordered allocations.
  iree_status_t status = iree_hal_device_queue_barrier(
      base_device, queue_affinity, wait_semaphore_list, signal_semaphore_list,
      IREE_HAL_EXECUTE_FLAG_NONE);
  iree_hal_torq_profile_scope_end(profile_scope);
  return status;
}

static iree_status_t iree_hal_torq_device_queue_host_call(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_host_call_t call, const uint64_t args[4],
    iree_hal_host_call_flags_t flags) {
  // Wait for all dependencies.
  IREE_RETURN_IF_ERROR(
      iree_hal_semaphore_list_wait(wait_semaphore_list, iree_infinite_timeout(),
                                   IREE_ASYNC_WAIT_FLAG_NONE));

  // If non-blocking then immediately signal the dependencies instead of letting
  // the call do it. We don't expect this to allow more work to proceed in the
  // sync device case _on this device_ but it may on others.
  const bool is_nonblocking =
      iree_any_bit_set(flags, IREE_HAL_HOST_CALL_FLAG_NON_BLOCKING);
  if (is_nonblocking) {
    // NOTE: the signals can fail in which case we never perform the call.
    // That's ok as failure to signal is considered a device-loss/death
    // situation as there's no telling what has gone wrong.
    IREE_RETURN_IF_ERROR(iree_hal_semaphore_list_signal(signal_semaphore_list, /*frontier=*/NULL));
  }

  // Issue the call.
  iree_hal_host_call_context_t context = {
      .device = base_device,
      .queue_affinity = queue_affinity,
      .signal_semaphore_list = is_nonblocking ? iree_hal_semaphore_list_empty()
                                              : signal_semaphore_list,
  };
  iree_status_t call_status = call.fn(call.user_data, args, &context);

  if (is_nonblocking || iree_status_is_deferred(call_status)) {
    // User callback will signal in the future (or they are fire-and-forget).
    return iree_ok_status();
  } else if (iree_status_is_ok(call_status)) {
    // Signal callback completed synchronously.
    return iree_hal_semaphore_list_signal(signal_semaphore_list, /*frontier=*/NULL);
  } else {
    // If the call failed we need to fail all dependent semaphores to propagate
    // the error.
    if (!is_nonblocking) {
      iree_hal_semaphore_list_fail(signal_semaphore_list, call_status);
    } else {
      iree_status_ignore(call_status);
    }
    return iree_ok_status();
  }
}


static iree_status_t iree_hal_torq_device_apply_deferred_command_buffer(
    iree_hal_torq_device_t* device, iree_hal_command_buffer_t* command_buffer,
    iree_hal_buffer_binding_table_t binding_table) {
  // If there were no deferred command buffers no-op this call - they've already
  // been issued.
  if (!command_buffer ||
      !iree_hal_deferred_command_buffer_isa(command_buffer)) {
    return iree_ok_status();
  }

  // Stack allocate storage for an inline command buffer we'll use to replay
  // the deferred command buffers. We want to reset it between each apply so
  // that we don't get state carrying across.
  iree_host_size_t storage_size = iree_hal_torq_command_buffer_size(
      iree_hal_command_buffer_mode(command_buffer) |
          IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT |
          IREE_HAL_COMMAND_BUFFER_MODE_ALLOW_INLINE_EXECUTION |
          // NOTE: we need to validate if a binding table is provided as
          // the bindings were not known when it was originally recorded.
          (iree_hal_buffer_binding_table_is_empty(binding_table)
               ? IREE_HAL_COMMAND_BUFFER_MODE_UNVALIDATED
               : 0),
      /*binding_capacity=*/0);
  iree_byte_span_t storage =
      iree_make_byte_span(iree_alloca(storage_size), storage_size);

  // NOTE: we run unvalidated as inline command buffers don't support
  // binding tables and can be validated entirely while recording.
  //
  // The replay command buffer records instead of executing inline, so that
  // the whole dispatch sequence is visible before anything runs; it is then
  // executed in one go (cross-dispatch chaining) right after the replay.
  iree_hal_command_buffer_t* inline_command_buffer = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_torq_command_buffer_initialize(
      device->device_allocator,
      iree_hal_command_buffer_mode(command_buffer) |
          IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT |
          IREE_HAL_COMMAND_BUFFER_MODE_ALLOW_INLINE_EXECUTION |
          // NOTE: we need to validate if a binding table is provided as the
          // bindings were not known when it was originally recorded.
          (iree_hal_buffer_binding_table_is_empty(binding_table)
               ? IREE_HAL_COMMAND_BUFFER_MODE_UNVALIDATED
               : 0),
      iree_hal_command_buffer_allowed_categories(command_buffer),
      IREE_HAL_QUEUE_AFFINITY_ANY,
      /*binding_capacity=*/0, device->host_allocator, storage,
      /*deferred=*/true, &inline_command_buffer));

  iree_status_t status = iree_hal_deferred_command_buffer_apply(
      command_buffer, inline_command_buffer, binding_table);
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_torq_command_buffer_execute_deferred(inline_command_buffer);
  }

  iree_hal_torq_command_buffer_deinitialize(inline_command_buffer);
  return status;
}


static iree_status_t iree_hal_torq_device_queue_read(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_file_t* source_file, uint64_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, iree_hal_read_flags_t flags) {
  // TODO: expose streaming chunk count/size options.
  iree_hal_file_transfer_options_t options = {
      .chunk_count = IREE_HAL_FILE_TRANSFER_CHUNK_COUNT_DEFAULT,
      .chunk_size = IREE_HAL_FILE_TRANSFER_CHUNK_SIZE_DEFAULT,
  };
  return iree_hal_device_queue_read_streaming(
      base_device, queue_affinity, wait_semaphore_list, signal_semaphore_list,
      source_file, source_offset, target_buffer, target_offset, length, flags,
      options);
}

static iree_status_t iree_hal_torq_device_queue_write(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    iree_hal_file_t* target_file, uint64_t target_offset,
    iree_device_size_t length, iree_hal_write_flags_t flags) {
  // TODO: expose streaming chunk count/size options.
  iree_hal_file_transfer_options_t options = {
      .chunk_count = IREE_HAL_FILE_TRANSFER_CHUNK_COUNT_DEFAULT,
      .chunk_size = IREE_HAL_FILE_TRANSFER_CHUNK_SIZE_DEFAULT,
  };
  return iree_hal_device_queue_write_streaming(
      base_device, queue_affinity, wait_semaphore_list, signal_semaphore_list,
      source_buffer, source_offset, target_file, target_offset, length, flags,
      options);
}

static iree_status_t iree_hal_torq_device_queue_execute(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_buffer_binding_table_t binding_table,
    iree_hal_execute_flags_t flags) {
  iree_hal_torq_device_t* device = iree_hal_torq_device_cast(base_device);
  void* profile_scope = iree_hal_torq_profile_scope_begin(
      "__HAL_QUEUE_EXECUTE__");
  iree_status_t status = iree_ok_status();

  // TODO(#4680): there is some better error handling here needed; we should
  // propagate failures to all signal semaphores. Today we aren't as there
  // shouldn't be any failures or if there are there's not much we'd be able to
  // do - chances are we already executed everything inline!

  // Wait for semaphores to be signaled before performing any work.
  IREE_HAL_TORQ_PROFILE_STAGE_IF_OK(
      profile_scope, status, IREE_HAL_TORQ_PROFILE_EVENT_HAL_QUEUE_WAIT,
      iree_hal_semaphore_list_wait(wait_semaphore_list, iree_infinite_timeout(),
                     IREE_ASYNC_WAIT_FLAG_NONE));

  // Run all deferred command buffers - any we could have run inline we
  // already did during recording. Our own deferred command buffer executes
  // here, after the finalize stitch.
  if (iree_hal_torq_command_buffer_is_deferred(command_buffer)) {
    IREE_HAL_TORQ_PROFILE_STAGE_IF_OK(
        profile_scope, status,
        IREE_HAL_TORQ_PROFILE_EVENT_HAL_QUEUE_APPLY_DEFERRED,
        iree_hal_torq_command_buffer_execute_deferred(command_buffer));
  } else {
    IREE_HAL_TORQ_PROFILE_STAGE_IF_OK(
        profile_scope, status,
        IREE_HAL_TORQ_PROFILE_EVENT_HAL_QUEUE_APPLY_DEFERRED,
        iree_hal_torq_device_apply_deferred_command_buffer(
          device, command_buffer, binding_table));
  }

  // Signal all semaphores now that batch work has completed.
  IREE_HAL_TORQ_PROFILE_STAGE_IF_OK(
      profile_scope, status,
      IREE_HAL_TORQ_PROFILE_EVENT_HAL_QUEUE_SIGNAL,
      iree_hal_semaphore_list_signal(signal_semaphore_list, /*frontier=*/NULL));

  iree_hal_torq_profile_scope_end(profile_scope);
  return status;
}

static iree_status_t iree_hal_torq_device_queue_flush(
    iree_hal_device_t* base_device, iree_hal_queue_affinity_t queue_affinity) {
  // Currently unused; we flush as submissions are made.
  return iree_ok_status();
}

static iree_status_t iree_hal_torq_device_profiling_begin(
    iree_hal_device_t* base_device,
    const iree_hal_device_profiling_options_t* options) {
  // Unimplemented (and that's ok).
  // We could hook in to vendor APIs (Intel/ARM/etc) or generic perf infra:
  // https://man7.org/linux/man-pages/man2/perf_event_open.2.html
  // Capturing things like:
  //   PERF_COUNT_HW_CPU_CYCLES / PERF_COUNT_HW_INSTRUCTIONS
  //   PERF_COUNT_HW_CACHE_REFERENCES / PERF_COUNT_HW_CACHE_MISSES
  //   etc
  // TODO(benvanik): shared iree/hal/local/profiling implementation of this.
  return iree_ok_status();
}

static iree_status_t iree_hal_torq_device_profiling_flush(
    iree_hal_device_t* base_device) {
  // Unimplemented (and that's ok).
  return iree_ok_status();
}

static iree_status_t iree_hal_torq_device_profiling_end(
    iree_hal_device_t* base_device) {
  // Unimplemented (and that's ok).
  return iree_ok_status();
}

static const iree_hal_device_vtable_t iree_hal_torq_device_vtable = {
    .destroy = iree_hal_torq_device_destroy,
    .id = iree_hal_torq_device_id,
    .host_allocator = iree_hal_torq_device_host_allocator,
    .device_allocator = iree_hal_torq_device_allocator,
    .replace_device_allocator = iree_hal_torq_replace_device_allocator,
    .replace_channel_provider = iree_hal_torq_replace_channel_provider,
    .trim = iree_hal_torq_device_trim,
    .query_i64 = iree_hal_torq_device_query_i64,
    .query_capabilities = iree_hal_torq_device_query_capabilities,
    .topology_info = iree_hal_torq_device_topology_info,
    .refine_topology_edge = iree_hal_torq_device_refine_topology_edge,
    .assign_topology_info = iree_hal_torq_device_assign_topology_info,
    .create_channel = iree_hal_torq_device_create_channel,
    .create_command_buffer = iree_hal_torq_device_create_command_buffer,
    .create_event = iree_hal_torq_device_create_event,
    .create_executable_cache = iree_hal_torq_device_create_executable_cache,
    .import_file = iree_hal_torq_device_import_file,
    .create_semaphore = iree_hal_torq_device_create_semaphore,
    .query_semaphore_compatibility =
        iree_hal_torq_device_query_semaphore_compatibility,
    .queue_alloca = iree_hal_torq_device_queue_alloca,
    .queue_dealloca = iree_hal_torq_device_queue_dealloca,
    .queue_fill = iree_hal_device_queue_emulated_fill,
    .queue_update = iree_hal_device_queue_emulated_update,
    .queue_copy = iree_hal_device_queue_emulated_copy,
    .queue_read = iree_hal_torq_device_queue_read,
    .queue_write = iree_hal_torq_device_queue_write,
    .queue_host_call = iree_hal_torq_device_queue_host_call,
    .queue_dispatch = iree_hal_device_queue_emulated_dispatch,
    .queue_execute = iree_hal_torq_device_queue_execute,
    .queue_flush = iree_hal_torq_device_queue_flush,
    .profiling_begin = iree_hal_torq_device_profiling_begin,
    .profiling_flush = iree_hal_torq_device_profiling_flush,
    .profiling_end = iree_hal_torq_device_profiling_end,
};
