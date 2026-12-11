// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq_command_buffer.h"
#include "native_executable.h"
#include "torq_allocator.h"
#include "torq_device.h"
#include "torq_profile_scope.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "iree/base/api.h"
#include "iree/base/internal/cpu.h"
#include "iree/base/internal/fpu_state.h"
#include "iree/base/internal/math.h"
#include "iree/hal/local/executable_library.h"
#include "iree/hal/local/local_executable.h"

//===----------------------------------------------------------------------===//
// iree_hal_torq_command_buffer_t
//===----------------------------------------------------------------------===//

// A deferred command buffer's recorded command.
typedef enum {
  IREE_HAL_TORQ_CB_RECORD_DISPATCH = 0,
  IREE_HAL_TORQ_CB_RECORD_COPY,
  IREE_HAL_TORQ_CB_RECORD_FILL,
  IREE_HAL_TORQ_CB_RECORD_UPDATE,
} iree_hal_torq_cb_record_kind_t;

typedef struct iree_hal_torq_cb_record_t {
  iree_hal_torq_cb_record_kind_t kind;
  union {
    struct {
      iree_hal_executable_t* executable;  // retained
      uint32_t ordinal;  // entry point of the executable
      iree_hal_torq_dispatch_state_v0_t state;  // snapshot (incl. chain context)
      uint32_t* constants;  // owned copy of dispatch_state.constant_count words
      // finalize decisions
      uint8_t chained_from_prev;
      uint8_t chained_to_next;
    } dispatch;
    struct {
      iree_hal_buffer_ref_t source;  // buffers retained
      iree_hal_buffer_ref_t target;
      iree_hal_copy_flags_t flags;
    } copy;
    struct {
      iree_hal_buffer_ref_t target;  // buffer retained
      uint8_t* pattern;              // owned copy
      iree_host_size_t pattern_length;
      iree_hal_fill_flags_t flags;
    } fill;
    struct {
      iree_hal_buffer_ref_t target;  // buffer retained
      uint8_t* source;               // owned copy of target.length bytes
    } update;
  } u;
} iree_hal_torq_cb_record_t;

// Inline synchronous one-shot command "buffer"; in deferred mode it records
// instead and executes at queue-execute time.
typedef struct iree_hal_torq_command_buffer_t {
  iree_hal_command_buffer_t base;
  iree_allocator_t host_allocator;

  struct {
    iree_hal_torq_dispatch_state_v0_t dispatch_state;

    // An opaque tag used to reduce the cost of processor ID queries.
    iree_cpu_processor_tag_t processor_tag;
    // Guess at the current processor ID.
    iree_cpu_processor_id_t processor_id;
  } state;

  // deferred mode: record commands and execute them at queue-execute time so
  // cross-dispatch chains can be decided with the whole sequence in view
  bool deferred;
  iree_hal_torq_cb_record_t* records;
  iree_host_size_t record_count;
  iree_host_size_t record_capacity;
} iree_hal_torq_command_buffer_t;

static const iree_hal_command_buffer_vtable_t
    iree_hal_torq_command_buffer_vtable;

// Appends a zeroed record, growing the records array as needed.
static iree_status_t iree_hal_torq_command_buffer_append_record(
    iree_hal_torq_command_buffer_t* command_buffer,
    iree_hal_torq_cb_record_t** out_record);

static iree_hal_torq_command_buffer_t* iree_hal_torq_command_buffer_cast(
    iree_hal_command_buffer_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_torq_command_buffer_vtable);
  return (iree_hal_torq_command_buffer_t*)base_value;
}

// Releases every resource retained by the recorded commands.
static void iree_hal_torq_command_buffer_release_records(
    iree_hal_torq_command_buffer_t* command_buffer) {
  for (iree_host_size_t i = 0; i < command_buffer->record_count; i++) {
    iree_hal_torq_cb_record_t* record = &command_buffer->records[i];
    switch (record->kind) {
      case IREE_HAL_TORQ_CB_RECORD_DISPATCH:
        iree_hal_executable_release(record->u.dispatch.executable);
        for (iree_host_size_t b = 0;
             b < record->u.dispatch.state.dispatch_state.binding_count; b++) {
          if (record->u.dispatch.state.binding_buffer_storage[b]) {
            iree_hal_buffer_release(record->u.dispatch.state.binding_buffer_storage[b]);
          }
        }
        iree_allocator_free(command_buffer->host_allocator,
                            record->u.dispatch.constants);
        break;
      case IREE_HAL_TORQ_CB_RECORD_COPY:
        if (record->u.copy.source.buffer) {
          iree_hal_buffer_release(record->u.copy.source.buffer);
        }
        if (record->u.copy.target.buffer) {
          iree_hal_buffer_release(record->u.copy.target.buffer);
        }
        break;
      case IREE_HAL_TORQ_CB_RECORD_FILL:
        if (record->u.fill.target.buffer) {
          iree_hal_buffer_release(record->u.fill.target.buffer);
        }
        iree_allocator_free(command_buffer->host_allocator, record->u.fill.pattern);
        break;
      case IREE_HAL_TORQ_CB_RECORD_UPDATE:
        if (record->u.update.target.buffer) {
          iree_hal_buffer_release(record->u.update.target.buffer);
        }
        iree_allocator_free(command_buffer->host_allocator, record->u.update.source);
        break;
    }
  }
  command_buffer->record_count = 0;
}

static void iree_hal_torq_command_buffer_reset(
    iree_hal_torq_command_buffer_t* command_buffer) {
  iree_hal_torq_command_buffer_release_records(command_buffer);
  memset(&command_buffer->state, 0, sizeof(command_buffer->state));

  // Setup the cached dispatch state pointers that don't change.
  iree_hal_executable_dispatch_state_v0_t* dispatch_state =
      &command_buffer->state.dispatch_state.dispatch_state;
  dispatch_state->binding_ptrs = command_buffer->state.dispatch_state.binding_ptr_storage;
  dispatch_state->binding_lengths =
      command_buffer->state.dispatch_state.binding_length_storage;

  // cross-dispatch chain context: no actions skipped (-1 sentinel), all
  // chain flags clear = normal per-dispatch execution
  command_buffer->state.dispatch_state.chain_skip_actions[0] = -1;
  command_buffer->state.dispatch_state.chain_skip_actions[1] = -1;
  command_buffer->state.dispatch_state.chain_skip_actions[2] = -1;
}

iree_host_size_t iree_hal_torq_command_buffer_size(
    iree_hal_command_buffer_mode_t mode, iree_host_size_t binding_capacity) {
  return sizeof(iree_hal_torq_command_buffer_t) +
         iree_hal_command_buffer_validation_state_size(mode, binding_capacity);
}

iree_status_t iree_hal_torq_command_buffer_initialize(
    iree_hal_allocator_t* device_allocator, iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_hal_queue_affinity_t queue_affinity, iree_host_size_t binding_capacity,
    iree_allocator_t host_allocator, iree_byte_span_t storage,
    bool deferred, iree_hal_command_buffer_t** out_command_buffer) {
  IREE_ASSERT_ARGUMENT(out_command_buffer);
  *out_command_buffer = NULL;

  if (!iree_all_bits_set(
          mode, IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT |
                    IREE_HAL_COMMAND_BUFFER_MODE_ALLOW_INLINE_EXECUTION)) {
    // This implementation only supports command buffers that are allowed to
    // execute inline. This mode is a contract with the caller that it is ok if
    // we begin executing prior to submission.
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "inline command buffers must have a mode with ALLOW_INLINE_EXECUTION");
  }
  if (binding_capacity > 0) {
    // We execute as we record and can't use binding tables to do that.
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "indirect command buffers do not support binding tables");
  }
  if (storage.data_length <
      iree_hal_torq_command_buffer_size(mode, binding_capacity)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "storage must have at least the capacity as "
                            "defined by iree_hal_torq_command_buffer_size");
  }

  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_torq_command_buffer_t* command_buffer =
      (iree_hal_torq_command_buffer_t*)storage.data;
  memset(command_buffer, 0, sizeof(*command_buffer));

  iree_hal_command_buffer_initialize(
      device_allocator, mode, command_categories, queue_affinity,
      binding_capacity, (uint8_t*)command_buffer + sizeof(*command_buffer),
      &iree_hal_torq_command_buffer_vtable, &command_buffer->base);
  command_buffer->host_allocator = host_allocator;
  // deferred mode records commands and executes them at queue-execute time;
  // the inline mode contract (ALLOW_INLINE_EXECUTION) still holds: executing
  // at submission is always allowed
  command_buffer->deferred = deferred;
  iree_hal_torq_command_buffer_reset(command_buffer);

  *out_command_buffer = &command_buffer->base;

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

void iree_hal_torq_command_buffer_deinitialize(
    iree_hal_command_buffer_t* base_command_buffer) {
  iree_hal_torq_command_buffer_t* command_buffer =
      iree_hal_torq_command_buffer_cast(base_command_buffer);
  iree_hal_torq_command_buffer_reset(command_buffer);
  iree_allocator_free(command_buffer->host_allocator, command_buffer->records);
  command_buffer->records = NULL;
  command_buffer->record_capacity = 0;
}

iree_status_t iree_hal_torq_command_buffer_create(
    iree_hal_allocator_t* device_allocator, iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_hal_queue_affinity_t queue_affinity, iree_host_size_t binding_capacity,
    iree_allocator_t host_allocator,
    iree_hal_command_buffer_t** out_command_buffer) {
  IREE_ASSERT_ARGUMENT(out_command_buffer);
  *out_command_buffer = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  uint8_t* storage = NULL;
  iree_status_t status = iree_allocator_malloc(
      host_allocator, iree_hal_torq_command_buffer_size(mode, binding_capacity), (void**)&storage);
  iree_hal_command_buffer_t* command_buffer = NULL;
  if (iree_status_is_ok(status)) {
    // the torq command buffer is always deferred: it records and executes
    // at queue-execute time (cross-dispatch chaining needs the whole
    // sequence in view before anything runs)
    status = iree_hal_torq_command_buffer_initialize(
        device_allocator, mode, command_categories, queue_affinity,
        binding_capacity, host_allocator,
        iree_make_byte_span(storage, iree_hal_torq_command_buffer_size(
                                    mode, binding_capacity)),
        /*deferred=*/true, &command_buffer);
  }

  if (iree_status_is_ok(status)) {
    *out_command_buffer = command_buffer;
  } else {
    iree_allocator_free(host_allocator, storage);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_torq_command_buffer_destroy(
    iree_hal_command_buffer_t* base_command_buffer) {
  iree_hal_torq_command_buffer_t* command_buffer =
      iree_hal_torq_command_buffer_cast(base_command_buffer);
  iree_allocator_t host_allocator = command_buffer->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_torq_command_buffer_deinitialize(base_command_buffer);
  iree_allocator_free(host_allocator, command_buffer);

  IREE_TRACE_ZONE_END(z0);
}

bool iree_hal_torq_command_buffer_isa(
    iree_hal_command_buffer_t* command_buffer) {
  return iree_hal_resource_is(&command_buffer->resource,
                              &iree_hal_torq_command_buffer_vtable);
}

//===----------------------------------------------------------------------===//
// iree_hal_torq_command_buffer_t recording
//===----------------------------------------------------------------------===//

// Updates the cached processor ID field in the command buffer.
static void iree_hal_torq_command_buffer_update_processor_id(
    iree_hal_torq_command_buffer_t* command_buffer) {
  iree_cpu_requery_processor_id(&command_buffer->state.processor_tag,
                                &command_buffer->state.processor_id);
}

static bool iree_hal_torq_command_buffer_is_zero_copy_binding(
    iree_hal_executable_t* executable, uint32_t ordinal, iree_host_size_t binding_id,
    iree_hal_buffer_t* binding_buffer, iree_device_size_t effective_offset) {
#if TORQ_OS_LINUX
  const torq_hw_device_buffer_t* device_buffer =
      iree_hal_torq_buffer_device_buffer(iree_hal_buffer_allocated_buffer(binding_buffer));
  if (!device_buffer || !torq_hw_device_buffer_is_dmabuf(device_buffer)) {
    return false;
  }

  return iree_hal_torq_native_executable_is_zero_copy_binding(
      executable, ordinal, binding_id, effective_offset);
#else
  return false;
#endif
}

static iree_status_t iree_hal_torq_command_buffer_begin(
    iree_hal_command_buffer_t* base_command_buffer) {
  iree_hal_torq_command_buffer_t* command_buffer =
      iree_hal_torq_command_buffer_cast(base_command_buffer);
  iree_hal_torq_command_buffer_reset(command_buffer);

  // Query the processor ID we start out on. We may update it during execution.
  iree_hal_torq_command_buffer_update_processor_id(command_buffer);

  return iree_ok_status();
}

static iree_status_t iree_hal_torq_command_buffer_end(
    iree_hal_command_buffer_t* base_command_buffer) {
  iree_hal_torq_command_buffer_t* command_buffer =
      iree_hal_torq_command_buffer_cast(base_command_buffer);
  // Deferred mode: the records must survive until queue-execute; they are
  // released on re-begin or deinitialize instead. Inline mode keeps the
  // original behavior of clearing the scratch state at end.
  if (!command_buffer->deferred) {
    iree_hal_torq_command_buffer_reset(command_buffer);
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// iree_hal_torq_command_buffer_t debug utilities
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_torq_command_buffer_begin_debug_group(
    iree_hal_command_buffer_t* base_command_buffer, iree_string_view_t label,
    iree_hal_label_color_t label_color,
    const iree_hal_label_location_t* location) {
  // TODO(benvanik): tracy event stack.
  return iree_ok_status();
}

static iree_status_t iree_hal_torq_command_buffer_end_debug_group(
    iree_hal_command_buffer_t* base_command_buffer) {
  // TODO(benvanik): tracy event stack.
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_execution_barrier
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_torq_command_buffer_execution_barrier(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_hal_execution_barrier_flags_t flags,
    iree_host_size_t memory_barrier_count,
    const iree_hal_memory_barrier_t* memory_barriers,
    iree_host_size_t buffer_barrier_count,
    const iree_hal_buffer_barrier_t* buffer_barriers) {
  // No-op; we execute synchronously.
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_signal_event
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_torq_command_buffer_signal_event(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_event_t* event,
    iree_hal_execution_stage_t source_stage_mask) {
  // No-op; we execute synchronously.
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_reset_event
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_torq_command_buffer_reset_event(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_event_t* event,
    iree_hal_execution_stage_t source_stage_mask) {
  // No-op; we execute synchronously.
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_wait_events
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_torq_command_buffer_wait_events(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_host_size_t event_count, const iree_hal_event_t** events,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_host_size_t memory_barrier_count,
    const iree_hal_memory_barrier_t* memory_barriers,
    iree_host_size_t buffer_barrier_count,
    const iree_hal_buffer_barrier_t* buffer_barriers) {
  // No-op; we execute synchronously.
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_advise_buffer
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_torq_command_buffer_advise_buffer(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_buffer_ref_t buffer_ref, iree_hal_memory_advise_flags_t flags,
    uint64_t arg0, uint64_t arg1) {
  // Could be treated as a cache invalidation as it indicates we won't be using
  // the existing buffer contents again.
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_fill_buffer
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_torq_command_buffer_fill_buffer(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_buffer_ref_t target_ref, const void* pattern,
    iree_host_size_t pattern_length, iree_hal_fill_flags_t flags) {
  iree_hal_torq_command_buffer_t* command_buffer =
      iree_hal_torq_command_buffer_cast(base_command_buffer);
  if (command_buffer->deferred) {
    iree_hal_torq_cb_record_t* record = NULL;
    IREE_RETURN_IF_ERROR(
        iree_hal_torq_command_buffer_append_record(command_buffer, &record));
    record->kind = IREE_HAL_TORQ_CB_RECORD_FILL;
    record->u.fill.target = target_ref;
    iree_hal_buffer_retain(target_ref.buffer);
    record->u.fill.pattern_length = pattern_length;
    record->u.fill.flags = flags;
    iree_status_t status =
        iree_allocator_malloc(command_buffer->host_allocator, pattern_length,
                              (void**)&record->u.fill.pattern);
    if (!iree_status_is_ok(status)) {
      return status;
    }
    memcpy(record->u.fill.pattern, pattern, pattern_length);
    return iree_ok_status();
  }
  return iree_hal_buffer_map_fill(target_ref.buffer, target_ref.offset,
                                  target_ref.length, pattern, pattern_length);
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_update_buffer
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_torq_command_buffer_update_buffer(
    iree_hal_command_buffer_t* base_command_buffer, const void* source_buffer,
    iree_host_size_t source_offset, iree_hal_buffer_ref_t target_ref,
    iree_hal_update_flags_t flags) {
  iree_hal_torq_command_buffer_t* command_buffer =
      iree_hal_torq_command_buffer_cast(base_command_buffer);
  if (command_buffer->deferred) {
    iree_hal_torq_cb_record_t* record = NULL;
    IREE_RETURN_IF_ERROR(
        iree_hal_torq_command_buffer_append_record(command_buffer, &record));
    record->kind = IREE_HAL_TORQ_CB_RECORD_UPDATE;
    record->u.update.target = target_ref;
    iree_hal_buffer_retain(target_ref.buffer);
    iree_status_t status =
        iree_allocator_malloc(command_buffer->host_allocator, target_ref.length,
                              (void**)&record->u.update.source);
    if (!iree_status_is_ok(status)) {
      return status;
    }
    memcpy(record->u.update.source, (const uint8_t*)source_buffer + source_offset,
           target_ref.length);
    return iree_ok_status();
  }
  return iree_hal_buffer_map_write(
      target_ref.buffer, target_ref.offset,
      (const uint8_t*)source_buffer + source_offset, target_ref.length);
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_copy_buffer
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_torq_command_buffer_copy_buffer(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_buffer_ref_t source_ref, iree_hal_buffer_ref_t target_ref,
    iree_hal_copy_flags_t flags) {
  iree_hal_torq_command_buffer_t* command_buffer =
      iree_hal_torq_command_buffer_cast(base_command_buffer);
  if (command_buffer->deferred) {
    iree_hal_torq_cb_record_t* record = NULL;
    IREE_RETURN_IF_ERROR(
        iree_hal_torq_command_buffer_append_record(command_buffer, &record));
    record->kind = IREE_HAL_TORQ_CB_RECORD_COPY;
    record->u.copy.source = source_ref;
    record->u.copy.target = target_ref;
    record->u.copy.flags = flags;
    iree_hal_buffer_retain(source_ref.buffer);
    iree_hal_buffer_retain(target_ref.buffer);
    return iree_ok_status();
  }
  void* profile_scope =
      iree_hal_torq_profile_scope_begin("__HAL_COMMAND_BUFFER_COPY_BUFFER__");
  iree_status_t status = iree_ok_status();

  IREE_HAL_TORQ_PROFILE_STAGE_IF_OK(
      profile_scope, status,
      IREE_HAL_TORQ_PROFILE_EVENT_HAL_COMMAND_BUFFER_COPY_BUFFER,
      iree_hal_buffer_map_copy(source_ref.buffer, source_ref.offset,
                                  target_ref.buffer, target_ref.offset,
                                  target_ref.length));
  iree_hal_torq_profile_scope_end(profile_scope);
  return status;
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_collective
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_torq_command_buffer_collective(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_channel_t* channel,
    iree_hal_collective_op_t op, uint32_t param, iree_hal_buffer_ref_t send_ref,
    iree_hal_buffer_ref_t recv_ref, iree_device_size_t element_count) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "collectives not yet implemented on CPU");
}
//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_dispatch
//===----------------------------------------------------------------------===//

// Appends a zeroed record, growing the records array as needed.
static iree_status_t iree_hal_torq_command_buffer_append_record(
    iree_hal_torq_command_buffer_t* command_buffer,
    iree_hal_torq_cb_record_t** out_record) {
  if (command_buffer->record_count == command_buffer->record_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        command_buffer->host_allocator, command_buffer->record_count + 1,
        sizeof(iree_hal_torq_cb_record_t), &command_buffer->record_capacity,
        (void**)&command_buffer->records));
  }
  iree_hal_torq_cb_record_t* record =
      &command_buffer->records[command_buffer->record_count++];
  memset(record, 0, sizeof(*record));
  *out_record = record;
  return iree_ok_status();
}

// Deferred mode: snapshot the built dispatch state into a record (the
// executable and binding buffers are retained until the record executes at
// queue-execute time).
static iree_status_t iree_hal_torq_command_buffer_record_dispatch(
    iree_hal_torq_command_buffer_t* command_buffer,
    iree_hal_executable_t* executable, uint32_t ordinal,
    iree_const_byte_span_t constants) {
  iree_hal_torq_cb_record_t* record = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_torq_command_buffer_append_record(command_buffer, &record));
  record->kind = IREE_HAL_TORQ_CB_RECORD_DISPATCH;
  record->u.dispatch.executable = executable;
  record->u.dispatch.ordinal = ordinal;
  iree_hal_executable_retain(executable);

  // snapshot the dispatch state; repoint the internal arrays at the record's
  // own storage (the command buffer's arrays are reused by the next dispatch)
  record->u.dispatch.state = command_buffer->state.dispatch_state;
  record->u.dispatch.state.dispatch_state.binding_ptrs =
      record->u.dispatch.state.binding_ptr_storage;
  record->u.dispatch.state.dispatch_state.binding_lengths =
      record->u.dispatch.state.binding_length_storage;

  // the constants span is caller-owned record-time memory: take a copy
  if (constants.data_length > 0) {
    uint32_t* constants_copy = NULL;
    iree_status_t status =
        iree_allocator_malloc(command_buffer->host_allocator,
                              constants.data_length, (void**)&constants_copy);
    if (!iree_status_is_ok(status)) {
      return status;
    }
    memcpy(constants_copy, constants.data, constants.data_length);
    record->u.dispatch.constants = constants_copy;
    record->u.dispatch.state.dispatch_state.constants = constants_copy;
  }

  for (iree_host_size_t i = 0;
       i < record->u.dispatch.state.dispatch_state.binding_count; i++) {
    if (record->u.dispatch.state.binding_buffer_storage[i]) {
      iree_hal_buffer_retain(record->u.dispatch.state.binding_buffer_storage[i]);
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_torq_command_buffer_dispatch(
    iree_hal_command_buffer_t* base_command_buffer,
    iree_hal_executable_t* executable,
    iree_hal_executable_function_t function,
    const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_hal_buffer_ref_list_t bindings, iree_hal_dispatch_flags_t flags) {

  iree_hal_torq_command_buffer_t* command_buffer =
      iree_hal_torq_command_buffer_cast(base_command_buffer);

  void* profile_scope =
      command_buffer->deferred
          ? NULL  // deferred: the execution profiles at queue-execute time
          : iree_hal_torq_profile_scope_begin("__HAL_COMMAND_BUFFER_DISPATCH__");

  iree_status_t status = iree_ok_status();

  do {

    // The function value is the ordinal of the entry point.
    iree_host_size_t entry_point_count =
        iree_hal_torq_native_executable_cast(executable)->entry_point_count;
    if (!iree_hal_executable_function_is_index_in_range(function, entry_point_count)) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "function %" PRIu64 " out of range [0, %" PRIhsz ")",
                                function.value, entry_point_count);
      break;
    }
    uint32_t ordinal = (uint32_t)function.value;
    
    // TODO(benvanik): support here; should be easy as we just either pass in the
    // constants or dereference the indirect buffer.
    if (iree_hal_dispatch_uses_custom_arguments(flags)) {
      status = iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "direct/indirect arguments are not supported on "
                              "the torq command buffer");
      break;
    }

    // Update the ID of the processor we are running on.
    // We don't know how much time has passed since we last updated as we are
    // running inline with the user program; if we knew we were going to be
    // handling a batch of dispatches we could reduce the amount of times we call
    // this - but that's what the task system is for.
    iree_hal_torq_command_buffer_update_processor_id(command_buffer);

    iree_hal_executable_dispatch_state_v0_t* dispatch_state =
        &command_buffer->state.dispatch_state.dispatch_state;

      // TODO(benvanik): expose on API or keep fixed on executable.
    dispatch_state->workgroup_size_x =
        config.workgroup_size[0] ? config.workgroup_size[0] : 1;
    dispatch_state->workgroup_size_y =
        config.workgroup_size[1] ? config.workgroup_size[1] : 1;
    dispatch_state->workgroup_size_z =
        config.workgroup_size[2] ? config.workgroup_size[2] : 1;
    if (iree_hal_dispatch_uses_indirect_parameters(flags)) {
      // TODO(benvanik): track mapping so we can properly map/unmap/flush/etc.
      iree_hal_buffer_mapping_t buffer_mapping = {{0}};
      IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
          config.workgroup_count_ref.buffer, IREE_HAL_MAPPING_MODE_PERSISTENT,
          IREE_HAL_MEMORY_ACCESS_READ, config.workgroup_count_ref.offset,
          3 * sizeof(uint32_t), &buffer_mapping));
      memcpy(&dispatch_state->workgroup_count_x, buffer_mapping.contents.data,
            sizeof(uint32_t) * 3);
    } else {
      dispatch_state->workgroup_count_x = config.workgroup_count[0];
      dispatch_state->workgroup_count_y = config.workgroup_count[1];
      dispatch_state->workgroup_count_z = config.workgroup_count[2];
    }

    // Single-threaded.
    dispatch_state->max_concurrency = 1;

    // Push constants are pulled directly from the args. Note that we require 4
    // byte alignment and if the input buffer is not aligned we have to fail.
    if (IREE_UNLIKELY((constants.data_length % sizeof(uint32_t)) != 0)) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "constants must be 4-byte aligned");
      break;
    }
    dispatch_state->constant_count = constants.data_length / sizeof(uint32_t);
    dispatch_state->constants = (const uint32_t*)constants.data;

    // Check the bindings against the entry point before mapping any buffer.
    status = iree_hal_torq_native_executable_validate_dispatch(
        executable, ordinal, bindings, dispatch_state->constant_count);
    if (!iree_status_is_ok(status)) {
      break;
    }

    // Produce the dense binding list based on the declared bindings used.
    //
    // Note that we are just directly setting the binding data pointers here with
    // no ownership/retaining/etc - it's part of the HAL contract that buffers are
    // kept valid for the duration they may be in use.

    // per-dispatch state: clear the flags before recomputing them
    memset(command_buffer->state.dispatch_state.binding_flags_storage, 0,
           sizeof(command_buffer->state.dispatch_state.binding_flags_storage));

    dispatch_state->binding_count = bindings.count;
    for (iree_host_size_t i = 0; i < bindings.count; ++i) {
      // TODO(benvanik): track mapping so we can properly map/unmap/flush/etc.
      iree_hal_buffer_mapping_t buffer_mapping = {{0}};
      if (IREE_LIKELY(bindings.values[i].buffer)) {
        IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
            bindings.values[i].buffer, IREE_HAL_MAPPING_MODE_PERSISTENT,
            IREE_HAL_MEMORY_ACCESS_ANY, bindings.values[i].offset,
            bindings.values[i].length, &buffer_mapping));
        command_buffer->state.dispatch_state.binding_buffer_storage[i] =
            bindings.values[i].buffer;
        command_buffer->state.dispatch_state.binding_offset_storage[i] =
            iree_hal_buffer_byte_offset(bindings.values[i].buffer) + bindings.values[i].offset;
        command_buffer->state.dispatch_state.binding_range_storage[i] =
            bindings.values[i].length;
        if (iree_hal_torq_command_buffer_is_zero_copy_binding(
                executable, ordinal, i, bindings.values[i].buffer,
                command_buffer->state.dispatch_state.binding_offset_storage[i])) {
          command_buffer->state.dispatch_state.binding_flags_storage[i] |=
              IREE_HAL_TORQ_BINDING_FLAG_ZERO_COPY_ELIGIBLE;
        }
      } else {
        status = iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "required binding %" PRIhsz
            " is NULL; all bindings must have a valid pointer",
            i);
        break;
      }
      command_buffer->state.dispatch_state.binding_ptr_storage[i] = buffer_mapping.contents.data;
      command_buffer->state.dispatch_state.binding_length_storage[i] =
          buffer_mapping.contents.data_length;
    }
    if (!iree_status_is_ok(status)) {
      break;
    }

    if (command_buffer->deferred) {
      // record now, execute at queue-execute time
      status = iree_hal_torq_command_buffer_record_dispatch(command_buffer,
                                                            executable, ordinal, constants);
    } else {
      status = iree_hal_torq_native_executable_run(executable, ordinal, dispatch_state);
    }

  } while (false);

  iree_hal_torq_profile_scope_end(profile_scope);

  return status;
}

//===----------------------------------------------------------------------===//
// Deferred execution: finalize (chain decisions) + execute
//===----------------------------------------------------------------------===//

bool iree_hal_torq_command_buffer_is_deferred(
    iree_hal_command_buffer_t* base_command_buffer) {
  if (!iree_hal_torq_command_buffer_isa(base_command_buffer)) {
    return false;
  }
  return iree_hal_torq_command_buffer_cast(base_command_buffer)->deferred;
}

// The successor's action list after its head pair must carry only NSS
// start/wait and bookkeeping: a host copy or host program would read baked
// (unforwarded) addresses and race the chained engine.
static bool iree_hal_torq_cb_pure_nss_tail(iree_hal_executable_t* executable,
                                           uint32_t ordinal,
                                           uint32_t after_action) {
  iree_hal_torq_HostAction_vec_t actions =
      iree_hal_torq_native_executable_actions(executable, ordinal);
  if (!actions) {
    return true;
  }
  iree_host_size_t count = iree_hal_torq_HostAction_vec_len(actions);
  for (iree_host_size_t i = after_action + 1; i < count; i++) {
    iree_hal_torq_HostAction_table_t action =
        iree_hal_torq_HostAction_vec_at(actions, i);
    iree_hal_torq_HostActionParams_union_type_t type =
        iree_hal_torq_HostAction_params_type(action);
    if (type == iree_hal_torq_HostActionParams_HostCopyParams ||
        type == iree_hal_torq_HostActionParams_StartHostParams ||
        type == iree_hal_torq_HostActionParams_WaitHostParams) {
      return false;
    }
  }
  return true;
}

static bool iree_hal_torq_cb_chain_debug_enabled(void);
static const char* iree_hal_torq_cb_exec_name(iree_hal_executable_t* executable);

// TORQ_CHAIN_DEBUG=1 prints one line per dispatch boundary telling whether it
// chained and, when not, which gate refused.
static bool iree_hal_torq_cb_chain_debug_enabled(void) {
  static int cached = -1;
  if (cached < 0) {
    const char* value = getenv("TORQ_CHAIN_DEBUG");
    cached = (value && value[0] == '1') ? 1 : 0;
  }
  return cached == 1;
}

static const char* iree_hal_torq_cb_exec_name(iree_hal_executable_t* executable) {
  iree_hal_torq_ExecutableDef_table_t def = iree_hal_torq_ExecutableDef_as_root(
      iree_hal_torq_native_executable_cast(executable)->program);
  if (!def || !iree_hal_torq_ExecutableDef_executable_name_is_present(def)) {
    return "?";
  }
  return iree_hal_torq_ExecutableDef_executable_name_get(def);
}

static void iree_hal_torq_cb_chain_debug(iree_hal_torq_cb_record_t* rec_a,
                                         iree_hal_torq_cb_record_t* rec_b,
                                         const char* verdict) {
  if (!iree_hal_torq_cb_chain_debug_enabled()) {
    return;
  }
  fprintf(stderr, "[chain] %s -> %s: %s\n",
          iree_hal_torq_cb_exec_name(rec_a->u.dispatch.executable),
          iree_hal_torq_cb_exec_name(rec_b->u.dispatch.executable), verdict);
}

// Debug aid: caps how many dispatches may be linked into one kernel job.
// --torq_chain_max_dispatches=1 disables cross-dispatch chaining, which is
// useful for A/B runs; 0 means no cap. Chaining is opportunistic, so a
// boundary that cannot be stitched stays a host-driven boundary.
static iree_host_size_t iree_hal_torq_cb_chain_max_dispatches(void) {
  const int32_t value = iree_hal_torq_native_executable_chain_max_dispatches();
  return value > 0 ? (iree_host_size_t)value : 0;
}

// TORQ_CHAIN_DEBUG: for each read binding of records[b_index] that the
// adjacent predecessor cannot cover, scan every earlier record for a writable
// binding on the same HAL buffer covering the range — i.e. find the real
// producer of the tensor and whether the content is reachable inside this
// command buffer.
static void iree_hal_torq_cb_debug_find_producer(
    iree_hal_torq_cb_record_t* records, iree_host_size_t b_index) {
  iree_hal_torq_cb_record_t* rec_b = &records[b_index];
  iree_hal_executable_t* exec_b = rec_b->u.dispatch.executable;
  iree_hal_torq_Binding_vec_t bindings_b =
      iree_hal_torq_native_executable_bindings(exec_b, rec_b->u.dispatch.ordinal);
  if (!bindings_b) {
    return;
  }
  iree_host_size_t count_b = iree_hal_torq_Binding_vec_len(bindings_b);
  for (iree_host_size_t pos_b = 0; pos_b < count_b; pos_b++) {
    iree_hal_torq_Binding_table_t binding_b =
        iree_hal_torq_Binding_vec_at(bindings_b, pos_b);
    if (iree_hal_torq_Binding_is_write_only_get(binding_b)) {
      continue;
    }
    uint32_t id_b = iree_hal_torq_Binding_id_get(binding_b);
    if (id_b >= rec_b->u.dispatch.state.dispatch_state.binding_count) {
      continue;
    }
    iree_hal_buffer_t* buffer_b =
        rec_b->u.dispatch.state.binding_buffer_storage[id_b];
    iree_device_size_t off_b =
        rec_b->u.dispatch.state.binding_offset_storage[id_b] +
        iree_hal_torq_Binding_offset_get(binding_b);
    uint32_t size_b = iree_hal_torq_Binding_size_get(binding_b);
    uint32_t xram_b = iree_hal_torq_native_executable_final_xram(
        exec_b, iree_hal_torq_Binding_address_get(binding_b));
    int found_in = -1;
    uint32_t xram_p = 0;
    for (iree_host_size_t p = 0; p < b_index && found_in < 0; p++) {
      iree_hal_torq_cb_record_t* rec_p = &records[p];
      if (rec_p->kind != IREE_HAL_TORQ_CB_RECORD_DISPATCH) {
        continue;
      }
      iree_hal_executable_t* exec_p = rec_p->u.dispatch.executable;
      iree_hal_torq_Binding_vec_t bindings_p =
          iree_hal_torq_native_executable_bindings(
              exec_p, rec_p->u.dispatch.ordinal);
      if (!bindings_p) {
        continue;
      }
      iree_host_size_t count_p = iree_hal_torq_Binding_vec_len(bindings_p);
      for (iree_host_size_t pos_p = 0; pos_p < count_p; pos_p++) {
        iree_hal_torq_Binding_table_t binding_p =
            iree_hal_torq_Binding_vec_at(bindings_p, pos_p);
        if (iree_hal_torq_Binding_is_read_only_get(binding_p)) {
          continue;
        }
        uint32_t id_p = iree_hal_torq_Binding_id_get(binding_p);
        if (id_p >= rec_p->u.dispatch.state.dispatch_state.binding_count ||
            rec_p->u.dispatch.state.binding_buffer_storage[id_p] != buffer_b) {
          continue;
        }
        iree_device_size_t off_p =
            rec_p->u.dispatch.state.binding_offset_storage[id_p] +
            iree_hal_torq_Binding_offset_get(binding_p);
        uint32_t size_p = iree_hal_torq_Binding_size_get(binding_p);
        if (off_b >= off_p && off_b + size_b <= off_p + size_p) {
          found_in = (int)p;
          xram_p = iree_hal_torq_native_executable_final_xram(
              exec_p, iree_hal_torq_Binding_address_get(binding_p));
          xram_p += (uint32_t)(off_b - off_p);
          break;
        }
      }
    }
    fprintf(stderr,
            "[xdisp] %s pos=%zu size=%u off=%llu xram=0x%x: producer=%d %s\n",
            iree_hal_torq_cb_exec_name(exec_b), pos_b, size_b,
            (unsigned long long)off_b, xram_b, found_in,
            found_in >= 0
                ? (xram_p == xram_b ? "(xram match)" : "(xram differs)")
                : "");
    if (found_in >= 0 && xram_p != xram_b) {
      fprintf(stderr, "[xdisp]   producer xram=0x%x\n", xram_p);
    }
  }
}

// A chained successor's writeInputs is skipped, so every one of its bindings
// reaches XRAM only through the chain-setup attach: every one of them must be
// zero-copy eligible (there is no load-time mapping to fall back on). The
// content of its read bindings is whatever the producer left in the shared
// pages via the producer's own attachment, so chaining additionally requires
// every dispatch up to the boundary to be attach-path (the finalize prefix).
static bool iree_hal_torq_cb_all_attachable(iree_hal_torq_cb_record_t* rec_b) {
  iree_hal_executable_t* exec_b = rec_b->u.dispatch.executable;
  uint32_t ordinal_b = rec_b->u.dispatch.ordinal;
  iree_hal_torq_Binding_vec_t bindings_b =
      iree_hal_torq_native_executable_bindings(exec_b, ordinal_b);
  if (!bindings_b) {
    return true;
  }
  iree_host_size_t count_b = iree_hal_torq_Binding_vec_len(bindings_b);
  for (iree_host_size_t pos_b = 0; pos_b < count_b; pos_b++) {
    iree_hal_torq_Binding_table_t binding_b =
        iree_hal_torq_Binding_vec_at(bindings_b, pos_b);
    uint32_t id_b = iree_hal_torq_Binding_id_get(binding_b);
    if (id_b >= rec_b->u.dispatch.state.dispatch_state.binding_count) {
      return false;
    }
    iree_hal_buffer_t* buffer_b =
        rec_b->u.dispatch.state.binding_buffer_storage[id_b];
    if (!buffer_b ||
        !iree_hal_torq_command_buffer_is_zero_copy_binding(
            exec_b, ordinal_b, id_b, buffer_b,
            rec_b->u.dispatch.state.binding_offset_storage[id_b])) {
      return false;
    }
  }
  return true;
}

// true when another dispatch record in this command buffer runs the same
// entry point of the same executable: the two share one code image in XRAM.
static bool iree_hal_torq_cb_shares_image(iree_hal_torq_command_buffer_t* command_buffer,
                                          iree_host_size_t index) {
  iree_hal_torq_cb_record_t* record = &command_buffer->records[index];
  for (iree_host_size_t j = 0; j < command_buffer->record_count; j++) {
    if (j == index) {
      continue;
    }
    iree_hal_torq_cb_record_t* other = &command_buffer->records[j];
    if (other->kind != IREE_HAL_TORQ_CB_RECORD_DISPATCH) {
      continue;
    }
    if (other->u.dispatch.executable == record->u.dispatch.executable &&
        other->u.dispatch.ordinal == record->u.dispatch.ordinal) {
      return true;
    }
  }
  return false;
}

// Two adjacent dispatch records chain when the predecessor has a pure
// cross-dispatch tail, the successor a pure NSS head, the successor can be
// shifted into the predecessor's free LRAM slot, and every binding of the
// successor (and every dispatch before it) is zero-copy attachable.
static bool iree_hal_torq_cb_chainable(iree_hal_torq_cb_record_t* rec_a,
                                       iree_hal_torq_cb_record_t* rec_b,
                                       bool attach_prefix, bool predecessor_shared,
                                       bool successor_shared, int32_t* slot_delta) {
  *slot_delta = 0;
  iree_hal_torq_xdisp_info_t info_a, info_b;
  if (!iree_status_is_ok(iree_hal_torq_native_executable_xdisp_info(
          rec_a->u.dispatch.executable, rec_a->u.dispatch.ordinal, &info_a)) ||
      !iree_status_is_ok(iree_hal_torq_native_executable_xdisp_info(
          rec_b->u.dispatch.executable, rec_b->u.dispatch.ordinal, &info_b))) {
    iree_hal_torq_cb_chain_debug(rec_a, rec_b, "FAIL xdisp_info");
    return false;
  }
  if (!info_a.has_tail) {
    iree_hal_torq_cb_chain_debug(rec_a, rec_b, "FAIL no_tail");
    return false;
  }
  if (!info_a.pure_after_wait) {
    iree_hal_torq_cb_chain_debug(rec_a, rec_b, "FAIL impure_after_wait");
    return false;
  }
  if (!info_b.has_head) {
    iree_hal_torq_cb_chain_debug(rec_a, rec_b, "FAIL no_head");
    return false;
  }
  // The successor's baked entry slot need not match the predecessor's free
  // slot: the runtime shifts the successor's descriptor words by one slot at
  // stitch time. Normalize the predecessor's effective free slot first (it may
  // itself have been shifted when it was chained), then the difference is 0 or
  // exactly one stride.
  int32_t free_slot = (int32_t)info_a.free_slot;
  int32_t shift_a = rec_a->u.dispatch.state.slot_delta;
  if (shift_a != 0) {
    int32_t window = (shift_a < 0 ? -shift_a : shift_a) * 2;
    free_slot = ((free_slot + shift_a) % window + window) % window;
  }
  *slot_delta = free_slot - (int32_t)info_b.entry_slot;
  // Chaining works per entry point, and one entry point is one code image in
  // XRAM. The stitch rewrites the tail of A's image, once, at setup, so an A
  // that also serves another record would end that other instance in the wrong
  // successor, with the wrong bindings (YOLO26n: a repeated pool/conv pair hung
  // the engine until the wait timed out).
  if (predecessor_shared) {
    iree_hal_torq_cb_chain_debug(rec_a, rec_b, "FAIL shared_predecessor");
    *slot_delta = 0;
    return false;
  }
  // A shifted B has its descriptor words rewritten in the loaded image, which
  // every other record of that image shares (MBV2's first conv pair computed on
  // the wrong slot before this). An unshifted B is only started, and every
  // instance of it starts at the same address, so that is safe.
  if (*slot_delta != 0 && successor_shared) {
    iree_hal_torq_cb_chain_debug(rec_a, rec_b, "FAIL shared_successor");
    *slot_delta = 0;
    return false;
  }
  if (info_b.block_bytes > info_a.preload_bytes) {
    if (iree_hal_torq_cb_chain_debug_enabled()) {
      char verdict[128];
      snprintf(verdict, sizeof(verdict), "FAIL size block=%u preload=%u",
               info_b.block_bytes, info_a.preload_bytes);
      iree_hal_torq_cb_chain_debug(rec_a, rec_b, verdict);
    }
    return false;
  }
  if (!iree_hal_torq_cb_pure_nss_tail(rec_b->u.dispatch.executable,
                                      rec_b->u.dispatch.ordinal,
                                      info_b.head_start_action)) {
    iree_hal_torq_cb_chain_debug(rec_a, rec_b, "FAIL impure_successor_tail");
    return false;
  }
  if (!attach_prefix || !iree_hal_torq_cb_all_attachable(rec_b)) {
    iree_hal_torq_cb_chain_debug(rec_a, rec_b, "FAIL not_attachable");
    return false;
  }
  if (*slot_delta != 0 && iree_hal_torq_cb_chain_debug_enabled()) {
    char verdict[128];
    snprintf(verdict, sizeof(verdict), "OK slot shift=0x%x free=0x%x entry=0x%x",
             (unsigned)(*slot_delta < 0 ? -*slot_delta : *slot_delta), free_slot,
             info_b.entry_slot);
    iree_hal_torq_cb_chain_debug(rec_a, rec_b, verdict);
    return true;
  }
  iree_hal_torq_cb_chain_debug(rec_a, rec_b, "OK");
  return true;
}

// Restore the executable's own binding bases where a previous chained run
// forwarded them.
static iree_status_t iree_hal_torq_cb_restore_forwards(
    iree_hal_executable_t* executable, uint32_t ordinal) {
  iree_hal_torq_Binding_vec_t bindings =
      iree_hal_torq_native_executable_bindings(executable, ordinal);
  if (!bindings) {
    return iree_ok_status();
  }
  iree_host_size_t count = iree_hal_torq_Binding_vec_len(bindings);
  for (iree_host_size_t pos = 0; pos < count; pos++) {
    uint32_t forwarded = 0;
    if (iree_hal_torq_native_executable_binding_forwarded_base(
            executable, ordinal, (uint32_t)pos, &forwarded)) {
      uint32_t own = iree_hal_torq_native_executable_final_xram(
          executable,
          iree_hal_torq_Binding_address_get(iree_hal_torq_Binding_vec_at(bindings, pos)));
      IREE_RETURN_IF_ERROR(iree_hal_torq_native_executable_forward_binding(
          executable, ordinal, (uint32_t)pos, own));
    }
  }
  return iree_ok_status();
}

iree_status_t iree_hal_torq_command_buffer_execute_deferred(
    iree_hal_command_buffer_t* base_command_buffer) {
  iree_hal_torq_command_buffer_t* command_buffer =
      iree_hal_torq_command_buffer_cast(base_command_buffer);
  iree_status_t status = iree_ok_status();

  // ---- finalize ----
  // load every dispatch executable so the images can be stitched
  for (iree_host_size_t i = 0; i < command_buffer->record_count; i++) {
    iree_hal_torq_cb_record_t* record = &command_buffer->records[i];
    if (record->kind != IREE_HAL_TORQ_CB_RECORD_DISPATCH) {
      continue;
    }
    status = iree_hal_torq_native_executable_ensure_loaded(
        record->u.dispatch.executable);
    if (!iree_status_is_ok(status)) {
      return status;
    }
    // Chain state is rewritten by every submission; clear the previous run's
    // marks first so a re-executed command buffer cannot inherit them.
    record->u.dispatch.chained_to_next = 0;
    record->u.dispatch.chained_from_prev = 0;
    record->u.dispatch.state.chain_skip_actions[0] = -1;
    record->u.dispatch.state.chain_skip_actions[1] = -1;
    record->u.dispatch.state.chain_skip_actions[2] = -1;
    record->u.dispatch.state.chain_skip_write_inputs = 0;
    record->u.dispatch.state.chain_defer_outputs = 0;
    record->u.dispatch.state.chain_skip_acquire = 0;
    record->u.dispatch.state.chain_skip_release = 0;
    // a re-executed command buffer must not inherit the previous run's shift
    record->u.dispatch.state.slot_delta = 0;
  }

  // decide chains over adjacent dispatch records; the attach-path prefix
  // tracks that every dispatch up to the boundary is zero-copy attachable,
  // so a chained successor reads content that flowed through attachments
  bool attach_prefix = true;
  const iree_host_size_t chain_max = iree_hal_torq_cb_chain_max_dispatches();
  iree_host_size_t chain_run = 0;  // dispatches already linked into this job
  iree_host_size_t chain_boundaries = 0;  // adjacent dispatch pairs in this buffer
  iree_host_size_t chained_boundaries = 0;
  for (iree_host_size_t i = 0; i + 1 < command_buffer->record_count; i++) {
    iree_hal_torq_cb_record_t* rec_a = &command_buffer->records[i];
    iree_hal_torq_cb_record_t* rec_b = &command_buffer->records[i + 1];
    if (rec_a->kind != IREE_HAL_TORQ_CB_RECORD_DISPATCH ||
        rec_b->kind != IREE_HAL_TORQ_CB_RECORD_DISPATCH) {
      chain_run = 0;
      continue;  // any non-dispatch command between dispatches breaks chaining
    }
    chain_boundaries++;
    attach_prefix = attach_prefix && iree_hal_torq_cb_all_attachable(rec_a);
    if (chain_max > 0 && chain_run + 1 >= chain_max) {
      // segment full: leave this boundary unchained so each kernel job holds
      // at most chain_max dispatches
      chain_run = 0;
      iree_hal_torq_cb_chain_debug(rec_a, rec_b, "SKIP chain segment cap");
      continue;
    }
    int32_t slot_delta = 0;
    if (iree_hal_torq_cb_chainable(
            rec_a, rec_b, attach_prefix, iree_hal_torq_cb_shares_image(command_buffer, i),
            iree_hal_torq_cb_shares_image(command_buffer, i + 1), &slot_delta
        )) {
      rec_a->u.dispatch.chained_to_next = 1;
      rec_b->u.dispatch.chained_from_prev = 1;
      rec_b->u.dispatch.state.slot_delta = slot_delta;
      chain_run++;
      chained_boundaries++;
    } else {
      chain_run = 0;
      if (iree_hal_torq_cb_chain_debug_enabled()) {
        iree_hal_torq_cb_debug_find_producer(command_buffer->records, i + 1);
      }
    }
  }

  if (iree_hal_torq_cb_chain_debug_enabled()) {
    fprintf(stderr, "[chain] chained %zu dispatch boundaries\n", chained_boundaries);
  }
  // Testing hook: a model that is expected to chain must fail the submission
  // when no boundary does, so a fallback to separate dispatches cannot pass
  // a board test numerically.
  if (iree_hal_torq_native_executable_chain_require() && chain_boundaries > 0 &&
      chained_boundaries == 0) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "no dispatch boundary chained, and --torq_chain_require is set");
  }

  // Acquire the hardware once per command buffer instead of once per
  // dispatch: the first dispatch that needs the NPU acquires it, the last
  // one releases it, and every dispatch in between skips both (the network
  // stays up, idle, between dispatches — the same state writeInputs and
  // readOutputs already run in within a single dispatch).
  iree_host_size_t first_npu = command_buffer->record_count;
  iree_host_size_t last_npu = 0;
  for (iree_host_size_t i = 0; i < command_buffer->record_count; i++) {
    iree_hal_torq_cb_record_t* record = &command_buffer->records[i];
    if (record->kind != IREE_HAL_TORQ_CB_RECORD_DISPATCH) {
      continue;
    }
    if (iree_hal_torq_native_executable_needs_npu_network(
            record->u.dispatch.executable)) {
      if (first_npu == command_buffer->record_count) {
        first_npu = i;
      }
      last_npu = i;
    }
  }

  // Stitching, network acquire/release, dispatch and cleanup all touch the
  // device's shared hardware. Keep it locked until cb_done has restored all
  // shared state; per-dispatch locking would leave the network active but
  // unprotected between records.
  TorqMemoryMapC* memory_map = NULL;
  for (iree_host_size_t i = 0; i < command_buffer->record_count; i++) {
    iree_hal_torq_cb_record_t* record = &command_buffer->records[i];
    if (record->kind == IREE_HAL_TORQ_CB_RECORD_DISPATCH) {
      iree_hal_torq_native_executable_t* native_executable =
          iree_hal_torq_native_executable_cast(record->u.dispatch.executable);
      memory_map = iree_hal_torq_device_memory_map(native_executable->device);
      break;
    }
  }
  if (memory_map) {
    torq_memory_map_lock_hardware(memory_map);
  }

  // ---- execute ----
  for (iree_host_size_t i = 0; i < command_buffer->record_count; i++) {
    iree_hal_torq_cb_record_t* record = &command_buffer->records[i];

    switch (record->kind) {
      case IREE_HAL_TORQ_CB_RECORD_DISPATCH: {
        iree_hal_executable_t* executable = record->u.dispatch.executable;
        iree_hal_torq_dispatch_state_v0_t* state = &record->u.dispatch.state;

        // The records array is realloc-grown: the snapshot's self-referential
        // binding_ptrs/binding_lengths (pointing into the record's own
        // storage) dangle after any move. Repair them against this record's
        // final location before use.
        state->dispatch_state.binding_ptrs = state->binding_ptr_storage;
        state->dispatch_state.binding_lengths = state->binding_length_storage;
        state->chain_skip_device_lock = memory_map != NULL;

        if (record->u.dispatch.chained_from_prev) {
          // successor side: the chain does the block load and the start, and
          // every input is forwarded (already in place)
          iree_hal_torq_xdisp_info_t info_b;
          status = iree_hal_torq_native_executable_xdisp_info(
              executable, record->u.dispatch.ordinal, &info_b);
          if (!iree_status_is_ok(status)) {
            goto cb_done;
          }
          state->chain_skip_actions[0] = (int32_t)info_b.head_copy_action;
          state->chain_skip_actions[1] = (int32_t)info_b.head_start_action;
          state->chain_skip_write_inputs = 1;
          state->chain_skip_acquire = 1;
        } else {
          // unchained head: restore any forwards a previous chained run left
          status = iree_hal_torq_cb_restore_forwards(executable,
                                                     record->u.dispatch.ordinal);
          if (!iree_status_is_ok(status)) {
            goto cb_done;
          }
        }

        if (record->u.dispatch.chained_to_next) {
          // predecessor side: stitch the tail before the engine starts
          iree_hal_torq_cb_record_t* next = &command_buffer->records[i + 1];
          iree_hal_executable_t* next_executable = next->u.dispatch.executable;
          iree_hal_torq_xdisp_info_t info_a;
          status = iree_hal_torq_native_executable_xdisp_info(
              executable, record->u.dispatch.ordinal, &info_a);
          if (!iree_status_is_ok(status)) {
            goto cb_done;
          }
          state->chain_skip_actions[2] = (int32_t)info_a.wait_action_index;
          state->chain_skip_release = 1;
          state->chain_defer_outputs = 1;
          status = iree_hal_torq_native_executable_stitch(
              executable, record->u.dispatch.ordinal, next_executable,
              next->u.dispatch.ordinal);
          if (!iree_status_is_ok(status)) {
            goto cb_done;
          }
          // the successor's writeInputs is skipped by the chain: attach all
          // its bindings now so its reads see the produced content and its
          // outputs have backing pages
          status = iree_hal_torq_native_executable_attach_chained_outputs(
              next_executable, next->u.dispatch.ordinal,
              &next->u.dispatch.state.dispatch_state);
          if (!iree_status_is_ok(status)) {
            goto cb_done;
          }
          // the successor starts in this dispatch's free LRAM slot: shift its
          // descriptor words before the engine walks into it
          if (next->u.dispatch.state.slot_delta != 0) {
            status = iree_hal_torq_native_executable_apply_slot_shift(
                next_executable, next->u.dispatch.ordinal,
                next->u.dispatch.state.slot_delta);
            if (!iree_status_is_ok(status)) {
              goto cb_done;
            }
          }
        } else {
          // not chained onward: make sure a previous run's stitch is removed
          status = iree_hal_torq_native_executable_stitch(
              executable, record->u.dispatch.ordinal, NULL, 0);
          if (!iree_status_is_ok(status)) {
            goto cb_done;
          }
        }

        // one acquire/release window per command buffer (see above); ignored
        // by dispatches that need no NPU network
        if (first_npu != command_buffer->record_count) {
          if (i != first_npu) {
            state->chain_skip_acquire = 1;
          }
          if (i != last_npu) {
            state->chain_skip_release = 1;
          }
        }

        void* profile_scope =
            iree_hal_torq_profile_scope_begin("__HAL_COMMAND_BUFFER_DISPATCH__");
        status = iree_hal_torq_native_executable_run(
            executable, record->u.dispatch.ordinal, &state->dispatch_state);
        iree_hal_torq_profile_scope_end(profile_scope);
        if (!iree_status_is_ok(status)) {
          goto cb_done;
        }

        // chain end: the engine just halted; finish the deferred outputs of
        // every mid-chain member
        if (record->u.dispatch.chained_from_prev &&
            !record->u.dispatch.chained_to_next) {
          iree_host_size_t j = i;
          while (j > 0 && command_buffer->records[j - 1].kind ==
                              IREE_HAL_TORQ_CB_RECORD_DISPATCH &&
                 command_buffer->records[j - 1].u.dispatch.chained_to_next) {
            j--;
            iree_hal_torq_cb_record_t* member = &command_buffer->records[j];
            status = iree_hal_torq_native_executable_finish_deferred_outputs(
                member->u.dispatch.executable, member->u.dispatch.ordinal,
                &member->u.dispatch.state.dispatch_state);
            if (!iree_status_is_ok(status)) {
              goto cb_done;
            }
          }
          // the chain end's own attachments: its readback detached the
          // writable bindings, and this detaches the read-only ones the
          // chain setup attached (it attaches every binding)
          status = iree_hal_torq_native_executable_detach_chained_attachments(
              executable, record->u.dispatch.ordinal, &state->dispatch_state);
          if (!iree_status_is_ok(status)) {
            goto cb_done;
          }
        }
        break;
      }
      case IREE_HAL_TORQ_CB_RECORD_COPY:
        status = iree_hal_buffer_map_copy(
            record->u.copy.source.buffer, record->u.copy.source.offset,
            record->u.copy.target.buffer, record->u.copy.target.offset,
            record->u.copy.target.length);
        break;
      case IREE_HAL_TORQ_CB_RECORD_FILL:
        status = iree_hal_buffer_map_fill(
            record->u.fill.target.buffer, record->u.fill.target.offset,
            record->u.fill.target.length, record->u.fill.pattern,
            record->u.fill.pattern_length);
        break;
      case IREE_HAL_TORQ_CB_RECORD_UPDATE:
        status = iree_hal_buffer_map_write(record->u.update.target.buffer,
                                           record->u.update.target.offset,
                                           record->u.update.source,
                                           record->u.update.target.length);
        break;
    }
    if (!iree_status_is_ok(status)) {
      goto cb_done;
    }
  }

cb_done:
  // Undo what execution left in shared state: stitched terminators, chain
  // attachments and deferred outputs, then every binding forwarding. This
  // also runs on the normal path, where the per-record cleanups have already
  // cleared their marks and the calls are no-ops.
  for (iree_host_size_t i = 0; i < command_buffer->record_count; i++) {
    iree_hal_torq_cb_record_t* record = &command_buffer->records[i];
    if (record->kind != IREE_HAL_TORQ_CB_RECORD_DISPATCH) {
      continue;
    }
    iree_hal_executable_t* executable = record->u.dispatch.executable;
    if (record->u.dispatch.state.slot_delta != 0) {
      // undo the one-slot descriptor shift applied for this chained run
      iree_status_ignore(iree_hal_torq_native_executable_restore_slot_shift(
          executable, record->u.dispatch.ordinal));
    }
    if (record->u.dispatch.chained_to_next) {
      // restore the predecessor's terminator last_cmd; the next execution
      // re-stitches it if it chains again
      iree_status_ignore(iree_hal_torq_native_executable_stitch(
          executable, record->u.dispatch.ordinal, NULL, 0));
    }
    if (record->u.dispatch.chained_from_prev ||
        record->u.dispatch.state.chain_defer_outputs) {
      // detach what the chain setup attached for this record and what its
      // deferred outputs still hold
      iree_status_ignore(
          iree_hal_torq_native_executable_detach_chained_attachments(
              executable, record->u.dispatch.ordinal,
              &record->u.dispatch.state.dispatch_state));
    }
    iree_status_ignore(
        iree_hal_torq_cb_restore_forwards(executable, record->u.dispatch.ordinal));
  }

  // A chained predecessor skips its release, assuming the chain's last
  // dispatch will release. If the run failed before that, the lease is still
  // held. TorqHw::release() is a no-op once it was released, so this is safe
  // on the normal path too.
  if (first_npu != command_buffer->record_count) {
    (void)iree_hal_torq_native_executable_release_npu(
        command_buffer->records[first_npu].u.dispatch.executable);
  }
  if (memory_map) {
    torq_memory_map_unlock_hardware(memory_map);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_vtable_t
//===----------------------------------------------------------------------===//

static const iree_hal_command_buffer_vtable_t
    iree_hal_torq_command_buffer_vtable = {
        .destroy = iree_hal_torq_command_buffer_destroy,
        .begin = iree_hal_torq_command_buffer_begin,
        .end = iree_hal_torq_command_buffer_end,
        .begin_debug_group = iree_hal_torq_command_buffer_begin_debug_group,
        .end_debug_group = iree_hal_torq_command_buffer_end_debug_group,
        .execution_barrier = iree_hal_torq_command_buffer_execution_barrier,
        .signal_event = iree_hal_torq_command_buffer_signal_event,
        .reset_event = iree_hal_torq_command_buffer_reset_event,
        .wait_events = iree_hal_torq_command_buffer_wait_events,
        .advise_buffer = iree_hal_torq_command_buffer_advise_buffer,
        .fill_buffer = iree_hal_torq_command_buffer_fill_buffer,
        .update_buffer = iree_hal_torq_command_buffer_update_buffer,
        .copy_buffer = iree_hal_torq_command_buffer_copy_buffer,
        .collective = iree_hal_torq_command_buffer_collective,
        .dispatch = iree_hal_torq_command_buffer_dispatch
};
