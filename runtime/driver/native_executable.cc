// Copyright 2024 Synaptics
// Copyright 2019 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "native_executable.h"
#include "TorqExecutable.h"
#if TORQ_OS_RTOS
#include "TorqExecutableRTOS.h"
#endif

#include "TorqHw.h"
#include "TorqUtils.h"
#include "TorqEventLog.h"
#include "iree/base/api.h"

#include "iree/base/internal/flatcc/parsing.h"

#include "iree/hal/utils/executable_header.h"

#include "torq_executable_def_reader.h"
#include "torq_executable_def_verifier.h"
#include "torq_device.h"

//#include "iree/hal/pipeline_layout.h"
#include "iree/base/tooling/flags.h"

#include <unistd.h>

namespace {

extern const iree_hal_executable_vtable_t
    iree_hal_torq_native_executable_vtable;
}  // namespace

iree_hal_torq_native_executable_t*
iree_hal_torq_native_executable_cast(iree_hal_executable_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_torq_native_executable_vtable);
  return (iree_hal_torq_native_executable_t*)base_value;
}

iree_status_t iree_hal_torq_native_executable_create(
    iree_hal_device_t* device,
    iree_allocator_t allocator,
    const iree_hal_executable_params_t* executable_params,
    iree_hal_executable_t** out_executable) {
  IREE_ASSERT_ARGUMENT(executable_params);
  IREE_ASSERT_ARGUMENT(out_executable);
  *out_executable = NULL;
  iree_allocator_t host_allocator = allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_torq_native_executable_t* executable = NULL;
  iree_status_t status = iree_allocator_malloc(
      host_allocator,
      sizeof(*executable) +
      executable_params->constant_count * sizeof(*executable_params->constants),
      (void**)&executable);

  executable->torq_executable = nullptr;
  executable->program = nullptr;

  if (iree_all_bits_set(executable_params->caching_mode,
                        IREE_HAL_EXECUTABLE_CACHING_MODE_ALIAS_PROVIDED_DATA)) {
    executable->program = (void*)executable_params->executable_data.data;
    executable->program_allocator = iree_allocator_null();
  } else {
    status = iree_allocator_clone(host_allocator,
                                  executable_params->executable_data,
                                  &executable->program);
    executable->program_allocator = host_allocator;
  }

  if (executable_params->constant_count > 0) {
    uint32_t* target_constants =
        (uint32_t*)((uint8_t*)executable + sizeof(*executable));    
    memcpy(target_constants, executable_params->constants,
           executable_params->constant_count *
               sizeof(*executable_params->constants));
    executable->constants = target_constants;
  } else {
    executable->constants = NULL;
  }

  synaptics::TorqExecutable* torq_executable = nullptr;

  if (iree_status_is_ok(status)) {
    iree_hal_resource_initialize(&iree_hal_torq_native_executable_vtable,
                                 &executable->resource);
    executable->allocator = allocator;
    executable->entry_point_count = 0;
    
    executable->device = device;
  
#if TORQ_OS_LINUX
    torq_executable = new synaptics::TorqExecutable(executable);
#else
    torq_executable = new synaptics::TorqExecutableRTOS(executable);
#endif

    executable->torq_executable = torq_executable;

    if (!executable->torq_executable) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
    }    

  }

  if (iree_status_is_ok(status)) {
    status = torq_executable->initialize();   
  }  

  if (iree_status_is_ok(status)) {
    executable->entry_point_count = torq_executable->entryPointCount();
    *out_executable = (iree_hal_executable_t*)executable;
  } else {
    iree_hal_executable_destroy((iree_hal_executable_t*)executable);
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_torq_native_executable_destroy(
    iree_hal_executable_t* base_executable) {
  iree_hal_torq_native_executable_t* executable =
      iree_hal_torq_native_executable_cast(base_executable);
  iree_allocator_t host_allocator =
      executable->allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  if (executable->torq_executable) {
    delete static_cast<synaptics::TorqExecutable*>(executable->torq_executable);   
  }

  iree_allocator_free(executable->program_allocator, executable->program);

  iree_allocator_free(host_allocator, executable);

  IREE_TRACE_ZONE_END(z0);
}

static void printDispatchInvocationInfo(iree_hal_torq_native_executable_t* executable, uint32_t ordinal, iree_hal_executable_dispatch_state_v0_t* dispatch_state) {

  iree_hal_torq_ExecutableDef_table_t executable_def =
    iree_hal_torq_ExecutableDef_as_root(executable->program);

  std::string executable_name = iree_hal_torq_ExecutableDef_executable_name_get(executable_def);
  
  LOGD << "Dispatch State:";
  LOGD << "  executable=" << executable_name;
  LOGD << "  entry point=" << ordinal;
  LOGD << "  workgroup_count x=" << dispatch_state->workgroup_count_x << " y=" << dispatch_state->workgroup_count_y << " z=" << dispatch_state->workgroup_count_z;  
  LOGD << "  binding count=" << std::to_string(dispatch_state->binding_count);
  LOGD << "  constants count=" << dispatch_state->constant_count;
  
  for (iree_host_size_t i = 0; i < dispatch_state->binding_count; ++i) {
      LOGD << "  binding[" << i << "]: buffer=" << dispatch_state->binding_ptrs[i] << " length=" << dispatch_state->binding_lengths[i];
  }

}

iree_status_t iree_hal_torq_native_executable_infer_format(
    iree_const_byte_span_t executable_data,
    iree_host_size_t executable_format_capacity, char* executable_format,
    iree_host_size_t* out_inferred_size) {
        
  // Read the header prefix (with unsafe inference if size is unknown).
  const bool unsafe_infer_size = (executable_data.data_length == 0);
  iree_const_byte_span_t flatbuffer_data = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_hal_read_executable_flatbuffer_header(
      executable_data, unsafe_infer_size,
      iree_hal_torq_ExecutableDef_file_identifier, &flatbuffer_data));

  // Verify the flatbuffer structure.
  if (!iree_hal_torq_ExecutableDef_verify_as_root(
          flatbuffer_data.data, flatbuffer_data.data_length)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "failed to verify executable flatbuffer structure");
  }

  std::string torq_file_format = "torq-fb";
  memcpy(executable_format, torq_file_format.c_str(), torq_file_format.length() + /*NUL*/ 1);

  // Return the total size (header + flatbuffer).
  *out_inferred_size =
      sizeof(iree_flatbuffer_file_header_t) + flatbuffer_data.data_length;
  return iree_ok_status();
}

static synaptics::TorqExecutable* get_torq_executable(iree_hal_executable_t* base_value) {
  return static_cast<synaptics::TorqExecutable*>(
      iree_hal_torq_native_executable_cast(base_value)->torq_executable);
}

iree_status_t iree_hal_torq_native_executable_validate_dispatch(
    iree_hal_executable_t* base_value, uint32_t ordinal,
    iree_hal_buffer_ref_list_t bindings, iree_host_size_t constant_count) {
  return get_torq_executable(base_value)->validateDispatch(ordinal, bindings, constant_count);
}

bool iree_hal_torq_native_executable_is_zero_copy_binding(
    iree_hal_executable_t* base_value, uint32_t ordinal,
    iree_host_size_t binding_id, iree_device_size_t effective_offset) {
  return get_torq_executable(base_value)->isZeroCopyBinding(ordinal, binding_id, effective_offset);
}

iree_hal_torq_Binding_vec_t iree_hal_torq_native_executable_bindings(
    iree_hal_executable_t* base_value, uint32_t ordinal) {
  synaptics::TorqExecutable* executable = get_torq_executable(base_value);
  if (!executable || ordinal >= executable->entryPointCount()) {
    return nullptr;
  }
  return executable->bindingsAt(ordinal);
}

iree_hal_torq_HostAction_vec_t iree_hal_torq_native_executable_actions(
    iree_hal_executable_t* base_value, uint32_t ordinal) {
  synaptics::TorqExecutable* executable = get_torq_executable(base_value);
  if (!executable || ordinal >= executable->entryPointCount()) {
    return nullptr;
  }
  return executable->actionsAt(ordinal);
}

iree_status_t iree_hal_torq_native_executable_run(iree_hal_executable_t* base_value, uint32_t ordinal, iree_hal_executable_dispatch_state_v0_t* dispatch_state) {

    iree_hal_torq_native_executable_t* executable = iree_hal_torq_native_executable_cast(base_value);

    if (TorqLogger::enabled(TORQ_LOG_DEBUG)) {
      printDispatchInvocationInfo(executable, ordinal, dispatch_state);
    }
    
    return get_torq_executable(base_value)->executeDispatch(ordinal, dispatch_state);
}

// cross-dispatch chaining support for the deferred command buffer.
iree_status_t iree_hal_torq_native_executable_xdisp_info(
    iree_hal_executable_t* base_value, uint32_t ordinal,
    iree_hal_torq_xdisp_info_t* out_info) {

    iree_hal_torq_native_executable_t* executable = iree_hal_torq_native_executable_cast(base_value);
    synaptics::TorqExecutable* torq_executable = static_cast<synaptics::TorqExecutable*>(executable->torq_executable);

    memset(out_info, 0, sizeof(*out_info));

    synaptics::TorqExecutable::XdispTailInfo tail;
    if (torq_executable->xdispTailInfo(ordinal, tail)) {
      out_info->has_tail = 1;
      out_info->wait_action_index = tail.waitActionIndex;
      out_info->pure_after_wait = tail.pureAfterWait ? 1 : 0;
      out_info->free_slot = tail.freeSlot;
      out_info->preload_bytes = tail.preloadBytes;
    }

    synaptics::TorqExecutable::XdispHeadInfo head;
    if (torq_executable->xdispHeadInfo(ordinal, head)) {
      out_info->has_head = 1;
      out_info->head_copy_action = head.hostCopyAction;
      out_info->head_start_action = head.startAction;
      out_info->entry_slot = head.entrySlot;
      out_info->block_bytes = head.blockBytes;
    }

    return iree_ok_status();
}

bool iree_hal_torq_native_executable_needs_npu_network(
    iree_hal_executable_t* base_value) {

    iree_hal_torq_native_executable_t* executable = iree_hal_torq_native_executable_cast(base_value);
    synaptics::TorqExecutable* torq_executable = static_cast<synaptics::TorqExecutable*>(executable->torq_executable);

    return torq_executable->needsNpuNetwork();
}

int32_t iree_hal_torq_native_executable_chain_max_dispatches(void) {
#if TORQ_OS_LINUX
    return synaptics::io::FLAG_torq_chain_max_dispatches;
#else
    return 0;
#endif
}

bool iree_hal_torq_native_executable_chain_require(void) {
#if TORQ_OS_LINUX
    return synaptics::io::FLAG_torq_chain_require;
#else
    return false;
#endif
}

bool iree_hal_torq_native_executable_release_npu(
    iree_hal_executable_t* base_value) {
    return get_torq_executable(base_value)->releaseNpu();
}

iree_status_t iree_hal_torq_native_executable_apply_slot_shift(
    iree_hal_executable_t* base_value, uint32_t ordinal, int32_t delta) {
    return get_torq_executable(base_value)->applySlotShift(ordinal, delta);
}

iree_status_t iree_hal_torq_native_executable_restore_slot_shift(
    iree_hal_executable_t* base_value, uint32_t ordinal) {
    return get_torq_executable(base_value)->restoreSlotShift(ordinal);
}

iree_status_t iree_hal_torq_native_executable_ensure_loaded(
    iree_hal_executable_t* base_value) {

    iree_hal_torq_native_executable_t* executable = iree_hal_torq_native_executable_cast(base_value);
    synaptics::TorqExecutable* torq_executable = static_cast<synaptics::TorqExecutable*>(executable->torq_executable);

    return torq_executable->ensureLoaded();
}

iree_status_t iree_hal_torq_native_executable_stitch(
    iree_hal_executable_t* exec_a, uint32_t ordinal_a,
    iree_hal_executable_t* exec_b, uint32_t ordinal_b) {

    synaptics::TorqExecutable* torq_a =
        static_cast<synaptics::TorqExecutable*>(iree_hal_torq_native_executable_cast(exec_a)->torq_executable);
    synaptics::TorqExecutable* torq_b =
        exec_b ? static_cast<synaptics::TorqExecutable*>(iree_hal_torq_native_executable_cast(exec_b)->torq_executable)
               : nullptr;

    return torq_a->stitchCrossDispatch(ordinal_a, torq_b, ordinal_b);
}

iree_status_t iree_hal_torq_native_executable_finish_deferred_outputs(
    iree_hal_executable_t* base_value, uint32_t ordinal,
    iree_hal_executable_dispatch_state_v0_t* dispatch_state) {

    iree_hal_torq_native_executable_t* executable = iree_hal_torq_native_executable_cast(base_value);
    synaptics::TorqExecutable* torq_executable = static_cast<synaptics::TorqExecutable*>(executable->torq_executable);

    return torq_executable->finishDeferredOutputs(ordinal, dispatch_state);
}

iree_status_t iree_hal_torq_native_executable_detach_chained_attachments(
    iree_hal_executable_t* base_value, uint32_t ordinal,
    iree_hal_executable_dispatch_state_v0_t* dispatch_state) {

    iree_hal_torq_native_executable_t* executable = iree_hal_torq_native_executable_cast(base_value);
    synaptics::TorqExecutable* torq_executable = static_cast<synaptics::TorqExecutable*>(executable->torq_executable);

    return torq_executable->detachChainedAttachments(ordinal, dispatch_state);
}

iree_status_t iree_hal_torq_native_executable_attach_chained_outputs(
    iree_hal_executable_t* base_value, uint32_t ordinal,
    iree_hal_executable_dispatch_state_v0_t* dispatch_state) {

    iree_hal_torq_native_executable_t* executable = iree_hal_torq_native_executable_cast(base_value);
    synaptics::TorqExecutable* torq_executable = static_cast<synaptics::TorqExecutable*>(executable->torq_executable);

    return torq_executable->attachChainedOutputBindings(ordinal, dispatch_state);
}

uint32_t iree_hal_torq_native_executable_final_xram(
    iree_hal_executable_t* base_value, uint32_t baked_address) {

    iree_hal_torq_native_executable_t* executable = iree_hal_torq_native_executable_cast(base_value);
    synaptics::TorqExecutable* torq_executable = static_cast<synaptics::TorqExecutable*>(executable->torq_executable);

    return torq_executable->finalXramAddress(baked_address);
}

iree_status_t iree_hal_torq_native_executable_forward_binding(
    iree_hal_executable_t* base_value, uint32_t ordinal, uint32_t binding_vec_pos,
    uint32_t new_base) {

    iree_hal_torq_native_executable_t* executable = iree_hal_torq_native_executable_cast(base_value);
    synaptics::TorqExecutable* torq_executable = static_cast<synaptics::TorqExecutable*>(executable->torq_executable);

    return torq_executable->forwardBinding(ordinal, binding_vec_pos, new_base);
}

bool iree_hal_torq_native_executable_binding_forwarded_base(
    iree_hal_executable_t* base_value, uint32_t ordinal, uint32_t binding_vec_pos,
    uint32_t* out_base) {

    iree_hal_torq_native_executable_t* executable = iree_hal_torq_native_executable_cast(base_value);
    synaptics::TorqExecutable* torq_executable = static_cast<synaptics::TorqExecutable*>(executable->torq_executable);

    return torq_executable->bindingForwardedBase(ordinal, binding_vec_pos, *out_base);
}

namespace {

// 3.12: executable functions are looked up by name at runtime (function IDs).
// The function value is the ordinal of the entry point with that name.
static iree_status_t iree_hal_torq_native_executable_lookup_function_by_name(
    iree_hal_executable_t* base_executable, iree_string_view_t function_name,
    iree_hal_executable_function_t* out_function) {
  uint32_t ordinal = 0;
  IREE_RETURN_IF_ERROR(
      get_torq_executable(base_executable)->lookupEntryPoint(function_name, &ordinal));
  *out_function = iree_hal_executable_function_from_index(ordinal);
  return iree_ok_status();
}

const iree_hal_executable_vtable_t iree_hal_torq_native_executable_vtable = {
    .destroy = iree_hal_torq_native_executable_destroy,
    .lookup_function_by_name =
        iree_hal_torq_native_executable_lookup_function_by_name,
};
}  // namespace
