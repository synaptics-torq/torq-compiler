// Copyright 2024 Synaptics
// Copyright 2019 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "iree/base/api.h"
#include "iree/hal/api.h"

#include "iree/hal/local/executable_library.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus


typedef struct iree_hal_torq_native_executable_t {
  iree_hal_resource_t resource;
  iree_allocator_t allocator;
  iree_hal_device_t *device;
  iree_host_size_t entry_point_count;
  
  uint32_t* constants;

  // binary data the executable flat buffer
  void *program;

  iree_allocator_t program_allocator;

  // the torq executable associated with this executable
  void *torq_executable;

} iree_hal_torq_native_executable_t;

typedef struct iree_hal_torq_source_location_t {
  iree_string_view_t file_name;
  int line;
  iree_string_view_t func_name;
} iree_hal_torq_source_location_t;

iree_status_t iree_hal_torq_native_executable_create(
    iree_hal_device_t* device,
    iree_allocator_t allocator,
    const iree_hal_executable_params_t* executable_params,
    iree_hal_executable_t** out_executable);

void iree_hal_torq_native_executable_entry_point_source_location(
    iree_hal_executable_t* executable, iree_host_size_t entry_ordinal,
    iree_hal_torq_source_location_t* out_source_location);

iree_status_t iree_hal_torq_native_executable_infer_format(
    iree_const_byte_span_t executable_data,
    iree_host_size_t executable_format_capacity, char* executable_format,
    iree_host_size_t* out_inferred_size);

// Checks the bindings and constants of a dispatch of the entry point with
// the given export ordinal, before any buffer is mapped.
iree_status_t iree_hal_torq_native_executable_validate_dispatch(
    iree_hal_executable_t* base_value, uint32_t ordinal,
    iree_hal_buffer_ref_list_t bindings, iree_host_size_t constant_count);

// Returns true if the binding with this id of the entry point can be
// attached at this buffer offset instead of being copied.
bool iree_hal_torq_native_executable_is_zero_copy_binding(
    iree_hal_executable_t* base_value, uint32_t ordinal,
    iree_host_size_t binding_id, iree_device_size_t effective_offset);

iree_status_t iree_hal_torq_native_executable_run(
    iree_hal_executable_t* base_value, uint32_t ordinal,
    iree_hal_executable_dispatch_state_v0_t* dispatch_state);

iree_hal_torq_native_executable_t* iree_hal_torq_native_executable_cast(
    iree_hal_executable_t* base_value);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus
