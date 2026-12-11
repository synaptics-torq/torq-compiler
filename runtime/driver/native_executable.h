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

#include "torq_executable_def_reader.h"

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

// entry-point bindings/actions by ordinal (version 4 entry point tables; a
// legacy image has exactly one entry point)
iree_hal_torq_Binding_vec_t iree_hal_torq_native_executable_bindings(
    iree_hal_executable_t* base_value, uint32_t ordinal);
iree_hal_torq_HostAction_vec_t iree_hal_torq_native_executable_actions(
    iree_hal_executable_t* base_value, uint32_t ordinal);

// cross-dispatch chaining support for the deferred command buffer.
typedef struct iree_hal_torq_xdisp_info_t {
  // predecessor (A) side; valid when has_tail
  uint32_t has_tail;
  uint32_t wait_action_index;  // A's final WaitNSS (skipped when stitched)
  uint32_t pure_after_wait;    // no hardware-touching actions after it
  uint32_t free_slot;          // baked LRAM base of A's free slot
  uint32_t preload_bytes;      // A's tail DMA length
  // successor (B) side; valid when has_head
  uint32_t has_head;
  uint32_t head_copy_action;   // first-block HostCopy action index
  uint32_t head_start_action;  // first StartNSS action index
  uint32_t entry_slot;         // baked entry of B's first program
  uint32_t block_bytes;        // first-block load size
} iree_hal_torq_xdisp_info_t;

iree_status_t iree_hal_torq_native_executable_xdisp_info(
    iree_hal_executable_t* executable, uint32_t ordinal,
    iree_hal_torq_xdisp_info_t* out_info);

// true when a dispatch of this executable needs the NPU network acquired
bool iree_hal_torq_native_executable_needs_npu_network(
    iree_hal_executable_t* executable);

// value of --torq_chain_max_dispatches (0 = no cap; 1 disables chaining)
int32_t iree_hal_torq_native_executable_chain_max_dispatches(void);

// true when --torq_chain_require is set: a submission whose command buffer
// chains no dispatch boundary fails
bool iree_hal_torq_native_executable_chain_require(void);

// best-effort release of the NPU network lease this executable's context
// holds; false when nothing was acquired
bool iree_hal_torq_native_executable_release_npu(
    iree_hal_executable_t* executable);

// shift this entry point's descriptor words by one NSS slot so it runs from
// the predecessor's free slot; restored by the command buffer at done
iree_status_t iree_hal_torq_native_executable_apply_slot_shift(
    iree_hal_executable_t* executable, uint32_t ordinal, int32_t delta);
iree_status_t iree_hal_torq_native_executable_restore_slot_shift(
    iree_hal_executable_t* executable, uint32_t ordinal);

// run any deferred load path so the loaded image can be stitched (a no-op
// while loading is eager at executable creation)
iree_status_t iree_hal_torq_native_executable_ensure_loaded(
    iree_hal_executable_t* executable);

// stitch exec_a's ordinal_a chain tail to exec_b's ordinal_b
// (exec_b NULL restores the terminator)
iree_status_t iree_hal_torq_native_executable_stitch(
    iree_hal_executable_t* exec_a, uint32_t ordinal_a,
    iree_hal_executable_t* exec_b, uint32_t ordinal_b);

// finish the deferred output sync of a mid-chain dispatch after the chain's
// final engine halt
iree_status_t iree_hal_torq_native_executable_finish_deferred_outputs(
    iree_hal_executable_t* executable, uint32_t ordinal,
    iree_hal_executable_dispatch_state_v0_t* dispatch_state);

// detach any attachments a chain setup or deferred output left behind (error
// path); a no-op when nothing is marked
iree_status_t iree_hal_torq_native_executable_detach_chained_attachments(
    iree_hal_executable_t* executable, uint32_t ordinal,
    iree_hal_executable_dispatch_state_v0_t* dispatch_state);

// attach a chained successor's writable bindings at chain setup (its
// writeInputs is skipped by the chain, so its outputs would otherwise have
// no backing pages when the engine reaches them)
iree_status_t iree_hal_torq_native_executable_attach_chained_outputs(
    iree_hal_executable_t* executable, uint32_t ordinal,
    iree_hal_executable_dispatch_state_v0_t* dispatch_state);

// baked -> final XRAM translation (for forwarding address computation)
uint32_t iree_hal_torq_native_executable_final_xram(
    iree_hal_executable_t* executable, uint32_t baked_address);

// re-point every patched word of binding[vec_pos] to a new base address
// (cross-dispatch input forwarding); the binding's own final address restores
iree_status_t iree_hal_torq_native_executable_forward_binding(
    iree_hal_executable_t* executable, uint32_t ordinal, uint32_t binding_vec_pos,
    uint32_t new_base);

// current forwarded base of binding[vec_pos]; false = not forwarded
bool iree_hal_torq_native_executable_binding_forwarded_base(
    iree_hal_executable_t* executable, uint32_t ordinal, uint32_t binding_vec_pos,
    uint32_t* out_base);

iree_hal_torq_native_executable_t* iree_hal_torq_native_executable_cast(
    iree_hal_executable_t* base_value);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus
