// Copyright 2026 Synaptics
// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq_semaphore_rtos.h"

#include "iree/async/proactor.h"
#include "iree/async/semaphore.h"

typedef struct iree_hal_torq_semaphore_t {
  iree_async_semaphore_t async;
  iree_allocator_t host_allocator;
} iree_hal_torq_semaphore_t;

// IREE asserts a non-NULL proactor on semaphore init, and Zephyr builds do not
// define NDEBUG. This stand-in only rejects fence import/export, which the
// RTOS semaphore does not support.
static iree_status_t iree_hal_torq_rtos_import_fence(
    iree_async_proactor_t* proactor, iree_async_primitive_t fence,
    iree_async_semaphore_t* semaphore, uint64_t signal_value) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "RTOS semaphores cannot import fences");
}

static iree_status_t iree_hal_torq_rtos_export_fence(
    iree_async_proactor_t* proactor, iree_async_semaphore_t* semaphore,
    uint64_t wait_value, iree_async_primitive_t* out_fence) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "RTOS semaphores cannot export fences");
}

static const iree_async_proactor_vtable_t iree_hal_torq_rtos_vtable = {
    .import_fence = iree_hal_torq_rtos_import_fence,
    .export_fence = iree_hal_torq_rtos_export_fence,
};

static iree_async_proactor_t iree_hal_torq_rtos_proactor = {
    .vtable = &iree_hal_torq_rtos_vtable,
};

static void iree_hal_torq_semaphore_destroy(
    iree_async_semaphore_t* base_semaphore) {
  iree_hal_torq_semaphore_t* semaphore =
      (iree_hal_torq_semaphore_t*)base_semaphore;
  iree_allocator_t host_allocator = semaphore->host_allocator;
  iree_async_semaphore_deinitialize(base_semaphore);
  iree_allocator_free(host_allocator, semaphore);
}

static uint64_t iree_hal_torq_semaphore_query(
    iree_async_semaphore_t* semaphore) {
  iree_status_t failure = (iree_status_t)iree_atomic_load(
      &semaphore->failure_status, iree_memory_order_acquire);
  if (!iree_status_is_ok(failure)) {
    return iree_hal_status_as_semaphore_failure(failure);
  }
  return (uint64_t)iree_atomic_load(&semaphore->timeline_value,
                                    iree_memory_order_acquire);
}

static iree_status_t iree_hal_torq_semaphore_signal(
    iree_async_semaphore_t* semaphore, uint64_t value,
    const iree_async_frontier_t* frontier) {
  IREE_RETURN_IF_ERROR(
      iree_async_semaphore_advance_timeline(semaphore, value, frontier));
  iree_async_semaphore_dispatch_timepoints(semaphore, value);
  return iree_ok_status();
}

static iree_status_t iree_hal_torq_semaphore_wait(
    iree_hal_semaphore_t* base_semaphore, uint64_t value,
    iree_timeout_t timeout, iree_async_wait_flags_t flags) {
  iree_hal_torq_semaphore_t* semaphore =
      (iree_hal_torq_semaphore_t*)base_semaphore;
  iree_async_semaphore_t* async_semaphore = &semaphore->async;
  return iree_async_semaphore_multi_wait(IREE_ASYNC_WAIT_MODE_ALL,
                                         &async_semaphore, &value, 1, timeout,
                                         flags, semaphore->host_allocator);
}

static iree_status_t iree_hal_torq_semaphore_import_timepoint(
    iree_hal_semaphore_t* semaphore, uint64_t value,
    iree_hal_queue_affinity_t queue_affinity,
    iree_hal_external_timepoint_t external_timepoint) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "RTOS semaphore timepoint import is not supported");
}

static iree_status_t iree_hal_torq_semaphore_export_timepoint(
    iree_hal_semaphore_t* semaphore, uint64_t value,
    iree_hal_queue_affinity_t queue_affinity,
    iree_hal_external_timepoint_type_t requested_type,
    iree_hal_external_timepoint_flags_t requested_flags,
    iree_hal_external_timepoint_t* out_external_timepoint) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "RTOS semaphore timepoint export is not supported");
}

static const iree_hal_semaphore_vtable_t iree_hal_torq_semaphore_vtable = {
    .async =
        {
            .destroy = iree_hal_torq_semaphore_destroy,
            .query = iree_hal_torq_semaphore_query,
            .signal = iree_hal_torq_semaphore_signal,
        },
    .wait = iree_hal_torq_semaphore_wait,
    .import_timepoint = iree_hal_torq_semaphore_import_timepoint,
    .export_timepoint = iree_hal_torq_semaphore_export_timepoint,
};

iree_status_t iree_hal_torq_rtos_semaphore_create(
    uint64_t initial_value, iree_allocator_t host_allocator,
    iree_hal_semaphore_t** out_semaphore) {
  IREE_ASSERT_ARGUMENT(out_semaphore);
  *out_semaphore = NULL;
  iree_host_size_t frontier_offset = 0, total_size = 0;
  IREE_RETURN_IF_ERROR(iree_async_semaphore_layout(
      sizeof(iree_hal_torq_semaphore_t), 0, &frontier_offset, &total_size));
  iree_hal_torq_semaphore_t* semaphore = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total_size, (void**)&semaphore));
  iree_async_semaphore_initialize(
      &iree_hal_torq_semaphore_vtable.async, &iree_hal_torq_rtos_proactor,
      initial_value, frontier_offset, 0, &semaphore->async);
  semaphore->host_allocator = host_allocator;
  *out_semaphore = iree_hal_semaphore_cast(&semaphore->async);
  return iree_ok_status();
}
