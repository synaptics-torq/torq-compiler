// Copyright 2026 Synaptics
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TorqDeviceBufferAPI.h"

#include <cstring>

#include <zephyr/cache.h>
#include <zephyr/dt-bindings/memory-attr/memory-attr-sr2xx.h>
#include <zephyr/mem_mgmt/mem_attr_heap.h>

constexpr size_t kHeapAlignment = 4096;

extern "C" {

iree_status_t torq_hw_dma_heap_node_acquire(void) { return iree_ok_status(); }

void torq_hw_dma_heap_node_release(void) {}

iree_status_t torq_hw_device_buffer_allocate(
    torq_hw_device_buffer_mode_t mode, size_t size, torq_hw_device_buffer_t *out_buffer
) {
    if (!out_buffer) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "out_buffer must be non-null");
    }
    uint32_t attr = 0;
    switch (mode) {
    case TORQ_HW_DEVICE_BUFFER_MODE_RTOS_CACHED:
        attr = DT_MEM_SW_APSRAM | DT_MEM_SW_CACHED;
        break;
    default:
        return iree_make_status(
            IREE_STATUS_UNIMPLEMENTED, "device buffer mode %d not supported on RTOS", (int)mode);
    }

    memset(out_buffer, 0, sizeof(*out_buffer));
    out_buffer->handle = TORQ_HW_INVALID_FD;

    const size_t requested_size = size;
    size_t alloc_size = size ? size : 1;
    if (alloc_size > SIZE_MAX - (kHeapAlignment - 1)) {
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "device buffer size overflow");
    }
    const size_t aligned_size = (alloc_size + kHeapAlignment - 1) & ~(kHeapAlignment - 1);

    void *ptr = mem_attr_heap_aligned_alloc(attr, kHeapAlignment, aligned_size);
    if (!ptr) {
        return iree_make_status(
            IREE_STATUS_RESOURCE_EXHAUSTED, "failed to allocate APSRAM device buffer");
    }

    out_buffer->mapped = ptr;
    out_buffer->requestedSize = requested_size;
    out_buffer->allocatedSize = aligned_size;
    out_buffer->mode = mode;
    out_buffer->hostCached = (mode == TORQ_HW_DEVICE_BUFFER_MODE_RTOS_CACHED);
    return iree_ok_status();
}

static iree_status_t torq_hw_device_buffer_validate_range(
    const torq_hw_device_buffer_t *buffer, size_t offset, size_t length
) {
    if (!buffer || !buffer->mapped) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "buffer must be mapped");
    }
    if (offset > buffer->requestedSize || length > buffer->requestedSize - offset) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "buffer range is out of bounds");
    }
    return iree_ok_status();
}

iree_status_t torq_hw_device_buffer_invalidate_range(
    torq_hw_device_buffer_t *buffer, size_t offset, size_t length
) {
    IREE_RETURN_IF_ERROR(torq_hw_device_buffer_validate_range(buffer, offset, length));
    int rc = sys_cache_data_invd_range(static_cast<uint8_t *>(buffer->mapped) + offset, length);
    if (rc != 0) {
        return iree_make_status(IREE_STATUS_INTERNAL, "data cache invalidate failed: %d", rc);
    }
    return iree_ok_status();
}

iree_status_t torq_hw_device_buffer_flush_range(
    torq_hw_device_buffer_t *buffer, size_t offset, size_t length
) {
    IREE_RETURN_IF_ERROR(torq_hw_device_buffer_validate_range(buffer, offset, length));
    int rc = sys_cache_data_flush_range(static_cast<uint8_t *>(buffer->mapped) + offset, length);
    if (rc != 0) {
        return iree_make_status(IREE_STATUS_INTERNAL, "data cache flush failed: %d", rc);
    }
    return iree_ok_status();
}

iree_status_t torq_hw_device_buffer_free(torq_hw_device_buffer_t *buffer) {
    if (!buffer) {
        return iree_ok_status();
    }
    if (buffer->mapped) {
        mem_attr_heap_free(buffer->mapped);
    }
    *buffer = {};
    buffer->handle = TORQ_HW_INVALID_FD;
    return iree_ok_status();
}

} // extern "C"
