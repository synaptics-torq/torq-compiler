// Copyright 2026 Synaptics Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "iree/hal/api.h"

// C bridge to the C++ synaptics::TorqMemoryMap class, so that torq_device.c
// can own the per-device memory map without including C++ headers. In C++
// TorqMemoryMapC is the class itself; in C it is an opaque struct.

#ifdef __cplusplus
namespace synaptics {
class TorqMemoryMap;
}
typedef synaptics::TorqMemoryMap TorqMemoryMapC;
extern "C" {
#else
typedef struct TorqMemoryMapC TorqMemoryMapC;
#endif  // __cplusplus

// Creates the memory map for a device. The map is always created; version 2
// executables simply never use it and keep the per-executable address space.
TorqMemoryMapC* torq_memory_map_create(iree_hal_device_t* device);

void torq_memory_map_destroy(TorqMemoryMapC* memoryMap);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus
