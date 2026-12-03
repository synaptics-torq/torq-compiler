/*
 * Copyright 2026 Synaptics
 *
 * Licensed under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

/* macOS host shim, force-included: keep Darwin's uuid_t for its own headers, and let
 * file2alias.c define the kernel's uuid_t under another name. */
#include <unistd.h>
#define uuid_t kernel_uuid_t
