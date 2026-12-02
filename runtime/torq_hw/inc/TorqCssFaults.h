// Copyright 2026 Synaptics
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

// Special CSS mailbox 0 status and fault codes shared by CSS firmware,
// TorqHw, and the Mpact simulator. Keep the Linux kernel driver copy in
// runtime/torq_hw/hal/SL2610/src/torq_core_linux.c in sync with these values.
#define TORQ_CSS_FAULT_CDMA_ERR 0xFFFFFFFCU
#define TORQ_CSS_FAULT_CDMA_ADDR 0xFFFFFFFDU
#define TORQ_CSS_FAULT_STACK_OVERFLOW 0xFFFFFFFEU
#define TORQ_CSS_STATUS_OK 0xFFFFFFFFU
