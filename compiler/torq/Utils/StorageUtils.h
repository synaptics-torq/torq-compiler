// Copyright 2024 Synaptics Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cstdint>

namespace mlir::syna {

/// Returns the storage width of one element in bits. Torq packs i2 and i4
/// at their original widths and rounds other widths up to a whole byte.
/// TODO: pack i1 at 1 bit per element; this regresses for now because the
/// lowerings and kernels expect each i1 element to occupy one byte.
int64_t getStorageBitWidth(int64_t elementBitWidth);

/// Returns the bytes needed to store elementCount elements of the given
/// element bit width, packed as in getStorageBitWidth() and rounded up to a
/// whole byte.
int64_t getStorageSizeBytes(int64_t elementCount, int64_t elementBitWidth);

} // namespace mlir::syna
