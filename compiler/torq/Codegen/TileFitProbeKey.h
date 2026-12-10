// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/ArrayRef.h"

#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::syna::torq {

// A key that is equal for two tile-fit probe modules when the probe gives them the same answer:
// TileAndFuse reuses the answer of an earlier probe with the same key (and the same `settings`,
// the probe options that are not in the module). Two modules get the same key when they have the
// same ops, operand wiring, types and attributes, constants included (compared by attribute
// identity), up to the names of the module and its functions, the locations and the numbering of
// the fuse groups (kept in order). nullopt for a module of more than `maxOps` ops, where the key
// would cost more than a hit is likely to save.
std::optional<std::pair<uint64_t, uint64_t>>
getTileFitProbeKey(ModuleOp moduleOp, llvm::ArrayRef<int64_t> settings, int64_t maxOps);

} // namespace mlir::syna::torq
