// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

#include <memory>

namespace mlir::syna::torq {

std::unique_ptr<InterfacePass<FunctionOpInterface>> createOptimizeTosaForTorqPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createEliminateInputQuantizePrefixPass();

void registerTosaForTorqPasses();

} // namespace mlir::syna::torq
