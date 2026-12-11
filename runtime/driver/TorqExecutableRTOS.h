// Copyright 2026 Synaptics Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "TorqExecutable.h"

extern "C" {

// Returns the host function named `function_name` of the executable named
// `executable_name`, or null if the application does not provide it. The
// runtime fails to load the executable when this returns null. The default
// definition is weak, so the application supplies a strong definition.
iree_hal_executable_dispatch_v0_t torq_resolve_static_host_function(
    const char* executable_name, const char* function_name);

}  // extern "C"

namespace synaptics {

class TorqExecutableRTOS : public TorqExecutable {
 public:
  using TorqExecutable::TorqExecutable;

 protected:
  iree_status_t loadHostCode() override;
  iree_status_t resolveHostFunction(const char* functionName,
                                    void** hostFunction) override;
};

}  // namespace synaptics
