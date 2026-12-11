// Copyright 2026 Synaptics Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TorqExecutableRTOS.h"

extern "C" __attribute__((weak)) iree_hal_executable_dispatch_v0_t
torq_resolve_static_host_function(const char*, const char*) {
  // Weak default: applications override it with a strong definition.
  return nullptr;
}

namespace synaptics {

iree_status_t TorqExecutableRTOS::loadHostCode() {
  if (hasEntryPointHostCode()) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "executable has host code, which RTOS cannot load; host functions "
        "must come from torq_resolve_static_host_function");
  }
  return iree_ok_status();
}

iree_status_t TorqExecutableRTOS::resolveHostFunction(const char* functionName,
                                                      void** hostFunction) {
  *hostFunction = reinterpret_cast<void*>(torq_resolve_static_host_function(
      executableName().c_str(), functionName));
  if (!*hostFunction) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "Failed to find host function %s", functionName);
  }
  return iree_ok_status();
}

}  // namespace synaptics
