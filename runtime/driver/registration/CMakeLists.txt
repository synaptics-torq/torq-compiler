# Copyright 2023 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set(torq_registration_deps
    iree::base
    iree::hal
    iree::hal::utils::caching_allocator
    driver::torq
)
if(TORQ_OS_LINUX)
  list(APPEND torq_registration_deps
    iree::hal::local::loaders::registration
    iree::hal::local::plugins::registration)
endif()

iree_cc_library(
  NAME
    registration
  HDRS
    "driver_module.h"
  SRCS
    "driver_module.c"
  DEPS
    ${torq_registration_deps}
  DEFINES
    "IREE_HAVE_HAL_TORQ_DRIVER_MODULE=1"
  PUBLIC
)
