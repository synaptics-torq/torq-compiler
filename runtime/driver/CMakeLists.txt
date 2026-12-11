# Copyright 2024 Synaptics
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#-------------------------------------------------------------------------------
# TORQ HAL driver
# Enable with: -DIREE_EXTERNAL_HAL_DRIVERS=torq
#-------------------------------------------------------------------------------

iree_add_all_subdirs()

iree_register_external_hal_driver(
  NAME
    torq
  DRIVER_TARGET
    driver::registration
  REGISTER_FN
    iree_hal_torq_driver_module_register
)

set(torq_hdrs
    native_executable.h
    nop_executable_cache.h
    TestVectorWriter.h
    torq_command_buffer.h
    torq_device.h
    torq_driver.h
    torq_event.h
    torq_allocator.h
    torq_profile_scope.h
    TorqExecutable.h
    TorqIO.h
    TorqDump.h
)
set(torq_srcs
    native_executable.cc
    nop_executable_cache.cc
    torq_command_buffer.c
    torq_allocator.c
    torq_device.c
    torq_driver.c
    torq_event.c
    torq_profile_scope.cc
    TorqMemoryMap.cc
    TorqExecutable.cc
    TorqIO.cc
)

if(TORQ_OS_LINUX)
  list(APPEND torq_srcs TestVectorWriter.cc TorqDump.cc)
endif()

if(TORQ_OS_RTOS)
  list(APPEND torq_hdrs TorqExecutableRTOS.h)
  list(APPEND torq_hdrs torq_semaphore_rtos.h)
  list(APPEND torq_srcs TorqExecutableRTOS.cc torq_semaphore_rtos.c)
endif()

set(torq_deps
    iree::base
    iree::base::internal
    iree::base::internal::arena
    iree::base::internal::cpu
    iree::async
    iree::hal
    iree::hal::local
    iree::hal::utils::deferred_command_buffer
    iree::hal::utils::executable_header
    iree::hal::utils::file_transfer
    iree::hal::utils::queue_emulation
    schemas::torq_executable_def_c_fbs
    torq_hw::TorqHw
)
if(TORQ_OS_LINUX)
  list(APPEND torq_deps
    iree::base::internal::flatcc::parsing
    iree::async::util::proactor_pool
    iree::hal::drivers::local_task::task_driver
    iree::hal::local::executable_environment
    iree::tooling::numpy_io
    iree::io::stream)
endif()

set(torq_defs
    TORQ_OS_LINUX=$<BOOL:${TORQ_OS_LINUX}>
    TORQ_OS_RTOS=$<BOOL:${TORQ_OS_RTOS}>
)

if(DEFINED IREE_FILE_IO_ENABLE)
  if(IREE_FILE_IO_ENABLE)
    list(APPEND torq_defs "IREE_FILE_IO_ENABLE=1")
  else()
    list(APPEND torq_defs "IREE_FILE_IO_ENABLE=0")
  endif()
endif()

if(DEFINED TORQ_ENABLE_DEBUG_LOG)
  list(APPEND torq_defs TORQ_ENABLE_DEBUG_LOG=$<BOOL:${TORQ_ENABLE_DEBUG_LOG}>)
endif()

iree_cc_library(
  NAME
    torq
  HDRS
    ${torq_hdrs}
  INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${TORQ_HW_DIR}
    ${TORQ_SIMULATOR_INC_DIR}
    ${AWS_FPGA_INC_DIR}
  SRCS
    ${torq_srcs}
  DEPS
    ${torq_deps}
  DEFINES
    ${torq_defs}
  PUBLIC
)
