# Copyright 2024 Synaptics
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#-------------------------------------------------------------------------------
# TORQ HAL driver
# Enable with: -DIREE_EXTERNAL_HAL_DRIVERS=torq
#-------------------------------------------------------------------------------

set(torq_deps iree::base::internal)
set(torq_srcs src/TorqUtils.cpp src/TorqHw.cpp src/TorqEventLog.cpp)
if(TORQ_OS_RTOS)
  list(APPEND torq_srcs src/TorqDeviceBufferAPI_rtos.cpp)
else()
  list(APPEND torq_srcs src/TorqDeviceBufferAPI.cpp)
endif()

set(torq_defs
    TORQ_OS_LINUX=$<BOOL:${TORQ_OS_LINUX}>
    TORQ_OS_RTOS=$<BOOL:${TORQ_OS_RTOS}>
)

if(TORQ_OS_LINUX AND DEFINED IREE_FILE_IO_ENABLE)
  list(APPEND torq_defs IREE_FILE_IO_ENABLE=$<BOOL:${IREE_FILE_IO_ENABLE}>)
endif()

if(DEFINED TORQ_ENABLE_DEBUG_LOG)
  list(APPEND torq_defs TORQ_ENABLE_DEBUG_LOG=$<BOOL:${TORQ_ENABLE_DEBUG_LOG}>)
endif()
if(TORQ_OS_RTOS)
  list(APPEND torq_deps "$<BUILD_LOCAL_INTERFACE:zephyr_interface>")
endif()

set(include_dirs
    ${TORQ_HW_DIR}
    ${CMAKE_CURRENT_LIST_DIR}/inc
    ${TORQ_HW_DIR}/reg
    ${TORQ_HW_DIR}/ct
    ${TORQ_HW_DIR}/css_sw/common
)

if (TORQ_ENABLE_SIMULATOR)
  set(TORQ_MPACT_SIMULATOR_LIB
    ${IREE_TORQ_SOURCE_DIR}/third_party/coralnpu-mpact/${CMAKE_HOST_SYSTEM_PROCESSOR}-${CMAKE_HOST_SYSTEM_NAME}/libcoralnpu_simulator_mpact.so
      CACHE FILEPATH "Path to the mpact simulator shared library")

  set(TORQ_MPACT_SIMULATOR_INC_DIR
    ${IREE_TORQ_SOURCE_DIR}/third_party/coralnpu-mpact/${CMAKE_HOST_SYSTEM_PROCESSOR}-${CMAKE_HOST_SYSTEM_NAME}/
      CACHE PATH "Path to the mpact simulator include directory")

  if(EXISTS ${TORQ_MPACT_SIMULATOR_LIB} AND EXISTS ${TORQ_MPACT_SIMULATOR_INC_DIR})

    list(APPEND torq_defs "ENABLE_SIMULATOR=1")
    list(APPEND torq_srcs
        src/TorqSimulator.h
        src/TorqSimulator.cpp
        src/TorqHw.cpp
    )
    list(APPEND torq_deps iree::hal::local::executable_library)

    # Note: that doesn´t work for some obscure EXPORT problem
    # target_link_libraries(torq_hw_TorqHw PRIVATE torq_cm)
    # so we need to add the include directories and the library manually instead
    list(APPEND include_dirs ${TORQ_SIMULATOR_INC_DIR})
    list(APPEND torq_deps ${TORQ_SIMULATOR_LIB})

    message(STATUS "Using mpact simulator library: ${TORQ_MPACT_SIMULATOR_LIB}")
    list(APPEND include_dirs ${TORQ_MPACT_SIMULATOR_INC_DIR})
    list(APPEND torq_srcs src/MpactCSSSimulation.cpp)
    list(APPEND torq_deps ${TORQ_MPACT_SIMULATOR_LIB})

  else()
    message(WARNING "mpact simulator library or include directory not found. mpact simulation will be disabled.")
  endif()
endif()

if(TORQ_HW_DEBUG)
  list(APPEND torq_defs "TORQ_HW_DEBUG=1")
endif()

if(TORQ_ENABLE_AWS_FPGA)

    list(APPEND torq_deps aws_fpga_mgmt)

    list(APPEND torq_srcs src/TorqAwsFpga.cpp src/TorqAwsFpga.h)
    list(APPEND torq_defs "ENABLE_AWS_FPGA=1")
endif()

if(TORQ_ENABLE_SOC_FPGA)
    list(APPEND torq_srcs src/TorqSoCFpga.cpp src/TorqSoCFpga.h)
    list(APPEND torq_defs "ENABLE_SOC_FPGA=1")
endif()

if(TORQ_ENABLE_ASTRA_MACHINA)
    list(APPEND torq_defs "ENABLE_ASTRA_MACHINA=1")
    list(APPEND torq_srcs src/TorqAstraMachina.h)
    if(TORQ_OS_RTOS)
        list(APPEND torq_srcs src/TorqAstraMachinaRTOS.cpp src/TorqAstraMachinaRTOS.h)
        list(APPEND include_dirs "${TORQ_SRSDK_ROOT}/soc/SR220/common/include")
    else()
        list(APPEND torq_srcs src/TorqAstraMachinaLinux.cpp src/TorqAstraMachinaLinux.h)
        list(APPEND include_dirs ${CMAKE_CURRENT_LIST_DIR}/hal/SL2610/inc)
        add_subdirectory(hal/SL2610)
    endif()
endif()

if(TORQ_ENABLE_AWS_FPGA)
    list(APPEND include_dirs ${AWS_FPGA_INC_DIR})
endif()

iree_cc_library(
  NAME
    TorqHw
  HDRS
    inc/TorqCssFaults.h
    inc/TorqHw.h
    inc/TorqDeviceBufferAPI.h
    inc/TorqUtils.h
  INCLUDES
    ${include_dirs}
  SRCS
    ${torq_srcs}
  DEPS
    ${torq_deps}
  DEFINES
    ${torq_defs}
  PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}/inc
)

if(TORQ_OS_RTOS)
  add_dependencies(torq_hw_TorqHw.objects zephyr_generated_headers)
endif()
