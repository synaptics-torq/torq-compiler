# Cross-compiles for the Astra SL boards (aarch64 Linux, Yocto Poky) with clang and lld, against the
# target sysroot of the Astra SDK packaged by scripts/setup_astra_sysroot.sh. Unlike the Poky SDK
# toolchain, it runs on any host clang runs on, macOS included.
#
#   -DASTRA_SYSROOT=<dir>   the unpacked package (required)
#   -DLLVM_BIN_DIR=<dir>    where clang, clang++ and ld.lld are (default: found in PATH; on macOS,
#                           Homebrew's llvm and lld)

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

# try_compile projects get the toolchain file again, but not the cache
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ASTRA_SYSROOT LLVM_BIN_DIR)

if(NOT ASTRA_SYSROOT OR NOT EXISTS "${ASTRA_SYSROOT}/usr/include/stdio.h")
  message(FATAL_ERROR "Set ASTRA_SYSROOT to the unpacked astra-sysroot.tgz "
                      "(scripts/setup_astra_sysroot.sh)")
endif()

if(NOT LLVM_BIN_DIR)
  find_program(_ASTRA_CLANG clang HINTS /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin)
  if(NOT _ASTRA_CLANG)
    message(FATAL_ERROR "clang not found: install LLVM or set LLVM_BIN_DIR")
  endif()
  get_filename_component(LLVM_BIN_DIR "${_ASTRA_CLANG}" DIRECTORY)
endif()

find_program(_ASTRA_LLD ld.lld HINTS "${LLVM_BIN_DIR}" /opt/homebrew/opt/lld/bin /usr/local/opt/lld/bin)
if(NOT _ASTRA_LLD)
  message(FATAL_ERROR "ld.lld not found: install lld")
endif()

set(_ASTRA_TARGET aarch64-poky-linux)
set(CMAKE_SYSROOT "${ASTRA_SYSROOT}")

# Poky keeps GCC's files (startup files, libgcc) in usr/lib/<target>/<version> rather than in
# usr/lib/gcc/<target>/<version>, so clang must be told where they and the libstdc++ headers are
file(GLOB _ASTRA_GCC_DIRS LIST_DIRECTORIES true "${ASTRA_SYSROOT}/usr/lib/${_ASTRA_TARGET}/*")
list(LENGTH _ASTRA_GCC_DIRS _ASTRA_GCC_COUNT)
if(NOT _ASTRA_GCC_COUNT EQUAL 1)
  message(FATAL_ERROR "Expected one GCC version in ${ASTRA_SYSROOT}/usr/lib/${_ASTRA_TARGET}")
endif()
get_filename_component(_ASTRA_GCC_VERSION "${_ASTRA_GCC_DIRS}" NAME)
set(_ASTRA_CXX_INCLUDE "${ASTRA_SYSROOT}/usr/include/c++/${_ASTRA_GCC_VERSION}")
set(_ASTRA_FLAGS "-mcpu=cortex-a55 --gcc-install-dir=${_ASTRA_GCC_DIRS}")
set(CMAKE_C_COMPILER "${LLVM_BIN_DIR}/clang")
set(CMAKE_CXX_COMPILER "${LLVM_BIN_DIR}/clang++")
set(CMAKE_C_COMPILER_TARGET ${_ASTRA_TARGET})
set(CMAKE_CXX_COMPILER_TARGET ${_ASTRA_TARGET})
set(CMAKE_ASM_COMPILER_TARGET ${_ASTRA_TARGET})
set(CMAKE_C_FLAGS_INIT "${_ASTRA_FLAGS}")
set(CMAKE_CXX_FLAGS_INIT "${_ASTRA_FLAGS} -stdlib++-isystem ${_ASTRA_CXX_INCLUDE} -stdlib++-isystem ${_ASTRA_CXX_INCLUDE}/${_ASTRA_TARGET}")
set(CMAKE_ASM_FLAGS_INIT "${_ASTRA_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-fuse-ld=${_ASTRA_LLD}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=${_ASTRA_LLD}")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "-fuse-ld=${_ASTRA_LLD}")

set(CMAKE_FIND_ROOT_PATH "${ASTRA_SYSROOT}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
