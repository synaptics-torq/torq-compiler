// Copyright 2026 Synaptics
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TorqIO.h"
#include "torq_hw/inc/TorqHw.h"

#if TORQ_OS_RTOS
#include <zephyr/kernel.h>
#endif

#if IREE_FILE_IO_ENABLE
#include "iree/base/tooling/flags.h"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <system_error>
#include <unistd.h>
#include <dlfcn.h>
#endif  // IREE_FILE_IO_ENABLE

namespace synaptics {
namespace io {

#if IREE_FILE_IO_ENABLE

const char* FLAG_torq_hw_type      = DEF_HW_TYPE;
bool        FLAG_torq_step_by_step = false;
const char* FLAG_torq_fill_memory  = "";
bool        FLAG_torq_explicit_dmabuf_sync = false;
bool        FLAG_torq_enable_css_logs = false;
bool        FLAG_torq_skip_hardware_compatibility_check = false;
int         FLAG_torq_rebase       = 0;
int         FLAG_torq_chain_max_dispatches = 0;
bool        FLAG_torq_chain_require = false;

#if IREE_FLAGS_ENABLE_CLI == 1
IREE_STATIC_INITIALIZER(iree_flag_register_torq_hw_type) {
  iree_flag_register(__FILE__, __LINE__, IREE_FLAG_TYPE_string,
                     (void*)&FLAG_torq_hw_type, NULL, NULL,
                     iree_make_cstring_view("torq_hw_type"),
                     iree_make_cstring_view("Hardware type [sim, aws_fpga, soc_fpga, astra_machina]"));
}
IREE_STATIC_INITIALIZER(iree_flag_register_torq_step_by_step) {
  iree_flag_register(__FILE__, __LINE__, IREE_FLAG_TYPE_bool,
                     (void*)&FLAG_torq_step_by_step, NULL, NULL,
                     iree_make_cstring_view("torq_step_by_step"),
                     iree_make_cstring_view("Enable step-by-step NPU debug mode"));
}
IREE_STATIC_INITIALIZER(iree_flag_register_torq_fill_memory) {
  iree_flag_register(__FILE__, __LINE__, IREE_FLAG_TYPE_string,
                     (void*)&FLAG_torq_fill_memory, NULL, NULL,
                     iree_make_cstring_view("torq_fill_memory"),
                     iree_make_cstring_view("Fill LRAM and XRAM with this byte value before execution, e.g. 0, "
                                            "or 0xff (NaN in bf16 and f32) to find reads of memory that no task writes"));
}
IREE_STATIC_INITIALIZER(iree_flag_register_torq_explicit_dmabuf_sync) {
  iree_flag_register(__FILE__, __LINE__, IREE_FLAG_TYPE_bool,
                     (void*)&FLAG_torq_explicit_dmabuf_sync, NULL, NULL,
                     iree_make_cstring_view("torq_explicit_dmabuf_sync"),
                     iree_make_cstring_view("Explicitly sync cached zero-copy DMA-BUF bindings in userspace instead of relying on kernel attach/detach"));
}
IREE_STATIC_INITIALIZER(iree_flag_register_torq_enable_css_logs) {
  iree_flag_register(__FILE__, __LINE__, IREE_FLAG_TYPE_bool,
                     (void*)&FLAG_torq_enable_css_logs, NULL, NULL,
                     iree_make_cstring_view("torq_enable_css_logs"),
                     iree_make_cstring_view("Enable reading of CSS logs"));
}
IREE_STATIC_INITIALIZER(iree_flag_register_torq_skip_hardware_compatibility_check) {
  iree_flag_register(__FILE__, __LINE__, IREE_FLAG_TYPE_bool,
                     (void*)&FLAG_torq_skip_hardware_compatibility_check, NULL, NULL,
                     iree_make_cstring_view("torq_skip_hardware_compatibility_check"),
                     iree_make_cstring_view("Skip hardware compatibility check"));
}

IREE_STATIC_INITIALIZER(iree_flag_register_torq_rebase) {
  iree_flag_register(__FILE__, __LINE__, IREE_FLAG_TYPE_int32_t,
                     (void*)&FLAG_torq_rebase, NULL, NULL,
                     iree_make_cstring_view("torq_rebase"),
                     iree_make_cstring_view("Testing: uniformly translate every XRAM address by this many bytes to catch baked-address reads (requires relocation-enabled vmfb)"));
}
IREE_STATIC_INITIALIZER(iree_flag_register_torq_chain_max_dispatches) {
  iree_flag_register(__FILE__, __LINE__, IREE_FLAG_TYPE_int32_t,
                     (void*)&FLAG_torq_chain_max_dispatches, NULL, NULL,
                     iree_make_cstring_view("torq_chain_max_dispatches"),
                     iree_make_cstring_view("Debug: cap the number of dispatches linked into one kernel job "
                                            "(1 disables cross-dispatch chaining; 0 = no cap)"));
}
IREE_STATIC_INITIALIZER(iree_flag_register_torq_chain_require) {
  iree_flag_register(__FILE__, __LINE__, IREE_FLAG_TYPE_bool,
                     (void*)&FLAG_torq_chain_require, NULL, NULL,
                     iree_make_cstring_view("torq_chain_require"),
                     iree_make_cstring_view("Testing: fail a submission whose command buffer chains no "
                                            "dispatch boundary"));
}
#endif  // IREE_FLAGS_ENABLE_CLI

#else  // !IREE_FILE_IO_ENABLE

#if TORQ_OS_LINUX
const char* FLAG_torq_hw_type      = DEF_HW_TYPE;
bool        FLAG_torq_step_by_step = false;
const char* FLAG_torq_fill_memory  = "";
bool        FLAG_torq_explicit_dmabuf_sync = false;
bool        FLAG_torq_enable_css_logs = false;
bool        FLAG_torq_skip_hardware_compatibility_check = false;
int         FLAG_torq_rebase       = 0;
int         FLAG_torq_chain_max_dispatches = 0;
bool        FLAG_torq_chain_require = false;
#endif

#endif  // IREE_FILE_IO_ENABLE

#if TORQ_OS_RTOS
// A native Zephyr mutex: it is recursive and needs no CMSIS-RTOS v2 pool slot.
struct TorqMutex::Impl { struct k_mutex mutex; };
TorqMutex::TorqMutex() : impl_(new Impl{}) { k_mutex_init(&impl_->mutex); }
TorqMutex::~TorqMutex() { delete impl_; }
void TorqMutex::lock() { k_mutex_lock(&impl_->mutex, K_FOREVER); }
void TorqMutex::unlock() { k_mutex_unlock(&impl_->mutex); }
#elif IREE_FILE_IO_ENABLE
struct TorqMutex::Impl { std::mutex m; };
TorqMutex::TorqMutex()  : impl_(new Impl{}) {}
TorqMutex::~TorqMutex() { delete impl_; }
#if defined(__clang__)
[[clang::no_thread_safety_analysis]]
#endif
void TorqMutex::lock()   { impl_->m.lock(); }
#if defined(__clang__)
[[clang::no_thread_safety_analysis]]
#endif
void TorqMutex::unlock() { impl_->m.unlock(); }
#else
struct TorqMutex::Impl {};
TorqMutex::TorqMutex()  : impl_(nullptr) {}
TorqMutex::~TorqMutex() {}
void TorqMutex::lock()   {}
void TorqMutex::unlock() {}
#endif

#if IREE_FILE_IO_ENABLE

bool writeFile(const std::string& path, const void* data, size_t size) {
  std::ofstream ofs(path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) return false;
  if (data && size > 0)
    ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
  ofs.close();
  return ofs.good();
}

bool writeTextFile(const std::string& path, const std::string& content) {
  std::ofstream ofs(path, std::ios::out | std::ios::trunc);
  if (!ofs.is_open()) return false;
  ofs << content;
  ofs.close();
  return ofs.good();
}

bool appendTextFile(const std::string& path, const std::string& content) {
  std::ofstream ofs(path, std::ios::out | std::ios::app);
  if (!ofs.is_open()) return false;
  ofs << content;
  ofs.close();
  return ofs.good();
}

iree_status_t createDirectory(const std::string& path) {
  std::error_code ec;
  std::filesystem::create_directory(path, ec);
  if (ec && ec != std::errc::file_exists) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "failed to create directory '%s': %s",
                            path.c_str(), ec.message().c_str());
  }
  return iree_ok_status();
}

bool pathExists(const std::string& path) {
  std::error_code ec;
  return std::filesystem::exists(path, ec);
}

void removeDirectoryTree(const std::string& path) {
  std::error_code ec;
  std::filesystem::remove_all(path, ec);
}

iree_status_t loadLibraryFromMemory(const uint8_t* data, size_t size,
                                    void** out_handle) {
  *out_handle = nullptr;
  std::string tmp = "/tmp/torq_host_code.XXXXXX.so";
  int fd = mkstemps(&tmp[0], 3);
  if (fd == -1) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "failed to create temporary file: %s",
                            std::strerror(errno));
  }
  ssize_t written = write(fd, data, size);
  close(fd);
  if (written < 0 || static_cast<size_t>(written) != size) {
    unlink(tmp.c_str());
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "failed to write temporary library file");
  }
  void* handle = dlopen(tmp.c_str(), RTLD_NOW | RTLD_LOCAL);
  // the loaded mapping outlives the file, so remove it now to avoid leaking one per load
  unlink(tmp.c_str());
  if (!handle) {
    return iree_make_status(IREE_STATUS_INTERNAL, "dlopen failed: %s", dlerror());
  }
  *out_handle = handle;
  return iree_ok_status();
}

void unloadLibrary(void* handle) {
  if (handle) dlclose(handle);
}

void* resolveSymbol(void* handle, const std::string& name) {
  if (!handle) return nullptr;
  return dlsym(handle, name.c_str());
}

#else  // !IREE_FILE_IO_ENABLE

bool writeFile(const std::string&, const void*, size_t)     { return true; }
bool writeTextFile(const std::string&, const std::string&)  { return true; }
bool appendTextFile(const std::string&, const std::string&) { return true; }
iree_status_t createDirectory(const std::string&)           { return iree_ok_status(); }
bool pathExists(const std::string&)                         { return false; }
void removeDirectoryTree(const std::string&)                {}

iree_status_t loadLibraryFromMemory(const uint8_t*, size_t, void** out_handle) {
  *out_handle = nullptr;
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "dynamic library loading is not supported on bare-metal builds");
}
void unloadLibrary(void*)                                   {}
void* resolveSymbol(void*, const std::string&)              { return nullptr; }

#endif  // IREE_FILE_IO_ENABLE

}  // namespace io
}  // namespace synaptics
