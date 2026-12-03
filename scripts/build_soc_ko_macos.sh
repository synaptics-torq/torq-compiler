#!/bin/bash

# Build the SoC NPU kernel module (syna_npu.ko) on macOS, to test it on the Astra SL emulator
# (torq-lab boards setup --local-ko-path ...).
#
# It uses the same prepared kernel tree as the CMake build (syna-kernel-artifacts.tgz, built by
# setup_soc_ko_build_deps.sh on Linux, or the ko-dependencies artifact of a CI run), with two
# changes for macOS:
# - the kernel's host tools (fixdep, modpost) are Linux x86-64 binaries in the package: they are
#   rebuilt natively, with the shim headers of scripts/macos/soc-ko for the glibc ones macOS lacks;
# - the module is built with LLVM (clang, ld.lld) instead of aarch64-linux-gnu-gcc. The kernel
#   is configured for GCC, so the one GCC-only flag clang rejects (-fconserve-stack) is dropped,
#   and clang's set-but-unused warning, which GCC 11 doesn't report, stays a warning under the
#   module's -Werror (e.g. for counters only read by logs that are compiled out).
#   CI still builds the released module with GCC.
#
# Needs: GNU make >= 4 (brew install make, as gmake), LLVM and lld (brew install llvm lld), and
# gh for --from-ci.

set -euo pipefail

BASE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SHIM_DIR=${BASE_DIR}/scripts/macos/soc-ko
PACKAGE_PATH=${BASE_DIR}/third_party/runtimes-prebuilt/soc-kernel/syna-kernel-artifacts.tgz
BUILD_DIR=${BASE_DIR}/tmp/soc-ko-macos
MODULE_SRC=${BASE_DIR}/runtime/torq_hw/hal/SL2610
FROM_CI=0
EXTRA_KCFLAGS=""

usage() {
  cat <<EOF
Usage: $0 [--from-ci] [--package-path <tgz>] [--build-dir <dir>] [--module-src <dir>]
          [--kcflags "<flags>"]
  --from-ci              Download the ko-dependencies artifact of the last successful Release
                         run of main (needs gh), instead of using --package-path.
  --package-path <tgz>   Prepared kernel tree (default: ${PACKAGE_PATH}).
  --build-dir <dir>      Where the kernel tree is extracted and the module built
                         (default: ${BUILD_DIR}).
  --module-src <dir>     Module sources (default: ${MODULE_SRC}).
  --kcflags "<flags>"    Extra compiler flags, e.g. "-DDEBUG_LEVEL=2" for the driver's info logs.
The module is written to <build-dir>/module/syna_npu.ko.
EOF
}

while [[ $# -gt 0 ]]; do
  case $1 in
    --from-ci) FROM_CI=1; shift ;;
    --package-path) PACKAGE_PATH=$2; shift 2 ;;
    --build-dir) BUILD_DIR=$2; shift 2 ;;
    --module-src) MODULE_SRC=$2; shift 2 ;;
    --kcflags) EXTRA_KCFLAGS=$2; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
done

if [[ $(uname -s) != Darwin ]]; then
  echo "This script is for macOS; on Linux, build the torq_kernel_module CMake target." >&2
  exit 1
fi

BREW_PREFIX=$(brew --prefix 2>/dev/null || echo /opt/homebrew)
LLVM_BIN=${BREW_PREFIX}/opt/llvm/bin
LLD=${BREW_PREFIX}/opt/lld/bin/ld.lld
for tool in gmake "${LLVM_BIN}/clang" "${LLVM_BIN}/llvm-objcopy" "${LLD}"; do
  if ! command -v "${tool}" > /dev/null; then
    echo "Missing ${tool}: brew install make llvm lld" >&2
    exit 1
  fi
done

mkdir -p "${BUILD_DIR}"
BUILD_DIR=$(cd "${BUILD_DIR}" && pwd)

if [[ ${FROM_CI} -eq 1 ]]; then
  RUN_ID=$(gh run list -R synaptics-torq/torq-compiler-dev --workflow release.yml --branch main \
             --status success --limit 1 --json databaseId --jq '.[0].databaseId')
  echo "Downloading ko-dependencies from Release run ${RUN_ID}"
  rm -rf "${BUILD_DIR}/ko-dependencies"
  gh run download "${RUN_ID}" -R synaptics-torq/torq-compiler-dev -n ko-dependencies \
    -D "${BUILD_DIR}/ko-dependencies"
  PACKAGE_PATH=${BUILD_DIR}/ko-dependencies/syna-kernel-artifacts.tgz
fi

if [[ ! -f ${PACKAGE_PATH} ]]; then
  echo "Kernel package not found: ${PACKAGE_PATH} (use --from-ci or --package-path)" >&2
  exit 1
fi

KERNEL_DIR=${BUILD_DIR}/kernel
echo "Extracting ${PACKAGE_PATH}"
rm -rf "${KERNEL_DIR}"
mkdir -p "${KERNEL_DIR}"
tar -xzf "${PACKAGE_PATH}" -C "${KERNEL_DIR}"

# Rebuild the host tools that the module build runs, for macOS
echo "Building fixdep and modpost for macOS"
cc -O2 -I"${KERNEL_DIR}/scripts/include" -o "${KERNEL_DIR}/scripts/basic/fixdep" \
  "${KERNEL_DIR}/scripts/basic/fixdep.c"
MODPOST_OBJS=()
for src in modpost file2alias sumversion symsearch; do
  cc -O2 -include "${SHIM_DIR}/darwin_prefix.h" -I"${SHIM_DIR}/include" \
    -I"${KERNEL_DIR}/scripts/include" -I"${KERNEL_DIR}/include/uapi" -I"${KERNEL_DIR}/scripts/mod" \
    -c "${KERNEL_DIR}/scripts/mod/${src}.c" -o "${BUILD_DIR}/${src}.o"
  MODPOST_OBJS+=("${BUILD_DIR}/${src}.o")
done
cc -o "${KERNEL_DIR}/scripts/mod/modpost" "${MODPOST_OBJS[@]}"

# clang for a kernel configured with GCC: drop the GCC-only flag it rejects
CC_WRAPPER=${BUILD_DIR}/kclang
cat > "${CC_WRAPPER}" <<EOF
#!/bin/bash
args=()
for a in "\$@"; do
  [[ \$a == -fconserve-stack ]] || args+=("\$a")
done
exec "${LLVM_BIN}/clang" "\${args[@]}"
EOF
chmod +x "${CC_WRAPPER}"

# Build out of the source tree
MODULE_DIR=${BUILD_DIR}/module
rm -rf "${MODULE_DIR}"
mkdir -p "${MODULE_DIR}"
cp -R "${MODULE_SRC}/." "${MODULE_DIR}/"

# The package has no Module.symvers, as in the CMake build: unresolved symbols are warnings
KBUILD_MODPOST_WARN=1 gmake -C "${KERNEL_DIR}" ARCH=arm64 LLVM="${LLVM_BIN}/" CC="${CC_WRAPPER}" \
  LD="${LLD}" KCFLAGS="-Wno-unknown-warning-option -Wno-error=unused-but-set-variable ${EXTRA_KCFLAGS}" \
  M="${MODULE_DIR}" modules

echo "Built ${MODULE_DIR}/syna_npu.ko"
