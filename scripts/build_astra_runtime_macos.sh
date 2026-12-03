#!/bin/bash

# Build the torq runtime for the Astra SL boards (torq-run-module) on macOS, to test it on the
# Astra SL emulator or a board. CI builds it with the Astra SDK (configure_soc_build.sh ... poky),
# whose tools only run on x86-64 Linux; here clang and lld build it against the SDK's target
# sysroot (astra-sysroot.tgz, made by setup_astra_sysroot.sh, or the astra-sysroot artifact of a
# CI run), with scripts/toolchain.aarch64-astra.cmake.
#
# Needs: LLVM and lld (brew install llvm lld), ninja, a host build of this checkout (for its host
# tools, e.g. iree-flatcc-cli), and gh for --from-ci.

set -euo pipefail

BASE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PACKAGE_PATH=${BASE_DIR}/third_party/runtimes-prebuilt/astra-sysroot/astra-sysroot.tgz
BUILD_DIR=${BASE_DIR}/tmp/astra-runtime-macos
HOST_BUILD_DIR=""
FROM_CI=0

usage() {
  cat <<EOF
Usage: $0 --host-build-dir <dir> [--from-ci] [--package-path <tgz>] [--build-dir <dir>]
  --host-build-dir <dir>  Host build of this checkout, for its host tools.
  --from-ci               Download the astra-sysroot artifact of the last successful Release run
                          of main (needs gh), instead of using --package-path.
  --package-path <tgz>    Astra sysroot package (default: ${PACKAGE_PATH}; make it with
                          scripts/setup_astra_sysroot.sh).
  --build-dir <dir>       Where the sysroot is unpacked and the runtime built
                          (default: ${BUILD_DIR}).
The runner is written to <build-dir>/build/runtime/tools/torq-run-module.
EOF
}

while [[ $# -gt 0 ]]; do
  case $1 in
    --host-build-dir) HOST_BUILD_DIR=$2; shift 2 ;;
    --from-ci) FROM_CI=1; shift ;;
    --package-path) PACKAGE_PATH=$2; shift 2 ;;
    --build-dir) BUILD_DIR=$2; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
done

if [[ -z ${HOST_BUILD_DIR} ]]; then
  usage
  exit 1
fi
HOST_TOOLS=$(cd "${HOST_BUILD_DIR}" && pwd)/third_party/iree/tools
if [[ ! -x ${HOST_TOOLS}/iree-flatcc-cli ]]; then
  echo "${HOST_TOOLS}/iree-flatcc-cli not found: build the host tools first" >&2
  exit 1
fi

mkdir -p "${BUILD_DIR}"
BUILD_DIR=$(cd "${BUILD_DIR}" && pwd)

if [[ ${FROM_CI} -eq 1 ]]; then
  RUN_ID=$(gh run list -R synaptics-torq/torq-compiler-dev --workflow release.yml --branch main \
             --status success --limit 1 --json databaseId --jq '.[0].databaseId')
  echo "Downloading astra-sysroot from Release run ${RUN_ID}"
  rm -rf "${BUILD_DIR}/astra-sysroot-download"
  gh run download "${RUN_ID}" -R synaptics-torq/torq-compiler-dev -n astra-sysroot \
    -D "${BUILD_DIR}/astra-sysroot-download"
  PACKAGE_PATH=${BUILD_DIR}/astra-sysroot-download/astra-sysroot.tgz
fi

if [[ ! -f ${PACKAGE_PATH} ]]; then
  echo "Astra sysroot package not found: ${PACKAGE_PATH} (use --from-ci or --package-path)" >&2
  exit 1
fi

SYSROOT=${BUILD_DIR}/sysroot
echo "Extracting ${PACKAGE_PATH}"
rm -rf "${SYSROOT}"
mkdir -p "${SYSROOT}"
tar -xzf "${PACKAGE_PATH}" -C "${SYSROOT}"

# The options of configure_soc_build.sh for astra_machina, without the Python bindings
cmake -S "${BASE_DIR}" -B "${BUILD_DIR}/build" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="${BASE_DIR}/scripts/toolchain.aarch64-astra.cmake" \
  -DASTRA_SYSROOT="${SYSROOT}" \
  -DIREE_HOST_BIN_DIR="${HOST_TOOLS}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DIREE_BUILD_COMPILER=OFF \
  -DIREE_BUILD_TESTS=OFF \
  -DIREE_BUILD_PYTHON_BINDINGS=OFF \
  -DTORQ_ENABLE_AWS_FPGA=OFF \
  -DTORQ_ENABLE_SOC_FPGA=OFF \
  -DTORQ_ENABLE_ASTRA_MACHINA=ON \
  -DTORQ_ENABLE_SIMULATOR=OFF \
  -DIREE_HAL_DRIVER_LOCAL_SYNC=ON \
  -DIREE_HAL_DRIVER_LOCAL_TASK=ON \
  -DIREE_ENABLE_CPUINFO=OFF \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "${BUILD_DIR}/build" --target torq-run-module

echo "Built ${BUILD_DIR}/build/runtime/tools/torq-run-module"
