#!/bin/bash

# Package the part of the Astra SDK that cross-builds the torq runtime for the Astra SL boards: the
# target sysroot (headers and libraries of the board image, aarch64 Linux). Like
# syna-kernel-artifacts.tgz (setup_soc_ko_build_deps.sh) for the kernel module, the package lets a
# host without the SDK installer build for the board, e.g. macOS with clang and lld
# (scripts/toolchain.aarch64-astra.cmake).
#
# The SDK installer is an x86-64 Linux self-extracting script; it is not run: its payload is
# unpacked directly, keeping only the target sysroot, and only the parts listed below.

set -euo pipefail

BASE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=astra_toolchain.env
source "${BASE_DIR}/scripts/astra_toolchain.env"

PACKAGE_PATH=${BASE_DIR}/third_party/runtimes-prebuilt/astra-sysroot/astra-sysroot.tgz
INSTALLER=""
WORK_DIR=""
FROM_CI=0

usage() {
  cat <<EOF
Usage: $0 [--from-ci] [--package-path <tgz>] [--installer <file>] [--work-dir <dir>]
  --from-ci             Download astra-sysroot.tgz from the snapshot GitHub release (needs gh).
  --package-path <tgz>  Package to write (default: ${PACKAGE_PATH}).
  --installer <file>    SDK installer already downloaded (${ASTRA_TOOLCHAIN_FILE}); by default it
                        is downloaded from ${ASTRA_TOOLCHAIN_URL}.
  --work-dir <dir>      Temporary directory (default: a new one, deleted at the end).
EOF
}

while [[ $# -gt 0 ]]; do
  case $1 in
    --from-ci) FROM_CI=1; shift ;;
    --package-path) PACKAGE_PATH=$2; shift 2 ;;
    --installer) INSTALLER=$2; shift 2 ;;
    --work-dir) WORK_DIR=$2; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
done

if [[ ${FROM_CI} -eq 1 ]]; then
  if ! command -v gh > /dev/null; then
    echo "gh is required to download the Astra sysroot from the snapshot release" >&2
    exit 1
  fi

  DOWNLOAD_DIR=$(mktemp -d)
  trap 'rm -rf "${DOWNLOAD_DIR}"' EXIT
  mkdir -p "$(dirname "${PACKAGE_PATH}")"
  echo "Downloading astra-sysroot.tgz from the snapshot release"
  (cd "${BASE_DIR}" && gh release download snapshot \
    --pattern astra-sysroot.tgz --dir "${DOWNLOAD_DIR}")
  if [[ ! -f ${DOWNLOAD_DIR}/astra-sysroot.tgz ]]; then
    echo "The snapshot release did not contain astra-sysroot.tgz" >&2
    exit 1
  fi
  mv "${DOWNLOAD_DIR}/astra-sysroot.tgz" "${PACKAGE_PATH}"
  echo "Downloaded Astra sysroot to ${PACKAGE_PATH}"
  exit 0
fi

if [[ -f ${PACKAGE_PATH} ]]; then
  echo "Astra sysroot already packed. To rebuild, remove ${PACKAGE_PATH}"
  exit 0
fi

if [[ -z ${WORK_DIR} ]]; then
  WORK_DIR=$(mktemp -d)
  trap 'rm -rf "${WORK_DIR}"' EXIT
fi
mkdir -p "${WORK_DIR}"

md5_of() {
  if command -v md5sum > /dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi
}

if [[ -z ${INSTALLER} ]]; then
  INSTALLER=${WORK_DIR}/${ASTRA_TOOLCHAIN_FILE}
  echo "Downloading ${ASTRA_TOOLCHAIN_FILE} (${ASTRA_TOOLCHAIN_VERSION}, about 2.3 GB)"
  for part in 000 001; do
    curl -fL --retry 3 -o "${INSTALLER}.${part}" "${ASTRA_TOOLCHAIN_URL}/${ASTRA_TOOLCHAIN_FILE}.${part}"
  done
  cat "${INSTALLER}.000" "${INSTALLER}.001" > "${INSTALLER}"
  rm -f "${INSTALLER}.000" "${INSTALLER}.001"
fi

if [[ $(md5_of "${INSTALLER}") != "${ASTRA_TOOLCHAIN_MD5}" ]]; then
  echo "MD5 of ${INSTALLER} does not match ${ASTRA_TOOLCHAIN_MD5}" >&2
  exit 1
fi

# What the runtime build uses from the target sysroot: the C and C++ headers, the C library,
# libstdc++, libgcc and the GCC startup files, and the NumPy headers (for the runtime's Python
# bindings; the Python headers are in usr/include). Only these are unpacked: the whole sysroot is
# about 11 GB.
SYSROOT=./sysroots/cortexa55-poky-linux
MEMBERS=(
  "${SYSROOT}/lib"  # a symbolic link to usr/lib
  "${SYSROOT}/usr/include"
  "${SYSROOT}/usr/lib/aarch64-poky-linux"
  "${SYSROOT}/usr/lib/python3.*/site-packages/numpy/_core/include"
)
for lib in ld-linux-aarch64.so.1 'libc.so*' libc_nonshared.a 'libm.so*' 'libmvec.so*' 'libpthread*' \
           'libdl*' 'librt.so*' 'libresolv.so*' 'libutil*' 'libanl*' 'libgcc_s.so*' 'libstdc++.so*' \
           'libatomic.so*' 'crt1.o' 'crti.o' 'crtn.o' 'Scrt1.o' 'Mcrt1.o' 'gcrt1.o' 'grcrt1.o' 'rcrt1.o'; do
  MEMBERS+=("${SYSROOT}/usr/lib/${lib}")
done

# GNU tar needs --wildcards for the patterns above; bsdtar (macOS) matches them by default
TAR_PATTERNS=()
if tar --version | grep -q 'GNU tar'; then
  TAR_PATTERNS=(--wildcards --no-wildcards-match-slash)
fi

# The payload (a tar.xz of the SDK tree) follows the "MARKER:" line of the installer
PAYLOAD_LINE=$(( $(grep -na -m1 '^MARKER:$' "${INSTALLER}" | cut -d: -f1) + 1 ))
echo "Extracting the target sysroot from the installer"
# bsdtar stops reading at the end-of-archive marker, so tail and xz can get SIGPIPE (status 141) on
# the data that follows it; a corrupt payload still fails xz with another status
set +o pipefail
tail -n +"${PAYLOAD_LINE}" "${INSTALLER}" | xz -dc |
  tar -x ${TAR_PATTERNS[@]+"${TAR_PATTERNS[@]}"} -C "${WORK_DIR}" "${MEMBERS[@]}"
STATUS=("${PIPESTATUS[@]}")
set -o pipefail
for s in "${STATUS[0]}" "${STATUS[1]}"; do
  if [[ $s != 0 && $s != 141 ]]; then STATUS[2]=$s; fi
done
if [[ ${STATUS[2]} != 0 ]]; then
  echo "Extracting the target sysroot failed (tail, xz, tar: ${STATUS[*]})" >&2
  exit 1
fi

OUT=${WORK_DIR}/${SYSROOT}
echo "${ASTRA_TOOLCHAIN_VERSION} ${ASTRA_TOOLCHAIN_FILE}" > "${OUT}/astra-sysroot-version.txt"

mkdir -p "$(dirname "${PACKAGE_PATH}")"
tar -czf "${PACKAGE_PATH}" -C "${OUT}" .
echo "Packed $(du -sh "${OUT}" | cut -f1) into ${PACKAGE_PATH} ($(du -h "${PACKAGE_PATH}" | cut -f1))"
