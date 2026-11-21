#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PLATFORM="$(uname -m)-$(uname -s)"

mkdir -p qemu-build
cd qemu-build

CONFIGURE_ARGS=(
    --prefix=/opt/qemu \
    --target-list=aarch64-softmmu \
    --enable-slirp \
    --disable-docs \
    --disable-werror \
    --with-torq-ext-incdir="$REPO_ROOT/third_party/torq-hw" \
    --with-torq-ext-lib="$REPO_ROOT/third_party/torq-hw/cm/$MODEL_PLATFORM/libtorq_cm.a" \
    --with-torq-mpact-sim-incdir="$REPO_ROOT/third_party/coralnpu-mpact/$MODEL_PLATFORM" \
    --with-torq-mpact-sim-lib="$REPO_ROOT/third_party/coralnpu-mpact/$MODEL_PLATFORM/libcoralnpu_simulator_mpact.so"
)

if [[ "$(uname -s)" == Linux && -d "$REPO_ROOT/aws-fpga/sdk/userspace/include" ]]; then
    CONFIGURE_ARGS+=(
        "-Dtorq_fpga_incdir=$REPO_ROOT/aws-fpga/sdk/userspace/include"
        "-Dtorq_fpga_lib=$REPO_ROOT/aws-fpga/sdk/userspace/lib/so/libfpga_mgmt.so.1.0.0"
    )
fi

exec "$REPO_ROOT/third_party/qemu/configure" "${CONFIGURE_ARGS[@]}"
