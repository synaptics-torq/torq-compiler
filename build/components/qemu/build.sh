#!/bin/bash

set -euo pipefail

platform="$(uname -m)-$(uname -s)"
mpact_dir="third_party/coralnpu-mpact/$platform"
qemu_dir="third_party/qemu-prebuilt/$platform"
component_dir="$PWD/.component-build/$TORQ_COMPONENT"

if [[ "$(uname -s)" == Darwin ]]; then
    bash scripts/install_dependencies_qemu_macos.sh
else
    bash scripts/build_fpga_lib.sh
fi

mkdir -p "$mpact_dir"
tar -xzf "${TORQ_COMPONENT_DEP_MPACT:-${TORQ_COMPONENT_DEP_MPACT_MACOS:?}}" -C "$mpact_dir"
if [[ "$(uname -s)" == Darwin ]]; then
    install_name_tool -id "$PWD/$mpact_dir/libcoralnpu_simulator_mpact.so" \
        "$mpact_dir/libcoralnpu_simulator_mpact.so"
else
    chmod u+w "$mpact_dir/libcoralnpu_simulator_mpact.so"
    patchelf --set-soname libcoralnpu_simulator_mpact.so "$mpact_dir/libcoralnpu_simulator_mpact.so"
fi

bash scripts/configure_qemu.sh
bash scripts/build_qemu.sh

if [[ "$(uname -s)" != Darwin ]]; then
    # the FPGA backend of the server on a fake FPGA (third_party/qemu/tests/unit/fake-fpga): its job
    # durations and time limit, on any host and without an FPGA. It runs before the smoke test, which
    # moves the mpact library away
    ninja -C qemu-build hw/misc/torq-device-model-server-fake-fpga
    LD_LIBRARY_PATH="$PWD/$mpact_dir" python3 third_party/qemu/tests/unit/test-torq-server-fpga.py \
        "$PWD/qemu-build/hw/misc/torq-device-model-server-fake-fpga"
fi

# the bundle must not need the libraries it was built with
mv "$mpact_dir" "$mpact_dir-build-only"
if [[ "$(uname -s)" == Darwin ]]; then
    file "$qemu_dir/bin/qemu-system-aarch64" | grep 'arm64'
    file "$qemu_dir/bin/torq-device-model-server" | grep 'arm64'
else
    mv aws-fpga aws-fpga-build-only
    readelf -d "$qemu_dir/bin/torq-device-model-server" | grep 'libfpga_mgmt.so.1'
fi
"$qemu_dir/bin/qemu-system-aarch64" --version
"$qemu_dir/bin/qemu-system-aarch64" -machine help | grep '^astra_sl '
python3 third_party/qemu/tests/unit/test-torq-server.py \
    "$PWD/$qemu_dir/bin/torq-device-model-server"

mkdir -p "$component_dir"
tar -czf "$component_dir/qemu.tgz" -C "$(dirname "$qemu_dir")" "$(basename "$qemu_dir")"
