#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLATFORM="$(uname -m)-$(uname -s)"
QEMU_DIR="$REPO_ROOT/third_party/qemu-prebuilt/$PLATFORM"
MPACT_DIR="$REPO_ROOT/third_party/coralnpu-mpact/$PLATFORM"

STAGING_DIR=$(mktemp -d)
trap 'rm -rf "$STAGING_DIR"' EXIT

ninja -C "$REPO_ROOT/qemu-build"
DESTDIR="$STAGING_DIR" ninja -C "$REPO_ROOT/qemu-build" install
test -x "$STAGING_DIR/opt/qemu/bin/torq-device-model-server"
mkdir -p "$QEMU_DIR"
cp -R "$STAGING_DIR/opt/qemu/." "$QEMU_DIR/"
mkdir -p "$QEMU_DIR/lib"

cp -f "$MPACT_DIR/libcoralnpu_simulator_mpact.so" "$QEMU_DIR/lib/"

if [[ "$(uname -s)" == Darwin ]]; then
    dylibbundler -od -b -x "$QEMU_DIR/bin/qemu-system-aarch64" \
        -x "$QEMU_DIR/bin/torq-device-model-server" \
        -d "$QEMU_DIR/lib" -p '@executable_path/../lib/'
    find "$QEMU_DIR/lib" -type f -exec codesign --force --sign - {} \;
    codesign --force --sign - --preserve-metadata=entitlements "$QEMU_DIR/bin/qemu-system-aarch64"
    codesign --force --sign - "$QEMU_DIR/bin/torq-device-model-server"
else
    cp "$REPO_ROOT/aws-fpga/sdk/userspace/lib/so/libfpga_mgmt.so.1.0.0" "$QEMU_DIR/lib/libfpga_mgmt.so.1"
    chmod u+w "$QEMU_DIR/bin/qemu-system-aarch64" "$QEMU_DIR/bin/torq-device-model-server"
    patchelf --set-rpath '$ORIGIN/../lib' "$QEMU_DIR/bin/qemu-system-aarch64"
    patchelf --set-rpath '$ORIGIN/../lib' "$QEMU_DIR/bin/torq-device-model-server"
fi

echo "QEMU installed at $QEMU_DIR/bin/qemu-system-aarch64"