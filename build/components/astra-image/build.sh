#!/bin/bash

set -euo pipefail

root="$PWD"
astra_dir="third_party/qemu/tests/astra_sl_linux"

(
    cd "$astra_dir"
    KERNEL_COMMIT="$(tr -d '[:space:]' < "$root/scripts/kernel.gitlink")" \
    DRIVER_COMMIT="$(tr -d '[:space:]' < "$root/scripts/driver.gitlink")" \
        ./build_modules.sh
)
bash scripts/build_astra_image.sh

component_dir="$PWD/.component-build/astra-image"
mkdir -p "$component_dir"
tar -C "$astra_dir" -czf "$component_dir/astra-sl-image.tgz" \
    run.sh linux kernel_cmdline.txt initramfs.cpio.gz astra_sl_image/eMMCimg/rootfs.subimg
