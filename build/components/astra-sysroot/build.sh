#!/bin/bash

set -euo pipefail

component_dir="$PWD/.component-build/astra-sysroot"
mkdir -p "$component_dir"

bash scripts/setup_astra_sysroot.sh \
    --package-path "$component_dir/astra-sysroot.tgz"
