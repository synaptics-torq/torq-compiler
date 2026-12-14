#!/bin/bash

set -euo pipefail

output_dir="$PWD/.component-build/ko-dependencies"
mkdir -p "$output_dir"

bash scripts/setup_soc_ko_build_deps.sh \
    --package-path "$output_dir/syna-kernel-artifacts.tgz"
