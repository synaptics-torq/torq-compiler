#!/bin/bash

set -euo pipefail

component_dir="$PWD/.component-build/iree-flatcc-cli"
build_dir="$component_dir/cmake"
output_dir="$component_dir/output"
tool_dir="$output_dir/host-tools/third_party/iree/tools"
mkdir -p "$tool_dir"

cmake -S . -B "$build_dir" -G Ninja \
    -DIREE_BUILD_COMPILER=OFF -DIREE_BUILD_TESTS=OFF -DIREE_BUILD_BENCHMARKS=OFF \
    -DIREE_HAL_DRIVER_LOCAL_TASK=ON \
    -DCMAKE_C_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache

cmake --build "$build_dir" --target iree-flatcc-cli iree-c-embed-data -j"$(nproc)"

cp "$build_dir/third_party/iree/tools/iree-flatcc-cli" "$tool_dir/"
cp "$build_dir/third_party/iree/tools/iree-c-embed-data" "$tool_dir/"
tar -chzf "$component_dir/iree-flatcc-cli.tgz" -C "$output_dir" .
