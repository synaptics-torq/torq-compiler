#!/bin/bash

set -euo pipefail

if ! bash scripts/format-code --check; then
    echo "::error::Code is not formatted correctly"
    exit 1
fi

component_dir="$PWD/.component-build/torq-host-build"
build_dir="$component_dir/cmake"
output_dir="$component_dir/output"
mpact_dir="third_party/coralnpu-mpact/$(uname -m)-Linux"
mkdir -p "$mpact_dir"
tar -xzf "$TORQ_COMPONENT_DEP_MPACT" -C "$mpact_dir"
export PYTHONPATH="$PWD/python"
# Keep the build directory out of the objects, so that main and pull requests, which use different
# sccache buckets, build the same torq-run-module: pull requests reuse the C model runs of main only
# for the same binary (torq_runtime in python/torq/testing/iree.py). sccache leaves the directory
# out of its keys, so its buckets still serve objects compiled in the random directories Forge
# used before it built at a fixed path.
export CFLAGS="${CFLAGS:-} -ffile-prefix-map=$PWD=."
export CXXFLAGS="${CXXFLAGS:-} -ffile-prefix-map=$PWD=."
bash scripts/configure_build.sh "$build_dir"

cmake --build "$build_dir" --target torq \
    iree_runtime_bindings_python_runtime torq_runtime_python_bindings \
    torq_compiler_python_bindings

cmake -DCMAKE_INSTALL_PREFIX="$output_dir/compiler-install/" \
    -DCMAKE_INSTALL_DO_STRIP=ON \
    -P "$build_dir/third_party/iree/compiler/bindings/python/cmake_install.cmake"
cmake -DCMAKE_INSTALL_PREFIX="$output_dir/compiler-install/" \
    -DCMAKE_INSTALL_COMPONENT=TorqPythonPackage-compiler \
    -DCMAKE_INSTALL_DO_STRIP=ON \
    -P "$build_dir/third_party/iree/compiler/plugins/target/TORQ/bindings/python/cmake_install.cmake"

runtime_install_dir="$output_dir/runtime-install"
cmake --install "$build_dir" --prefix "$runtime_install_dir" --component IreePythonPackage-runtime
cmake --install "$build_dir" --prefix "$runtime_install_dir" --component TorqPythonPackage-runtime
mkdir -p "$runtime_install_dir/bin"
cp "$build_dir/runtime/tools/torq-run-module" "$runtime_install_dir/bin/"

mkdir -p "$output_dir/bin" "$output_dir/host-tools/third_party/iree/tools"
cp "$build_dir/third_party/torq-hw/rt/torq_rt_cm" "$output_dir/bin/"
tar -czf "$component_dir/torq-rt-cm.tgz" -C "$output_dir/bin" torq_rt_cm
cp "$build_dir/third_party/iree/tools/iree-flatcc-cli" \
    "$build_dir/third_party/iree/tools/iree-c-embed-data" \
    "$build_dir/third_party/iree/llvm-project/bin/FileCheck" \
    "$output_dir/host-tools/third_party/iree/tools/"

bash scripts/build-wheel.sh "$PWD/compiler" "$output_dir/compiler-install"
tar -chzf "$component_dir/torq-host-build.tgz" -C "$output_dir" .
bash scripts/build-wheel.sh "$PWD/runtime" "$runtime_install_dir" \
    "$component_dir/runtime-wheel"
