#!/bin/bash

set -euo pipefail

component_dir="$PWD/.component-build/torq-astra-build"
build_dir="$component_dir/cmake"
output_dir="$component_dir/output"
release_dir="$output_dir/release"
mkdir -p "$component_dir/host"
tar -xzf "$TORQ_COMPONENT_DEP_IREE_HOST_BUILD_TOOLS" \
    -C "$component_dir/host"
export PYTHONPATH="$PWD/python"
bash scripts/configure_soc_build.sh "$build_dir" "$component_dir/host/host-tools" \
    astra_machina poky "" "$TORQ_COMPONENT_DEP_KO_DEPENDENCIES"
cmake --build "$build_dir" --target torq-run-module torq_kernel_module \
    iree_runtime_bindings_python_runtime torq_runtime_python_bindings

runtime_install_dir="$output_dir/runtime-install"
cmake --install "$build_dir" --prefix "$runtime_install_dir" --component IreePythonPackage-runtime
cmake --install "$build_dir" --prefix "$runtime_install_dir" --component TorqPythonPackage-runtime
mkdir -p "$runtime_install_dir/bin"
cp "$build_dir/runtime/tools/torq-run-module" "$runtime_install_dir/bin/"

mkdir -p "$release_dir/tools" "$release_dir/lib"
cp "$build_dir/runtime/tools/torq-run-module" \
    "$release_dir/tools/astra-sl-torq-run-module"
cp "$build_dir/third_party/iree/runtime/plugins/TORQ/torq_hw/hal/SL2610/syna_npu.ko" \
    "$release_dir/lib/"

bash scripts/build-wheel.sh "$PWD/runtime" "$runtime_install_dir"

# Preserve the unstripped executable in the build archive.
tar -chzf "$component_dir/torq-astra-build.tgz" -C "$output_dir" .

bash scripts/package_astra_release.sh "$build_dir" "$release_dir"
tar -czf "$component_dir/torq-astra-release.tgz" -C "$release_dir" .
