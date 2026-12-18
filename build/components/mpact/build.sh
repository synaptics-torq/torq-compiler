#!/bin/bash

set -euo pipefail

export USER="$(whoami)"

mpact_dir="third_party/coralnpu/mpact"
(cd "$mpact_dir" && bazel build sim/hw_sim:libcoralnpu_simulator_mpact.so)

component_dir=".component-build/$TORQ_COMPONENT"
output_dir="$component_dir/output"
mkdir -p "$output_dir"
cp "$mpact_dir/bazel-bin/sim/hw_sim/libcoralnpu_simulator_mpact.so" \
    "$mpact_dir/sim/hw_sim/coralnpu_simulator.h" "$output_dir/"
tar -czf "$component_dir/mpact.tgz" -C "$output_dir" .