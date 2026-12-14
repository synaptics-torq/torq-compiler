#!/bin/bash

set -euo pipefail
shopt -s nullglob

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 <package-source-dir> <install-dir-or-empty> [output-dir]" >&2
    exit 2
fi

package_dir="${1:?package source directory is required}"
install_dir="$2"
output_dir="${3:-$PWD/.component-build/$TORQ_COMPONENT}"
mkdir -p "$output_dir/wheels"
export PYTHONPATH="$PWD/python"
export TORQ_WHEEL_VERSION="${TORQ_WHEEL_VERSION:-0.dev0+${TORQ_COMPONENT_SOURCE_HASH:?TORQ_COMPONENT_SOURCE_HASH must be set}}"
export TORQ_PREBUILT_INSTALL_DIR="$install_dir"
python -c 'import os; from packaging.version import Version; Version(os.environ["TORQ_WHEEL_VERSION"])'

python -m pip wheel --no-build-isolation --no-deps \
    --wheel-dir "$output_dir/wheels" "$package_dir"

wheels=("$output_dir/wheels/"*.whl)
if [[ ${#wheels[@]} -ne 1 ]]; then
    echo "Expected exactly one wheel for $TORQ_COMPONENT, found ${#wheels[@]}" >&2
    exit 1
fi
tar -czf "$output_dir/package.tgz" -C "$output_dir/wheels" "$(basename "${wheels[0]}")"
