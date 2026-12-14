#!/bin/bash

set -euo pipefail

compiler_wheel_artifact="${TORQ_COMPONENT_DEP_TORQ_HOST_BUILD_TORQ_COMPILER_WHEEL:?compiler wheel dependency must be set}"
compiler_wheel_dir="$(mktemp -d)"
trap 'rm -rf "$compiler_wheel_dir"' EXIT
tar -xzf "$compiler_wheel_artifact" -C "$compiler_wheel_dir"
compiler_wheels=("$compiler_wheel_dir"/*.whl)
if [[ ${#compiler_wheels[@]} -ne 1 ]]; then
    echo "Expected one compiler wheel in artifact, found ${#compiler_wheels[@]}" >&2
    exit 1
fi
TORQ_WHEEL_VERSION="$(
    python3 - "${compiler_wheels[0]}" <<'PY'
import sys
from pathlib import Path
from packaging.utils import canonicalize_name, parse_wheel_filename

name, version, _, _ = parse_wheel_filename(Path(sys.argv[1]).name)
if canonicalize_name(name) != "torq-compiler":
    raise SystemExit("Dependency artifact does not contain a torq-compiler wheel")
print(version)
PY
)"
export TORQ_WHEEL_VERSION

bash scripts/build-wheel.sh "$PWD/third_party/iree-turbine" ""
