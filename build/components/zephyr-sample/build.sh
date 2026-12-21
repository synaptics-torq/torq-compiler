#!/bin/bash

# Builds the Zephyr SR sample (torq-run-module) against the commit being built
# and exports zephyr.bin. The image provides west, cmake, ninja and the Zephyr SDK.

set -euo pipefail

root="${TORQ_SOURCE_DIR:-$PWD}"
output_dir="$PWD/.component-build/zephyr-sample"
mkdir -p "$output_dir"

# the image holds the SR SDK workspace cloned at build time (see the Dockerfile)
workspace="${ZEPHYR_SRSDK_WORKSPACE:?ZEPHYR_SRSDK_WORKSPACE must be set by the zephyr-image}"

# west.yml pins torq-compiler to an upstream revision; replace its content with the sources
# staged for this build. The image's .git is kept so the west project stays a valid repository.
torq_dir="$workspace/synaptics/modules/ai/torq-compiler"
# the Torq runtime build checks for .git in IREE and flatcc, so keep the git metadata west created for them
git_meta="$(mktemp -d)"
mv "$torq_dir/third_party/iree/.git" "$git_meta/iree"
mv "$torq_dir/third_party/iree/third_party/flatcc/.git" "$git_meta/flatcc"
find "$torq_dir" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
for path in CMakeLists.txt iree_runtime_plugin.cmake runtime third_party; do
    cp -a "$root/$path" "$torq_dir/"
done
mv "$git_meta/iree" "$torq_dir/third_party/iree/.git"
mv "$git_meta/flatcc" "$torq_dir/third_party/iree/third_party/flatcc/.git"
test -f "$torq_dir/third_party/iree/CMakeLists.txt"
test -e "$torq_dir/third_party/iree/.git" -a -e "$torq_dir/third_party/iree/third_party/flatcc/.git"
echo "Patched $torq_dir with torq-compiler-dev sources (source hash ${TORQ_COMPONENT_SOURCE_HASH:-unknown})"

cd "$workspace/synaptics"
# syna-patch apply fails on a zephyr tree with leftovers from an earlier build, so reset zephyr to
# the revision west update checked out (synaptics is left alone)
git -C "$workspace/zephyr" checkout -- .
git -C "$workspace/zephyr" clean -fd
west syna-patch apply
west build -p -b sr257_rdk/sr257/cm85 samples/drivers/npu/torq-run-module -- -DTORQ_PROFILE_ENABLE=ON

cp build/zephyr/zephyr.bin "$output_dir/zephyr.bin"
