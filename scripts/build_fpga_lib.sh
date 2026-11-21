#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

AWS_FPGA_REF=c34f88e97eaf8a9b6ea7a3516ab65ee64690ab82

export AWS_FPGA_REPO_DIR="$REPO_ROOT/aws-fpga"
export SDK_DIR="$AWS_FPGA_REPO_DIR/sdk"

if [[ ! -d "$AWS_FPGA_REPO_DIR/.git" ]]; then
    git init "$AWS_FPGA_REPO_DIR"
    git -C "$AWS_FPGA_REPO_DIR" remote add origin https://github.com/aws/aws-fpga.git
fi
git -C "$AWS_FPGA_REPO_DIR" fetch --depth=1 origin "$AWS_FPGA_REF"
git -C "$AWS_FPGA_REPO_DIR" checkout --detach FETCH_HEAD
(cd "$SDK_DIR/userspace" && bash ./mkall_fpga_mgmt_tools.sh)
test -s "$SDK_DIR/userspace/lib/so/libfpga_mgmt.so.1.0.0"
