#!/usr/bin/env bash

set -euo pipefail

if [[ "$(uname -s)" == "Darwin" ]]; then
    if ! command -v brew >/dev/null 2>&1; then
        echo "Homebrew is required on macOS: https://brew.sh" >&2
        exit 1
    fi

    brew install cmake ninja llvm lld wget curl git git-lfs gh clang-format \
        python@3.14 flex bison bc file-formula ccache vim \
        graphviz imagemagick meson pkgconf patchelf \
        glib pixman libslirp dtc lz4 cpio libusb dylibbundler
    brew install --cask android-platform-tools

    echo "Linux cross-compilers and sysroot packages are not available through this macOS setup." >&2
elif command -v apt-get >/dev/null 2>&1; then
    apt-get update

    # vim, ccache, gdb, ping: for development convenience
    # file: is used by the toolchain extraction script
    # adb can be useful to connect to the astra board from inside the docker
    # graphviz imagemagick: these are for building the documentation
    apt-get install -y cmake ninja-build clang lld llvm wget curl git git-lfs gh clang-format-18 \
                             python3-pip python3-dev python3-venv python3-setuptools \
                             libc6-dev-armhf-cross libgcc-s1-armhf-cross libgcc-13-dev-armhf-cross libstdc++-13-dev-armhf-cross binutils-arm-linux-gnueabihf \
                             libstdc++-13-dev-arm64-cross \
                             gcc-aarch64-linux-gnu flex bison bc \
                             file ccache vim adb gdb iputils-ping \
                             graphviz imagemagick \
                             meson python3 pkgconf patchelf libglib2.0-dev libpixman-1-dev \
                             libcap-dev libcap-ng-dev libslirp-dev libfdt-dev \
                             e2fsprogs android-sdk-libsparse-utils lz4 cpio \
                             libattr1-dev libusb-1.0-0-dev \
                             unzip zstd
else
    echo "Unsupported platform: install dependencies manually." >&2
    exit 1
fi
