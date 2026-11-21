#!/usr/bin/env bash

set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASTRA_DIR="$BASE_DIR/third_party/qemu/tests/astra_sl_linux"
IMAGE_DIR="$ASTRA_DIR/astra_sl_image"
IMAGE_ZIP="$IMAGE_DIR/image.zip"
SDK_URL_FILE="$BASE_DIR/scripts/astra_sdk_version.txt"
BUILD_ID_FILE="$BASE_DIR/scripts/astra_build_version.txt"

mkdir -p "$IMAGE_DIR"

SDK_URL=""
if [[ -s "$SDK_URL_FILE" ]]; then
    SDK_URL="$(tr -d '[:space:]' < "$SDK_URL_FILE")"
fi

if [[ -n "$SDK_URL" ]]; then
    echo "Trying Astra SDK image URL from scripts/astra_sdk_version.txt"
    if curl -fL --retry 3 -o "${IMAGE_ZIP}.tmp" "$SDK_URL" && unzip -tq "${IMAGE_ZIP}.tmp" >/dev/null; then
        mv "${IMAGE_ZIP}.tmp" "$IMAGE_ZIP"
    else
        rm -f "${IMAGE_ZIP}.tmp"
        echo "SDK URL image unavailable or invalid; falling back to build ID"
    fi
fi

if [[ ! -s "$IMAGE_ZIP" ]]; then
    BUILD_ID="$(tr -d '[:space:]' < "$BUILD_ID_FILE")"
    if [[ ! "$BUILD_ID" =~ ^[0-9]{12}$ ]]; then
        echo "Invalid Astra build id: '$BUILD_ID'" >&2
        exit 1
    fi
    : "${ASTRA_SDK_BASE_URL:?ASTRA_SDK_BASE_URL must be set for build-ID downloads}"
    : "${ASTRA_SDK_IMAGE_SUBDIR:?ASTRA_SDK_IMAGE_SUBDIR must be set for build-ID downloads}"
    DIR_URL="${ASTRA_SDK_BASE_URL}/${BUILD_ID:0:6}/${BUILD_ID:0:8}/${BUILD_ID}/${ASTRA_SDK_IMAGE_SUBDIR}"

    LISTING="$(curl -fsSL "${DIR_URL}/")"
    FILENAME="$(printf '%s\n' "$LISTING" | grep -oE "eMMCimg_[0-9]+_${BUILD_ID}\.zip" | sort -u | tail -n 1 || true)"
    if [[ -z "$FILENAME" ]]; then
        echo "No eMMCimg zip found in ${DIR_URL}/" >&2
        exit 1
    fi

    echo "Downloading fallback image ${DIR_URL}/${FILENAME}"
    curl -fL --retry 3 -o "${IMAGE_ZIP}.tmp" "${DIR_URL}/${FILENAME}"
    unzip -tq "${IMAGE_ZIP}.tmp" >/dev/null
    mv "${IMAGE_ZIP}.tmp" "$IMAGE_ZIP"
fi

python3 "$ASTRA_DIR/prepare_astra_sl_image.py"