#!/bin/bash

set -e

function usage() {
    echo "usage: $0 PATH/TO/TOOLCHAIN_DIR"
}

if [[ -z "$1" ]]; then
    usage
    exit 1
fi

# Install Synaptics Astra Toolchain if not present
TOOLCHAIN_DIR="$1"
source "$(dirname "${BASH_SOURCE[0]}")/astra_toolchain.env"
TOOLCHAIN_VERSION="${ASTRA_TOOLCHAIN_VERSION}"
TOOLCHAIN_VERSION_FILE="${TOOLCHAIN_DIR}/.astra_toolchain_release"
FILE="${ASTRA_TOOLCHAIN_FILE}"
HASH="${ASTRA_TOOLCHAIN_MD5}"
URL="${ASTRA_TOOLCHAIN_URL}"

if [ -d "$TOOLCHAIN_DIR" ] && { [ ! -f "$TOOLCHAIN_VERSION_FILE" ] || [ "$(cat "$TOOLCHAIN_VERSION_FILE")" != "$TOOLCHAIN_VERSION" ]; }; then
    if [ -t 0 ]; then
        read -r -p "Existing Astra toolchain at $TOOLCHAIN_DIR does not match $TOOLCHAIN_VERSION. Reinstall? [y/N]: " REINSTALL_CONFIRM
        case "$REINSTALL_CONFIRM" in
            [yY]|[yY][eE][sS])
                echo "Removing existing Astra toolchain from $TOOLCHAIN_DIR to install $TOOLCHAIN_VERSION..."
                rm -rf "$TOOLCHAIN_DIR"
                ;;
            *)
                echo "Keeping existing toolchain at $TOOLCHAIN_DIR"
                exit 0
                ;;
        esac
    else
        echo "Non-interactive shell detected. Removing existing Astra toolchain from $TOOLCHAIN_DIR to install $TOOLCHAIN_VERSION..."
        rm -rf "$TOOLCHAIN_DIR"
    fi
fi

if [ ! -d "$TOOLCHAIN_DIR" ]; then
    echo "Downloading Astra toolchain... at $1"
    wget -nv -c "$URL/$FILE.000" "$URL/$FILE.001"

    echo "Combining and installing..."
    cat "${FILE}."* > "$FILE" && rm -f "${FILE}."*

    if echo "$HASH $FILE" | md5sum -c -; then
        chmod +x "$FILE"
        ./"$FILE" -y -d "$TOOLCHAIN_DIR"
        printf '%s\n' "$TOOLCHAIN_VERSION" > "$TOOLCHAIN_VERSION_FILE"
        rm -f "$FILE"
        echo "Toolchain installed to $TOOLCHAIN_DIR"
    else
        echo "MD5 Verification Failed!"
        rm -f "$FILE"
        exit 1
    fi
else
    echo "Toolchain $TOOLCHAIN_VERSION already installed at $TOOLCHAIN_DIR"
fi
