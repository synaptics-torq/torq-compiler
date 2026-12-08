#!/bin/bash

# This scripts creates a Python3 venv and install requirements for building and testing

# abort on error
set -e

function usage() {
    echo "usage: $0 PATH/TO/VENV PATH/TO/IREE_BUILD"
    echo  "  or, in case you want to specify a version of python:"
    echo "usage: $0 PATH/TO/VENV PATH/TO/IREE_BUILD PYTHON_CMD"
}

if [[ -z "$1" ]] ; then
    usage
    exit 1
fi

if [[ -z "$2" ]] ; then
    usage
    exit 1
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
    if [[ -z "${TOSA_CONVERTER_FILE:-}" ]]; then
        echo "Set TOSA_CONVERTER_FILE to the local TOSA converter package file on macOS." >&2
        exit 1
    fi
    if [[ ! -f "$TOSA_CONVERTER_FILE" ]]; then
        echo "TOSA converter package file not found: $TOSA_CONVERTER_FILE" >&2
        exit 1
    fi
    TOSA_CONVERTER_FILE="$(realpath "$TOSA_CONVERTER_FILE")"
fi

if [[ -z "$3" ]] ; then
    if [[ "$(uname -s)" == "Darwin" ]]; then
        if ! command -v brew >/dev/null 2>&1; then
            echo "Homebrew is required to select Python 3.14 on macOS." >&2
            exit 1
        fi

        PYTHON_CMD="$(brew --prefix python@3.14)/bin/python3.14"
        if [[ ! -x "$PYTHON_CMD" ]]; then
            echo "Python 3.14 was not found. Install it with: brew install python@3.14" >&2
            exit 1
        fi
    else
        PYTHON_CMD=python3
    fi
else
    PYTHON_CMD=$3
    echo "using ${PYTHON_CMD}"
fi

BASE_DIR=$(dirname "$(realpath "${BASH_SOURCE[0]}")")/..

# create a new virtual env if one doesn't exist yet
if [[ ! -d $1 ]]; then
    ${PYTHON_CMD} -m venv $1
fi

VENV_DIR=$(readlink -f $1)
BUILD_DIR=$(readlink -f $2)

if [[ "$(uname -s)" == "Darwin" && -z "$3" ]] &&
    ! "$VENV_DIR/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 14))'; then
    echo "The existing virtual environment does not use Python 3.14. Recreate it to use the macOS default." >&2
    exit 1
fi


# activate the virtual env
source $VENV_DIR/bin/activate

cd $BASE_DIR

# install requirements
# these following lines must be in sync with the contents of assemble_release_docker.sh
pip install -r requirements.txt || {
    echo "Dependency resolution failed. Check requirements.txt for version conflicts."
    exit 1
}
if [[ "$(uname -s)" == "Darwin" ]]; then
    pip install "$TOSA_CONVERTER_FILE"
fi
pip install third_party/iree/integrations/tensorflow/python_projects/iree_tf
pip install third_party/iree/integrations/tensorflow/python_projects/iree_tflite

# pre-register build outputs in virtual env
cat > $(python -c "import site; print(site.getsitepackages()[0])")/iree.pth << EOF
${BUILD_DIR}/third_party/iree/compiler/bindings/python
${BUILD_DIR}/third_party/iree/runtime/bindings/python
EOF

# register library code in virtual env
# this is fragile and currently works only because neither torq namespace has an __init__.py
cat > $(python -c "import site; print(site.getsitepackages()[0])")/torq.pth << EOF
${BASE_DIR}/python
${BASE_DIR}/runtime/bindings/python
EOF
