#!/usr/bin/env bash
set -euo pipefail

# Run inside x86-64 Linux / WSL2. All Python tools stay in a user cache.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COSIM_ENV_ROOT="${COSIM_ENV_ROOT:-${HOME}/.cache/deepstack-astrasim}"
UV_VERSION=0.13.14
PYTHON_VERSION=3.11.15
PROTOBUF_VERSION=4.25.8
export UV_PYTHON_INSTALL_DIR="${COSIM_ENV_ROOT}/python"
export UV_PYTHON_BIN_DIR="${COSIM_ENV_ROOT}/bin"
export UV_CACHE_DIR="${COSIM_ENV_ROOT}/uv-cache"
UV="${COSIM_ENV_ROOT}/tools/bin/uv"
VENV="${COSIM_ENV_ROOT}/venv"

if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'DeepStack reference libraries require x86-64 Linux.' >&2
    exit 1
fi

mkdir -p "${COSIM_ENV_ROOT}"
python3 -m pip install --disable-pip-version-check --no-warn-script-location \
    --upgrade --target "${COSIM_ENV_ROOT}/tools" "uv==${UV_VERSION}"
"${UV}" python install "${PYTHON_VERSION}"
"${UV}" venv --python "${PYTHON_VERSION}" --allow-existing "${VENV}"
# Match pip's resolution across PyPI and the CPU PyTorch extra index.
"${UV}" pip install --python "${VENV}/bin/python" --index-strategy unsafe-best-match \
    -r "${PROJECT_ROOT}/requirements.txt"
"${UV}" pip install --python "${VENV}/bin/python" --no-deps -e "${PROJECT_ROOT}"
"${UV}" pip install --python "${VENV}/bin/python" "protobuf==${PROTOBUF_VERSION}"
"${UV}" pip check --python "${VENV}/bin/python"
"${VENV}/bin/python" --version
printf 'DeepStack Python: %s\n' "${VENV}/bin/python"
