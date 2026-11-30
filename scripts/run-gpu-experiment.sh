#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "${GPU_VENV:-/home/philip/venvs/dsc180a-gpu}/bin/activate"
source scripts/activate-gpu.sh
mkdir -p .cache/gpu-validation
label="$1"
shift
flock --nonblock .cache/gpu-validation/drift-gpu.lock \
    python -u "$@" 2>&1 | tee ".cache/gpu-validation/$label.log"
