#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"
source .venv/bin/activate

CUDA_LIBS=$(find "$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia" \
    -type d -name lib | paste -sd: -)

export LD_LIBRARY_PATH="$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec python "$@"