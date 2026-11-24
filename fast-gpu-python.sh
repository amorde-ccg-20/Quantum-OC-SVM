#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv-fast-gpu/bin/python ]; then
  echo 'Run bash scripts/setup-fast-gpu.sh first.' >&2
  exit 1
fi
base_site="$PWD/.venv/lib/python3.12/site-packages"
fast_cuda_libs="$(find "$base_site/nvidia" -type d -name lib | paste -sd: -)"
export LD_LIBRARY_PATH="$fast_cuda_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec ./.venv-fast-gpu/bin/python "$@"
