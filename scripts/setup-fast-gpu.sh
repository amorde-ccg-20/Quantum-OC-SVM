#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test -x .venv/bin/python
if [ ! -x .venv-fast-gpu/bin/python ]; then
  .venv/bin/python -m venv .venv-fast-gpu
fi
.venv-fast-gpu/bin/python - <<'PY'
from pathlib import Path
import site
Path(site.getsitepackages()[0], 'qml-base.pth').write_text(
    str(Path('.venv/lib/python3.12/site-packages').resolve()) + '\n')
PY
# cuQuantum 24.08 uses NumPy behavior removed in NumPy 2.4. Isolate its
# compatible version instead of downgrading the original experiment venv.
./.venv-fast-gpu/bin/python -m pip install \
  'numpy==2.2.6' 'cuquantum-python-cu12==24.8.0' 'cupy-cuda12x==13.6.0'
bash fast-gpu-python.sh -c 'import cupy, cuquantum; from cuquantum import Network; print("Direct GPU imports OK")'
