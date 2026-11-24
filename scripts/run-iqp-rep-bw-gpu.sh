#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
bash fast-gpu-python.sh -u -m experiments.run_guarded_gpu \
  --config configs/validation/iqp-sweep/iqp-sweep-rep-bw-gpu.yaml \
  --benchmark-report research/iqp-rep-bw-cpu-gpu-benchmark.json \
  2>&1 | tee "logs/iqp-rep-bw-gpu-$(date -u +%Y%m%dT%H%M%SZ).log"
