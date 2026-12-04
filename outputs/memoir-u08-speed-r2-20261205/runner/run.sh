#!/usr/bin/env bash
set -euo pipefail
cd /home/xxl/runs/memoir-u08-speed-r2-20261205
source /home/xxl/memoir-full-20261119/experiments/memoir-loop-author-ir2r-20261129/activate.sh
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
exec 9>/home/xxl/memoir-full-20261119/gpu-experiment.lock
flock 9
if [[ ${1:-} == train ]]; then exec python -P -u runner/evaluate.py train "$2"; fi
exec python -P -u runner/schedule.py
