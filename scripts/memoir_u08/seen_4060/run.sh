#!/usr/bin/env bash
set -eo pipefail
code=$(cd "$(dirname "$0")" && pwd)
config=$(realpath "$1")
root="${U08_RUNS:-/home/xxl/runs}/memoir-u08-seen-b4-20261205"
mkdir -p "$root/official"
source /home/xxl/memoir-full-20261119/experiments/memoir-loop-author-ir2r-20261129/activate.sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
exec 9>/home/xxl/memoir-full-20261119/gpu-experiment.lock
flock 9
for seed in 0 1 2; do
    cell="$root/official/seed-$seed"
    if [[ -s "$cell.exit" && "$(cat "$cell.exit")" = 0 && -s "$cell/complete.json" ]]; then continue; fi
    if [[ -e "$cell.log" || -e "$cell" ]]; then exit 73; fi
    rc=0
    python -P -u "$code/evaluate.py" "$config" "$seed" >"$cell.log" 2>&1 || rc=$?
    echo "$rc" >"$cell.exit.tmp"
    mv "$cell.exit.tmp" "$cell.exit"
    if [[ $rc != 0 ]]; then exit "$rc"; fi
done
