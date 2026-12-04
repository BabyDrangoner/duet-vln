#!/usr/bin/env bash
set -eo pipefail
root=/home/xxl/runs/memoir-spl-budget-20261204/full
cd "$root"
access=access/SR2-20261204-U08
test -s "$access/registration.json" && test -s "$access/method.json"
mkdir -p official
exec 7>official/.lock
flock -n 7 || exit 75
test ! -e official/U08.log && test ! -e official/U08.exit || exit 73
exec >official/U08.log 2>&1
trap 'rc=$?; echo "$rc" >official/U08.exit.part; mv official/U08.exit.part official/U08.exit' EXIT
source /home/xxl/memoir-full-20261119/experiments/memoir-loop-author-ir2r-20261129/activate.sh
threads=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["cpu_threads"])' "$access/method.json")
case "$threads" in 2|3) ;; *) exit 64 ;; esac
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
exec 9>/home/xxl/memoir-full-20261119/gpu-experiment.lock
flock 9
bash ../control/slot.sh python -u runner/run.py
