#!/usr/bin/env bash
set -euo pipefail
root=/home/xxl/runs/memoir-spl-budget-20261204
until false; do
 for id in 1 2; do
   exec 8>"$root/slot-$id.lock"
   if flock -n 8; then exec "$@"; fi
   exec 8>&-
 done
 sleep 4
done
