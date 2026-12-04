#!/usr/bin/env bash
set -euo pipefail
root=/home/xxl/runs/memoir-u08-matrix-20261204
cd "$root"
mkdir -p official
exec 7>official/.queue.lock
flock -n 7 || exit 75
source /home/xxl/memoir-full-20261119/experiments/memoir-loop-author-ir2r-20261129/activate.sh
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
exec 9>/home/xxl/memoir-full-20261119/gpu-experiment.lock
flock 9
if (( $# == 0 )); then set -- B2S1 B2S2; fi
for pair in "$@"; do
    case "$pair" in B2S1|B2S2) ;; *) exit 64 ;; esac
    id="U08M-20261204-$pair"
    test -s "access/$id/registration.json"
    log="official/$id.log"
    finish="official/$id.exit"
    if [[ -f "$finish" && "$(cat "$finish")" = 0 ]]; then
        test -s "official/$id/complete.json"
        continue
    fi
    if [[ -e "$log" || -e "$finish" || -e "official/$id" ]]; then
        echo "Existing partial run requires inspection: $id" >&2
        exit 73
    fi
    rc=0
    bash ../memoir-spl-budget-20261204/control/slot.sh python -u runner/evaluate.py "${pair:1:1}" "${pair:3:1}" >"$log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$finish.part"
    mv "$finish.part" "$finish"
    if (( rc != 0 )); then exit "$rc"; fi
done
