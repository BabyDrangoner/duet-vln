#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
project="$(cd "$here/../../.." && pwd)"
py="$project/.venv/bin/python"
"$py" "$here/access/control.py" collect
"$py" "$here/report/verify.py" audit
"$py" "$here/access/registry.py" finish
"$py" "$here/report/verify.py" publish
