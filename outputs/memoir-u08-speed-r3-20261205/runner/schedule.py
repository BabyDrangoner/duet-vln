"""Run the preregistered profile on WSL, including a throughput-selected full run."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "official"
ACCESS = ROOT / "control/access.py"
PYTHON = sys.executable


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    os.replace(temp, path)


def ledger(action, cell=None):
    cmd = [PYTHON, str(ACCESS), action]
    if cell:
        cmd.append(cell)
    return subprocess.run(cmd, cwd=ROOT, check=True, text=True,
                          stdout=subprocess.PIPE if action == "best" else None)


def cell_id(mode, batch):
    return f"U08SPD3-20261205-{'P' if mode == 'panel' else 'F'}{batch:02d}"


def execute(mode, batch):
    cell = cell_id(mode, batch)
    end_file = OUTPUT / (cell + ".exit")
    log = OUTPUT / (cell + ".log")
    wall = OUTPUT / (cell + ".wall.json")
    # Resume the controller without reading the split twice.
    if end_file.exists():
        rc = int(end_file.read_text())
    else:
        if log.exists() or (OUTPUT / cell).exists():
            raise RuntimeError(f"Partial, unclosed access: {cell}. Inspect before resuming.")
        ledger("start", cell)
        started = timestamp()
        print("START", started, cell, flush=True)
        with log.open("xb") as stream:
            begin = time.monotonic()
            proc = subprocess.run([PYTHON, "-P", "-u", "runner/evaluate.py", mode, str(batch)],
                                  cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            elapsed = time.monotonic() - begin
        rc = proc.returncode
        wall_meta = dict(exit_code=rc, started_utc=started, ended_utc=timestamp(), process_wall_seconds=elapsed)
        atomic(wall, json.dumps(wall_meta, indent=2) + "\n")
        atomic(end_file, str(rc) + "\n")
    outcome = ROOT / "access" / cell / "outcome.json"
    if outcome.exists():
        state = json.loads(outcome.read_bytes())["status"]
        if (state == "completed") != (rc == 0):
            raise RuntimeError(f"Previously recorded outcome disagrees: {cell}")
    else:
        ledger("finish" if rc == 0 else "fail", cell)
    print("END", timestamp(), cell, rc, flush=True)
    if rc != 0:
        tail = log.read_bytes()[-8192:].decode(errors="replace")
        capacity = rc in (-9,137) or any(token in tail.lower() for token in (
            "out of memory", "bad_alloc", "cannot allocate memory", "memoryerror", "cublas_status_alloc_failed"))
        if not capacity:
            raise RuntimeError(f"Unexpected evaluator failure at {cell}; see {log}.")
    return rc == 0


def main():
    OUTPUT.mkdir(exist_ok=True)
    for batch in (8, 16, 32):
        execute("panel", batch)
    winner = int(ledger("best").stdout.strip().splitlines()[-1])
    print("FASTEST_PANEL_BATCH", winner, flush=True)
    assert winner in (1, 2, 4, 8, 16, 32)
    execute("full", winner)
    print("QUEUE_COMPLETE", timestamp(), flush=True)


if __name__ == "__main__":
    main()
