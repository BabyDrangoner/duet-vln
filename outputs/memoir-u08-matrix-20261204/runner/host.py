"""Transfer registered requests and collect a complete cell from the WSL queue."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
HOST = "laptop-wsl"
REMOTE = f"/home/xxl/runs/{ROOT.name}"
SESSION = "memoir-u08-fixed-b2-multiseed"
FILES = ("complete.json", "episodes.jsonl", "metrics.json", "predictions.json",
         "execution.json", "teacher-diagnostic.json")


def remote(command):
    return subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST,
         f"cd {REMOTE} && {command}"], text=True
    ).strip()


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(paths):
    return {name: hash_file(ROOT / name) for name in paths}


def verify_remote(paths):
    args = shlex.join(sorted(paths))
    text = remote(f"sha256sum {args}")
    observed = {name: digest for digest, name in (row.split(None, 1) for row in text.splitlines())}
    if observed != hashes(paths):
        raise ValueError("WSL files differ from local files")


def launch():
    sys.path.insert(0, str(PROJECT / "src"))
    from vln_improve.study_ledger import StudyLedger
    config = json.loads((PROJECT / "configs/research_study.json").read_bytes())
    ledger = StudyLedger(PROJECT / config["evaluation_protocol"]["access_ledger_target"], config)
    paths = []
    for seed in (1, 2):
        cell = f"U08M-20261204-B2S{seed}"
        name = f"access/{cell}/registration.json"
        receipt = json.loads((ROOT / name).read_bytes())
        registered = ledger.lookup(cell)
        data = json.dumps(registered["registration"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if hashlib.sha256(data.encode()).hexdigest() != receipt["registration_sha256"]:
            raise ValueError(f"Local registration mismatch: {cell}")
        if receipt["runner_files"] != hashes(receipt["runner_files"]):
            raise ValueError(f"Local source mismatch: {cell}")
        verify_remote(receipt["runner_files"])
        paths.append(name)
    subprocess.run(["rsync", "-rt", "--ignore-existing", "--files-from=-", f"{ROOT}/",
                    f"{HOST}:{REMOTE}/"], input="\n".join(paths)+"\n", check=True, text=True)
    verify_remote(paths)
    remote(f"tmux has-session -t ={SESSION} 2>/dev/null || tmux new-session -d -s {SESSION} "
           f"'cd {REMOTE} && bash runner/queue.sh B2S1 B2S2 >queue.log 2>&1'")
    print("WSL queue", SESSION)


def collect(seed):
    cell = f"U08M-20261204-B2S{seed}"
    base = f"official/{cell}"
    if remote(f"cat {base}.exit") != "0":
        raise ValueError(f"WSL exit was not successful: {cell}")
    paths = [f"{base}/{name}" for name in FILES] + [f"{base}.log", f"{base}.exit"]
    subprocess.run(["rsync", "-rt", "--ignore-existing", "--files-from=-",
                    f"{HOST}:{REMOTE}/", f"{ROOT}/"], input="\n".join(paths)+"\n", text=True, check=True)
    verify_remote(paths)
    print(f"Collected {cell}, {len(paths)} files match WSL SHA-256")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("launch")
    sub.add_parser("collect").add_argument("seed", type=int, choices=(1, 2))
    args = p.parse_args()
    if args.command == "launch":
        launch()
    else:
        collect(args.seed)
