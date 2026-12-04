"""Mirror closed WSL runs, audit the routes, and import the original access times."""
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
REMOTE = "/home/xxl/runs/" + ROOT.name
PUBLIC = PROJECT / "results/memoir/20261205-u08-4060-throughput"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", "laptop-wsl"]
STATE = """
import json
from pathlib import Path
base = Path.cwd()
def result(name):
    path = base / name
    return int(path.read_text()) if path.is_file() else None
started = sorted(p.parent.name for p in (base/'access').glob('*/registration.json'))
closed = {key: json.loads((base/'access'/key/'outcome.json').read_bytes())['status'] for key in started
          if (base/'access'/key/'outcome.json').is_file()}
print(json.dumps(dict(started=started, closed=closed, queue=result('queue.exit'), published=result('publish.exit'))))
"""


def note(*values):
    print(time.strftime("%F %T"), *values, flush=True)


def run(*args):
    subprocess.run(args, cwd=PROJECT, check=True)


def fetch_state():
    result = subprocess.run(SSH + [f"cd {REMOTE} && python3 -"], input=STATE, cwd=PROJECT,
                            text=True, capture_output=True, timeout=18)
    return json.loads(result.stdout) if result.returncode == 0 else None


def pull(paths):
    if paths:
        subprocess.run(["rsync", "-rt", "--files-from=-", "laptop-wsl:" + REMOTE + "/", str(ROOT) + "/"],
                       input="\n".join(paths) + "\n", text=True, timeout=150, check=True)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def same_report(remote, local):
    if isinstance(remote, dict) and isinstance(local, dict):
        return remote.keys() == local.keys() and all(same_report(v, local[k]) for k, v in remote.items())
    if isinstance(remote, list) and isinstance(local, list):
        return len(remote) == len(local) and all(same_report(x,y) for x,y in zip(remote,local))
    if isinstance(remote, float) and isinstance(local, float):
        return math.isclose(remote, local, rel_tol=1e-12, abs_tol=1e-10)
    return remote == local


def collect(key, status):
    access = f"access/{key}"
    base = f"official/{key}"
    pull([f"{access}/registration.json", f"{access}/outcome.json", base+".wall.json", base+".exit", base+".log"])
    out = json.loads((ROOT/access/"outcome.json").read_bytes())
    assert out["status"] == status and out["registration_sha256"] == digest(ROOT/access/"registration.json")
    assert out["wall_sha256"] == digest(ROOT/(base+".wall.json"))
    if status == "failed":
        assert out["log_sha256"] == digest(ROOT/(base+".log"))
        return
    files = out["artifacts"]
    assert all(Path(n).name == n for n in files)
    pull([base+"/"+n for n in files])
    assert all(digest(ROOT/base/n) == value for n,value in files.items())
    run(sys.executable, ROOT/"audit/report.py", "audit", key)


def follow():
    lock = (ROOT/"host/follow.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    seen, synced = set(), set()
    online = None
    while True:
        try:
            state = fetch_state()
        except (subprocess.TimeoutExpired, OSError):
            state = None
        if state is None:
            if online is not False:
                note("WSL offline; reconnecting")
            online = False
            time.sleep(30)
            continue
        online = True
        started = set(state["started"])
        assert all(re.fullmatch(r"U08SPD2-20261205-[PF][0-9]{2}", s) for s in started)
        new = set(state["closed"]).difference(synced)
        try:
            pull([f"access/{s}/registration.json" for s in sorted(started-seen)])
            for key in sorted(new):
                collect(key, state["closed"][key])
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            if isinstance(error,subprocess.CalledProcessError) and str(error.cmd[0]) != "rsync":
                raise
            note("Transfer interrupted; retrying", str(error)[:160])
            time.sleep(30)
            continue
        if started != seen or new:
            run(sys.executable, ROOT/"control/registry.py", "reconcile")
            note("registered", len(started), "audited/settled", len(state["closed"]), "new", sorted(new))
            seen = started
            synced.update(new)
        if state["queue"] is not None and state["queue"] != 0:
            pull(["queue.log", "queue.exit"])
            raise SystemExit(f"WSL queue exit {state['queue']}; inspect queue.log")
        if state["published"] is not None:
            note("WSL report exit", state["published"])
            pull(["queue.log", "queue.exit", "publish.exit"])
            if state["published"] != 0:
                raise SystemExit("WSL report failed")
            pull(["report/summary.json", "report/README.md"])
            run(sys.executable, ROOT/"audit/report.py", "publish", "--output", PUBLIC)
            remote_report = json.loads((ROOT/"report/summary.json").read_bytes())
            local_report = json.loads((PUBLIC/"summary.json").read_bytes())
            assert same_report(remote_report, local_report), "Mac and WSL summaries differ"
            note("Published", PUBLIC)
            return
        time.sleep(40)


if __name__ == "__main__":
    follow()
