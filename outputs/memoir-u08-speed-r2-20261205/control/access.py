"""Atomic on-device journal for the frozen, speed-only RTX 4060 study."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JOURNAL = ROOT / "access"
PREFIX = "U08SPD2-20261205-"
PANELS = [f"{PREFIX}P{b:02}" for b in range(1, 34)]
RUNNER = ("runner/evaluate.py", "runner/schedule.py", "runner/run.sh")
ARTIFACTS = ("predictions.json", "episodes.jsonl", "metrics.json", "complete.json",
             "speed.json", "execution.json", "teacher-diagnostic.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def put(path, obj, *, reuse=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    if reuse and path.exists():
        require(read(path) == obj, f"Immutable artifact changed: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
        name = stream.name
    try:
        os.link(name, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        os.unlink(name)


def now():
    return datetime.now(timezone.utc).isoformat()


def authority():
    budget = read(HERE / "budget.json")
    seal = read(HERE / "authority.json")
    require(sha(HERE / "budget.json") == seal["budget_sha256"], "Incorrect budget")
    require(sha(ROOT / "protocol.json") == budget["protocol_sha256"], "Incorrect protocol")
    config = read(ROOT / "protocol.json")
    require(all(sha(ROOT / k) == v for k, v in config["binding_files"].items()),
            "Runner or local registry source changed")
    return budget, config, seal


def best():
    records = [(key, read(JOURNAL / key / "outcome.json")) for key in PANELS]
    valid = [(record["metrics"]["elapsed_seconds"], int(key[-2:])) for key, record in records if record["status"] == "completed"]
    return min(valid)[1]


def start(key, budget, config, seal):
    req = budget["requests"][key]
    batch = int(key[-2:])
    if not req["subset"]:
        require(batch == best(), "Outside the scheduled full validations")
        panel = read(JOURNAL / PANELS[batch - 1] / "outcome.json")
        require(panel["status"] == "completed", "Full run unavailable or already reused")
        others = [p for p in JOURNAL.glob(f"{PREFIX}F*/registration.json") if p.parent.name != key]
        require(not others, "Only the fastest batch may run once on the whole split")
    ids_hash = digest(sorted(req["subset_ids"])) if req["subset"] else config["all_member_ids_sha256"]
    reg = dict(access_id=key, batch_size=batch, seed=0, replica_seeds=[0,37591],
               expected_episodes=req["expected_episodes"], prefix_per_tour=6 if req["subset"] else None,
               member_ids_sha256=ids_hash, budget_sha256=seal["budget_sha256"],
               protocol_sha256=budget["protocol_sha256"], runner_files=config["runner_files"],
               code_sha256=req["code_sha256"], checkpoint_sha256=req["checkpoint_sha256"],
               original_method_sha256=config["original_method_sha256"], source_commit=config["source_commit"],
               registered_utc=now(), request_sha256=digest(req))
    put(JOURNAL / key / "registration.json", reg)
    return key


def finish(key, status):
    folder = JOURNAL / key
    receipt = folder / "registration.json"
    registration = read(receipt)
    out = ROOT / "official" / key
    wall_path = out.with_suffix(".wall.json")
    wall = read(wall_path)
    code = int(out.with_suffix(".exit").read_text())
    require(code == wall["exit_code"] and (code == 0) == (status == "completed"), "Exit status mismatch")
    result = dict(access_id=key, registration_sha256=sha(receipt), status=status, recorded_utc=now(),
                  resources={"process_wall_seconds":wall["process_wall_seconds"], "gpu":"RTX 4060 Laptop",
                             "batch_size":registration["batch_size"]},
                  wall_sha256=sha(wall_path), exit_code=code, metrics={})
    if status == "completed":
        complete = read(out / "complete.json")
        n = registration["expected_episodes"]
        for field, expected in dict(batch_size=registration["batch_size"], seed=0, secondary_seed=37591,
                                    split="val_unseen", expected_instructions=n, completed_instructions=n,
                                    member_ids_sha256=registration["member_ids_sha256"], replicas=2,
                                    composite_checkpoint_sha256=registration["checkpoint_sha256"],
                                    source_commit=registration["source_commit"], horizon=5, max_pairs=10).items():
            require(complete[field] == expected, f"{key}: unexpected {field}")
        ids = [r["instr_id"] for r in read(out / "predictions.json")]
        require(len(set(ids)) == len(ids) == n and digest(sorted(ids)) == registration["member_ids_sha256"],
                "Incorrect prediction coverage")
        seconds = complete["elapsed_seconds"]
        require(math.isfinite(seconds) and seconds > 0 and complete["peak_reserved_mib"] > 0,
                "Invalid measured time or memory")
        result["metrics"] = {"elapsed_seconds":seconds, "throughput_per_minute":60*n/seconds}
        result["resources"].update(peak_reserved_mib=complete["peak_reserved_mib"], episodes=n)
        result["artifacts"] = {name:sha(out / name) for name in ARTIFACTS}
    else:
        log = out.with_suffix(".log")
        result["error"] = (log.read_bytes()[-1600:].decode(errors="replace") or f"Exit code {code}").strip()
        result["log_sha256"] = sha(log)
    put(folder / "outcome.json", result)
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start","finish","fail","best"])
    parser.add_argument("access_id", nargs="?")
    args = parser.parse_args()
    budget, config, seal = authority()
    JOURNAL.mkdir(exist_ok=True)
    with (JOURNAL / ".journal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "best":
            print(best())
            return
        require(args.access_id in budget["requests"], "Not in frozen access requests")
        if args.action == "start":
            print(start(args.access_id, budget, config, seal))
        else:
            print(finish(args.access_id, "completed" if args.action == "finish" else "failed"))


if __name__ == "__main__":
    main()
