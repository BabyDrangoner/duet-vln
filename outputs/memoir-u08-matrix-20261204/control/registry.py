"""Freeze U08's two fixed-batch repeats, register them, and settle audited results."""
import argparse
import fcntl
import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT.parent
PROJECT = OUTPUTS.parent
BASE = OUTPUTS / "memoir-spl-budget-20261204/full"
PARENT = "SR2-20261204-U08"
PARENT_METHOD = BASE / "access" / PARENT / "method.json"
METHOD_SHA = "5c0bef997aaa57561ba89c98c26fb475d4255cf03e03335f826d1f16c78a9222"
PROTOCOL = ROOT / "protocol.json"
BUDGET = Path("configs/memoir_u08_fixed_seeds_20261204.json")
STUDY = Path("configs/research_study.json")
CELLS = {f"U08M-20261204-B2S{seed}": seed for seed in (1, 2)}
sys.path[:0] = [str(BASE / "access"), str(PROJECT / "scripts"), str(PROJECT / "src")]
from common import check_files, digest, put, read, sha
from reconcile_loop_posttrain_access import persist_study
from vln_improve.study_ledger import StudyLedger


def require(condition, message):
    if not condition:
        raise ValueError(message)


def get_ledger(study):
    return StudyLedger(study["evaluation_protocol"]["access_ledger_target"], study)


def source(ledger):
    parent = ledger.lookup(PARENT)
    outcome = parent["outcome"]
    require(outcome["event"] == "completed" and sha(Path(outcome["report"])) == outcome["report_sha256"],
            "Original access outcome integrity check failed")
    require(sha(PARENT_METHOD) == METHOD_SHA == parent["registration"]["request"]["config_sha256"],
            "Original frozen method does not match ledger")
    saved = read(Path(outcome["report"]))
    parent_run = BASE / "official" / PARENT
    for name, checksum in saved["files"].items():
        require(sha(parent_run / name) == checksum, f"Original result file changed: {name}")
    require(sha(BASE / "access" / PARENT / "audit.json") == saved["audit_sha256"],
            "Original route audit changed")
    method = read(PARENT_METHOD)
    check_files(method["runtime"])
    return parent["registration"]["request"], method, read(parent_run / "complete.json")


def freeze(study):
    ledger = get_ledger(study)
    parent_req, method, complete = source(ledger)
    runner = {str(path.relative_to(ROOT)): sha(path)
              for path in (ROOT / "runner/evaluate.py", ROOT / "runner/queue.sh")}
    weights = method["model_identity"]
    code = digest({"original_runtime": method["runtime"], "runner_files": runner})
    protocol = dict(study_id=study["study_id"], source_access_id=PARENT,
                    reason="Repeat the best SR model under the existing SPL constraint at one fixed batch.",
                    split="val_unseen", batch_size=2, seeds=[0,1,2], new_access_ids=CELLS,
                    reuse={PARENT: {"batch_size": 2, "seed": 0}},
                    replica_seeds="seed, 37591 + seed", environment_seed="seed", cpu_threads=3,
                    pythonhashseed=0, horizon=5, max_pairs=10, native_sampling=True,
                    episodes=2349, tours=33, scenes=11, original_method_sha256=METHOD_SHA,
                    source_commit=method["source_commit"], model_identity=weights,
                    checkpoint_sha256=method["composite_checkpoint_sha256"], assets=complete["assets"],
                    member_ids_sha256=complete["member_ids_sha256"], original_runtime=method["runtime"],
                    runner_files=runner, code_sha256=code,
                    summary="Publish each seed, arithmetic mean and sample SD. Fixed weights and full tours.")
    require(complete["seed"] == 0 and complete["batch_size"] == 2 and complete["secondary_seed"] == 37591,
            "Original cell identity changed")
    put(PROTOCOL, protocol)
    budget = dict(schema_version=1, study_id=study["study_id"], budget_id="memoir-u08-fixed-seeds-20261204",
                  category="confirmatory", reason="User requested multiple evaluation seeds at a single batch for U08. "
                  "Reuse completed seed 0. Register seed 1 and 2 only, with identical weights and batch 2.",
                  usage_before={"accesses": 14,"variants": 7}, additional_authorized_accesses=2,
                  max_variants=8, max_accesses=16, max_accesses_per_variant=2,
                  seeds=[1,2], splits=["val_unseen"], variants={parent_req["variant_id"]: METHOD_SHA},
                  repeat_requests={key:dict(source_access_id=PARENT,seed=s) for key,s in CELLS.items()},
                  batch_size=2, protocol=str(PROTOCOL.relative_to(PROJECT)), protocol_sha256=sha(PROTOCOL))
    put(BUDGET, budget)
    return protocol, parent_req


def pin(study):
    pins = study["evaluation_protocol"]["frozen_seed_repeat_budget_sha256"]
    checksum = sha(BUDGET)
    if checksum not in pins:
        pins.append(checksum)
        persist_study(STUDY, (json.dumps(study, ensure_ascii=False, indent=2)+"\n").encode())


def make_request(parent, protocol, seed):
    return dict(parent, category="confirmatory", seed=seed, code_sha256=protocol["code_sha256"],
                purpose=f"Repeat frozen U08 at batch 2, seed {seed}. Use full val_unseen H5/P10 with both original models.")


def register(study):
    protocol, parent = freeze(study)
    ep = study["evaluation_protocol"]
    # Validate both admissions against a copy before changing the authoritative study or ledger.
    simulated = json.loads(json.dumps(study))
    simulated["evaluation_protocol"]["frozen_seed_repeat_budget_sha256"].append(sha(BUDGET))
    requests = {key:make_request(parent, protocol, s) for key,s in CELLS.items()}
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "ledger.jsonl"
        clone.write_bytes(Path(ep["access_ledger_target"]).read_bytes())
        trial = StudyLedger(clone, simulated)
        for key, req in requests.items():
            trial.register(access_id=key, budget_path=BUDGET, **req)
    pin(study)
    master = get_ledger(study)
    for key, req in requests.items():
        record = master.register(access_id=key, budget_path=BUDGET, **req)
        require(record["budget"]["sha256"] == sha(BUDGET), "Historical registration budget differs")
        receipt = dict(access_id=key, registered_utc=record["registered_utc"],
                       registration_sha256=digest(record), batch_size=2, seed=req["seed"],
                       replica_seeds=[req["seed"], 37591+req["seed"]], budget_sha256=sha(BUDGET),
                       protocol_sha256=sha(PROTOCOL), original_method_sha256=METHOD_SHA,
                       code_sha256=protocol["code_sha256"], runner_files=protocol["runner_files"],
                       checkpoint_sha256=protocol["checkpoint_sha256"], source_commit=protocol["source_commit"])
        put(ROOT / "access" / key / "registration.json", receipt)


def finish(study, key):
    folder = ROOT / "access" / key
    run = ROOT / "official" / key
    master = get_ledger(study)
    registered = master.lookup(key)["registration"]
    protocol = read(PROTOCOL)
    receipt_path = folder / "registration.json"
    receipt = read(receipt_path)
    execution = read(run / "execution.json")
    complete = read(run / "complete.json")
    audit_path = folder / "audit.json"
    audit = read(audit_path)
    require(registered["budget"]["sha256"] == receipt["budget_sha256"] == sha(BUDGET)
            and sha(PROTOCOL) == receipt["protocol_sha256"] == read(BUDGET)["protocol_sha256"]
            and receipt["registration_sha256"] == digest(registered), "Registration changed")
    for field in ("access_id", "batch_size", "seed", "replica_seeds", "registration_sha256",
                  "budget_sha256", "protocol_sha256", "original_method_sha256", "runner_files",
                  "code_sha256", "checkpoint_sha256", "source_commit"):
        require(execution[field] == receipt[field], f"Execution/receipt mismatch: {field}")
    require(execution["receipt_sha256"] == sha(receipt_path) and receipt["seed"] == CELLS[key],
            "Retained receipt does not match execution")
    weights = protocol["model_identity"]
    check = dict(seed=CELLS[key], secondary_seed=37591+CELLS[key], batch_size=2, horizon=5, max_pairs=10,
                 split="val_unseen", expected_instructions=2349, completed_instructions=2349, replicas=2,
                 assets=protocol["assets"], source_commit=protocol["source_commit"], sampling="native",
                 fusion_rule=read(PARENT_METHOD)["fusion_rule"], member_ids_sha256=protocol["member_ids_sha256"],
                 composite_checkpoint_sha256=protocol["checkpoint_sha256"],
                 base_sha256=weights["loop6004_composed_tensor_sha256"],
                 adapter_sha256=weights["loop_e8_stop_file_sha256"],
                 author_scorer_file_sha256=weights["author_tssm_checkpoint_file_sha256"])
    for field, expected in check.items():
        require(complete[field] == expected, f"Result mismatch: {field}")
    require(execution["model_identity"] == weights and execution["cpu_threads"] == 3, "Model or runtime changed")
    route = audit["route"]
    require(audit["access_id"] == key and audit["batch_size"] == 2 and audit["seed"] == CELLS[key]
            and route["passed"] and route["episode_mismatch_count"] == 0 and route["instructions"] == 2349,
            "Independent route audit failed")
    files = {name:sha(run / name) for name in ("predictions.json", "episodes.jsonl", "metrics.json",
                                               "complete.json", "execution.json", "teacher-diagnostic.json")}
    for name in ("predictions.json","episodes.jsonl","metrics.json","complete.json"):
        require(files[name] == route["sha256_files"][name], f"Audited file changed: {name}")
    metrics = read(run / "metrics.json")
    for name in ("sr","oracle_sr","spl"):
        require(math.isclose(metrics[name],route["recomputed_percent"][name],rel_tol=0,abs_tol=1e-8),
                f"Aggregated {name} differs from trajectories")
    result = dict(access_id=key, registration_sha256=digest(registered), files=files, audit_sha256=sha(audit_path),
                  batch_size=2, seed=CELLS[key], metrics=metrics, episodes=2349)
    put(folder / "outcome.json", result)
    master.finish(key, status="completed", metrics=metrics, resources={
        "episodes":2349, "gpu":"RTX 4060 Laptop", "elapsed_seconds":complete["elapsed_seconds"],
        "peak_reserved_mib":complete["peak_reserved_mib"]}, report_path=(folder / "outcome.json").relative_to(PROJECT),
        decision="Report the three prespecified evaluation seeds at batch 2, sharing frozen U08 weights.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze","register-all","finish","fail"])
    parser.add_argument("access_id", choices=CELLS, nargs="?")
    parser.add_argument("--error")
    args = parser.parse_args()
    if (args.action in ("finish","fail")) != bool(args.access_id):
        parser.error("finish/fail require an access ID; freeze/register-all cover both fixed seeds")
    os.chdir(PROJECT)
    with STUDY.with_name(STUDY.name + ".fulltrain-sidecar.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        study = read(STUDY)
        if args.action == "freeze":
            freeze(study)
        elif args.action == "register-all":
            register(study)
        elif args.action == "finish":
            finish(study,args.access_id)
        else:
            if not args.error:
                parser.error("fail requires --error")
            get_ledger(study).finish(args.access_id, status="failed", metrics={}, resources={
                "gpu":"RTX 4060 Laptop", "elapsed_seconds":None}, error=args.error,
                decision="Preserve the charged failed attempt and attached run logs.")
    print(args.action, args.access_id or list(CELLS))


if __name__ == "__main__":
    main()
