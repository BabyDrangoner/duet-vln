#!/usr/bin/env python3
"""Import actual 4060 Loop post-training registrations and outcomes without invoking an evaluator."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vln_improve.protocol import file_sha256
from vln_improve.study_ledger import StudyLedger

STUDY = ROOT / "configs/research_study.json"
POLICY = ROOT / "configs/memoir_loop_author_ir2r_access_20261129.json"
AUTH = "memoir-loop-author-ir2r-20261129"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def check_fields(subset, record, keys):
    require(all(subset[key] == record[key] for key in keys), "Journal identity differs")


def load_evidence(run, policy):
    identity = read(run / "identity.json")
    contract = identity["contract"]
    source = json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    require(identity["experiment_id"] == hashlib.sha256(source).hexdigest(), "Training identity checksum differs")
    require(contract["access_policy_sha256"] == file_sha256(POLICY) and contract["source_commit"] == policy["source_commit"]
            and (contract["train_max_pairs"], contract["eval_max_pairs"], contract["look_ahead_steps"]) == (10, 10, 5)
            and contract["target"] == 10000 and contract["training_split"] == "full_train",
            "Training identity differs from the delegated protocol")
    require(file_sha256(run / "method-config.json") == policy["method_file_sha256"]
            == identity["contract"]["method_config_sha256"], "Training method checksum differs")
    expected_threshold = policy["first_threshold"]
    for ordinal, entry in enumerate(sorted((run / "access-ledger").glob("*.json")), 1):
        receipt = read(entry)
        access = f"{policy['access_id_prefix']}{ordinal:02d}"
        require(entry.name == access + ".json" and ordinal <= policy["max_attempts"]
                and receipt["access_id"] == access and receipt["authorization_id"] == AUTH
                and receipt["policy_sha256"] == file_sha256(POLICY), "Unknown, out-of-order or stale receipt")
        req = receipt["request"]
        require(req["ordinal"] == ordinal and receipt["threshold"] == expected_threshold
                and expected_threshold <= req["step"] <= 10000, "Unscheduled validation access")
        expected_threshold = (req["step"] // 500 + 1) * 500
        require(req["experiment_id"] == identity["experiment_id"] and req["code_sha256"] == identity["contract"]["code_sha256"]
                and req["config_sha256"] == policy["method_file_sha256"]
                and (req["split"], req["instructions"], req["train_seed"], req["eval_seed"]) == ("val_unseen", 2349, 0, 0),
                "Validation request and run identity differ")
        directory = run / "evaluations" / req["request_id"]
        require(directory.parent == run / "evaluations" and req == read(directory / "request.json"),
                "Remote request differs from its registration")
        timestamp = datetime.fromisoformat(receipt["registered_utc"])
        require(timestamp.tzinfo is not None, "Registration has no timestamp offset")
        keys = [key for key in req if key != "schema"]
        started = directory / "started.json"
        if started.exists():
            event = read(started)
            check_fields(req, event, keys)
            approval = read(directory / "approval.json")
            require(event["status"] == "started" and event["ledger_entry_id"] == access
                    and timestamp.timestamp() <= event["unix_time"]
                    and approval["registration_sha256"] == file_sha256(entry)
                    and approval["policy_sha256"] == receipt["policy_sha256"]
                    and approval["ledger_entry_id"] == access, "Invalid registration-before-inference evidence")
        terminal = directory / "result.json"
        result = read(terminal) if terminal.exists() else None
        report_path = None
        if result:
            require(started.exists(), "Terminal outcome without a started event")
            check_fields(req, result, keys)
            require(result["status"] in ("completed", "failed"), "Unsupported validation status")
            if result["status"] == "completed":
                report_path = directory / "report.json"
                report = read(report_path)
                check_fields(req, report, keys)
                require(file_sha256(report_path) == result["report_sha256"]
                        and report["metrics"] == result["metrics"] and report["resources"] == result["resources"],
                        "Terminal report mismatch")
                predictions = directory / "predictions.json"
                rows = read(predictions)
                require(file_sha256(predictions) == report["predictions_sha256"] and
                        len(rows) == len({r["instr_id"] for r in rows}) == policy["expected_episodes"],
                        "Predictions checksum or split size differs")
        request = dict(category="pilot", variant_id=policy["variant_id"], config_sha256=req["config_sha256"],
                       checkpoint_sha256=req["checkpoint"]["state_sha256"], code_sha256=req["code_sha256"],
                       purpose=f"Loop author-initialized IR2R post-training, update {req['step']}, threshold {receipt['threshold']}. "
                               "Full val_unseen for SR checkpoint selection; seed 0, H=5, P=10.",
                       split="val_unseen", seed=0, expected_episodes=2349, subset=False, subset_ids=[],
                       label_use="evaluation", parameter_fitting_split="full_train")
        yield access, ordinal, entry, receipt, request, result, report_path, terminal


def persist_study(path, blob):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(blob)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(stream.name, path.stat().st_mode & 0o777)
    os.replace(stream.name, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def reconcile(run, apply):
    # This is the study-sidecar writer lock used by the legacy full-training path.
    with STUDY.with_name(STUDY.name + ".fulltrain-sidecar.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        before = STUDY.read_bytes()
        study = json.loads(before)
        ep = study["evaluation_protocol"]
        policy = read(POLICY)
        spec = next(p for p in ep["delegated_remote_access_policies"] if p["id"] == AUTH)
        require(spec["policy_file_sha256"] == file_sha256(POLICY) and spec["variant_id"] == policy["variant_id"]
                and spec["method_file_sha256"] == file_sha256(ROOT / policy["method_config"]),
                "Frozen study authorization differs")
        ledger_path = ROOT / ep["access_ledger_target"]
        master = StudyLedger(ledger_path, study)
        with master._lock(), tempfile.TemporaryDirectory() as temp:
            original = ledger_path.read_bytes()
            trial_path = Path(temp) / "audit.jsonl"
            trial_path.write_bytes(original)
            trial = StudyLedger(trial_path, study)
            records, outcomes = master._read()
            new = []
            now = datetime.now(timezone.utc).isoformat()
            for access, ordinal, entry, receipt, request, result, report, terminal in load_evidence(run, policy):
                pin = dict(access_id=access, request=request, delegated_authorization_id=AUTH,
                           remote_registration_sha256=file_sha256(entry))
                old = next((x for x in ep["fixed_full_train_ir2r_diagnostics"] if x["access_id"] == access), None)
                if old is None:
                    ep["fixed_full_train_ir2r_diagnostics"].append(pin)
                else:
                    require(old == pin, "Existing exact-request pin differs")
                if ordinal > ep["pilot_checkpoint_evaluations_per_variant"]:
                    extras = ep["single_extra_pilot_accesses"]
                    require(access not in extras or extras[access] == request, "Prior individual exemption differs")
                    extras[access] = request
                registration = trial.register(access_id=access, **request)
                if access not in records:
                    new.append(dict(registration, registered_utc=receipt["registered_utc"],
                                    reconciled_utc=now, remote_registration_sha256=file_sha256(entry),
                                    remote_delegated_authorization_id=AUTH))
                else:
                    require(records[access]["registered_utc"] == receipt["registered_utc"]
                            and records[access].get("remote_registration_sha256") == file_sha256(entry),
                            "Prior import differs from remote receipt")
                if result:
                    outcome = trial.finish(access, status=result["status"], metrics=result["metrics"] or {},
                                           resources=result["resources"], decision="Full val_unseen. Select largest SR; retain earliest tie.",
                                           report_path=report, error=result["error"])
                    if access not in outcomes:
                        new.append(dict(outcome, reconciled_utc=now, remote_result_sha256=file_sha256(terminal)))
                    else:
                        require(outcomes[access].get("remote_result_sha256") == file_sha256(terminal),
                                "Previously imported outcome differs")
            candidate = (json.dumps(study, ensure_ascii=False, indent=2) + "\n").encode()
            require(before == STUDY.read_bytes() and ledger_path.read_bytes() == original, "Concurrent study edit")
            if apply:
                if candidate != before:
                    persist_study(STUDY, candidate)
                for row in new:
                    master._append(row)
            print(json.dumps(dict(applied=apply, rows=len(new), access_ids=sorted({r["access_id"] for r in new})),
                             ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Stable local copy of mirrored WSL IR2R run metadata and evaluations")
    parser.add_argument("--apply", action="store_true", help="Append after validation; default is dry-run")
    args = parser.parse_args()
    reconcile(args.run.resolve(), args.apply)
