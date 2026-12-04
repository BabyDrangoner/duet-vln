"""Freeze the 4060 timing protocol and reconcile actual WSL events into the Mac ledger."""
import argparse
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from access import HERE, ROOT, JOURNAL, PREFIX, PANELS, RUNNER, ARTIFACTS, digest, now, put, read, require, sha

PROJECT = ROOT.parents[1]
STUDY = Path("configs/research_study.json")
BUDGET = Path("configs/memoir_u08_speed_4060_r3_20261205.json")
PROTOCOL = ROOT / "protocol.json"
PARENT = "SR2-20261204-U08"
BASE = ROOT.parent / "memoir-spl-budget-20261204/full"
SEED0 = BASE / "official" / PARENT
sys.path[:0] = [str(PROJECT / "scripts"), str(PROJECT / "src")]
from reconcile_loop_posttrain_access import persist_study
from vln_improve.study_ledger import StudyLedger


def ledger(study):
    return StudyLedger(study["evaluation_protocol"]["access_ledger_target"], study)


def freeze():
    study = read(STUDY)
    parent = ledger(study).lookup(PARENT)
    methodfile = BASE / "access" / PARENT / "method.json"
    method = read(methodfile)
    complete = read(SEED0 / "complete.json")
    source_outcome = Path(parent["outcome"]["report"])
    require(parent["outcome"]["event"] == "completed" and sha(source_outcome) == parent["outcome"]["report_sha256"]
            and read(source_outcome)["files"]["complete.json"] == sha(SEED0 / "complete.json"),
            "Source run is not an intact completed validation")
    require(sha(methodfile) == parent["registration"]["request"]["config_sha256"]
            and all(sha(ROOT.parent / k) == v for k, v in method["runtime"].items()), "Modified U08")
    path = ROOT.parent / "memoir-colab-20261119/assets/datasets/R2R/tours_iVLN.json"
    require(sha(path) == complete["assets"][path.name], "Changed tour annotations")
    tours = read(path)["val_unseen"]
    groups = [t for scan in tours.values() for t in scan]
    ids = sorted(i for t in groups for i in t[:6])
    all_ids = sorted(i for t in groups for i in t)
    require(len(set(ids)) == len(ids) == 198 and len(groups) == 33 and len(tours) == 11, "Invalid prefixes")
    require(len(all_ids) == len(set(all_ids)) == 2349 and digest(all_ids) == complete["member_ids_sha256"],
            "Invalid full roster")
    runner = {p:sha(ROOT / p) for p in RUNNER}
    control = {"control/access.py":sha(HERE / "access.py")}
    settings = dict(method=sha(methodfile), H=5, P=10, primary_seed=0, secondary_seed=37591,
                    cpu_threads=3, pythonhashseed=0, source_commit=method["source_commit"])
    code = digest({"runtime":method["runtime"],"runner":runner})
    previous = ROOT.parent / "memoir-u08-speed-r2-20261205"
    master = ledger(study)
    reused = {}
    require(read(previous / "protocol.json")["panel_ids"] == ids, "Previously timed panel membership changed")
    for batch in (1, 2, 4):
        access = f"U08SPD2-20261205-P{batch:02}"
        local = previous / "access" / access
        audit = previous / "audit" / (access + ".json")
        measured = read(audit)
        outcome = read(local / "outcome.json")
        record = master.lookup(access)["outcome"]
        require(record["event"] == "completed" and sha(local / "outcome.json") == record["report_sha256"],
                "Source timing is not a completed, unchanged recorded access")
        require(measured["passed"] and measured["access_id"] == access and measured["expected_instructions"] == 198
                and outcome["metrics"]["elapsed_seconds"] == measured["elapsed_seconds"], "Timing audit mismatch")
        require(all(sha(previous / "official" / access / k) == v for k, v in outcome["artifacts"].items()),
                "Source timing artifacts changed")
        reused[str(batch)] = dict(access_id=access, elapsed_seconds=measured["elapsed_seconds"],
                                   audit_sha256=sha(audit), registration_sha256=sha(local / "registration.json"),
                                   outcome_sha256=sha(local / "outcome.json"))
    protocol = dict(study_id=study["study_id"], purpose="U08 diagnostic speed across native parallel tours",
                    split="val_unseen", prefix_per_tour=6, panel_ids=ids, panel_member_ids_sha256=digest(ids),
                    condition="Same first 6 instructions from each of the 33 original val_unseen tours, keep route order.",
                    all_member_ids_sha256=digest(all_ids), partial_episodes=198, full_episodes=2349, batches=[1,2,4,8,16,32], reused_panels=reused,
                    historical_reference=PARENT, source_commit=method["source_commit"], settings=settings,
                    checkpoint_sha256=complete["composite_checkpoint_sha256"], runner_files=runner,
                    binding_files={**runner,**control}, original_method_sha256=sha(methodfile),
                    runtime=method["runtime"], assets=complete["assets"], code_sha256=code,
                    full_rule="Use the audited R2 panels 1, 2 and 4, time new panels 8,16,32 on the same 198 members. After all three new panels reach terminal outcomes, run the full 2349 instructions exactly once at the successful panel batch with the smallest complete.elapsed_seconds, smaller batch wins exact ties. Always execute the measured winner, including batch 2. Historical batch 2 timings are a contextual reference only.",
                    measurement="Unique instructions divided by elapsed_seconds, including native padded and repeated rollout work. Report whole-process wall time separately; never use SR or SPL to select batch.")
    put(PROTOCOL, protocol, reuse=True)
    requests = {}
    for batch in (1,2,4,8,16,32):
        name = f"memoir-u08-4060-speed-r3-20261205-b{batch:02}"
        config_hash = digest({"speed_protocol":sha(PROTOCOL),"batch_size":batch})
        for stage in ("P","F"):
            if stage == "P" and str(batch) in reused:
                continue
            key = f"{PREFIX}{stage}{batch:02}"
            panel = stage == "P"
            requests[key] = dict(category="diagnostic_analysis",variant_id=name,config_sha256=config_hash,
                                 checkpoint_sha256=protocol["checkpoint_sha256"],code_sha256=code,
                                 purpose=f"Time frozen U08, fixed batch {batch}, seed 0; "
                                 + ("198-instruction common tour-prefix benchmark." if panel else "full 2349-instruction timing confirmation."),
                                 split="val_unseen", seed=0, expected_episodes=198 if panel else 2349,
                                 subset=panel, subset_ids=ids if panel else [], label_use="analysis",parameter_fitting_split="none")
    budget=dict(schema_version=1,study_id=study["study_id"],category="diagnostic_analysis",
                budget_id="u08-4060-val-unseen-throughput-r3-20261205", reason="Compare powers of two 1,2,4,8,16,32 on matched prefixes, reusing three independently audited R2 panels. Run the full split once at the fastest measured batch, including batch 2 if selected. All R1 and R2 charges remain. R2 batch 3 and interrupted batch 5 do not participate.",
                usage_before={"accesses":24,"variants":23}, max_accesses=28,max_variants=27,max_accesses_per_variant=2,
                seeds=[0],splits=["val_unseen"],allow_fixed_subset_trace=True,requests=requests,
                max_new_panel_accesses=3,max_new_full_accesses=1,protocol_sha256=sha(PROTOCOL),failed_attempts_consume_budget=True)
    put(BUDGET, budget, reuse=True)
    put(HERE / "budget.json", budget, reuse=True)
    require(sha(BUDGET) == sha(HERE / "budget.json"), "Budget copy differs")
    return budget


def pin_and_test(activate):
    budget=freeze()
    study=read(STUDY)
    ep=study["evaluation_protocol"]
    current=ledger(study).status()["usage"]["diagnostic_analysis"]
    reservation={"id":budget["budget_id"],"policy":str(BUDGET),"policy_file_sha256":sha(BUDGET),
                 "max_new_subset_attempts":3,"max_new_full_attempts":1,"new_reserved_accesses":4,
                 "writer_domain":"laptop-wsl speed study exclusive-create JSON receipts; reconcile original UTC into Mac",
                 "selection":read(PROTOCOL)["full_rule"],"failed_or_interrupted_attempts_consume_budget":True}
    prior_budget=Path("configs/memoir_u08_speed_4060_r2_20261205.json")
    previous_ids=[f"U08SPD2-20261205-P{b:02}" for b in range(1,6)]
    for key in previous_ids:
        record=ledger(study).lookup(key)
        expected="failed" if key.endswith("05") else "completed"
        require(record["outcome"]["event"]==expected and record["registration"]["budget"]["sha256"]==sha(prior_budget),
                f"Unsettled prior access: {key}")
    policies=ep["delegated_remote_access_policies"]
    old=next(p for p in policies if p.get("policy_file_sha256")==sha(prior_budget))
    old.update(status="closed",actual_charged_access_ids=previous_ids,remaining_reserved_accesses=0,
               closure_reason="User narrowed timing to batch 1,2,4,8,16,32. Previous batch 5 stopped by SIGTERM. Reuse audited 1,2,4 and retain 3 outside comparison.")
    pinned=ep["frozen_inference_budget_sha256"]
    if sha(prior_budget) in pinned:
        pinned.remove(sha(prior_budget))
    if sha(BUDGET) not in pinned:
        require(current["accesses"]==24 and len(current["variants"])==23, "Diagnostic usage changed; recompute prospective budget")
        pinned.append(sha(BUDGET))
    policies=ep["delegated_remote_access_policies"]
    if reservation not in policies:
        require(not any(p["id"]==reservation["id"] for p in policies),"Other delegation uses this ID")
        policies.append(reservation)
    with tempfile.TemporaryDirectory() as tmp:
        clone=Path(tmp)/"ledger.jsonl"
        clone.write_bytes(Path(ep["access_ledger_target"]).read_bytes())
        trial=StudyLedger(clone,study)
        for key in [*PANELS, f"{PREFIX}F02"]:
            trial.register(access_id=key,budget_path=BUDGET,**budget["requests"][key])
        require(trial.status()["usage"]["diagnostic_analysis"]["accesses"]==28,"Incorrect cumulative budget")
    if activate:
        if read(STUDY)!=study:
            persist_study(STUDY,(json.dumps(study,ensure_ascii=False,indent=2)+"\n").encode())
        put(HERE/"authority.json",dict(budget_sha256=sha(BUDGET),delegation=reservation),reuse=True)
    print("activated" if activate else "dry-run passed",sha(BUDGET),sha(PROTOCOL))


def reconcile():
    study=read(STUDY)
    budget=read(BUDGET)
    master=ledger(study)
    require(sha(BUDGET) in study["evaluation_protocol"]["frozen_inference_budget_sha256"]
            and sha(PROTOCOL)==budget["protocol_sha256"],"Unpinned budget or protocol")
    pull=sorted(JOURNAL.glob("*/registration.json"),key=lambda p:read(p)["registered_utc"])
    terminals={}
    for p in pull:
        out=p.with_name("outcome.json")
        if out.exists(): terminals[p.parent.name]=read(out)
    new=0
    with master._lock(),tempfile.TemporaryDirectory() as tmp:
        clone=Path(tmp)/"ledger.jsonl"
        clone.write_bytes(master.path.read_bytes())
        trial=StudyLedger(clone,study)
        registered,settled=master._read()
        events=[]
        for p in pull:
            r=read(p); key=p.parent.name
            req=budget["requests"][key]
            require(r["access_id"]==key and r["budget_sha256"]==sha(BUDGET)
                    and r["protocol_sha256"]==budget["protocol_sha256"] and r["request_sha256"]==digest(req),
                    "WSL registration identity changed")
            utc=datetime.fromisoformat(r["registered_utc"])
            require(utc.tzinfo is not None,"WSL registration has no timezone")
            if not req["subset"]:
                b=int(key[-2:])
                require(all(k in terminals and datetime.fromisoformat(terminals[k]["recorded_utc"])<=utc for k in PANELS),
                        "Winner selected before the three new candidate panels reached terminal state")
                times=[(terminals[k]["metrics"]["elapsed_seconds"],int(k[-2:])) for k in PANELS if terminals[k]["status"]=="completed"]
                times += [(r["elapsed_seconds"],int(n)) for n,r in read(PROTOCOL)["reused_panels"].items()]
                ranking=min(times)
                require(b==ranking[1], "Full run differs from timing selection")
            reg=trial.register(access_id=key,budget_path=BUDGET,**req)
            if key not in registered:
                events.append(dict(reg,registered_utc=r["registered_utc"],reconciled_utc=now(),remote_registration_sha256=sha(p)))
            else:
                require(registered[key].get("remote_registration_sha256")==sha(p),"Changed remote registration")
            if key not in terminals:
                continue
            out=p.with_name("outcome.json"); res=terminals[key]
            require(res["access_id"]==key and res["registration_sha256"]==sha(p)
                    and datetime.fromisoformat(res["recorded_utc"])>=utc,"Unbound remote terminal event")
            if res["status"]=="completed":
                audited=read(ROOT/"audit"/f"{key}.json")
                require(audited["passed"] and audited["access_id"]==key
                        and audited["expected_instructions"]==req["expected_episodes"]
                        and math.isclose(audited["elapsed_seconds"],res["metrics"]["elapsed_seconds"],rel_tol=1e-10),
                        "Missing independent timing/trajectory audit")
                require(all(sha(ROOT/"official"/key/n)==res["artifacts"][n] for n in ARTIFACTS),
                        "Synchronized artifacts do not match WSL SHA")
            term=trial.finish(key,status=res["status"],metrics=res["metrics"],resources=res["resources"],
                              decision="Report all measured throughput, select confirmation only by matched-panel time.",
                              report_path=out.relative_to(PROJECT),error=res.get("error"))
            if key not in settled:
                events.append(dict(term,recorded_utc=res["recorded_utc"],reconciled_utc=now(),remote_result_sha256=sha(out)))
            else:
                require(settled[key].get("remote_result_sha256")==sha(out),"Changed remote outcome")
        for entry in events:
            master._append(entry)
        new=len(events)
    print(f"Reconciled {len(pull)} actual starts and {len(terminals)} outcomes; {new} new events")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","activate","reconcile"))
    args=parser.parse_args();os.chdir(PROJECT)
    with (Path(str(STUDY)+".fulltrain-sidecar.lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.command=="reconcile":
            reconcile()
        else:
            pin_and_test(args.command=="activate")
