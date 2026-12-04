"""Verify a saved, complete val_unseen run on CPU using the historical graph and route audit."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1]
LIB = OUTPUTS / "memoir-author-nav-pretrain-4x768-20261129/tools/recompute_metrics.py"
LIB_SHA = "de7f25d14d51184d3db65836dc130d95f6e8cfc30e74bca0f5a91ff2f65a80a8"
ASSETS = OUTPUTS / "memoir-colab-20261119/assets/datasets/R2R"
N = 2349
EPS = 1e-8
FIELDS = ("success", "oracle_success", "spl")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(rows, key):
    result = {}
    for row in rows:
        identifier = row[key]
        require(identifier not in result, f"Duplicate {key} {identifier}")
        result[identifier] = row
    return result


def audit(run, r2r):
    require(sha(LIB) == LIB_SHA, "Historical audit implementation changed")
    spec = importlib.util.spec_from_file_location("ir2r_offline", LIB)
    audit_lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit_lib)
    inputs = ("predictions.json", "episodes.jsonl", "metrics.json", "complete.json")
    hashes = {name: sha(run / name) for name in inputs}
    read = audit_lib.read_json
    complete = read(run / "complete.json")
    require(complete["split"] == "val_unseen" and complete["completed_instructions"] == complete["expected_instructions"] == N,
            "Expected a complete 2,349-instruction val_unseen run")
    gt_file = "annotations/R2R_val_unseen_enc.json"
    tours_file = "tours_iVLN.json"
    tours = read(r2r / tours_file)["val_unseen"]
    refs = indexed((dict(instr_id=f"{r['path_id']}_{j}",scan=r["scan"],path=r["path"])
                    for r in read(r2r / gt_file) for j in range(len(r["instructions"]))), "instr_id")
    predictions = indexed(read(run / "predictions.json"), "instr_id")
    with (run / "episodes.jsonl").open() as f:
        reported = indexed((json.loads(line) for line in f), "instr_id")
    tour_ids = [i for scan,groups in tours.items() for group in groups for i in group]
    require(len(tours) == 11 and sum(map(len,tours.values())) == 33 and len(tour_ids) == len(predictions) == N,
            "Official IR2R tour coverage differs")
    require(predictions.keys() == reported.keys() == refs.keys() == set(tour_ids), "Membership differs")
    for scan, groups in tours.items():
        require(all(refs[i]["scan"] == scan for group in groups for i in group), f"Tour scene mismatch {scan}")
    member_sha = hashlib.sha256(json.dumps(sorted(refs), separators=(",",":")).encode()).hexdigest()
    require(member_sha == complete["member_ids_sha256"], "Member SHA differs")
    graph_files = {s: f"connectivity/{s}_connectivity.json" for s in tours}
    assets = {name: sha(r2r / name) for name in (gt_file, tours_file, *graph_files.values())}
    require(all(digest == complete["assets"][name] for name, digest in assets.items()), "Source data SHA mismatch")
    graphs = {scan:audit_lib.graph_distances(r2r / name,nx) for scan,name in graph_files.items()}

    all_values = {k: [] for k in FIELDS}
    maximum = {k: 0.0 for k in FIELDS}
    diffs = []
    for key in sorted(refs):
        gt, pred, report = refs[key], predictions[key], reported[key]
        require(gt["scan"] == pred["scan"] == report["scan"] and gt["path"] == pred["gt_path"],
                f"{key}: scene or saved reference path differs from original annotations")
        dist = graphs[gt["scan"]]
        values = audit_lib.episode_metrics(pred,gt["path"],dist,np)
        goal = gt["path"][-1]
        closest = min(dist[vp][goal] for segment in pred["trajectory"] for vp in segment)
        result = {"success": int(values["sr"]), "oracle_success": int(closest < 3.0), "spl": float(values["spl"])}
        for metric, value in result.items():
            saved = report[metric]
            require(math.isfinite(saved), f"{key}: invalid saved {metric}")
            all_values[metric].append(value)
            delta = abs(saved - value)
            maximum[metric] = max(maximum[metric], delta)
            if delta > (EPS if metric == "spl" else 0.0):
                diffs.append(dict(instr_id=key,metric=metric,recomputed=value,reported=saved,absolute_error=delta))
    metrics = {name:100*math.fsum(all_values[column])/N for name,column in zip(("sr","oracle_sr","spl"), FIELDS)}
    saved = read(run / "metrics.json")
    aggregate_delta = {m: metrics[m]-saved[m] for m in metrics}
    return dict(passed=not diffs and all(math.isfinite(v) and abs(v)<=EPS for v in aggregate_delta.values()),
                instructions=N, scenes=len(graphs), tours=sum(map(len,tours.values())),
                success=sum(all_values["success"]), reached=sum(all_values["oracle_success"]),
                recomputed_percent=metrics, reported_percent={m:saved[m] for m in metrics},
                aggregate_delta_pp=aggregate_delta, maximum_absolute_per_episode_difference=maximum,
                episode_mismatch_count=len({d["instr_id"] for d in diffs}), mismatches=diffs,
                run=str(run.resolve()), sha256_files=hashes, sha256_reference_assets=assets,
                member_ids_sha256=member_sha, historical_audit_sha256=LIB_SHA, wrapper_sha256=sha(Path(__file__)),
                numpy=np.__version__, networkx=nx.__version__, absolute_tolerance=EPS,
                definition="All finalized trajectory segments flattened, geodesic distance <3 m, SPL uses annotated path length.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--r2r",type=Path,default=ASSETS)
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()
    report = audit(args.run,args.r2r)
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.report.exists():
        require(args.report.read_text() == encoded, f"Existing result differs: {args.report}")
    else:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        with args.report.open("x") as f:
            f.write(encoded)
    print(json.dumps({k:report[k] for k in ("passed","instructions","success","reached","recomputed_percent","episode_mismatch_count")}))
    raise SystemExit(0 if report["passed"] else 1)
