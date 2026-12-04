"""Compare frozen U08 runs on matching val_unseen instructions without running inference."""
import argparse
from functools import lru_cache
import hashlib
import importlib.util
from itertools import groupby
import json
from pathlib import Path
from statistics import mean

import networkx as nx
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
PUBLIC = PROJECT / "results/memoir/20261205-u08-batch-quality"
FIELDS = {"SR": ("success", "sr", 100), "SPL": ("spl", "spl", 100),
          "Oracle SR": ("oracle_success", "oracle_sr", 100), "TL": ("trajectory_lengths", "lengths", 1),
          "NE": ("nav_error", "nav_error", 1), "nDTW": ("nDTW", "nDTW", 100),
          "SDTW": ("SDTW", "SDTW", 100), "CLS": ("CLS", "CLS", 100)}
LABELS = [*FIELDS, "t-nDTW"]


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def index(rows):
    by_id = {r["instr_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate instruction")
    return by_id


def load_run(item, outputs, assets, tours, toolkit):
    folder = outputs / item["folder"]
    for name, digest in item["files"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"Source differs: {folder/name}")
    complete = read(folder / "complete.json")
    if (complete["seed"], complete["secondary_seed"], complete["batch_size"],
        complete["horizon"], complete["max_pairs"], complete["replicas"]) != (0,37591,item["batch"],5,10,2):
        raise ValueError("Changed batch, seed, or model arguments")
    for key in ("tours_iVLN.json", *[f"connectivity/{s}_connectivity.json" for s in tours]):
        if asset_sha(assets / key) != complete["assets"][key]:
            raise ValueError("Dataset changed: " + key)
    plan = {s:[t if item["full"] else t[:6] for t in group] for s,group in tours.items()}
    ids = {i for group in plan.values() for t in group for i in t}
    pred = index(read(folder/"predictions.json"))
    episodes = index([json.loads(l) for l in (folder/"episodes.jsonl").read_text().splitlines()])
    assert ids == episodes.keys() == pred.keys() and len(ids) == (2349 if item["full"] else 198)
    tour_scores = {}
    for scan, group in plan.items():
        distances = graph(assets, scan, toolkit)
        for t in group:
            assert all(episodes[i]["scan"] == pred[i]["scan"] == scan for i in t)
            # The Memoir Table II tour evaluator uses each action segment's head.
            # Reassemble by the original tour order, independently of rollout/batch order.
            predicted = [[seg[0] for seg in pred[i]["trajectory"]] for i in t]
            score = 100 * toolkit.tour_ndtw(predicted, [pred[i]["gt_path"] for i in t], distances)
            tour_scores.update(dict.fromkeys(t, score))
    points = {i:[episodes[i][field]*scale for field,_,scale in FIELDS.values()]+[tour_scores[i]] for i in ids}
    metrics = dict(zip(LABELS,np.mean([points[i] for i in sorted(ids)],axis=0).tolist()))
    original = read(folder / "metrics.json")
    assert all(abs(metrics[key]-original[field]) < 1e-8 for key,(_,field,_) in FIELDS.items())
    paths = {i:tuple(k for k,_ in groupby(v for seg in p["trajectory"] for v in seg)) for i,p in pred.items()}
    return dict(metrics=metrics, records=episodes, paths=paths, points=points, source=item,
                successes=sum(bool(e["success"]) for e in episodes.values()))


asset_sha = lru_cache(maxsize=None)(sha)


@lru_cache(maxsize=None)
def graph(assets, scan, toolkit):
    return toolkit.graph_distances(assets / "connectivity" / (scan+"_connectivity.json"), nx)


def compare(base, test, bootstrap=0):
    a,b = base["records"], test["records"]
    assert a.keys()==b.keys() and all(a[i]["scan"]==b[i]["scan"] for i in a)
    lost = sum(a[i]["success"] > b[i]["success"] for i in a)
    rescued = sum(a[i]["success"] < b[i]["success"] for i in a)
    scenes = sorted({x["scan"] for x in a.values()})
    totals = []
    by_scene = {}
    for s in scenes:
        ids=sorted(i for i,x in a.items() if x["scan"]==s)
        delta=np.asarray([test["points"][i] for i in ids])-np.asarray([base["points"][i] for i in ids])
        totals.append([len(ids), *delta.sum(axis=0)])
        by_scene[s] = {"n":len(ids), "success_delta":int(round(delta[:,0].sum()/100))}
    out = dict(rescued=rescued,lost=lost,both_success=base["successes"]-lost,both_failure=len(a)-test["successes"]-lost,
               changed_physical_paths=sum(base["paths"][i]!=test["paths"][i] for i in a),
               changed_final_viewpoint=sum(base["paths"][i][-1]!=test["paths"][i][-1] for i in a),
               delta={key:test["metrics"][key]-base["metrics"][key] for key in LABELS})
    if bootstrap:
        group = np.asarray(totals)
        draws=np.random.default_rng(0).integers(len(scenes),size=(bootstrap,len(scenes)))
        sums=group[draws].sum(axis=1)
        bounds=np.percentile(sums[:,1:]/sums[:,:1],[2.5,97.5],axis=0)
        out.update(scene_bootstrap_95=dict(zip(LABELS,bounds.T.tolist())),by_scene=by_scene)
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--outputs",type=Path,default=PROJECT/"outputs")
    cli.add_argument("--r2r",type=Path,default=PROJECT/"outputs/memoir-colab-20261119/assets/datasets/R2R")
    cli.add_argument("--output",type=Path,default=PUBLIC/"summary.json")
    args=cli.parse_args()
    protocol=read(PUBLIC/"protocol.json")
    helper=PROJECT/protocol["tour_metric_helper"]
    if sha(helper)!=protocol["tour_metric_helper_sha256"]:
        raise ValueError("Frozen tour evaluator changed")
    spec=importlib.util.spec_from_file_location("tour_metrics",helper)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tours=read(args.r2r/"tours_iVLN.json")["val_unseen"]
    runs={r["id"]:load_run(r,args.outputs,args.r2r,tours,module) for r in protocol["sources"]}
    full={r["source"]["batch"]:r for r in runs.values() if r["source"]["full"]}
    panel={r["source"]["batch"]:r for r in runs.values() if not r["source"]["full"]}
    data={"protocol_sha256":sha(PUBLIC/"protocol.json"),"full":{},"panel":{},
          "full_b8_minus_b2":compare(full[2],full[8],bootstrap=10000),"panel_b8_minus_each":{}}
    for block, collection in (("full",full),("panel",panel)):
        for batch, r in collection.items():
            data[block][batch]=dict(access_id=r["source"]["id"],successes=r["successes"],metrics=r["metrics"],
                                    reached=sum(bool(e["oracle_success"]) for e in r["records"].values()),
                                    instructions=len(r["records"]))
    for batch,r in panel.items():
        if batch!=8:
            data["panel_b8_minus_each"][batch]=compare(r,panel[8])
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
