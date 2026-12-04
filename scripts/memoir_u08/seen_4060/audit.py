"""Independently score the seen trajectories against connectivity and annotations."""
import argparse
import hashlib
import heapq
import json
import math
from functools import lru_cache
from pathlib import Path
import statistics

METRICS = {"sr":"success","oracle_sr":"oracle_success","spl":"spl","nDTW":"nDTW",
           "SDTW":"SDTW","CLS":"CLS","action_steps":"action_steps","steps":"trajectory_steps",
           "lengths":"trajectory_lengths","nav_error":"nav_error","oracle_error":"oracle_error"}
PERCENT = {"sr","oracle_sr","spl","nDTW","SDTW","CLS"}
LABELS = [("lengths","TL（米）"),("nav_error","NE（米）"),("nDTW","nDTW（%）"),
          ("sr","SR（%）"),("spl","SPL（%）"),("t-nDTW","t-nDTW（%）"),("oracle_sr","Oracle SR（%）")]


def read(file):
    return json.loads(file.read_bytes())


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check(actual, expected):
    if not math.isclose(actual, expected, abs_tol=1e-6, rel_tol=1e-8):
        raise ValueError(f"Independent value {actual} differs from recorded {expected}")


@lru_cache(maxsize=None)
def graph(assets,scene):
    nodes=read(assets/"connectivity"/(scene+"_connectivity.json"))
    g={a["image_id"]:{} for a in nodes if a["included"]}
    for i,a in enumerate(nodes):
        if not a["included"]:continue
        for j,b in enumerate(nodes[:i]):
            if b["included"] and a["unobstructed"][j]:
                assert b["unobstructed"][i]
                dist=math.sqrt(sum((a["pose"][k]-b["pose"][k])**2 for k in (3,7,11)))
                u,v=a["image_id"],b["image_id"]
                g[u][v]=g[v][u]=dist
    return g


@lru_cache(maxsize=None)
def shortest(assets,scene,start):
    g=graph(assets,scene)
    best={start:0.}
    heap=[(0.,start)]
    while heap:
        dist,u=heapq.heappop(heap)
        if dist!=best[u]:continue
        for v,w in g[u].items():
            new=dist+w
            if new<best.get(v,math.inf):
                best[v]=new
                heapq.heappush(heap,(new,v))
    return best


def length(seq,edges):
    return math.fsum(edges[u][v] for u,v in zip(seq,seq[1:]) if u!=v)


def ndtw(a,b,dist,alignment=None):
    """Symmetric1 DTW; each constrained reference column admits a single query index."""
    allowed=alignment or {}
    prev=[0.]+[math.inf]*len(b)
    for i,u in enumerate(a):
        row=[math.inf]*(len(b)+1)
        distances=dist(u)
        for j,v in enumerate(b):
            if allowed.get(j,i)==i or (i==0 and j==0):
                row[j+1]=distances[v]+min(prev[j],prev[j+1],row[j])
        prev=row
    return math.exp(-prev[-1]/(3*len(b)))


def tour_ndtw(parts,gt_parts,dist):
    query,reference=[],[]
    align={}
    for seq,gt in zip(parts,gt_parts):
        if query:
            align[len(reference)-1]=len(query)-1
            align[len(reference)]=len(query)
        query.extend(seq)
        reference.extend(gt)
    return ndtw(query,reference,dist,align)


def scores(pred,gt,dist,edges):
    runs=pred["trajectory"]
    path=[node for segment in runs for node in segment]
    assert pred["gt_path"]==gt and path[0]==gt[0]
    physical,reference=length(path,edges),length(gt,edges)
    navigation=dist(gt[-1])[path[-1]]
    oracle=min(dist(gt[-1])[v] for v in path)
    success=float(navigation<3.)
    agreement=ndtw(path,gt,dist)
    coverage=statistics.mean(math.exp(-min(dist(u)[v] for v in path)/3) for u in gt)
    expected=coverage*reference
    return dict(success=success,oracle_success=float(oracle<3),spl=success*reference/max(reference,physical,.01),
                nav_error=navigation,oracle_error=oracle,nDTW=agreement,SDTW=success*agreement,
                CLS=coverage*expected/(expected+abs(expected-physical)),action_steps=len(runs)-1,
                trajectory_steps=len(path)-1,trajectory_lengths=physical)


def audit(run,assets,config,seed):
    cfg=read(config)
    meta=read(run/"complete.json")
    execution=read(run/"execution.json")
    assert execution["config_sha256"]==sha(config) and execution["execution_seeds"]==[seed,37591+seed]
    assert meta["assets"]==cfg["assets"] and execution["model_identity"]==cfg["model_identity"]
    for k in ("split","source_commit","horizon","max_pairs","batch_size","member_ids_sha256","composite_checkpoint_sha256"):
        assert meta[k]==cfg[k], k
    assert meta["expected_instructions"]==meta["completed_instructions"]==1011
    assert meta["seed"]==seed and meta["secondary_seed"]==37591+seed and meta["replicas"]==2
    for name,expected in cfg["assets"].items():
        if not name.startswith("features/"):assert sha(assets/name)==expected
    ann={f"{r['path_id']}_{n}":r for r in read(assets/"annotations/R2R_val_seen_enc.json")
         for n in range(len(r["instructions"]))}
    tours=read(assets/"tours_iVLN.json")["val_seen"]
    ids={i for group in tours.values() for tour in group for i in tour}
    members=hashlib.sha256(json.dumps(sorted(ids),separators=(",",":")).encode()).hexdigest()
    assert members==cfg["member_ids_sha256"] and len(tours)==53 and sum(map(len,tours.values()))==159
    pred=read(run/"predictions.json")
    episodes=[json.loads(l) for l in (run/"episodes.jsonl").read_text().splitlines()]
    p={r["instr_id"]:r for r in pred}
    rows={r["instr_id"]:r for r in episodes}
    assert rows.keys()==p.keys()==ids and len(pred)==len(episodes)==len(ids)==1011
    recorded=read(run/"metrics.json")
    native_tours=read(run/"tour-metrics.json")
    native={(t["scene"],t["tour"]):t for t in native_tours}
    assert len(native)==len(native_tours)==159
    recomputed=[]
    sums={k:0. for k in ("t-nDTW","t-sr","t-spl")}
    for scene,group in tours.items():
        distances=lambda u:shortest(assets,scene,u)
        g=graph(assets,scene)
        for n,tour in enumerate(group):
            query,gold=[],[]
            ws,w_spl,w_sr=0.,0.,0.
            for i in tour:
                assert scene==ann[i]["scan"]==rows[i]["scan"]==p[i]["scan"]
                gt=ann[i]["path"]
                actual=scores(p[i],gt,distances,g)
                for k,v in actual.items():check(v,rows[i][k])
                recomputed.append(actual)
                # Memoir tour nDTW uses the first viewpoint of each action segment.
                query.append([seg[0] for seg in p[i]["trajectory"]])
                gold.append(gt)
                goal_dist=distances(gt[0])[gt[-1]]
                check(goal_dist,p[i]["gt_length"])
                w=max(goal_dist,actual["trajectory_lengths"])/goal_dist
                ws+=w
                w_sr+=w*actual["success"]
                w_spl+=w*actual["spl"]
            local={"t-nDTW":tour_ndtw(query,gold,distances),"t-sr":w_sr/ws,"t-spl":w_spl/ws}
            for k,v in local.items():
                check(v,native[(scene,n)][k])
                sums[k]+=v*len(tour)
    metrics={key:statistics.mean(r[col] for r in recomputed)*(100 if key in PERCENT else 1)
             for key,col in METRICS.items()}
    metrics.update({k:100*v/len(ids) for k,v in sums.items()})
    for k,v in metrics.items():check(v,recorded[k])
    assert metrics.keys()==recorded.keys()
    return dict(seed=seed,secondary_seed=37591+seed,successes=int(sum(r["success"] for r in recomputed)),
                metrics=recorded,elapsed_seconds=meta["elapsed_seconds"],peak_reserved_mib=meta["peak_reserved_mib"],
                checked_instructions=len(ids),checked_tours=len(native),source_files=meta["source_files"],
                execution=execution,files={f.name:sha(f) for f in sorted(run.iterdir()) if f.is_file()})


def publish(cells,config,out):
    cfg=read(config)
    stats={k:{"mean":statistics.mean(r["metrics"][k] for r in cells),
              "sample_sd":statistics.stdev(r["metrics"][k] for r in cells)} for k in cells[0]["metrics"]}
    summary=dict(split="val_seen",batch_size=4,device="NVIDIA GeForce RTX 4060 Laptop GPU",cells=cells,
                 mean_and_sample_sd=stats,config_sha256=sha(config),model_identity=cfg["model_identity"],
                 original_method_sha256=cfg["original_method_sha256"],source_commit=cfg["source_commit"],
                 member_ids_sha256=cfg["member_ids_sha256"],asset_sha256=cfg["assets"])
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    lines=["# U08 的 val_seen 三种子结果","",
           f"RTX 4060 Laptop 使用 batch 4，三个评测种子的平均 SR 为 **{stats['sr']['mean']:.3f}%**，平均 SPL 为 **{stats['spl']['mean']:.3f}%**。","",
           "| seed | 成功数 / 1,011 | "+" | ".join(label for _,label in LABELS)+" |",
           "|---:|---:|"+"---:|"*len(LABELS)]
    for r in cells:
        lines.append("| "+str(r["seed"])+" | "+str(r["successes"])+" | "+" | ".join(f"{r['metrics'][k]:.3f}" for k,_ in LABELS)+" |")
    lines.append("| 均值 ± 样本标准差 | — | "+" | ".join(f"{stats[k]['mean']:.3f} ± {stats[k]['sample_sd']:.3f}" for k,_ in LABELS)+" |")
    lines+=["","每个 seed 使用相同 U08 权重，覆盖全部 53 个场景、159 个 tour 和 1,011 条指令。两份副本的种子为 s 和 37591+s，H=5、P=10。"
            "每条物理轨迹、指令指标和 tour 指标均按原始标注和连通图独立复算。"
            "三个种子刻画固定权重的推理波动。[完整指标、耗时与 SHA](summary.json)",""]
    (out/"README.md").write_text("\n".join(lines))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-root",type=Path,required=True,help="Directory containing official/seed-*")
    cli.add_argument("--assets",type=Path,required=True,help="Original datasets/R2R directory")
    cli.add_argument("--config",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--seed",type=int,choices=(0,1,2),help="Audit only one completed cell")
    opt=cli.parse_args()
    seeds=[opt.seed] if opt.seed is not None else [0,1,2]
    audited=[audit(opt.run_root/"official"/f"seed-{s}",opt.assets,opt.config,s) for s in seeds]
    if opt.seed is None: publish(audited,opt.config,opt.output)
    print([(c["seed"],c["successes"],c["metrics"]["sr"],c["metrics"]["spl"]) for c in audited])
