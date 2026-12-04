"""Recompute frozen U08 navigation on CPU from saved physical trajectories."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT.parent
PROJECT = OUTPUTS.parent
HISTORICAL = OUTPUTS / "memoir-spl-budget-20261204/full"
ORIGINAL_ID = "SR2-20261204-U08"
METHOD = HISTORICAL / "access" / ORIGINAL_ID / "method.json"
METHOD_SHA = "5c0bef997aaa57561ba89c98c26fb475d4255cf03e03335f826d1f16c78a9222"
ROUTE_CODE = OUTPUTS / "memoir-loop-sr2-20261203/audit/audit_routes.py"
PUBLIC = PROJECT / "results/memoir/20261204-u08-batch-seed"
FILES = ("predictions.json", "episodes.jsonl", "metrics.json", "complete.json",
         "teacher-diagnostic.json", "execution.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def persist(path, data):
    if not isinstance(data, str):
        data = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(data)
    try:
        try:
            os.link(f.name, path)
        except FileExistsError:
            check(path.read_text() == data, f"Conflicting evidence at {path}")
    finally:
        os.unlink(f.name)


def access_id(seed):
    return ORIGINAL_ID if seed == 0 else f"U08M-20261204-B2S{seed}"


def access_dir(seed):
    return (HISTORICAL if seed == 0 else ROOT) / "access" / access_id(seed)


def run_dir(seed):
    return (HISTORICAL if seed == 0 else ROOT) / "official" / access_id(seed)


def audit_file(seed):
    return ROOT / "access" / access_id(seed) / "audit.json"


def rows(run):
    with (run / "episodes.jsonl").open() as stream:
        return {r["instr_id"]: r for r in (json.loads(line) for line in stream)}


@lru_cache(maxsize=None)
def graph_edges(assets, scan):
    slots = read(assets / f"connectivity/{scan}_connectivity.json")
    edges = {}
    for i, u in enumerate(slots):
        if not u["included"]:
            continue
        for j, v in enumerate(slots[:i]):
            if v["included"] and u["unobstructed"][j]:
                check(v["unobstructed"][i], f"{scan} has an asymmetric physical edge")
                a, b = u["image_id"], v["image_id"]
                distance = math.dist([u["pose"][k] for k in (3, 7, 11)],
                                     [v["pose"][k] for k in (3, 7, 11)])
                edges[a, b] = edges[b, a] = distance
    return edges


def physical_nodes(prediction):
    nodes = (vp for segment in prediction["trajectory"] for vp in segment)
    return tuple(node for node, repeats in groupby(nodes))


def audit(seed, run, out):
    check(sha(METHOD) == METHOD_SHA, "Historical U08 fingerprint differs")
    method = read(METHOD)
    check(sha(ROUTE_CODE) == method["sources"][str(ROUTE_CODE.relative_to(OUTPUTS))],
          "Historical audit code differs")
    check(all(sha(OUTPUTS / k) == v for k, v in method["runtime"].items()), "Runtime fingerprint differs")
    spec = importlib.util.spec_from_file_location("frozen_route_audit", ROUTE_CODE)
    routes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(routes)
    hashes = {name: sha(run / name) for name in FILES}
    original = read(run_dir(0) / "complete.json")
    archived = read(access_dir(0) / "outcome.json")
    check(sha(run_dir(0) / "complete.json") == archived["files"]["complete.json"], "Reference run changed")
    execution = read(run / "execution.json")
    check(execution["access_id"] == access_id(seed), "Wrong access ID")
    check(execution["model_identity"] == method["model_identity"], "Weights differ from U08")
    check(execution["registration_sha256"] == read(access_dir(seed) / "registration.json")["registration_sha256"],
          "Registration differs from execution")
    if seed == 0:
        check(hashes == archived["files"] and execution["method_sha256"] == METHOD_SHA,
              "Archived U08 evidence changed")
    else:
        receipt = access_dir(seed) / "registration.json"
        check(execution["receipt_sha256"] == sha(receipt), "Registration receipt changed")
        check(execution["original_method_sha256"] == METHOD_SHA, "Method differs")
        check((execution["seed"], execution["batch_size"], execution["replica_seeds"]) ==
              (seed, 2, [seed, 37591 + seed]), "Execution seed or batch differs")
    complete = read(run / "complete.json")
    invariant = ("split", "panel", "replicas", "sampling", "fusion_rule", "source_commit",
                 "composite_checkpoint_sha256", "base_sha256", "adapter_sha256", "author_scorer_file_sha256",
                 "horizon", "max_pairs", "batch_size", "expected_instructions", "completed_instructions",
                 "member_ids_sha256", "assets", "source_files")
    for field in invariant:
        check(complete[field] == original[field], f"Changed U08 field: {field}")
    check((complete["seed"], complete["secondary_seed"], complete["batch_size"]) ==
          (seed, 37591 + seed, 2), "Unexpected seed or batch")
    route = routes.audit(run, routes.ASSETS)
    check(route["passed"] and route["episode_mismatch_count"] == 0, "Trajectory audit failed")
    episodes = rows(run)
    lengths = []
    for pred in read(run / "predictions.json"):
        path = physical_nodes(pred)
        edges = graph_edges(routes.ASSETS, pred["scan"])
        distance = math.fsum(edges[u, v] for u, v in zip(path, path[1:]))
        check(abs(episodes[pred["instr_id"]]["trajectory_lengths"] - distance) < 1e-5,
              f"Physical trajectory length mismatch at {pred['instr_id']}")
        lengths.append(distance)
    check(len(lengths) == 2349 and abs(mean(lengths) - read(run / "metrics.json")["lengths"]) < 1e-5,
          "Reported mean path length differs from physical edges")
    elapsed = complete["elapsed_seconds"]
    peak = complete["peak_reserved_mib"]
    check(0 < elapsed < math.inf and 0 < peak < math.inf, "Invalid elapsed time or peak memory")
    result = dict(access_id=access_id(seed), batch_size=2, seed=seed, secondary_seed=37591 + seed, route=route,
                  files=hashes, model_identity=method["model_identity"], method_sha256=METHOD_SHA,
                  source_commit=method["source_commit"], assets=complete["assets"], meters=mean(lengths),
                  elapsed_seconds=elapsed, peak_reserved_mib=peak)
    persist(out, result)
    return result


def settle_check(seed, report):
    sys.path.insert(0, str(PROJECT / "src"))
    from vln_improve.study_ledger import StudyLedger
    study = read(PROJECT / "configs/research_study.json")
    ledger = StudyLedger(PROJECT / study["evaluation_protocol"]["access_ledger_target"], study)
    entry = ledger.lookup(access_id(seed))["outcome"]
    outcome = access_dir(seed) / "outcome.json"
    check(entry and entry["event"] == "completed" and entry["report_sha256"] == sha(outcome),
          f"Ledger has no matching completed result for {access_id(seed)}")
    if seed:
        check(read(outcome)["audit_sha256"] == sha(audit_file(seed)), "Registered audit changed")
    check(all(sha(run_dir(seed) / k) == v for k, v in report["files"].items()),
          "Saved trajectory bytes differ from audited bytes")
    return sha(outcome)


def pair(reference, other, paths_ref, paths_other):
    check(reference.keys() == other.keys() == paths_ref.keys() == paths_other.keys(), "Unmatched instructions")
    rescued = sum(reference[i]["success"] == 0 and other[i]["success"] == 1 for i in reference)
    lost = sum(reference[i]["success"] == 1 and other[i]["success"] == 0 for i in reference)
    return {"rescued": rescued, "lost": lost, "net_successes": rescued - lost,
            "sr_delta_pp": 100 * (rescued - lost) / len(reference),
            "spl_delta_pp": 100 * mean(other[i]["spl"] - reference[i]["spl"] for i in reference),
            "changed_physical_routes": sum(paths_ref[i] != paths_other[i] for i in reference)}


def publish():
    reports = [read(audit_file(seed)) for seed in range(3)]
    baseline = rows(run_dir(0))
    paths = [{r["instr_id"]: physical_nodes(r) for r in read(run_dir(seed) / "predictions.json")}
             for seed in range(3)]
    cells = []
    for seed, report in enumerate(reports):
        check(report["access_id"] == access_id(seed) and report["route"]["passed"], "Wrong audit")
        cell = {k: report[k] for k in ("access_id", "seed", "secondary_seed", "batch_size", "meters",
                                        "elapsed_seconds", "peak_reserved_mib", "files")}
        cell.update(audit_sha256=sha(audit_file(seed)), outcome_sha256=settle_check(seed, report),
                    successes=report["route"]["success"], reached=report["route"]["reached"],
                    **report["route"]["recomputed_percent"])
        if seed:
            cell["versus_seed0"] = pair(baseline, rows(run_dir(seed)), paths[0], paths[seed])
        cells.append(cell)
    stats = {}
    for key in ("sr", "oracle_sr", "spl", "meters", "elapsed_seconds", "peak_reserved_mib"):
        values = [c[key] for c in cells]
        stats[key] = {"mean": mean(values), "sample_sd": stdev(values)}
    summary = dict(cells=cells, across_three_inference_seeds=stats, device="NVIDIA GeForce RTX 4060 Laptop GPU",
                   split="val_unseen", instructions_per_seed=2349, scenes=11, tours=33, horizon=5, max_pairs=10,
                   original_method_sha256=METHOD_SHA, model_identity=reports[0]["model_identity"],
                   source_commit=reports[0]["source_commit"], assets=reports[0]["assets"])
    lines = ["# U08 在固定 batch 2 下的三种子评测", "",
             (f"在同一组 2,349 条指令上，三个推理种子的平均 SR 为 **{stats['sr']['mean']:.3f}%**"
              f"（样本标准差 {stats['sr']['sample_sd']:.3f} 个百分点），平均 SPL 为 **{stats['spl']['mean']:.3f}%**"
              f"（样本标准差 {stats['spl']['sample_sd']:.3f} 个百分点）。"), "",
             "| seed | 成功数 | SR（%） | SPL（%） | 曾进入 3 米（%） | 平均路程（米） | 推理耗时（分） | 峰值预留显存（MiB） |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cells:
        lines.append(f"| {c['seed']} | {c['successes']} | {c['sr']:.3f} | {c['spl']:.3f} | {c['oracle_sr']:.3f} | "
                     f"{c['meters']:.3f} | {c['elapsed_seconds']/60:.1f} | {c['peak_reserved_mib']:.0f} |")
    lines.append("")
    for c in cells[1:]:
        pair_result = c["versus_seed0"]
        lines.append(f"与 seed 0 逐条配对，seed {c['seed']} 挽回 {pair_result['rescued']} 条、损失 {pair_result['lost']} 条，"
                     f"净变化 {pair_result['net_successes']:+d} 条，SPL 相差 {pair_result['spl_delta_pp']:+.3f} 个百分点。")
        lines.append("")
    lines.extend(["三组评测均在 RTX 4060 Laptop GPU 上使用冻结的 U08 权重、H=5、P=10 和 batch 2。"
                  "两个采样副本的种子依次为 (0, 37591)、(1, 37592)、(2, 37593)。seed 0 复用上一轮已登记的轨迹。"
                  "每组均覆盖开发验证集 val_unseen 的 11 个场景、33 条完整 tour。", "",
                  "三组 SR、SPL、曾进入 3 米的成功率与逐条轨迹结果均经原始标注和连通图复算，"
                  "每条实际移动边及路程也已核对。[逐组指标、模型与轨迹 SHA-256](summary.json)", ""])
    persist(PUBLIC / "summary.json", summary)
    persist(PUBLIC / "README.md", "\n".join(lines))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    cell = modes.add_parser("cell")
    cell.add_argument("--batch", type=int, choices=(2,), default=2)
    cell.add_argument("--seed", type=int, choices=range(3), required=True)
    cell.add_argument("--run", type=Path)
    cell.add_argument("--out", type=Path)
    modes.add_parser("publish")
    args = parser.parse_args()
    if args.action == "cell":
        result = audit(args.seed, args.run or run_dir(args.seed), args.out or audit_file(args.seed))
        print(result["access_id"], result["route"]["success"], result["route"]["recomputed_percent"])
    else:
        print(publish()["across_three_inference_seeds"])
