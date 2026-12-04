"""Audit the fixed-U08 speed experiment locally or on the RTX 4060 host."""
import argparse
from functools import lru_cache
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OLD = RUNS / "memoir-spl-budget-20261204/full"
ORIGINAL = "SR2-20261204-U08"
PREFIX = "U08SPD3-20261205-"
PREVIOUS = RUNS / "memoir-u08-speed-r2-20261205"
BATCHES = (1, 2, 4, 8, 16, 32)
REUSED = {b: f"U08SPD2-20261205-P{b:02d}" for b in (1, 2, 4)}
PANEL_IDS = {b: REUSED.get(b, PREFIX + f"P{b:02d}") for b in BATCHES}
ORIGINAL_METHOD = "5c0bef997aaa57561ba89c98c26fb475d4255cf03e03335f826d1f16c78a9222"
ARCHIVE_COMPLETE = "de9d8138cb670f0c12da0c27fcbab547728b476149daee315c4edeb59627bb43"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, contents):
    if not isinstance(contents, str):
        contents = json.dumps(contents, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as f:
        f.write(contents)
    os.replace(f.name, path)


def find_assets():
    candidates = [RUNS / "memoir-colab-20261119/assets/datasets/R2R",
                  Path("/home/xxl/memoir-disk-20261116/assets/full-20261119/datasets/R2R")]
    return next(p for p in candidates if (p / "tours_iVLN.json").is_file())


@lru_cache(maxsize=None)
def edges(assets, scene):
    nodes = load(assets / "connectivity" / (scene + "_connectivity.json"))
    graph = {n["image_id"]: {} for n in nodes if n["included"]}
    for i, a in enumerate(nodes):
        if not a["included"]:
            continue
        for j, b in enumerate(nodes[:i]):
            if not b["included"] or not a["unobstructed"][j]:
                continue
            require(b["unobstructed"][i], "Asymmetric navigation graph")
            distance = math.sqrt(sum((a["pose"][k] - b["pose"][k]) ** 2 for k in (3, 7, 11)))
            u, v = a["image_id"], b["image_id"]
            graph[u][v] = graph[v][u] = distance
    return graph


@lru_cache(maxsize=None)
def goal_distances(assets, scene, goal):
    graph = edges(assets, scene)
    distance = {goal: 0.0}
    heap = [(0.0, goal)]
    while heap:
        d, u = heapq.heappop(heap)
        if d != distance[u]:
            continue
        for v, weight in graph[u].items():
            if v not in distance or d + weight < distance[v]:
                distance[v] = d + weight
                heapq.heappush(heap, (d + weight, v))
    return distance


def path_length(path, graph):
    return math.fsum(graph[u][v] for u, v in zip(path, path[1:]) if u != v)


def indexed(rows):
    table = {}
    for r in rows:
        i = r["instr_id"]
        require(i not in table, "Duplicate prediction or episode: " + i)
        table[i] = r
    return table


def setup_roster(assets, panel, batch):
    tours = load(assets / "tours_iVLN.json")["val_unseen"]
    groups = [tr[:6] if panel else tr for group in tours.values() for tr in group]
    require(len(tours) == 11 and len(groups) == 33 and 1 <= batch <= 33, "Unexpected roster or batch")
    expected = {i for group in groups for i in group}
    require(len(expected) == (198 if panel else 2349), "Unexpected number of unique IDs")
    random.Random(0).shuffle(groups)
    # Native .test waits for a repeat and finishes the whole last cluster.
    enqueued = groups + groups[:batch - len(groups) % batch]
    visits = sum(map(len, enqueued))
    calls = sum(max(len(t) for t in enqueued[j:j + batch]) for j in range(0, len(enqueued), batch))
    return expected, visits, calls


def verify_episodes(run, expected, assets):
    refs = {f"{r['path_id']}_{j}": r for r in load(assets / "annotations/R2R_val_unseen_enc.json")
            for j in range(len(r["instructions"]))}
    pred = indexed(load(run / "predictions.json"))
    with (run / "episodes.jsonl").open() as stream:
        episodes = indexed(json.loads(line) for line in stream)
    require(expected == pred.keys() == episodes.keys(), "Wrong IDs or incomplete results")
    scores = {"sr": [], "spl": [], "oracle_sr": []}
    for i, p in pred.items():
        r, e = refs[i], episodes[i]
        scene, gt = r["scan"], r["path"]
        require(p["scan"] == e["scan"] == scene and gt == p["gt_path"], "Wrong scan or reference for " + i)
        path = [v for segment in p["trajectory"] for v in segment]
        require(path and path[0] == gt[0], "Wrong start at " + i)
        graph = edges(assets, scene)
        distances = goal_distances(assets, scene, gt[-1])
        physical = path_length(path, graph)
        reference = path_length(gt, graph)
        success = int(distances[path[-1]] < 3.0)
        oracle = int(min(distances[v] for v in path) < 3.0)
        spl = success * reference / max(reference, physical, 0.01)
        require(abs(e["trajectory_lengths"] - physical) < 1e-5 and abs(e["spl"] - spl) < 1e-8
                and e["success"] == success and e["oracle_success"] == oracle, "Route mismatch " + i)
        for k, value in (("sr", success), ("spl", spl), ("oracle_sr", oracle)):
            scores[k].append(value)
    recomputed = {k:100 * statistics.mean(v) for k,v in scores.items()}
    saved = load(run / "metrics.json")
    require(all(abs(value - saved[k]) < 1e-8 for k, value in recomputed.items()), "Aggregate score mismatch")
    return recomputed


def audit(key, assets):
    archived = key == ORIGINAL
    origin = OLD if archived else PREVIOUS if key in REUSED.values() else ROOT
    run = origin / "official" / key
    old_run = OLD / "official" / ORIGINAL
    require(sha(old_run / "complete.json") == ARCHIVE_COMPLETE and
            sha(OLD / "access" / ORIGINAL / "method.json") == ORIGINAL_METHOD, "Frozen U08 changed")
    c = load(run / "complete.json")
    base = load(old_run / "complete.json")
    for k in ("split", "seed", "secondary_seed", "replicas", "horizon", "max_pairs", "sampling",
              "fusion_rule", "source_commit", "composite_checkpoint_sha256", "base_sha256",
              "adapter_sha256", "author_scorer_file_sha256", "assets"):
        require(c[k] == base[k], "Model, seed or assets differ: " + k)
    panel = key in PANEL_IDS.values()
    require(archived or panel or key in {PREFIX + f"F{b:02d}" for b in BATCHES}, "Out-of-scope access ID")
    batch = c["batch_size"]
    require(archived or int(key[-2:]) == batch, "Batch differs from access")
    expected, visits, calls = setup_roster(assets, panel, batch)
    n = len(expected)
    member_sha = hashlib.sha256(json.dumps(sorted(expected), separators=(",", ":")).encode()).hexdigest()
    require(c["expected_instructions"] == c["completed_instructions"] == n and
            member_sha == c["member_ids_sha256"], "Wrong member identity/count")
    for name, digest in base["assets"].items():
        if not name.startswith("features/"):
            require(sha(assets / name) == digest, "Original dataset file changed: " + name)
    scores = verify_episodes(run, expected, assets)
    elapsed = c["elapsed_seconds"]
    mem = c["peak_reserved_mib"]
    require(math.isfinite(elapsed) and elapsed > 0 and math.isfinite(mem) and mem > 0, "Invalid cost")
    speed = {}
    paths = ["predictions.json","episodes.jsonl","metrics.json","complete.json","execution.json"]
    if not archived:
        speed = load(run / "speed.json")
        paths.append("speed.json")
        require(load(run / "execution.json")["access_id"] == key, "Execution ID differs")
        require(int((run.parent / (key + ".exit")).read_text()) == 0, "Unsuccessful exit")
        require(speed["returned_instructions"] == visits and speed["rollout_calls"] == calls,
                f"Native wrapped visits/calls differ from expected {visits}/{calls}: {speed}")
        wall = load(run.parent / (key + ".wall.json"))
        costs = [speed[k] for k in ("navigation_seconds", "scoring_seconds", "output_seconds")]
        require(speed["mode"] == ("panel" if panel else "full") and
                speed["batch_size"] == batch and speed["scored_instructions"] == n, "Wrong timing scope")
        require(all(math.isfinite(t) and t >= 0 for t in costs) and speed["setup_seconds"] > 0
                and abs(sum(costs) - elapsed) < 1e-5 and abs(speed["elapsed_seconds"] - elapsed) < 1e-5
                and wall["process_wall_seconds"] + 0.5 >= speed["setup_seconds"] + elapsed
                and speed["peak_reserved_mib"] == mem, "Inconsistent timing or memory")
        speed["wall_seconds"] = wall["process_wall_seconds"]
    results = dict(access_id=key, passed=True, full=not panel, batch_size=batch, expected_instructions=n,
                   member_ids_sha256=member_sha, results_sha256={name:sha(run / name) for name in paths},
                   elapsed_seconds=elapsed, throughput_per_minute=n * 60 / elapsed, peak_reserved_mib=mem,
                   expected_native_visits=visits, expected_native_calls=calls, measured=speed,
                   original_method_sha256=ORIGINAL_METHOD, source_commit=c["source_commit"],
                   scores=scores, mismatches=0)
    save(ROOT / "audit" / (key + ".json"), results)
    return results


def rate(row):
    return row["throughput_per_minute"]


def publish(output, assets):
    outcomes = {key: load(PREVIOUS / "access" / key / "outcome.json") for key in REUSED.values()}
    for path in sorted((ROOT / "access").glob(PREFIX + "*/outcome.json")):
        q = load(path)
        require(path.parent.name == q["access_id"], "Outcome ID mismatch")
        outcomes[q["access_id"]] = q
    panel_ids = list(PANEL_IDS.values())
    require({k for k in outcomes if "P" == k[-3]} == set(panel_ids), "Expected exactly the six power-of-two panels")
    require(all(load((PREVIOUS if k in REUSED.values() else ROOT) / "access" / k / "registration.json")["access_id"] == k
                for k in panel_ids), "Source registration differs")
    require(all(key in outcomes for key in panel_ids), "Missing panel outcome")
    base = audit(ORIGINAL, assets)
    rows = {ORIGINAL: base}
    for key, q in outcomes.items():
        if q["status"] == "failed":
            require(q["exit_code"] != 0 and q["error"], "Failure record lacks exit status")
            continue
        require(q["status"] == "completed", "Result still pending: " + key)
        r = audit(key, assets)
        require(all(q["artifacts"][k] == v for k, v in r["results_sha256"].items()) and
                abs(q["metrics"]["elapsed_seconds"] - r["elapsed_seconds"]) < 1e-6 and
                abs(q["metrics"]["throughput_per_minute"] - rate(r)) < 1e-8, "Registered result differs")
        rows[key] = r
    panels = [rows[k] for k in panel_ids if k in rows]
    require(panels, "No successful panel timing")
    best = min(panels, key=lambda r: (-rate(r), r["batch_size"]))
    selected = PREFIX + f"F{best['batch_size']:02d}"
    require({k for k in outcomes if k.startswith(PREFIX + "F")} == {selected},
            "Exactly one newly measured full access must correspond to the fastest panel batch")
    winner = rows.get(selected)
    full = [base] + ([winner] if winner else [])
    failures = {k: {"error":q["error"], "exit_code":q["exit_code"], "wall_seconds":q["resources"]["process_wall_seconds"]}
                for k, q in outcomes.items() if q["status"] == "failed"}
    previous_id = "U08SPD-20261205-P02"
    previous_path = RUNS / "memoir-u08-speed-20261205/access" / previous_id / "outcome.json"
    previous = load(previous_path)
    require(previous["access_id"] == previous_id and previous["status"] == "failed", "Original failure missing")
    summary = dict(device="RTX 4060 Laptop 8188 MiB", split="val_unseen", seed=0, secondary_seed=37591,
                   horizon=5, max_pairs=10, threads=3, measured=rows, failures=failures,
                   prior_failed_attempt=previous, prior_failed_outcome_sha256=sha(previous_path),
                   batches=list(BATCHES), panel_access_ids=PANEL_IDS, reused_panel_access_ids=REUSED,
                   best_panel_batch=best["batch_size"], selected_full_access=selected,
                   ratio_vs_archived_b2=rate(winner)/rate(base) if winner else None, panel_count=len(panel_ids))
    lead = (f"短面板中最快的 **batch {best['batch_size']}** 在全量 2,349 条指令上"
            f"实测 **{winner['elapsed_seconds']/60:.2f} 分钟**，吞吐 **{rate(winner):.2f} 条/分钟**，"
            f"为同机历史 batch 2 的 **{rate(winner)/rate(base):.2f} 倍**。") if winner else (
            f"短面板中最快的是 batch {best['batch_size']}。该配置的全量评测退出码为 "
            f"{failures[selected]['exit_code']}，全量吞吐未取得。")
    t = ["# RTX 4060 Laptop 上 U08 的评测速度", "", lead, "",
         "## 全量 val_unseen", "",
         "| batch | 唯一指令 | 评测（分） | 条/分钟 | 相对 B2 | 峰值预留显存（MiB） | 启动至进程退出（分） | 面板条/分钟 | 全量÷面板吞吐 |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in full:
        wall = r["measured"].get("wall_seconds")
        wt = f"{wall / 60:.2f}" if wall else "未记录"
        panel = rows.get(PANEL_IDS[r["batch_size"]])
        comparison = f"{rate(panel):.2f} | {rate(r)/rate(panel):.2f}×" if panel else "— | —"
        source = "本轮" if r["access_id"] == selected else "历史"
        t.append(f"| {r['batch_size']}（{source}） | 2,349 | {r['elapsed_seconds']/60:.2f} | {rate(r):.2f} | "
                 f"{rate(r)/rate(base):.2f}× | {r['peak_reserved_mib']:.0f} | {wt} | {comparison} |")
    t += ["", "全量只运行一次，使用短面板耗时最短的 batch。历史 batch 2 采用同一台 4060 上 U08、相同 seed 的既有全量结果作参照。"
          "其余五个入选 batch 的速度来自同一组 198 条指令的实测。", "",
          "## 相同 198 条指令的 batch 扫描", "",
          f"取 11 个场景全部 33 个 tour 各自连续的前 6 条指令，按 1、2、4、8、16、32 六个 batch 各计时一次。"
          "batch 1、2、4 复用同设备、同模型和同计时口径的已完成面板，batch 8、16、32 为本轮新增。", "",
          f"面板最快的是 **batch {best['batch_size']}**，吞吐 **{rate(best):.2f} 条/分钟**。", "",
          "| batch | 原生返回条次 | 评测（秒） | 唯一指令/分钟 | 模拟器与模型导航（秒） | 峰值预留显存（MiB） |",
          "|---:|---:|---:|---:|---:|---:|"]
    for k in panel_ids:
        if k in failures:
            t.append(f"| {int(k[-2:])} | — | 退出码 {failures[k]['exit_code']} | — | — | — |")
            continue
        r = rows[k]
        t.append(f"| {r['batch_size']} | {r['measured']['returned_instructions']} | {r['elapsed_seconds']:.2f} | "
                 f"{rate(r):.2f} | {r['measured']['navigation_seconds']:.2f} | {r['peak_reserved_mib']:.0f} |")
    t += ["", "## 计时与覆盖", "",
          "同一份冻结权重使用 U08 双副本，评测种子 0 和 37591，H=5、P=10、CPU 线程数 3。"
          "评测计时从开始原生导航到打分和写出轨迹，含 CUDA 同步。进程总时长还包含模型、数据和模拟器初始化。"
          "显存取 PyTorch 峰值预留量。", "",
          "batch 的单位是并行 tour。该划分有 33 个独立 tour，本轮测试的最大二次幂为 32。"
          "原生评测器在遇到重复指令并完成该批全部 tour 后退出。末批会折回开头取 tour；"
          "batch 大小能整除 33 的情形也会另外执行一批。表中吞吐按唯一指令数除以评测时间，"
          "重复执行的时间已计入。全量 tour 长度不同，包含更长的记忆历史；短面板排名只用于选取全量比较项。", "",
          "每个成功结果均用原始标注、tour 成员和连通图独立核对起点、每条移动边、路程、SR、SPL 以及覆盖数。"
          "每组的运行计数、耗时分项、原始文件 SHA 和失败记录见[逐组数据](summary.json)。", ""]
    t += ["上一个版本的面板 batch 2 在导入模块时发生命名冲突并退出，已登记失败。"
          "后续按用户指定的二次幂集合收窄范围，先前 batch 3 已完成、batch 5 已中止。两组记录均归档在原访问账本。", ""]
    if failures:
        t += ["参与测速但未完成的访问有 " + "、".join(failures) + "。各次错误和耗时已保存。", ""]
    save(output / "summary.json", summary)
    save(output / "README.md", "\n".join(t))
    print(output, "panel", best["batch_size"], "full", selected, rate(winner) if winner else "failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    verify = modes.add_parser("audit")
    verify.add_argument("access_id")
    verify.add_argument("--assets", type=Path)
    report = modes.add_parser("publish")
    report.add_argument("--output", type=Path, default=ROOT / "report")
    report.add_argument("--assets", type=Path)
    args = parser.parse_args()
    if args.action == "publish":
        publish(args.output, args.assets or find_assets())
        return
    result = audit(args.access_id, args.assets or find_assets())
    print(result["access_id"], result["expected_instructions"], result["elapsed_seconds"], result["throughput_per_minute"])


if __name__ == "__main__":
    main()
