"""Render the audited, matched 198-instruction panel for the U08 throughput report."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT.parents[1] / "results/memoir/20261205-u08-4060-throughput"
PREFIX = "U08SPD2-20261205-"


def draw(summary_path, output_path):
    report = json.loads(summary_path.read_bytes())
    winner = report["best_panel_batch"]
    rows = report["measured"]
    batches = list(range(1, 34))
    rates = {}
    failed = []
    for b in batches:
        cell = PREFIX + f"P{b:02d}"
        if cell in rows:
            row = rows[cell]
            if (row["full"] or not row["passed"] or row["batch_size"] != b
                    or row["expected_instructions"] != 198):
                raise ValueError(f"Unverified or incomparable result: {cell}")
            actual = 60 * 198 / row["elapsed_seconds"]
            if not math.isclose(actual, row["throughput_per_minute"]):
                raise ValueError(f"Inconsistent throughput: {cell}")
            rates[b] = actual
        elif cell in report["failures"]:
            failed.append(b)
        else:
            raise ValueError(f"Missing result: {cell}")
    if min(rates, key=lambda b: (-rates[b], b)) != winner:
        raise ValueError("Winner disagrees with the measured rankings")

    ink, muted, teal, amber = "#182B38", "#495E6A", "#308082", "#C36424"
    mac_font = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if mac_font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=mac_font).get_name()
    else:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans"]
    plt.rcParams.update({"axes.unicode_minus": False, "text.color": ink,
                         "xtick.color": muted, "ytick.color": muted})
    fig, ax = plt.subplots(figsize=(13.5, 6.65))
    fig.subplots_adjust(left=.083, right=.975, top=.755, bottom=.24)
    fig.text(.083, .922, "U08 在 RTX 4060 Laptop 上的评测吞吐", fontsize=22, color=ink)
    fig.text(.083, .849, "val_unseen 短面板  ·  33 个 tour 各取前 6 条指令  ·  seed 0  ·  每种 batch 计时一次",
             fontsize=12, color=muted)
    ax.bar(list(rates), list(rates.values()), width=.68, color=[amber if b == winner else teal for b in rates],
           linewidth=0, zorder=3)
    peak = rates[winner]
    ax.text(winner, peak + .032 * peak, f"B{winner}   {peak:.2f}", fontsize=12,
            color=amber, ha="center", va="bottom", clip_on=False)
    if failed:
        ax.scatter(failed, [.02] * len(failed), marker="x", color=muted, transform=ax.get_xaxis_transform(),
                   clip_on=False, zorder=4)
    ax.set_xlim(.25, 33.75)
    ax.set_ylim(0, peak * 1.17)
    ax.set_xticks(batches)
    ax.tick_params(axis="both", length=0, pad=6, labelsize=10)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linewidth=.8, color="#DCE5E7")
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#B7C6CA")
    ax.set_ylabel("唯一指令 / 分钟", fontsize=12, labelpad=12)
    ax.set_xlabel("并行 tour 数（batch）", fontsize=12, labelpad=8)
    key = report["selected_full_access"]
    if key != PREFIX + f"F{winner:02d}":
        raise ValueError("Full validation is not the selected panel winner")
    if key in rows:
        full = rows[key]
        if not full["passed"] or not full["full"] or full["expected_instructions"] != 2349:
            raise ValueError("Selected full run is incomplete")
        note = (f"全量另测   B{winner}  ·  2,349 条指令  ·  {full['throughput_per_minute']:.2f} 条/分钟"
                f"  ·  {full['elapsed_seconds']/60:.2f} 分钟")
    else:
        if key not in report["failures"]:
            raise ValueError("Full result missing")
        note = f"全量另测   B{winner}  ·  2,349 条指令的评测未完成"
    fig.text(.083, .098, note, fontsize=12, color=ink)
    extra = "　× 表示该 batch 未完成。" if failed else ""
    fig.text(.083, .048, "吞吐按唯一指令数除以评测时间计算，计时含原生回绕重复、打分及轨迹写出。" + extra,
             fontsize=10, color=muted)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=PUBLIC / "summary.json")
    parser.add_argument("--output", type=Path, default=PUBLIC / "batch-throughput.png")
    args = parser.parse_args()
    draw(args.summary, args.output)
