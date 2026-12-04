#!/usr/bin/env python3
"""Show the live 4060 evaluator and the local trajectory audits in macOS Terminal."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "memoir-spl-budget-20261204/full"
PARENT = "SR2-20261204-U08"
EXPECTED = 2349
READ_REMOTE = """
import json
from pathlib import Path
import subprocess

root = Path('/home/xxl/runs/memoir-u08-matrix-20261204/official')
queue = subprocess.run(['tmux','has-session','-t','=memoir-u08-fixed-b2-multiseed'],
                       capture_output=True).returncode == 0
cells = {}
for seed in (1, 2):
    name = f'U08M-20261204-B2S{seed}'
    log = root / (name + '.log')
    result = root / name
    exit_file = root / (name + '.exit')
    n = 0
    if log.exists():
        with log.open('rb') as f:
            f.seek(max(0, log.stat().st_size - 65536))
            for line in reversed(f.read().splitlines()):
                if line.startswith(b'NAV_PROGRESS '):
                    try:
                        n = int(json.loads(line.split(b' ', 1)[1])['completed'])
                        break
                    except (ValueError, KeyError):
                        pass
    if exit_file.exists():
        code = int(exit_file.read_text())
        if code == 0:
            meta = json.loads((result/'complete.json').read_text())
            scores = json.loads((result/'metrics.json').read_text())
            cells[seed] = ['已完成', meta['completed_instructions'], scores['sr'], scores['spl']]
        else:
            cells[seed] = [f'退出码 {code}', n, None, None]
    elif queue:
        status = ('评测中' if n else '启动中') if log.exists() else '等待前一组'
        cells[seed] = [status, n, None, None]
    else:
        cells[seed] = ['队列未运行', n, None, None]
gpu = subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
                      '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
print(json.dumps({'cells':cells,'gpu':gpu.stdout.strip().split(', ') if gpu.returncode == 0 else []}))
"""


def fetch():
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "laptop-wsl", "python3 -"],
        input=READ_REMOTE, capture_output=True, text=True, timeout=13, check=True,
    )
    return json.loads(result.stdout)


def main(once):
    scores = json.loads((OLD / "official" / PARENT / "metrics.json").read_text())
    seed0 = ["已完成 · 复用", EXPECTED, scores["sr"], scores["spl"]]
    state = {"cells": {str(i): ["等待连接", 0, None, None] for i in (1, 2)}, "gpu": []}
    last = "尚未连接"
    if sys.stdout.isatty():
        print("\033]0;4060 · U08 val_unseen · batch 2 · 三个 seed\007", end="")
    while True:
        try:
            state = fetch()
            last = datetime.now().strftime("%H:%M:%S")
            connection = f"实时连接　{last}"
        except (OSError, ValueError, subprocess.SubprocessError):
            connection = f"SSH 暂时断开，自动重连中　上次更新 {last}"
        lines = ["RTX 4060 Laptop　·　U08　·　val_unseen　·　batch 2", connection, ""]
        for seed in range(3):
            status, done, sr, spl = seed0 if seed == 0 else state["cells"][str(seed)]
            blocks = round(16 * done / EXPECTED)
            bar = "█" * blocks + "░" * (16 - blocks)
            lines.append(f"seed {seed}   {bar}   {done:>5,} / 2,349   {done / EXPECTED:>6.1%}   {status}")
            if sr is not None:
                audit_id = PARENT if seed == 0 else f"U08M-20261204-B2S{seed}"
                checked = (ROOT / "access" / audit_id / "audit.json").is_file()
                lines.append(f"         SR {sr:.2f}%    SPL {spl:.2f}%    " + ("轨迹复核通过" if checked else "等待本机复核"))
        gpu = state["gpu"]
        if len(gpu) == 4:
            lines.extend(["", f"GPU 利用率 {gpu[0]}%　　显存 {gpu[1]} / {gpu[2]} MiB　　温度 {gpu[3]} °C"])
        report = ROOT.parents[1] / "results/memoir/20261204-u08-batch-seed/summary.json"
        finished = report.is_file()
        if finished:
            means = json.loads(report.read_text())["across_three_inference_seeds"]
            lines.extend(["", "三组结果已复核，均值 ± 样本标准差",
                          f"SR {means['sr']['mean']:.2f} ± {means['sr']['sample_sd']:.2f}%　　"
                          f"SPL {means['spl']['mean']:.2f} ± {means['spl']['sample_sd']:.2f}%"])
        else:
            lines.extend(["", "每 10 秒刷新　·　Ctrl-C 关闭监控，4060 继续评测"])
        if sys.stdout.isatty() and not once:
            print("\033[H\033[2J", end="")
        print("\n".join(lines), flush=True)
        if once or finished:
            return
        time.sleep(10)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--once", action="store_true")
    try:
        main(cli.parse_args().once)
    except KeyboardInterrupt:
        pass
