#!/usr/bin/env python3
"""Display the live U08 batch benchmark on the Mac."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time


REMOTE = r"""
import json
from pathlib import Path
import subprocess
root = Path('/home/xxl/runs/memoir-u08-speed-r3-20261205')
official = root / 'official'
cells = []
for log in sorted(official.glob('U08SPD3-*.log')):
    key = log.stem
    stage = key.split('-')[-1]
    finish = log.with_suffix('.exit')
    cell = dict(key=stage, batch=int(stage[1:]), full=stage.startswith('F'),
                target=2349 if stage.startswith('F') else 198, updated=log.stat().st_mtime)
    if finish.is_file():
        code = finish.read_text().strip()
        cell['status'] = 'done' if code == '0' else 'failed'
        cell['exit'] = code
        summary = official / key / 'complete.json'
        if cell['status'] == 'done' and summary.is_file():
            meta = json.loads(summary.read_bytes())
            cell.update(count=meta['completed_instructions'], seconds=meta['elapsed_seconds'],
                        mib=meta['peak_reserved_mib'])
    else:
        cell['status'] = 'running'
        with log.open('rb') as f:
            f.seek(max(0, log.stat().st_size - 65536))
            for line in reversed(f.read().splitlines()):
                if line.startswith(b'NAV_PROGRESS '):
                    try:
                        cell['count'] = json.loads(line.split(b' ', 1)[1])['completed']
                        break
                    except (ValueError, KeyError):
                        pass
    cells.append(cell)
previous = root.parent / 'memoir-u08-speed-r2-20261205' / 'official'
for b in (1, 2, 4):
    data = json.loads((previous / f'U08SPD2-20261205-P{b:02d}' / 'complete.json').read_bytes())
    cells.append(dict(key=f'P{b:02d}', batch=b, full=False, status='done', count=data['completed_instructions'],
                      seconds=data['elapsed_seconds'], mib=data['peak_reserved_mib'], reused=True))
end = root/'queue.exit'
gpu = subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
                      '--format=csv,noheader,nounits'], capture_output=True,text=True,timeout=5)
print(json.dumps(dict(cells=cells, exit=end.read_text().strip() if end.is_file() else None,
                      gpu=gpu.stdout.strip() if gpu.returncode==0 else None)))
"""


def snapshot():
    proc = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "laptop-wsl", "python3 -"],
                          input=REMOTE, capture_output=True, text=True, timeout=16, check=True)
    return json.loads(proc.stdout)


def render(state, connection):
    cells = state["cells"]
    done = [c for c in cells if c["status"] == "done" and c.get("seconds", 0) > 0]
    panel = [c for c in done if not c["full"]]
    full = [c for c in done if c["full"]]
    failed = [c["key"] for c in cells if c["status"] == "failed"]
    lines = ["RTX 4060 Laptop  ·  U08  ·  val_unseen  ·  batch 1 · 2 · 4 · 8 · 16 · 32", connection, "",
             f"198 条固定指令　已完成 {len(panel)} / 6 个 batch　｜　最快 batch 的全量　{len(full)} / 1 组"]
    running = [c for c in cells if c["status"] == "running"]
    if running:
        cell = max(running, key=lambda c:c["updated"])
        lines.append(f"正在测 batch {cell['batch']}　{'全量' if cell['full'] else '固定子集'}　"
                     f"{cell.get('count',0):,} / {cell['target']:,} 条")
    elif not cells:
        lines.append("正在准备其余三个 batch 的短测")
    if failed:
        lines.append("未完成的设置　" + "、".join(failed))
    original = Path(__file__).resolve().parents[2] / "memoir-spl-budget-20261204/full/official/SR2-20261204-U08/complete.json"
    ref = json.loads(original.read_bytes())
    minutes = ref["elapsed_seconds"]/60
    lines.extend(["", "batch       范围       实测耗时     唯一指令/分    峰值预留显存",
                  f"    2       全量      {minutes:>7.2f} 分      {ref['completed_instructions']/minutes:>9.2f}"
                  f"      {ref['peak_reserved_mib']:>6,.0f} MiB   上次 seed 0"])
    for cell in sorted(full, key=lambda c:c["batch"]) + sorted(panel, key=lambda c:c["seconds"]):
        lines.append(f"{cell['batch']:>5}       {'全量' if cell['full'] else '子集'}      "
                     f"{cell['seconds']/60:>7.2f} 分      {60*cell['count']/cell['seconds']:>9.2f}      {cell['mib']:>6,.0f} MiB")
    if state.get("gpu"):
        util, used, total, temp = [x.strip() for x in state["gpu"].split(",")]
        lines.extend(["", f"GPU {util}%　　显存 {used} / {total} MiB　　温度 {temp} °C"])
    if state.get("exit") is not None:
        lines.append(f"4060 队列已退出，退出码 {state['exit']}")
    else:
        lines.append("每 20 秒刷新　·　Ctrl-C 关闭窗口中的监控，4060 队列继续运行")
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--once", action="store_true")
    single = cli.parse_args().once
    last = "尚未连接"
    state = dict(cells=[])
    if sys.stdout.isatty():
        print("\033]0;4060 · U08 batch 测速\007", end="")
    while True:
        try:
            state = snapshot()
            last = datetime.now().strftime("%m-%d %H:%M:%S")
            connection = f"WSL 实时连接　{last}"
        except (subprocess.SubprocessError, OSError, ValueError):
            connection = f"SSH 重连中　最后收到数据 {last}"
        if sys.stdout.isatty() and not single:
            print("\033[H\033[2J", end="")
        print(render(state, connection), flush=True)
        if single or state.get("exit") is not None:
            return
        time.sleep(20)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
