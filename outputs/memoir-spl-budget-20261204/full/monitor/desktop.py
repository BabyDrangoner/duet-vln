"""Print the 4060's new progress lines and reconnect after Mac sleep or a Wi-Fi change."""
import datetime
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
method=json.loads((ROOT/'access/SR2-20261204-U08/method.json').read_bytes())
label=method['fusion_rule']+' | val_unseen'
reader="""
import json,sys
from pathlib import Path
folder=Path('/home/xxl/runs/memoir-spl-budget-20261204/full/official')
first=sys.argv[1]=='-1'
offset=max(0,int(sys.argv[1]))
seen=[]
with (folder/'U08.log').open('rb') as stream:
    stream.seek(offset)
    while True:
        line=stream.readline()
        if not line.endswith(b'\\n'):break
        offset=stream.tell()
        if line.startswith(b'NAV_PROGRESS '):
            seen.append(json.loads(line.split(b' ',1)[1])['completed'])
exit_file=folder/'U08.exit'
print(json.dumps(dict(offset=offset,seen=seen[-1:] if first else seen,
                      exit=int(exit_file.read_text()) if exit_file.is_file() else None)))
"""
cursor=-1
previous=-1
online=None
while True:
    try:
        cmd='python3 -c '+shlex.quote(reader)+' '+str(cursor)
        result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=6','laptop-wsl',cmd],
                              capture_output=True,text=True,check=True,timeout=15)
        result=json.loads(result.stdout)
        if online is False:print('SSH 已恢复。',flush=True)
        online=True
        for value in result['seen']:
            if value!=previous:
                stamp=datetime.datetime.now().strftime('%H:%M:%S')
                print(f'{stamp}  {label} | {value:,} / 2,349',flush=True)
                previous=value
        cursor=result['offset']
        if result['exit'] is not None:
            print('评估进程退出码',result['exit'],flush=True)
            break
    except (subprocess.SubprocessError,ValueError,OSError):
        if online is not False:print('SSH 暂时断开，正在重连。',flush=True)
        online=False
    time.sleep(6)
