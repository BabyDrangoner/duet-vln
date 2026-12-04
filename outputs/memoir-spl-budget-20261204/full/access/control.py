"""Transfer only the frozen inputs, checksum the remote staging, then launch once and collect."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from common import ID,FOLDER,PROJECT,ROOT,RUNS,check_files,digest,put,read,sha

HOST='laptop-wsl'
REMOTE='/home/xxl/runs'
SESSION='memoir-u08-val-unseen'


def shell(cmd, output=False):
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',HOST,cmd],
                          check=True,text=True,stdout=subprocess.PIPE if output else None).stdout


def upload(paths):
    # Preserve existing runtime files on the shared host. Conflicts fail the independent checksum below.
    listing=''.join(f'{p}\n' for p in sorted(paths))
    subprocess.run(['rsync','-rt','--ignore-existing','--files-from=-',str(RUNS)+'/',f'{HOST}:{REMOTE}/'],
                   input=listing,text=True,check=True)


def remote_hashes(keys):
    args=' '.join(shlex.quote(k) for k in sorted(keys))
    rows=shell(f'cd {REMOTE} && sha256sum {args}',True)
    return {l.split(maxsplit=1)[1]:l.split(maxsplit=1)[0] for l in rows.splitlines()}


def stage():
    m=read(FOLDER/'method.json'); expected=dict(m['sources'],**m['evidence'])
    check_files(expected)
    upload(expected)
    verified=remote_hashes(expected)
    assert verified==expected
    prefix=shlex.quote(ROOT.relative_to(RUNS).as_posix())
    shell(f'cd {REMOTE}/{prefix} && bash -n access/official.sh && test ! -e official/U08.log && test ! -e official/U08.exit')
    put(FOLDER/'staged.json',dict(method_sha256=sha(FOLDER/'method.json'),remote_files=verified))


def launch():
    sys.path.insert(0,str(PROJECT/'src'))
    from vln_improve.study_ledger import StudyLedger
    s=read(PROJECT/'configs/research_study.json')
    ledger=StudyLedger(PROJECT/s['evaluation_protocol']['access_ledger_target'],s)
    r=ledger.lookup(ID); local=read(FOLDER/'registration.json');m=read(FOLDER/'method.json')
    assert r['outcome'] is None and digest(r['registration'])==local['registration_sha256']
    assert sha(FOLDER/'method.json')==r['registration']['request']['config_sha256']
    all_inputs=dict(m['sources'],**m['evidence'])
    assert remote_hashes(all_inputs)==all_inputs
    keys={str((FOLDER/k).relative_to(RUNS)):sha(FOLDER/k) for k in ('method.json','registration.json')}
    upload(keys);assert remote_hashes(keys)==keys
    root=f'{REMOTE}/{ROOT.relative_to(RUNS)}'
    shell(f'cd {root} && test ! -e official/U08.log && test ! -e official/U08.exit && tmux new-session -d -s {SESSION} "bash {root}/access/official.sh"')
    subprocess.run(['open','-a','Terminal',str(ROOT/'monitor/monitor.command')],check=True)


def collect():
    root=f'{REMOTE}/{ROOT.relative_to(RUNS)}'
    shell(f'cd {root} && test "$(cat official/U08.exit)" = 0 && test -s official/{ID}/complete.json')
    dest=ROOT/'official';dest.mkdir(exist_ok=True)
    subprocess.run(['rsync','-art',f'{HOST}:{root}/official/',str(dest)+'/'],check=True)
    m=read(FOLDER/'method.json')
    names=['episodes.jsonl','predictions.json','metrics.json','complete.json','execution.json']
    if m['kind'] in ('n2','efficient'):names.append('teacher-diagnostic.json')
    if m['kind']=='limited':names.append('paid-traces.jsonl')
    expected={str((dest/ID/k).relative_to(RUNS)):sha(dest/ID/k) for k in names}
    assert expected==remote_hashes(expected)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('action',choices=['stage','launch','collect']);action=cli.parse_args().action
    {'stage':stage,'launch':launch,'collect':collect}[action]()
