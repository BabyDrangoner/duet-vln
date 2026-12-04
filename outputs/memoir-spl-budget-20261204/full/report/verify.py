"""Independently recompute all routes, pair the target baseline and best prior double model."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'access'))
from common import BASE,FOLDER,ID,PROJECT,RUNS,U03,put,read,sha

def module(file):
    spec=importlib.util.spec_from_file_location('independent_u07_routes',file)
    x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x);return x

routes=module(RUNS/'memoir-loop-sr2-20261203/audit/audit_routes.py')


def rows(p):
    records=[json.loads(line) for line in (p/'episodes.jsonl').read_text().splitlines()]
    by_id={r['instr_id']:r for r in records}
    assert len(records)==len(by_id)==2349
    return by_id


def compare(a,b):
    assert a.keys()==b.keys() and all(a[i]['scan']==b[i]['scan'] for i in a)
    scenes=sorted({r['scan'] for r in b.values()});assert len(scenes)==11
    totals=Counter((bool(a[i]['success']),bool(b[i]['success'])) for i in a)
    columns=('success','spl','oracle_success')
    detail=[]
    for s in scenes:
        members=[i for i in a if a[i]['scan']==s]
        detail.append([len(members)]+[sum(b[i][c]-a[i][c] for i in members) for c in columns])
    g=np.array(detail,dtype=float)
    rng=np.random.default_rng(0)
    boots=g[rng.integers(len(scenes),size=(10000,len(scenes)))].sum(axis=1)
    names=('sr','spl','oracle_sr')
    return dict(rescued=totals[(False,True)],harmed=totals[(True,False)],unchanged=totals[(False,False)]+totals[(True,True)],
                delta_pp={name:100*g[:,j+1].sum()/2349 for j,name in enumerate(names)},
                scene_bootstrap_95pct_pp={name:np.percentile(100*boots[:,j+1]/boots[:,0],[2.5,97.5]).tolist()
                                         for j,name in enumerate(names)})


def verify():
    from statistics import mean
    import math
    from functools import lru_cache
    out=ROOT/'official'/ID
    method=read(FOLDER/'method.json')
    r=routes.audit(out,routes.ASSETS)
    assert r['passed'] and r['episode_mismatch_count']==0 and r['instructions']==2349
    current=rows(out)
    old=RUNS/'memoir-sr2-followup-20261204'
    ref={'E8':RUNS/'memoir-loop-stop-20261203/access/mirror/eval','U03':BASE/'official'/U03,
         'U07':old/'official/SR2-20261204-U07'}
    archived=read(PROJECT/'results/memoir/20261203-dual-world-firsthop/comparison.json')['sources']
    for k in ['E8','U03']:
        z=archived[k]
        assert sha(ref[k]/'episodes.jsonl')==z.get('files',z.get('files_sha256'))['episodes.jsonl']
    assert read(PROJECT/'results/memoir/20261204-selected-world-model-validation/summary.json')['files']['episodes.jsonl']==sha(ref['U07']/'episodes.jsonl')
    @lru_cache(maxsize=None)
    def graph(scan):
        p=routes.ASSETS/'connectivity'/f'{scan}_connectivity.json'
        slots=read(p)
        assert sha(p)==r['sha256_reference_assets'][f'connectivity/{scan}_connectivity.json']
        result={}
        for i,a in enumerate(slots):
            if a['included']:
                for j,b in enumerate(slots[:i]):
                    if b['included'] and a['unobstructed'][j]:
                        assert b['unobstructed'][i]
                        u,v=a['image_id'],b['image_id']
                        result[u,v]=result[v,u]=math.dist([a['pose'][h] for h in (3,7,11)],[b['pose'][h] for h in (3,7,11)])
        return result
    actual={}
    for p in read(out/'predictions.json'):
        i=p['instr_id'];g=graph(p['scan']);nodes=[v for s in p['trajectory'] for v in s]
        edges=[(a,b) for a,b in zip(nodes,nodes[1:]) if a!=b]
        length=sum(g[e] for e in edges)
        assert abs(length-current[i]['trajectory_lengths'])<1e-5
        actual[i]=(nodes,edges)
    refrows={k:rows(p) for k,p in ref.items()}
    paired={k:compare(v,current) for k,v in refrows.items()}
    def measures(rr):
        return dict(successes=sum(int(x['success']) for x in rr.values()),sr=100*mean(x['success'] for x in rr.values()),
                    spl=100*mean(x['spl'] for x in rr.values()),meters=mean(x['trajectory_lengths'] for x in rr.values()),
                    reached=sum(int(x['oracle_success']) for x in rr.values()))
    summary={k:measures(v) for k,v in refrows.items()}
    summary['U08']=measures(current)
    scores=r['recomputed_percent']
    assert abs(scores['spl']-summary['U08']['spl'])<1e-8
    guards={k:{'reference_spl':summary[k]['spl'],'floor_spl':0.97*summary[k]['spl'],
               'change_percent':100*(scores['spl']/summary[k]['spl']-1),
               'passed':scores['spl']>=0.97*summary[k]['spl']} for k in ('E8','U03')}
    for k,guard in guards.items():
        scenes=sorted({x['scan'] for x in current.values()})
        sums=np.array([[sum(rr[i]['spl'] for i in rr if rr[i]['scan']==scene)
                        for rr in (current,refrows[k])] for scene in scenes],dtype=float)
        draw=np.random.default_rng(0).integers(len(scenes),size=(10000,len(scenes)))
        boot=sums[draw].sum(axis=1)
        guard['scene_bootstrap_95pct_relative_change']=np.percentile(100*(boot[:,0]/boot[:,1]-1),[2.5,97.5]).tolist()
    result=dict(access_id=ID,route=r,paired=paired,scores=summary,spl_guard=guards,
                target_successes=1878,gap=max(0,1878-r['success']),sr_target_met=r['success']>=1878,
                both_targets_met=guards['U03']['passed'] and r['success']>=1878)
    if method['kind']=='limited':
        paid=out/'paid-traces.jsonl'
        check=[json.loads(l) for l in paid.read_text().splitlines()]
        assert len(check)==len(current) and {x['instr_id'] for x in check}==set(current)
        for x in check:
            i=x['instr_id'];nodes,legs=actual[i]
            assert x['pre_oracle_endpoint']==nodes[-1] and x['oracle_after_selection']
            physical=[(e['from'],e['to']) for e in x['edges']]
            if x['probed'] or not x['native_historical']:assert physical==legs
            else:assert physical==legs[:len(physical)] and nodes[-1]==x['native_path'][-1][-1]
            assert all(abs(e['meters']-graph(x['scan'])[e['from'],e['to']])<1e-5 for e in x['edges'])
        trajectories={p['instr_id']:p['trajectory'] for p in read(out/'predictions.json')}
        spec=importlib.util.spec_from_file_location('charged_limited_routes',ROOT.parent/'limited/audit.py')
        charges=importlib.util.module_from_spec(spec);spec.loader.exec_module(charges)
        result['charged_exploration']=charges.verify(check,trajectories)
        result['paid_traces_sha256']=sha(paid)
        result['probes']=sum(x['probed'] for x in check)
    put(FOLDER/'audit.json',result)
    return result


def publish(d):
    reg=read(FOLDER/'outcome.json')
    assert reg['audit_sha256']==sha(FOLDER/'audit.json')
    from vln_improve.study_ledger import StudyLedger
    study=read(PROJECT/'configs/research_study.json');ledger=StudyLedger(PROJECT/study['evaluation_protocol']['access_ledger_target'],study)
    settled=ledger.lookup(ID)['outcome']
    assert settled['event']=='completed' and settled['report_sha256']==sha(FOLDER/'outcome.json')
    method=read(FOLDER/'method.json');done=read(ROOT/'official'/ID/'complete.json')
    selection=read(ROOT/'report/selection.json')
    summary={k:v for k,v in d.items() if k!='route'}
    summary.update(method=method['fusion_rule'],weights=method['weights'],source_commit=method['source_commit'],
        method_sha256=sha(FOLDER/'method.json'),files=reg['files'],audit_sha256=reg['audit_sha256'],seed=0,
        episodes=2349,scenes=11,tours=33,discovery=selection,elapsed_seconds=done['elapsed_seconds'],peak_reserved_mib=done['peak_reserved_mib'])
    path=PROJECT/'results/memoir/20261204-spl-constrained-validation'
    put(path/'summary.json',summary)
    names={'E8':'Loop + E8 STOP','U03':'原双模型','U07':'双模型＋低置信实走备选','U08':method['fusion_rule']}
    lines=['# 保留导航效率的 val_unseen 评估','',
           '4060 在 11 个场景的 33 个连续 tour 上完成了 2,349 条指令。种子为 0，H=5、P=10、batch=2。','',
           '| 方法 | 最终成功 | SR（%） | SPL（%） | 曾进入 3 米 | 平均路程（米） |','|---|---:|---:|---:|---:|---:|']
    for k,v in d['scores'].items():
        lines.append(f"| {names[k]} | {v['successes']} | {v['sr']:.3f} | {v['spl']:.3f} | {v['reached']} | {v['meters']:.3f} |")
    lines.extend(['',f"SR 目标为相对 E8 提高 2 个百分点，至少需要 1,878 条成功，本轮为 {d['scores']['U08']['successes']} 条。",
        f"以原双模型为参照，允许的 SPL 下限为 {d['spl_guard']['U03']['floor_spl']:.3f}%。本轮相对变化为 {d['spl_guard']['U03']['change_percent']:+.3f}%。",
        '两个条件均已达到。' if d['both_targets_met'] else '本轮未同时达到两个条件。',''])
    for k,z in d['paired'].items():
        lines.append(f"相对 {names[k]} 的逐指令对照中，挽回 {z['rescued']} 条，损失 {z['harmed']} 条。")
    lines+=['','所有实际轨迹均依据原始连通图和标注重新核对。该划分已用于方法开发，此处报告单种子开发验证结果。[逐项结果与配对区间](summary.json)']
    text='\n'.join(lines)+'\n';p=path/'README.md'
    if p.exists():assert p.read_text()==text
    else:p.write_text(text)

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('mode',choices=['audit','publish']);a=cli.parse_args()
    d=verify()
    if a.mode=='publish':
        sys.path.insert(0,str(PROJECT/'src'));publish(d)
    print(d['scores']['U08'],d['spl_guard']['U03'],d['both_targets_met'])
