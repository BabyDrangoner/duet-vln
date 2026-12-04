"""Frozen training smoke and sustained tour N=1/N=2 runner. Formal access can call run_navigation."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import torch
import mc
from teacher_guard import install_teacher_guard

ROOT=Path(__file__).resolve().parent
U03=ROOT.parent/'memoir-dual-world-pilot-20261203'
POLICY=ROOT.parent/'memoir-loop-sr2-20261203/policy'
s=importlib.util.spec_from_file_location('frozen_dual_run',U03/'runner/run.py')
core=importlib.util.module_from_spec(s);s.loader.exec_module(core)
sha,read=core.file_sha,core.read

def bind():
    historical=read(U03/'access/SR2-20261203-U03/method.json')['runner_source_files']
    assert all(sha(U03/k)==v for k,v in historical.items())
    assert sha(ROOT/'protocol.json')=='97f5bbaf873a7428569d7e195c0505ec0c8fe98c603c06ff183d090d76bef391'
    assert sha(ROOT.parent/'memoir-branch-outcome-20261203/collector/teacher_guard.py')=='3665239ecdfc3637aef22f13aee8d8a84583624327b4d1b93d892ec98748b94c'
    counts=[]
    install_teacher_guard(core.GMapNavAgent,counts.append)
    return counts

def environment(cfg,contract,panel):
    assert panel in ('discovery','confirm')
    mapping=read(POLICY/'panels.json')[panel]
    partition=core.SOURCE/'configs/drama-split.json'
    assert sha(partition)=='56933bcaa45d6340338f9c205dda9205269d993638f80c4a249056e7a6f1db71' and set(mapping)<=set(read(partition)['train_dev'])
    r2r=Path(os.environ['MEMOIR_DATASETS'])/'R2R'
    tours={s:[ts[mapping[s]]] for s,ts in read(r2r/'tours_iVLN.json')['train'].items() if s in mapping}
    ids={i for groups in tours.values() for tr in groups for i in tr}
    assert len(ids)==dict(discovery=477,confirm=486)[panel]
    assets={k:sha(r2r/k) for k in ['tours_iVLN.json','annotations/R2R_train_enc.json']+[f'connectivity/{s}_connectivity.json' for s in tours]}
    feat=Path(cfg.img_ft_file).relative_to(r2r).as_posix()
    assets[feat]=core.feature_digest(r2r/feat,contract['assets'][feat],core.OLD/'evidence/feature-verified.json',sha)
    assert all(contract['assets'][k]==v for k,v in assets.items())
    rows=[r for r in core.construct_instrs(cfg.anno_dir,'r2r',['train'],'bert',cfg.max_instr_len) if r['instr_id'] in ids]
    env=core.IR2RNavBatch(core.ImageFeaturesDB(cfg.img_ft_file,cfg.image_feat_size),rows,cfg.connectivity_dir,tours,
                           num_robots=1,batch_size=2,angle_feat_size=cfg.angle_feat_size,seed=0,name='train')
    return env,ids,assets

def run_navigation(main,shadow,adapter,env,ids,out,n,assets,split,panel):
    main.env=shadow.env=env
    for a in (main,shadow):
        a.gmaps=[];a.scanvp_cands={};a.store_obs={}
    stats=mc.install(main,shadow,core.Decisions(out,adapter).adjust,n)
    progress=core.Reporter(main,len(ids)); main.rollout=progress
    core.seed_all(0); torch.cuda.reset_peak_memory_stats(); start=time.monotonic()
    with torch.no_grad():
        main.test(use_dropout=False,feedback='argmax',extended_memory=True,iters=None)
    assert set(main.results)==progress.seen==ids
    pred=main.get_results();scores,detail=env.eval_metrics(pred)
    core.write(out/'predictions.json',core.json_safe(pred))
    core.write(out/'metrics.json',core.json_safe({k:v for k,v in scores.items() if not k.startswith('fut_')}))
    keys=('instr_id','scan','success','oracle_success','spl','nav_error','oracle_error','trajectory_lengths','trajectory_steps','action_steps','nDTW','SDTW','CLS')
    with (out/'episodes.jsonl').open('x') as f:
        for j,i in enumerate(detail['instr_id']):
            print(json.dumps(core.json_safe({k:detail[k][j] for k in keys}),allow_nan=False),file=f)
    elapsed=time.monotonic()-start
    core.write(out/'complete.json',dict(panel=panel,split=split,seed=0,replicas=n,secondary_seed=mc.SECOND_SEED,
         sampling='native',fusion_rule=mc.RULE,source_commit=core.SHA,composite_checkpoint_sha256=core.CHECKPOINT_SHA,
         base_sha256=core.BASE_SHA,adapter_sha256=core.ADAPTER_SHA,author_scorer_file_sha256=core.AUTHOR_SHA,
         horizon=5,max_pairs=10,batch_size=2,expected_instructions=len(ids),completed_instructions=len(pred),
         member_ids_sha256=core.digest(sorted(ids)),assets=assets,counts=dict(stats),elapsed_seconds=elapsed,
         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
         source_files={n:sha(ROOT/n) for n in ('run.py','mc.py','protocol.json')}))
    print('MC_DONE',n,len(pred),scores['sr'],scores['spl'],dict(stats),flush=True)

def engineering(main,shadow,cfg,contract,adapter):
    archived=read(U03/'runner/smoke-final.json')['mixed']
    reports={}
    for mode in ('reference','n1','n2'):
        env,ids,_=core.environment(cfg,contract,False)
        main.env=shadow.env=env
        for a in (main,shadow):
            a.gmaps=[];a.scanvp_cands={};a.store_obs={}
        trace=core.Trace(core.Decisions(ROOT,adapter).adjust,True)
        if mode=='reference':
            stats=mc.dual.install(main,shadow,trace)
        else:
            stats=mc.install(main,shadow,trace,1 if mode=='n1' else 2)
        core.seed_all(0);env.reset_epoch(shuffle=False);paths={}
        with torch.no_grad():
            for _ in range(2):
                for r in main.rollout(extended_memory=True):paths[r['instr_id']]=r['path']
                env.check_last()
        assert paths.keys()==ids
        reports[mode]=dict(paths=paths,scores_sha=trace.h.hexdigest(),score_batches=trace.n,counts=dict(stats))
    assert reports['reference']==archived
    assert reports['n1']==archived
    q=reports['n2']['counts']
    assert q.get('averaged',0)>0 and q.get('probabilities_differ',0)>0
    return dict(passed=True,reference_and_n1_identical=True,training_only=True,runs=reports,
                u03_archive_sha256=sha(U03/'runner/smoke-final.json'),rule=mc.RULE,
                sources={n:sha(ROOT/n) for n in ('run.py','mc.py','protocol.json')})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--panel',choices=['smoke','discovery','confirm'],required=True)
    p.add_argument('--n',choices=[1,2],type=int)
    a=p.parse_args()
    assert (a.panel=='smoke')==(a.n is None)
    path=ROOT/'artifacts'/('smoke' if a.n is None else f'{a.panel}-n{a.n}')
    path.mkdir(parents=True,exist_ok=True); assert not any(path.iterdir())
    bind();cfg,contract=core.configure(path)
    env,ids,assets=(core.environment(cfg,contract,False) if a.panel=='smoke' else environment(cfg,contract,a.panel))
    main_agent,shadow=core.models(cfg,env);adapter=core.load_adapter(core.ADAPTER,'cuda',expected_base_sha256=core.BASE_SHA)
    if a.panel=='smoke':
        res=engineering(main_agent,shadow,cfg,contract,adapter);core.write(path/'smoke.json',res)
        print('MC_SMOKE',res['passed'],res['runs']['n2']['counts'],flush=True)
    else:
        assert read(ROOT/'artifacts/smoke/smoke.json')['reference_and_n1_identical']
        run_navigation(main_agent,shadow,adapter,env,ids,path,a.n,assets,'train',a.panel)

if __name__=='__main__':main()
