"""Load the two verified full policies and run either a train-only engineering check or a receipted validation."""
import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from dual import install, require

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT.parent
BASE=Path('/home/xxl/memoir-full-20261119/experiments/memoir-loop-author-ir2r-20261129')
SOURCE=BASE/'Memoir'
AUTHOR=Path('/home/xxl/projects/memoir-smoke-20261022/datasets/R2R/outputs/ir2r_result/ckpts/best_val_unseen')
AUTHOR_SHA='8c91d263e806ca0e478fdb13d0a8489576fd3d4bd82d313de277e87c6dcb109d'
OLD=RUNS/'memoir-loop-stop-20261203'
ADAPTER=OLD/'fit/adapter.pt'
ADAPTER_SHA='55ecffba35d4cb3807037494d11b57ca13c171f4514f225fdc1d88c21ca0443d'
BASE_SHA='1d61693c0732db6b09f4223f1b426f128edde8b74bd99aa5f2393de93a039de6'
SNAP=BASE/'run/ir2r-b2/checkpoints/snapshots/step-000000006004-f52cc307ea744e48a75d4d84a1fc1946'
SHA='b2010464ace2b14bb57539f1bdf4488971ae4c54'
ACCESS='SR2-20261203-U03'
WEIGHTS=dict(author_tssm_checkpoint_file_sha256=AUTHOR_SHA,loop6004_retained_checkpoint_file_sha256='0ff58edfc78023b68f7ebb785113d987d2ea1e1ff4a99ab920eeb5d33b0a8658',loop6004_composed_tensor_sha256=BASE_SHA,loop_e8_stop_file_sha256=ADAPTER_SHA)
CHECKPOINT_SHA=hashlib.sha256(json.dumps(WEIGHTS,sort_keys=True,separators=(',',':')).encode()).hexdigest()
sys.path[:0]=list(map(str,[SOURCE,SOURCE/'scripts',OLD/'runner',RUNS/'memoir-loop-policy-wm-2x2-20261130/weights']))
from compose import compose_arm, file_sha
from drama_ir2r import author_args, configure_numerics, NUMERICS, digest
from drama_pretrain import code_manifest, runtime_identity, seed_all
from loop_pretrain_evaluate import normalized_author, json_safe
from nav_src.envs.r2r.data_utils import construct_instrs
from nav_src.envs.r2r.iter_env import IR2RNavBatch
from nav_src.iter_nav.agent_ir2r import GMapNavAgent
from stop_nav import Decisions, feature_digest
from stop_module import load_adapter
from utils.data import ImageFeaturesDB


def read(path):
    return json.loads(path.read_bytes())


def write(path,data):
    with path.open('x') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)


def check_receipt(receipt,out,sources):
    require(receipt is not None and receipt.resolve()==ROOT/'access'/ACCESS/'registration.json','Wrong receipt path')
    r=read(receipt); m=read(receipt.with_name('method.json'))
    fields=dict(access_id=ACCESS,split='val_unseen',seed=0,horizon=5,max_pairs=10,batch_size=2,episodes=2349,
                base_tensor_sha256=BASE_SHA,adapter_sha256=ADAPTER_SHA,alpha=.5,sampling='native')
    require(all(r.get(k)==v and m.get(k)==v for k,v in fields.items()),'Receipt or method differs')
    require(r.get('registered_utc') and len(r['registration_sha256'])==64,'Missing registration')
    require(file_sha(receipt.with_name('method.json'))==r['frozen_config_sha256'],'Method digest mismatch')
    require(m['weights']==WEIGHTS and m['composite_checkpoint_sha256']==r['composite_checkpoint_sha256']==r['checkpoint_sha256']==CHECKPOINT_SHA,'Composite weights differ')
    require(r['source_files']==sources and all(m['sources'].get(k)==v for k,v in sources.items()),'Runner digest mismatch')
    require(m['author_scorer_file_sha256']==AUTHOR_SHA and m['output']==f'official/{ACCESS}' and out==ROOT/m['output'],'Method identity mismatch')


def configure(out):
    os.chdir(SOURCE)
    contract=read(BASE/'run/ir2r-b2/identity.json')['contract']
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    require(head==contract['source_commit']==SHA and code_manifest()==contract['source_files'] and runtime_identity()==contract['runtime'],'Source/runtime mismatch')
    configure_numerics({'numerics':NUMERICS})
    cfg=author_args(dict(datasets=os.environ['MEMOIR_DATASETS'],run_dir=str(out),batch_size=2,seed=0),contract['architecture'])
    cfg.drama_loop_iterations,cfg.max_pairs,cfg.look_ahead_steps=2,10,5
    return cfg,contract


def environment(cfg,contract,official):
    r2r=Path(os.environ['MEMOIR_DATASETS'])/'R2R'
    split='val_unseen' if official else 'train'
    tours=read(r2r/'tours_iVLN.json')[split]
    if not official:
        partition=SOURCE/'configs/drama-split.json'
        require(file_sha(partition)=='56933bcaa45d6340338f9c205dda9205269d993638f80c4a249056e7a6f1db71','Changed train split')
        selected=sorted(read(partition)['train_fit'])[:2]
        tours={s:[tours[s][0][:2]] for s in selected}
    ids={i for ts in tours.values() for tr in ts for i in tr}
    require(len(ids)==(2349 if official else 4),'Unexpected instruction count')
    names=['tours_iVLN.json',f'annotations/R2R_{split}_enc.json']+[f'connectivity/{s}_connectivity.json' for s in tours]
    assets={k:file_sha(r2r/k) for k in names}
    key=Path(cfg.img_ft_file).relative_to(r2r).as_posix()
    assets[key]=feature_digest(r2r/key,contract['assets'][key],OLD/'evidence/feature-verified.json',file_sha)
    require(all(contract['assets'][k]==v for k,v in assets.items()),'Assets changed')
    rows=[r for r in construct_instrs(cfg.anno_dir,'r2r',[split],'bert',cfg.max_instr_len) if r['instr_id'] in ids]
    env=IR2RNavBatch(ImageFeaturesDB(cfg.img_ft_file,cfg.image_feat_size),rows,cfg.connectivity_dir,tours,
                     num_robots=1,batch_size=2,angle_feat_size=cfg.angle_feat_size,seed=0,name=split)
    return env,ids,assets


def models(cfg,env):
    state,receipt=compose_arm(BASE,SNAP,'post_post')
    require(receipt['composite_tensor_state_sha256']==BASE_SHA,'Loop donor mismatch')
    main=GMapNavAgent(cfg,env,0)
    main.vln_bert.vln_bert.load_state_dict(state,strict=True)
    del state
    tc=copy.copy(cfg);tc.world_model_backend='tssm';tc.initialize_drama_world=False;tc.drama_loop_iterations=None
    shadow=GMapNavAgent(tc,env,0)
    require(file_sha(AUTHOR)==AUTHOR_SHA and file_sha(ADAPTER)==ADAPTER_SHA,'Donor SHA mismatch')
    state=normalized_author(torch.load(AUTHOR,map_location='cpu',mmap=True,weights_only=True))
    shadow.vln_bert.vln_bert.load_state_dict(state,strict=True)
    del state
    for agent in (main,shadow):
        agent.feedback='argmax'
        agent.vln_bert.requires_grad_(False).eval()
    return main,shadow


class Reporter:
    def __init__(self,agent,expected):
        self.fn=agent.rollout
        self.seen=set();self.last=0;self.expected=expected

    def __call__(self,*args,**kwargs):
        rows=self.fn(*args,**kwargs)
        self.seen.update(r['instr_id'] for r in rows)
        if time.monotonic()-self.last>=25:
            print('NAV_PROGRESS',json.dumps(dict(completed=len(self.seen),expected=self.expected)),flush=True)
            self.last=time.monotonic()
        return rows


class Trace:
    def __init__(self,adjust,enabled):
        self.adjust=adjust;self.enabled=enabled;self.h=hashlib.sha256();self.n=0

    def __call__(self,logits,outs):
        y=self.adjust(logits,outs)
        if self.enabled:
            self.h.update(str(tuple(y.shape)).encode())
            self.h.update(y.contiguous().detach().cpu().numpy().tobytes())
            self.n+=1
        return y


def run_smoke_mode(mode,main,shadow,cfg,contract,adapter):
    env,ids,_=environment(cfg,contract,False)
    main.env=shadow.env=env
    for agent in (main,shadow):
        agent.gmaps=[];agent.scanvp_cands={};agent.store_obs={}
    original=type(main).rollout.__get__(main)
    main.rollout=original
    obs=Decisions(Path('.'),adapter)
    trace=Trace(obs.adjust,True)
    if mode=='reference':
        # Original single-policy agent, altering only its STOP scores, at the usual boundary.
        import inspect,textwrap
        from dual import ROLLOUT_SHA,replace_once
        s=textwrap.dedent(inspect.getsource(original))
        require(hashlib.sha256(s.encode()).hexdigest()==ROLLOUT_SHA,'Unexpected baseline code')
        key='        nav_probs = torch.softmax(nav_logits, 1)'
        s=replace_once(s,key,'        nav_logits = _adjust(nav_logits,nav_outs)\n'+key)
        ns=dict(original.__globals__,_adjust=trace)
        exec(compile(s,__file__+':baseline','exec'),ns)
        main.rollout=ns['rollout'].__get__(main)
        counts=Counter()
    else:
        counts=install(main,shadow,trace,primary_only=mode=='dual_primary')
    seed_all(0)
    env.reset_epoch(shuffle=False)
    outputs={}
    for _ in range(2):
        rows=main.rollout(extended_memory=True)
        for row in rows:outputs[row['instr_id']]=row['path']
        env.check_last()
    require(outputs.keys()==ids,'Smoke membership differs')
    return dict(paths=outputs,scores_sha=trace.h.hexdigest(),score_batches=trace.n,counts=dict(counts))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['smoke','val_unseen'],required=True)
    p.add_argument('--access-receipt',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    out=args.output.resolve();receipt=args.access_receipt.resolve() if args.access_receipt else None
    official=args.mode=='val_unseen'
    sources={f'runner/{p}':file_sha(ROOT/'runner'/p) for p in ('run.py','dual.py')}
    if official: check_receipt(receipt,out,sources)
    else: require(receipt is None,'Smoke takes no formal receipt')
    out.mkdir(parents=True,exist_ok=True);require(not any(out.iterdir()),'Output already exists')
    require(os.environ['PYTHONHASHSEED']=='0' and torch.cuda.is_available(),'Device or hash seed differs')
    cfg,contract=configure(out)
    env,ids,assets=environment(cfg,contract,official)
    main_agent,shadow=models(cfg,env)
    adapter=load_adapter(ADAPTER,'cuda',expected_base_sha256=BASE_SHA)
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        if not official:
            report={}
            for key in ('reference','dual_primary','mixed'):
                report[key]=run_smoke_mode(key,main_agent,shadow,cfg,contract,adapter)
                print('ENGINEERING',key,report[key]['score_batches'],flush=True)
            require(report['reference']['paths']==report['dual_primary']['paths'] and
                    report['reference']['scores_sha']==report['dual_primary']['scores_sha'],
                    'Primary identity diverged in presence of shadow')
            report.update(peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,elapsed_seconds=time.monotonic()-start,
                          sources=sources,reference_identical=True)
            write(out/'smoke.json',report)
            return
        counts=install(main_agent,shadow,Decisions(out,adapter).adjust)
        progress=Reporter(main_agent,len(ids));main_agent.rollout=progress
        seed_all(0)
        main_agent.test(use_dropout=False,feedback='argmax',extended_memory=True,iters=None)
        require(set(main_agent.results)==progress.seen==ids,'Incomplete results')
        preds=main_agent.get_results();metrics,episodes=env.eval_metrics(preds)
        write(out/'predictions.json',json_safe(preds))
        write(out/'metrics.json',json_safe({k:v for k,v in metrics.items() if not k.startswith('fut_')}))
        cols=('instr_id','scan','success','oracle_success','spl','nav_error','oracle_error','trajectory_lengths','trajectory_steps','action_steps','nDTW','SDTW','CLS')
        with (out/'episodes.jsonl').open('x') as stream:
            for j in range(len(preds)):
                print(json.dumps(json_safe({k:episodes[k][j] for k in cols}),allow_nan=False),file=stream)
        write(out/'complete.json',dict(split='val_unseen',panel='val_unseen',horizon=5,max_pairs=10,batch_size=2,seed=0,
            sampling='native',alpha=.5,base_sha256=BASE_SHA,source_commit=SHA,runner_sha256=sources['runner/run.py'],
            source_files=sources,adapter_sha256=ADAPTER_SHA,author_scorer_file_sha256=AUTHOR_SHA,
            assets=assets,composite_checkpoint_sha256=CHECKPOINT_SHA,expected_instructions=2349,completed_instructions=len(preds),member_ids_sha256=digest(sorted(ids)),
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,elapsed_seconds=time.monotonic()-start,menu_counts=counts))
        print('NAV_DONE',json.dumps({k:metrics[k] for k in ('sr','spl','oracle_sr')}),flush=True)


if __name__=='__main__':main()
