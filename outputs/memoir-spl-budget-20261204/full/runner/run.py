"""Apply the SHA-frozen train_dev winner to the complete, receipted val_unseen tour set."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'access'))
from common import BASE,FOLDER,ID,RUNS,check_files,digest,read,sha


def module(name,path):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path)
    out=importlib.util.module_from_spec(spec);sys.modules[name]=out;spec.loader.exec_module(out)
    return out


def installed(api,m,impl,main,author,adapter,env,ids,out,assets):
    import torch
    for a in (main,author):
        a.gmaps=[];a.store_obs={};a.scanvp_cands={}
    adjust=api.Decisions(out,adapter).adjust
    tracker=impl.install(main,author,adjust,read(RUNS/m['policy_file']) if m['policy_file'] else None)
    progress=api.Reporter(main,len(ids));main.rollout=progress;api.seed_all(0)
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    with torch.no_grad():
        main.test(use_dropout=False,feedback='argmax',extended_memory=True,iters=None)
    assert set(main.results)==progress.seen==ids
    pred=main.get_results();metrics,detail=env.eval_metrics(pred)
    api.write(out/'predictions.json',api.json_safe(pred))
    api.write(out/'metrics.json',api.json_safe({k:v for k,v in metrics.items() if not k.startswith('fut_')}))
    keys=('instr_id','scan','success','oracle_success','spl','nav_error','oracle_error','trajectory_lengths','trajectory_steps','action_steps','nDTW','SDTW','CLS')
    with (out/'episodes.jsonl').open('x') as f:
        for j,i in enumerate(detail['instr_id']):
            print(json.dumps(api.json_safe({k:detail[k][j] for k in keys}),allow_nan=False),file=f)
    if m['kind']=='limited':
        assert set(tracker.records)==ids
        with (out/'paid-traces.jsonl').open('x') as f:
            for i in detail['instr_id']:print(json.dumps(api.json_safe(tracker.records[i]),allow_nan=False),file=f)
    meta=dict(split='val_unseen',seed=0,horizon=5,max_pairs=10,batch_size=2,sampling='native',
              fusion_rule=m['fusion_rule'],source_commit=api.SHA,composite_checkpoint_sha256=m['composite_checkpoint_sha256'],
              base_sha256=api.BASE_SHA,adapter_sha256=api.ADAPTER_SHA,author_scorer_file_sha256=api.AUTHOR_SHA,assets=assets,
              expected_instructions=2349,completed_instructions=len(pred),member_ids_sha256=api.digest(sorted(ids)),
              elapsed_seconds=time.monotonic()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    api.write(out/'complete.json',meta)


def main():
    m,r=read(FOLDER/'method.json'),read(FOLDER/'registration.json')
    assert m['access_id']==r['access_id']==ID and sha(FOLDER/'method.json')==r['frozen_config_sha256']
    assert m['sources']==r['sources'] and m['runtime']==r['runtime'] and len(r['registration_sha256'])==64
    assert m['composite_checkpoint_sha256']==r['checkpoint_sha256']==digest(m['model_identity'])
    assert os.environ['PYTHONHASHSEED']=='0' and os.environ['OMP_NUM_THREADS']==os.environ['MKL_NUM_THREADS']==str(m['cpu_threads'])
    check_files(m['sources']);check_files(m['evidence'])
    out=ROOT/'official'/ID;out.mkdir(exist_ok=False,parents=True)
    api=module('run',BASE/'runner/run.py')
    api.write(out/'execution.json',dict(access_id=ID,kind=m['kind'],method_sha256=sha(FOLDER/'method.json'),runtime=m['runtime'],
        model_identity=m['model_identity'],registration_sha256=r['registration_sha256']))
    sys.path.insert(0,str(RUNS/'memoir-branch-outcome-20261203/collector'))
    impl=module('u08_selected',RUNS/m['implementation'])
    mc=m['kind'] in ('n2','efficient')
    events=impl.bind() if mc else None
    api=impl.core if mc else api
    cfg,contract=api.configure(out);env,ids,assets=api.environment(cfg,contract,True)
    assert len(ids)==2349
    main,author=api.models(cfg,env)
    adapter=api.load_adapter(api.ADAPTER,'cuda',expected_base_sha256=api.BASE_SHA)
    if mc:
        extra=[2] if m['kind']=='n2' else []
        impl.run_navigation(main,author,adapter,env,ids,out,*extra,assets,'val_unseen','val_unseen')
        api.write(out/'teacher-diagnostic.json',events)
    elif m['kind']=='memory':
        impl.run_navigation(main,author,adapter,env,ids,out,assets,'val_unseen','val_unseen')
    else:installed(api,m,impl,main,author,adapter,env,ids,out,assets)
    print('NAV_DONE',json.dumps({k:read(out/'metrics.json')[k] for k in ('sr','spl','oracle_sr')}),flush=True)


if __name__=='__main__':main()
