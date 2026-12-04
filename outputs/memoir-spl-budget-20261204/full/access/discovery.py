"""Apply the frozen SPL floor to independent 477-instruction trajectory scores."""
import argparse
import importlib.util
import json
from pathlib import Path

from common import ROOT,RUNS,put,read,sha

BR=RUNS/'memoir-branch-outcome-20261203'
MC=RUNS/'memoir-world-sampling-20261203'
routes_file=BR/'report/routes.py'
spec=importlib.util.spec_from_file_location('training_routes',routes_file)
routes=importlib.util.module_from_spec(spec)
spec.loader.exec_module(routes)

def score(path,scorer,ids):
    predictions=read(path/'predictions.json')
    logs=[json.loads(line) for line in (path/'episodes.jsonl').read_text().splitlines()]
    rows={r['instr_id']:r for r in logs}
    assert set(rows)==ids=={p['instr_id'] for p in predictions} and len(rows)==len(logs)==len(predictions)==477
    indexed={}
    for pred in predictions:
        i=pred['instr_id']
        r=rows[i]
        assert (pred['scan'],pred['gt_path'])==scorer.labels[i] and pred['scan']==r['scan']
        row=scorer.score(i,pred['trajectory'],r)
        flat=[vp for segment in pred['trajectory'] for vp in segment]
        indexed[i]=(bool(row['success']),tuple(v for j,v in enumerate(flat) if j==0 or v!=flat[j-1]))
    done=read(path/'complete.json')
    files=['predictions.json','metrics.json','episodes.jsonl','complete.json']
    if (path/'paid-traces.jsonl').is_file():files.append('paid-traces.jsonl')
    s=read(path/'metrics.json')
    k=sum(v[0] for v in indexed.values())
    spl=100*sum(float(r['spl']) for r in rows.values())/477
    assert abs(100*k/477-s['sr'])<1e-6 and abs(spl-s['spl'])<1e-6
    return dict(successes=k,sr=100*k/477,spl=spl,mean_m=float(s['lengths']),path=str(path.relative_to(RUNS)),
                sources={f:sha(path/f) for f in files}),indexed,done['assets']

def main():
    spec=read(ROOT/'protocol.json')
    cli=argparse.ArgumentParser()
    cli.add_argument('--limited',type=Path);cli.add_argument('--efficient',type=Path);cli.add_argument('--memory',type=Path)
    cli.add_argument('--abstain',action='append',default=[],help='name=path to frozen train-fit gate failure')
    cli.add_argument('--check-only',action='store_true')
    a=cli.parse_args()
    paths={'control':MC/'artifacts/discovery-n1','n2':MC/'artifacts/discovery-n2'}
    paths.update({k:getattr(a,k).resolve() for k in ('limited','efficient','memory') if getattr(a,k)})
    excluded={}
    for text in a.abstain:
        name,p=text.split('=',1);path=Path(p).resolve()
        assert name in spec['development_candidates'] and name not in paths and name not in excluded and path.is_file()
        excluded[name]={'evidence':str(path.relative_to(RUNS)),'sha256':sha(path)}
    if not a.check_only:
        assert (set(paths)-{'control'})|set(excluded)==set(spec['development_candidates'])
    scorer=routes.Routes()
    panel=read(RUNS/'memoir-loop-sr2-20261203/policy/panels.json')['discovery']
    ids={i for i,(s,t,_,_) in scorer.tours.items() if panel.get(s)==t}
    assert len(ids)==477 and len(panel)==6 and set(panel)<=scorer.scenes['train_dev']
    metrics={}
    for name,path in paths.items():
        m,seq,assets=score(path,scorer,ids)
        contract=read(path/'complete.json')
        if name in ('control','n2','efficient','memory'):
            for k,expected in [('seed',0),('horizon',5),('max_pairs',10),('batch_size',2),('split','train'),('completed_instructions',477)]:
                assert contract[k]==expected,(name,k)
        if name=='limited':
            assert contract['panel']=='discovery' and contract['episodes']==477
            audit_file=ROOT.parent/'limited/audit.py'
            pair=importlib.util.spec_from_file_location('limited_charge_check',audit_file)
            auditor=importlib.util.module_from_spec(pair);pair.loader.exec_module(auditor)
            pred={p['instr_id']:p['trajectory'] for p in read(path/'predictions.json')}
            trace=[json.loads(l) for l in (path/'paid-traces.jsonl').read_text().splitlines()]
            assert len(trace)==len(ids) and {r['instr_id'] for r in trace}==ids
            m['charged_routes']=auditor.verify(trace,pred)
        if name=='control':control=seq;control_assets=assets
        assert assets==control_assets
        m.update(physical_paths_changed=sum(seq[i][1]!=control[i][1] for i in ids),
                 rescued=sum(seq[i][0] and not control[i][0] for i in ids),
                 harmed=sum(control[i][0] and not seq[i][0] for i in ids))
        metrics[name]=m
    floor=metrics['control']['spl']*(1-spec['spl_guard']['relative_loss_max'])
    admissible=[k for k in spec['development_candidates'] if k in metrics and metrics[k]['spl']>=floor and metrics[k]['physical_paths_changed']]
    admissible.sort(key=lambda k:(-metrics[k]['successes'],-metrics[k]['spl']))
    rec=dict(protocol_sha256=sha(ROOT/'protocol.json'),members=477,spl_floor=floor,assets=control_assets,
             models=metrics,excluded=excluded,admissible=admissible,winner=admissible[0])
    if not a.check_only:put(ROOT/'report/selection.json',rec)
    print(json.dumps({k:(v['successes'],v['spl']) for k,v in metrics.items()}),admissible)

if __name__=='__main__':main()
