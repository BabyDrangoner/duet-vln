"""Register only after staging, or settle only against fully audited, immutable artifacts."""
import argparse
import fcntl
import hashlib
import json
import os
import sys
from common import FOLDER, ID, PARENT_MODEL, PROJECT, ROOT, RUNS, U03, U06, check_files, digest, put, read, sha
sys.path[:0]=[str(PROJECT/'src'),str(PROJECT/'scripts')]
from reconcile_loop_posttrain_access import persist_study
from vln_improve.study_ledger import StudyLedger

STUDY=PROJECT/'configs/research_study.json'


def enter(study,ledger,m,original):
    req=dict(category='pilot',variant_id=m['variant_id'],config_sha256=sha(FOLDER/'method.json'),
             checkpoint_sha256=m['composite_checkpoint_sha256'],code_sha256=digest(m['sources']),purpose=m['purpose'],
             split='val_unseen',seed=0,expected_episodes=2349,subset=False,subset_ids=[],
             label_use='evaluation',parameter_fitting_split='full_train')
    ep=study['evaluation_protocol']
    check_files(m['runtime']);check_files(m['sources']);check_files(m['evidence'])
    stage=read(FOLDER/'staged.json')
    assert stage['method_sha256']==req['config_sha256'] and stage['remote_files']==dict(m['sources'],**m['evidence'])
    assert m['access_id']==ID and m['base_tensor_sha256']==PARENT_MODEL
    for name,n in [('STOP20261203-U01',1831),(U03,1837),('SR2-20261204-U07',1849)]:
        archived=ledger.lookup(name)['outcome']
        assert archived['event']=='completed' and sha(PROJECT/archived['report'])==archived['report_sha256']
        assert abs(100*n/2349-archived['metrics']['sr'])<1e-8
    pins=ep['fixed_full_train_ir2r_diagnostics']
    pin=dict(access_id=ID,request=req,protocol=str((FOLDER/'method.json').relative_to(PROJECT)),base_tensor_sha256=PARENT_MODEL)
    existing=next((p for p in pins if p['access_id']==ID),None)
    if existing is None:
        status=ledger.status();usage=status['usage']['pilot']
        assert ep['pilot_max_variants']==len(usage['variants'])==30 and len(usage['variants'])<31
        assert m['variant_id'] not in usage['variants'] and ID not in status['pending'] and ID not in status['outcomes']
        ep['pilot_budget_revisions'].append(dict(
            id='memoir-sr2-spl-floor-20261204',local_date='2026-12-04',
            authorization_basis='User requested continued val_unseen SR optimization with the added 3% SPL-loss constraint. One newly selected, prospective full evaluation after train_dev selection.',
            evidence=m['selection_reason'],variant_id=m['variant_id'],access_id=ID,
            previous_max_variants=30,revised_max_variants=31,previous_derived_max_accesses=90,revised_derived_max_accesses=93,
            usage_before_revision=dict(pilot_accesses=usage['accesses'],pilot_variants=len(usage['variants'])),
            ledger_before_revision_sha256=sha(PROJECT/ep['access_ledger_target']),
            study_before_revision_file_sha256=hashlib.sha256(original).hexdigest(),method_file_sha256=req['config_sha256'],
            new_authorized_attempts=1,scope='One prospective full seed-zero val_unseen run for the single frozen selected U08. No threshold search, retries, second variant or additional seed. All previous charges persist.'))
        ep['pilot_max_variants']=31
        pins.append(pin)
        persist_study(STUDY,(json.dumps(study,ensure_ascii=False,indent=2)+'\n').encode())
    else:assert existing==pin
    ledger=StudyLedger(ep['access_ledger_target'],study)
    reg=ledger.register(access_id=ID,**req)
    put(FOLDER/'registration.json',dict(access_id=ID,registered_utc=reg['registered_utc'],registration_sha256=digest(reg),
            frozen_config_sha256=req['config_sha256'],checkpoint_sha256=req['checkpoint_sha256'],
            code_sha256=req['code_sha256'],runtime=m['runtime'],sources=m['sources'],evidence=m['evidence']))


def finish(ledger,m):
    audit=read(FOLDER/'audit.json')
    out=ROOT/'official'/ID
    results=read(out/'metrics.json')
    done=read(out/'complete.json')
    reg=ledger.lookup(ID)['registration']
    run=read(out/'execution.json')
    assert run['registration_sha256']==digest(reg) and run['method_sha256']==sha(FOLDER/'method.json')==reg['request']['config_sha256']
    assert done['source_commit']==m['source_commit'] and done.get('fusion_rule',done.get('method'))==m['fusion_rule']
    for attr in ('split','sampling','horizon','max_pairs','batch_size','seed','adapter_sha256'):
        assert done[attr]==m[attr],attr
    expected_checkpoint=digest(m['weights']) if m['kind']=='memory' else m['composite_checkpoint_sha256']
    assert done['composite_checkpoint_sha256']==expected_checkpoint
    assert done['base_sha256']==PARENT_MODEL and done['author_scorer_file_sha256']==m['weights']['author_tssm_checkpoint_file_sha256']
    assert run['runtime']==m['runtime'] and run['model_identity']==m['model_identity']
    assert run['method_sha256']==sha(FOLDER/'method.json') and run['runtime']==m['runtime']
    assert audit['route']['passed'] and audit['route']['episode_mismatch_count']==0 and audit['route']['instructions']==2349
    assert audit['route']['sha256_files']=={p:sha(out/p) for p in ('predictions.json','episodes.jsonl','metrics.json','complete.json')}
    files=dict(audit['route']['sha256_files'],**{'execution.json':sha(out/'execution.json')})
    if m['kind'] in ('n2','efficient'):
        files['teacher-diagnostic.json']=sha(out/'teacher-diagnostic.json')
    if m['kind']=='limited':
        files['paid-traces.jsonl']=sha(out/'paid-traces.jsonl')
        assert audit['paid_traces_sha256']==files['paid-traces.jsonl']
    metrics={k:float(results[k]) for k in ('sr','oracle_sr','spl')}
    assert all(abs(v-audit['route']['recomputed_percent'][k])<1e-8 for k,v in metrics.items())
    result=dict(access_id=ID,frozen_config_sha256=sha(FOLDER/'method.json'),method_sha256=reg['request']['code_sha256'],
                files=files,metrics=metrics,episodes=2349,audit_sha256=sha(FOLDER/'audit.json'))
    put(FOLDER/'outcome.json',result)
    ledger.finish(ID,status='completed',metrics=metrics,resources={'episodes':2349,'gpu':'RTX 4060 Laptop',
                  'elapsed_seconds':done['elapsed_seconds'],'peak_reserved_mib':done['peak_reserved_mib']},
                  report_path=(FOLDER/'outcome.json').relative_to(PROJECT),
                  decision='Report complete paired navigation, 1878-success objective and SPL retention against E8 and U03.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['register','finish','fail']);p.add_argument('--error')
    args=p.parse_args()
    os.chdir(PROJECT)
    with STUDY.with_name(STUDY.name+'.fulltrain-sidecar.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        original=STUDY.read_bytes();study=json.loads(original)
        ledger=StudyLedger(study['evaluation_protocol']['access_ledger_target'],study)
        method=read(FOLDER/'method.json')
        if args.action=='register':enter(study,ledger,method,original)
        elif args.action=='finish':finish(ledger,method)
        else:
            assert args.error
            ledger.finish(ID,status='failed',metrics={},resources={'gpu':'RTX 4060 Laptop','elapsed_seconds':None},
                          decision='Preserve charged attempt and the failure log',error=args.error)
    print(ID,args.action)
