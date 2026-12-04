"""Bind the eligible panel winner to exactly one formal inference implementation."""
import argparse

from common import BASE,FOLDER,ID,ROOT,RUNS,U03,WEIGHTS,digest,put,read,sha


def filemap(paths):
    return {str(p.relative_to(RUNS)):sha(p) for p in sorted(set(paths))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('kind',choices=('n2','efficient','limited','memory'))
    ap.add_argument('--source',action='append',default=[],help='Additional required runtime file relative to outputs')
    ap.add_argument('--evidence',action='append',default=[],help='Additional fitting, smoke or confirmation artifact relative to outputs')
    ap.add_argument('--parameter',action='append',default=[],help='Frozen learned parameter file relative to outputs')
    ap.add_argument('--policy',help='One of parameter paths, consumed by install()')
    ap.add_argument('--rule',help='Caller/deployment method identifier for custom installers')
    args=ap.parse_args()
    sel=ROOT/'report/selection.json';s=read(sel)
    assert s['winner']==args.kind==s['admissible'][0] and s['protocol_sha256']==sha(ROOT/'protocol.json')
    kind=args.kind
    base_method=read(BASE/'access'/U03/'method.json')
    assert base_method['weights']==WEIGHTS
    src=[BASE/'runner/run.py',BASE/'runner/dual.py',BASE/'access'/U03/'method.json',
         RUNS/'memoir-branch-outcome-20261203/collector/teacher_guard.py',ROOT/'runner/run.py',ROOT/'access/common.py']
    src.extend(RUNS/k for k in args.source+args.parameter)
    evidence=[ROOT/'protocol.json',sel]
    evidence.extend(RUNS/k for k in args.evidence)
    for r in s['models'].values():
        for key,h in r['sources'].items():
            p=RUNS/r['path']/key;assert sha(p)==h;evidence.append(p)
    for r in s['excluded'].values():
        p=RUNS/r['evidence'];assert sha(p)==r['sha256'];evidence.append(p)
    if kind in ('efficient','n2'):
        world=RUNS/'memoir-world-sampling-20261203'
        src.extend(world/k for k in ('run.py','mc.py','protocol.json'))
        assert sha(world/'mc.py')=='6e905cde29a2bc8589d8cbd84fb14b176e8fa271e49d8ee7a2a040870c4fe141'
        assert sha(world/'run.py')=='14bf1e9c54303d681209466d46f70c5c091591e62eeccf9a2000c1e2b2b5b58c'
        evidence.append(world/'artifacts/smoke/smoke.json')
        assert read(evidence[-1])['reference_and_n1_identical']
        impl=world/'run.py'
        if kind=='efficient':
            sub=ROOT.parent/kind
            src.extend(sub/k for k in ('run.py','algorithm.py','design.json'));impl=sub/'run.py'
            evidence.append(sub/'artifacts/smoke/smoke.json')
            assert read(evidence[-1])['n1_equals_archival_u03']
        meta=read(RUNS/s['models'][kind]['path']/'complete.json')
        rule=meta['fusion_rule']
        assert all(sha(impl.parent/k)==h for k,h in meta['source_files'].items())
    elif kind=='memory':
        sub=ROOT.parent/kind
        impl=sub/'run.py'
        src.extend(sub/k for k in ('language.py','inference.py','language.npz','reliability.json','run.py','design.json'))
        src.extend([RUNS/'memoir-world-sampling-20261203'/k for k in ('mc.py','run.py','protocol.json')])
        args.parameter.extend(str((sub/k).relative_to(RUNS)) for k in ('language.npz','reliability.json'))
        evidence.extend(sub/k for k in ('fit.py','calibration.json','smoke/complete.json','smoke/predictions.json'))
        assert read(sub/'calibration.json')['admissible']
        meta=read(RUNS/s['models'][kind]['path']/'complete.json')
        assert all(sha(sub/k)==h for k,h in meta['source_files'].items())
        rule=meta['method']
    else:
        assert args.rule and (args.source or kind=='limited')
        if kind=='limited':
            dep=ROOT.parent/'limited'
            manifest=read(dep/'identity.json')
            for k,h in manifest.items():
                f=(dep/k).resolve();assert sha(f)==h;src.append(f)
            src.extend([dep/'identity.json',dep/'audit.py'])
            assert args.policy and args.policy in args.parameter
        impl=ROOT.parent/kind/'runtime.py';src.append(impl);rule=args.rule
        assert not args.policy or args.policy in args.parameter
    bound=src+[ROOT.parent/'control/slot.sh']+[p for folder in ('access','monitor','report') for p in (ROOT/folder).glob('*') if p.suffix in ('.py','.sh','.command')]+[
        RUNS/'memoir-loop-sr2-20261203/audit/audit_routes.py',
        RUNS/'memoir-branch-outcome-20261203/report/routes.py',
        RUNS/'memoir-author-nav-pretrain-4x768-20261129/tools/recompute_metrics.py']
    params=filemap(RUNS/k for k in args.parameter)
    identity={'weights':WEIGHTS,'parameters':params} if params else WEIGHTS
    label=s['models'][kind]
    reason=f"Fixed train_dev discovery selection by SR conditional on SPL >= {s['spl_floor']:.6f}. Winner {kind}: {label['successes']}/477 successes, SPL {label['spl']:.6f}; see SHA-bound membership and paired records."
    method=dict(access_id=ID,kind=kind,variant_id=f'memoir-loop-tssm-splguard-{rule}-20261204',fusion_rule=rule,
        purpose='One full seed-0 development validation with jointly specified SR and SPL targets.',selection_reason=reason,
        split='val_unseen',episodes=2349,seed=0,batch_size=2,horizon=5,max_pairs=10,sampling='native',cpu_threads=3 if kind=='n2' else 2,
        implementation=str(impl.relative_to(RUNS)),policy_file=args.policy or None,
        weights=WEIGHTS,base_tensor_sha256=WEIGHTS['loop6004_composed_tensor_sha256'],model_identity=identity,
        source_commit=base_method['source_commit'],adapter_sha256=WEIGHTS['loop_e8_stop_file_sha256'],
        composite_checkpoint_sha256=digest(identity),runtime=filemap(src),sources=filemap(bound),evidence=filemap(evidence))
    put(FOLDER/'method.json',method)
    print(ID,kind,rule,sha(FOLDER/'method.json'))

if __name__=='__main__':main()
