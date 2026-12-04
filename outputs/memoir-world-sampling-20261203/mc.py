"""Share immutable weights between two independent, stateful U03 samples."""
from collections import Counter,defaultdict
import copy
import inspect
import random
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'memoir-dual-world-pilot-20261203/runner'))
sys.path.insert(0,str(HERE.parent/'memoir-branch-outcome-20261203/collector'))
import dual
from teacher_guard import protect_generated_source

RULE='native_world_replica_probability_mean_v1'
SECOND_SEED=37591

def replica_distribution(main,author,i):
    a,b=main.scores[i].float(),author.scores[i].float()
    ai,bi=dual.legal_menu(main.menus[i],a),dual.legal_menu(author.menus[i],b)
    keys=list(ai)
    z=a[list(ai.values())].log_softmax(0)
    if ai.keys()==bi.keys() and not author.no_move[i]:
        z=(z+b[[bi[node] for node in keys]].log_softmax(0))*.5
    return keys,z.double().softmax(0)

def decide(packets,max_steps,counter):
    a,b=packets[:2]
    base=dual.fuse(a,b,max_steps,counter,False)
    if len(packets)==2:
        return base
    c,d=packets[2:]
    for other in (c,d):
        dual.require((other.identity,other.step,other.ended)==(a.identity,a.step,a.ended),'Replica poses diverge')
    for i,old in enumerate(base):
        if a.ended[i] or a.no_move[i] or a.step+1==max_steps:
            continue
        counter['eligible']+=1
        if c.no_move[i]:
            counter['second_no_move']+=1;continue
        ka,pa=replica_distribution(a,b,i);kb,pb=replica_distribution(c,d,i)
        if set(ka)!=set(kb):
            counter['different_primary_menus']+=1;continue
        counter['averaged']+=1
        bi={k:j for j,k in enumerate(kb)}
        other=pb[[bi[k] for k in ka]]
        if not torch.equal(pa,other):counter['probabilities_differ']+=1
        winner=ka[((pa+other)*.5).argmax().item()]
        if old!=winner:
            counter['changed']+=1
            kind='stop_to_move' if old is None else 'move_to_stop' if winner is None else 'move_to_move'
            counter[kind]+=1
        base[i]=winner
    return base

def duplicate(a):
    out=copy.copy(a)
    out.scanvp_cands={};out.store_obs={};out.gmaps=[]
    out.results={};out.full_results=[];out.logs=defaultdict(list)
    assert out.vln_bert is a.vln_bert and out.env is a.env
    return out

def second_streams():
    original=dual.capture_rng()
    try:
        random.seed(SECOND_SEED);np.random.seed(SECOND_SEED)
        torch.manual_seed(SECOND_SEED);torch.cuda.manual_seed_all(SECOND_SEED)
        return [dual.ShadowRNG(),dual.ShadowRNG()]
    finally:
        dual.restore_rng(original)

def install(primary,shadow,adjust_primary,n=2):
    dual.require(n in (1,2) and primary.env is shadow.env,'Expected one shared environment')
    agents=[primary,shadow]
    if n==2:agents += [duplicate(primary),duplicate(shadow)]
    source=protect_generated_source(dual.generator_source(inspect.getsource(type(primary).rollout)))
    forwards=[]
    for j,agent in enumerate(agents):
        assert agent.env is primary.env and agent.args.share_graph and agent.args.fusion=='dynamic'
        agent.feedback='argmax';agent.vln_bert.eval()
        ns=dict(type(agent).rollout.__globals__,_packet=dual.vote_packet,_adjust=adjust_primary if j%2==0 else lambda x,y:x,
                _is_shadow=j!=0,_verify_step=dual.verify_shadow_step)
        exec(compile(source,'<joint-mc-world-rollout>','exec'),ns)
        forwards.append(ns['rollout'])
    counts=Counter();streams=None
    def rollout(train_ml=None,reset=True,extended_memory=True):
        nonlocal streams
        assert train_ml is None and extended_memory and primary.feedback=='argmax'
        if streams is None:
            streams=[None,dual.ShadowRNG()]+(second_streams() if n==2 else [])
        gs=[f(a,train_ml,reset,extended_memory) for f,a in zip(forwards,agents)]
        value=None
        try:
            while True:
                frames=[dual.advance(gs[0],value)]+[r.send(g,value) for r,g in zip(streams[1:],gs[1:])]
                kind=frames[0][0]
                assert all(k==kind for k,_ in frames)
                data=[v for _,v in frames]
                if kind=='reset':
                    value=primary.env.reset()
                elif kind=='vote':
                    value=decide(data,primary.args.max_action_len,counts)
                elif kind=='step':
                    actions,obs,t,m,traj=data[0]
                    assert all(actions==o[0] and obs is o[1] and t==o[2] for o in data[1:])
                    found=primary.make_equiv_action(actions,obs,t,m,traj)
                    seg=[list(traj[i]['path'][-1]) if act is not None else None for i,act in enumerate(actions)]
                    value=found,seg
                elif kind=='tour_end':
                    value=primary.env.check_reach()
                elif kind=='finished':
                    ids=[r['instr_id'] for r in data[0]]
                    assert all([r['instr_id'] for r in v]==ids for v in data[1:])
                    return data[0]
                else:raise ValueError(kind)
        finally:
            for g in gs:g.close()
    primary.rollout=rollout
    return counts
