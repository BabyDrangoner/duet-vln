"""Regression checks for menu alignment, fallback, physical path validation and RNG isolation."""
from collections import Counter
import random
from types import SimpleNamespace
import numpy as np
import torch
from dual import Vote, fuse, verify_shadow_step, ShadowRNG


def row(scores, ids, no_move=False):
    return Vote(1,(('scan','instr','vp',1),),(False,),(no_move,),[ids],torch.tensor([scores]))


def test():
    main=row([0.,3.,1.,float('-inf')],[None,'a','b'])
    shadow=row([0.,6.,0.],[None,'b','a'])
    c=Counter()
    assert fuse(main,shadow,15,c,False)==['b']
    assert fuse(main,shadow,15,c,True)==['a']
    assert fuse(main,row([0.,99.],[None,'c']),15,c,False)==['a']
    assert fuse(main,row([12.,1.,0.],[None,'a','b']),15,c,False)==[None]
    assert fuse(main,row([0.,1.,2.],[None,'a','b'],True),15,c,False)==['a']
    assert fuse(main,shadow,2,c,False)==[None]
    changed=row([0.,1.,2.],[None,'a','b']);changed.identity=(('other','instr','vp',1),)
    try:
        fuse(main,changed,15,c,False)
        raise AssertionError('Accepted inconsistent observation')
    except ValueError: pass
    pool=SimpleNamespace(path=lambda src,dest:['mid',dest])
    graph=SimpleNamespace(shared=True,graph_pool=pool,graph=['no access to the missing short-term waypoint'])
    verify_shadow_step(graph,'last','destination',['mid','destination'])
    try:
        verify_shadow_step(graph,'last','destination',['shortcut','destination'])
        raise AssertionError('Accepted divergent path')
    except ValueError: pass
    verify_shadow_step(graph,'last',None,None)

    def sample():
        return random.random(), np.random.uniform(), torch.randn(4).tolist()
    def stream():
        while True: yield 'sample',sample()
    random.seed(3);np.random.seed(3);torch.manual_seed(3)
    ref=[sample() for _ in range(4)]
    random.seed(3);np.random.seed(3);torch.manual_seed(3)
    rng=ShadowRNG();shadow_gen=stream()
    for expected in ref:
        assert rng.send(shadow_gen,None)[1]==sample()==expected
    print('CPU menu/order/STOP/fallback, shared physical path, mismatched observation and 3 RNG streams passed')


if __name__=='__main__':test()
