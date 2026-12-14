"""Activate pllm; python -m pytest -q THIS_FILE."""
import numpy as np
import torch
from downstream.cdr_edit_transition import collect,posterior


def test_stationary_exact_symmetric_denoising():
    prior=np.array([.1,.3,.6]);rho=.2;n=3
    corruption=np.full((n,n),rho/(n-1));np.fill_diagonal(corruption,1-rho)
    joint=prior[:,None]*corruption
    denoiser=joint.T/joint.sum(0)[:,None]
    row=dict(prior=prior,matrix=denoiser)
    recovered=posterior(row,dict(kind='stationary',noise=rho,weight=0))
    np.testing.assert_allclose(recovered,prior,atol=1e-10)


def test_collect_enumerates_without_condition_or_gold():
    class Fake:
        allowed=torch.tensor([1,2,3]);max_batch=4
        def __init__(self):self.queries=[]
        def __call__(self,ids,owners,purpose=None):
            assert (ids[:,0]==8).all() and (ids[:,-1]==9).all()
            self.queries.extend(ids.tolist())
            p=torch.zeros(*ids.shape,10);p[...,1:4]=torch.tensor([.4,.35,.25])
            return p
    oracle=Fake();ids=torch.tensor([[8,7,7,9]]);target=ids.eq(7)
    p,base,rows=collect(oracle,ids,target,7)
    assert len(rows)==2 and len(oracle.queries)==8
    assert all(np.allclose(r['matrix'].sum(-1),1) for r in rows)
    assert base.tolist()==[[8,1,1,9]]
    for q in oracle.queries[2:]:assert sum(a!=b for a,b in zip(q,base[0].tolist()))==1


def test_native_vocabulary_ties_do_not_duplicate_interventions():
    class Fake:
        allowed=torch.tensor([3,1,2]);max_batch=4
        def __init__(self):self.queries=[]
        def __call__(self,ids,owners,purpose=None):
            self.queries.extend(ids.tolist());p=torch.zeros(*ids.shape,10)
            p[...,1]=.45;p[...,2]=.1;p[...,3]=.45;return p
    o=Fake();ids=torch.tensor([[8,7,9]]);target=ids.eq(7)
    p,base,rows=collect(o,ids,target,7)
    assert base.tolist()==[[8,1,9]] and p[0,1].argmax()==0
    assert sorted(q[1] for q in o.queries[2:])==[2,3,7]
