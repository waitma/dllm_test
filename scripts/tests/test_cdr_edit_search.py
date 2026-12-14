"""Activate pllm; python -m pytest -q /project_c20250601/251105016/project/dllm_test/scripts/tests/test_cdr_edit_search.py."""
import pytest
import torch

from downstream.cdr_edit_search import sample,masked_distribution,worst_span


def oracle(ids,owners,scored=None,purpose=None):
    if scored is not None:assert ids[scored].eq(0).all()
    p=torch.zeros((*ids.shape,4));p[...,1]=.7;p[...,2]=.3
    return p


@pytest.mark.parametrize('config',[
    dict(kind='baseline'),dict(kind='linear',steps=4),
    dict(kind='llada',mask=.7,edit=.5,post=3),dict(kind='llada',mask=.5,edit=None),
    dict(kind='direct_edit'),dict(kind='ensemble',candidates=4,edit_context=True),
    dict(kind='rerank',candidates=4),dict(kind='span',candidates=4,edit_context=True),
    dict(kind='perturb',candidates=4,edit_context=True)])
def test_sampling_preserves_disjoint_context_and_has_no_gold(config):
    initial=torch.tensor([[3,0,0,3,0,3]])
    target=initial.eq(0)
    rng=torch.random.get_rng_state().clone()
    a,meta=sample(oracle,initial,target,0,config,[42])
    b,_=sample(oracle,initial,target,0,config,[42])
    assert torch.equal(a,b) and torch.equal(a[~target],initial[~target])
    assert not a[target].eq(0).any() and torch.equal(rng,torch.random.get_rng_state())


def test_scores_hide_each_target_exactly_once():
    ids=torch.tensor([[3,1,2,1,3]])
    target=torch.tensor([[False,True,True,True,False]])
    for groups in (2,3,'loo'):
        seen=torch.zeros_like(ids)
        def record(x,owners,scored=None,purpose=None):
            assert x[scored].eq(0).all();seen[scored]+=1
            return oracle(x,owners,scored,purpose)
        p=masked_distribution(record,ids,target,torch.tensor([0]),0,groups)
        assert seen[target].eq(1).all() and p.sum(-1)[target].eq(1).all()


def test_windows_do_not_cross_framework():
    ids=torch.tensor([[3,1,1,3,1,1,3]])
    target=ids.eq(1);p=oracle(ids,None)
    selected=worst_span(ids,target,p,3)
    assert selected.sum()==2 and not (selected&~target).any()
