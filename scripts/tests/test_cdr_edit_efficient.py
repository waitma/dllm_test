"""Activate pllm; python -m pytest -q /project_c20250601/251105016/project/dllm_test/scripts/tests/test_cdr_edit_efficient.py."""
import torch

from downstream.cdr_edit_search import sample as full
from downstream.cdr_edit_efficient import sample as efficient


class Conditional:
    def __init__(self):self.calls=0

    def __call__(self,ids,owners,scored=None,purpose=None):
        self.calls+=len(ids)
        if scored is not None:assert ids[scored].eq(0).all()
        p=torch.zeros((*ids.shape,4));p[...,1]=.65;p[...,2]=.35
        # Strongly anchored positions may be skipped; ambiguous sites use a
        # conditional distribution that can actually flip their cold argmax.
        p[:,1,1]=.9;p[:,1,2]=.1
        p[:,2,1]=.51;p[:,2,2]=.49
        visible=ids[:,3].eq(2)
        p[visible,2,1]=.05;p[visible,2,2]=.95
        return p


def test_same_predictions_with_fewer_scored_positions():
    ids=torch.tensor([[3,0,0,0,3],[3,0,0,0,3]])
    target=ids.eq(0)
    config=dict(kind='ensemble',groups='loo',candidates=4,temperature=.7,prior_weight=.8,edit_context=True)
    a,b=Conditional(),Conditional()
    expected,_=full(a,ids,target,0,config,[42,43])
    result,report=efficient(b,ids,target,0,config,[42,43])
    assert torch.equal(expected,result) and b.calls<a.calls
    assert report['pruned_positions']>=2


def test_all_confident_avoids_context_queries():
    def confident(ids,owners,scored=None,purpose=None):
        assert purpose=='cold_prior'
        p=torch.zeros((*ids.shape,4));p[...,1]=.99;p[...,2]=.01
        return p
    ids=torch.tensor([[3,0,0,3]]);target=ids.eq(0)
    config=dict(kind='ensemble',groups='loo',candidates=4,temperature=.7,prior_weight=.8,edit_context=True)
    result,report=efficient(confident,ids,target,0,config,[42])
    assert result.tolist()==[[3,1,1,3]] and report['unique_contexts']==0
