"""Activate pllm; python -m pytest -q THIS_FILE."""
from types import SimpleNamespace

import pytest
import torch

from downstream.cdr_soft_feedback import embedding_feedback,feedback_weights,sample


def fixture():
    torch.manual_seed(31);embedding=torch.nn.Embedding(8,5)
    model=SimpleNamespace(backbone=SimpleNamespace(transformer=SimpleNamespace(wte=embedding)),
        tokenizer=SimpleNamespace(mask_token_id=0))
    return model,embedding


def test_expected_embedding_and_onehot_recovery():
    model,embedding=fixture();ids=torch.tensor([[6,1,2,7]])
    active=torch.tensor([[False,True,True,False]])
    onehot=torch.nn.functional.one_hot(ids,8).float();original=embedding(ids)
    with embedding_feedback(model,ids,active,onehot,1.):assert torch.equal(embedding(ids),original)
    p=onehot.clone();p[0,1]=0;p[0,1,1]=.3;p[0,1,4]=.7
    with embedding_feedback(model,ids,active,p,1.):
        actual=embedding(ids);torch.testing.assert_close(actual[0,1],.3*embedding.weight[1]+.7*embedding.weight[4])
        assert torch.equal(actual[~active],original[~active])
    assert not embedding._forward_hooks


def test_zero_strength_and_failure_restore_native_embedding():
    model,embedding=fixture();ids=torch.tensor([[6,1,2,7]]);active=torch.tensor([[False,True,True,False]])
    p=torch.nn.functional.one_hot(ids,8).float()
    with pytest.raises(RuntimeError):
        with embedding_feedback(model,ids,active,p,0.):
            actual=embedding(ids);assert torch.equal(actual[active],embedding.weight[0].expand(2,-1))
            raise RuntimeError('intentional')
    assert not embedding._forward_hooks


@pytest.mark.parametrize('kind',['progressive','refine'])
def test_rollout_calls_and_feedback_masks(kind):
    initial=torch.tensor([[7,0,0,0,0,0,6]]);target=initial.eq(0)
    p=torch.zeros((1,7,8));p[...,1]=.6;p[...,2]=.4
    queries=[]
    def oracle(ids,active,weights,strength,step):
        assert torch.equal(ids[~target],initial[~target]) and not (active&~target).any()
        if kind=='progressive':assert ids[target&~active].eq(0).all()
        queries.append(active.clone());return p.clone()
    result=sample(oracle,initial,target,p,dict(kind=kind,representation='soft',temperature=1.,strength=1.,steps=4))
    assert len(queries)==3 and torch.equal(result,p)
    if kind=='progressive':assert [int(x.sum()) for x in queries]==[2,3,4]
    else:assert all(torch.equal(x,target) for x in queries)


def test_temperature_preserves_support_and_hard_limit():
    p=torch.tensor([[[0.,.2,.8,0.]]])
    q=feedback_weights(p,'soft',.5)
    assert q[0,0,0]==0 and q[0,0,3]==0 and q[0,0,2]>.8
    assert feedback_weights(p,'hard').tolist()==[[[0.,0.,1.,0.]]]
