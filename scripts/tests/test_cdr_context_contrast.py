"""Activate pllm; python -m pytest -q THIS_FILE."""
import torch
from downstream.cdr_context_contrast import decode,other_chain_mask


def test_uninformative_other_chain_has_zero_residual():
    p=torch.tensor([[.6,.4],[.3,.7]]).log();q=torch.tensor([[.2,.8],[.8,.2]]).log()
    for strength in [-2.,-.5,.5,2.]:
        assert torch.equal(decode(p,p,q,q,dict(kind='edit_residual',strength=strength)),p.argmax(-1))


def test_gate_requires_context_support_and_small_prior_margin():
    p=torch.tensor([[.51,.49],[.51,.49],[.8,.2]]).log()
    q=torch.tensor([[.3,.7],[.3,.7],[.3,.7]]).log()
    null=torch.tensor([[.7,.3],[.2,.8],[.7,.3]]).log()
    result=decode(p,p,q,null,dict(kind='gated_edit',margin=.1,support=.5))
    assert result.tolist()==[1,0,0]


def test_null_chain_includes_eos_but_not_structural_or_target():
    f=dict(role_ids=torch.tensor([[0,1,1,2,2,0],[0,1,1,2,2,0]]),
        target_slot_mask=torch.tensor([[0,1,1,1,1,0],[0,1,1,1,1,0]],dtype=torch.bool))
    t=torch.tensor([[0,1,0,0,0,0],[0,0,0,1,0,0]],dtype=torch.bool)
    assert other_chain_mask(f,t).tolist()==[[False,False,False,True,True,False],[False,True,True,False,False,False]]
