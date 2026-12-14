"""Activate pllm; python -m pytest -q THIS_FILE."""
import pytest
import torch

from downstream.cdr_categorical_reverse import reverse_bridge,loss_correct,collect


@pytest.mark.parametrize('alpha_t,alpha_s',[(0.,.25),(.25,.5),(.75,1.)])
def test_exact_reverse_recovers_the_correct_marginal(alpha_t,alpha_s):
    n=4;prior=torch.tensor([.1,.6,.3,0.],dtype=torch.float64)
    qt=alpha_t*torch.eye(n,dtype=torch.float64)+(1-alpha_t)/n
    marginal=prior@qt
    posterior=prior[None,:]*qt.T;posterior/=posterior.sum(-1,keepdim=True)
    reverse=reverse_bridge(posterior,torch.arange(n),alpha_t,alpha_s,n)
    expected=alpha_s*prior+(1-alpha_s)/n
    torch.testing.assert_close(marginal@reverse,expected)
    torch.testing.assert_close(reverse.sum(-1),torch.ones(n,dtype=torch.float64))


def test_native_loss_correction_including_noncanonical_observed_state():
    n=26;alpha=.5;rho=(1-alpha)*(n-1)/n
    p=torch.zeros((2,n),dtype=torch.float64);p[:,0]=.4;p[:,1]=.6
    observed=torch.tensor([0,25]);weights=torch.full_like(p,1/(rho+.05))
    weights[torch.arange(2),observed]=.1/(1-rho+.05)
    weighted=p*weights;weighted/=weighted.sum(-1,keepdim=True)
    torch.testing.assert_close(loss_correct(weighted,observed,alpha),p)


def test_reverse_requires_a_monotone_schedule():
    with pytest.raises(ValueError):reverse_bridge(torch.ones(1,3)/3,torch.tensor([0]),.5,.25,3)


def test_full_sampler_preserves_context_and_bills_all_trajectories():
    initial=torch.tensor([[44,32,32,32,32,32,45]])
    target=initial.eq(32)
    class Oracle:
        allowed=torch.arange(20)
        count=0
        def __call__(self,ids,owners,scored=None,purpose=None):
            assert torch.equal(ids[:,[0,6]],initial[:,[0,6]].expand(len(ids),-1))
            if scored is not None:assert ids[scored].eq(32).all()
            self.count+=len(ids)
            p=torch.zeros((*ids.shape,50));p[...,:20]=1/20
            return p
    oracle=Oracle()
    prior,methods=collect(oracle,initial,target,32,[42],torch.arange(26))
    assert oracle.count==49 and set(methods)=={'raw_reverse','loss_reverse','mask_ensemble'}
    for value in methods.values():
        torch.testing.assert_close(value.sum(-1)[target],torch.ones(5))
        assert value[...,20:].sum()==0
