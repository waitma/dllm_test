"""Activate pllm; python -m pytest -q THIS_FILE."""
import torch
from scripts.downstream.run_cdr_edit_continuation_control import make_views


def example(arm):
    f={'input_ids':torch.tensor([[8,7,7,9]])};target=torch.tensor([[False,True,True,False]])
    gold=torch.tensor([[8,1,2,9]]);teacher=torch.tensor([[8,3,2,9]])
    ids,w=make_views(f,target,gold,teacher,torch.tensor([1,2,3]),7,arm,torch.Generator().manual_seed(3))
    assert ids[:,0].eq(8).all() and ids[:,-1].eq(9).all()
    assert w[:,0].eq(0).all() and w[:,-1].eq(0).all()
    return ids,w


def test_conditional_self_errors_and_keep_weight():
    ids,w=example('self_edit');other,balanced=example('self_edit_keep1')
    assert torch.equal(ids,other) and ids.tolist()==[[8,3,2,9],[8,3,2,9]]
    assert torch.allclose(w[:,1],balanced[:,1]) and torch.allclose(w[:,2]*10,balanced[:,2])


def test_random_edit_complements_and_mask_control():
    ids,w=example('random_edit');gold=torch.tensor([1,2])
    changed=ids[:,1:3].ne(gold)
    assert torch.equal(changed[0],~changed[1])
    ids,w=example('mask_only');assert ids[:,1:3].eq(7).all()
    assert torch.allclose(w[:,1:3],torch.full((2,2),1/1.05/2))
