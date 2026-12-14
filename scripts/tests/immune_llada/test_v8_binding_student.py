"""Run with protenix_abtcr Python -m pytest ABS_PATH after activating pllm.

Check label/checkpoint identity and that affine export preserves the learned
binary function. The real eight-block inference check is a separate CPU gate.
"""
import copy

import pytest
import torch
import torch.nn.functional as F

from downstream.v8_binding_student import BindingStudent, validate_packet
from scripts.downstream.explore_v8_binding_readouts import Readout


def packet():
    p = dict(binding=dict(data=dict(model_sha256='model-A'),
                          config=dict(kind='token',pool='mask')),
             token_ids=[47,39], state=dict(block={'weight':torch.zeros(3,3)},
             head=dict(weight=torch.zeros(2,3),mean=torch.zeros(3),std=torch.ones(3))))
    receipt=dict(status='complete',binding=copy.deepcopy(p['binding']),inference_has_mlp=False)
    return p,receipt


def test_checkpoint_and_label_identity_are_required():
    p,r=packet()
    with pytest.raises(ValueError,match='different base checkpoint'):
        validate_packet(p,r,{'model_sha256':'model-B'},[47,39])
    p['token_ids']=[39,47]
    with pytest.raises(ValueError,match='token order'):
        validate_packet(p,r,{'model_sha256':'model-A'},[47,39])


def test_engineering_models_cannot_be_published_as_benchmark_models():
    p,r=packet();p['binding']['data']={'engineering_only':True}
    r['binding']=copy.deepcopy(p['binding'])
    with pytest.raises(ValueError,match='Engineering packets'):
        validate_packet(p,r,{'model_sha256':'model-A'},[47,39])


def test_token_packet_cannot_hide_a_nonlinear_head():
    p,r=packet();p['state']['head']['network.0.weight']=torch.ones(3,3)
    with pytest.raises(ValueError,match='unexpected head tensors'):
        validate_packet(p,r,{'model_sha256':'model-A'},[47,39])


def test_invalid_normalization_is_rejected():
    p,r=packet();p['state']['head']['std'][0]=0
    with pytest.raises(ValueError,match='normalization'):
        validate_packet(p,r,{'model_sha256':'model-A'},[47,39])


def test_affine_export_preserves_logits_and_input_gradients():
    torch.manual_seed(331)
    head=Readout(torch.randn(19),torch.rand(19)+.2,torch.randn(2,19),
                 normalized=True,bias=True)
    with torch.no_grad():
        head.weight.add_(torch.randn_like(head.weight)*.1)
        head.bias.add_(torch.tensor([.5,-.7]))
    student=BindingStudent.__new__(BindingStudent)
    student.head=head;student.config={'kind':'token'}
    w,b=student.folded_token_affine()
    x=torch.randn(23,19,requires_grad=True)
    direct=head(x);folded=F.linear(x,w,b)
    torch.testing.assert_close(direct,folded,rtol=2e-5,atol=1e-5)
    labels=torch.arange(23)%2
    a=torch.autograd.grad(F.cross_entropy(direct,labels),x,retain_graph=True)[0]
    b=torch.autograd.grad(F.cross_entropy(folded,labels),x)[0]
    torch.testing.assert_close(a,b,rtol=2e-5,atol=1e-6)
