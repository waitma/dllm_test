"""Activate pllm; run with protenix_abtcr Python -m pytest ABS_PATH.

Ensure calibration cannot reverse labels and its exported vocabulary rows
implement exactly the intended positive affine margin.
"""
import numpy as np
import pytest
import torch

from downstream.v8_binding_calibration import fit_positive_affine,calibrated_packet


def test_calibration_cannot_flip_a_reversed_classifier():
    x=np.array([-3.,-2.,-1.,1.,2.,3.]);y=np.array([1,1,1,0,0,0])
    calibrated=fit_positive_affine(x,y)
    assert calibrated['a']>0
    assert np.array_equal(np.argsort(x),np.argsort(calibrated['a']*x+calibrated['b']))


def test_exported_two_rows_preserve_affine_margin_and_feature_gradient():
    torch.manual_seed(19);d=7
    head=dict(weight=torch.randn(2,d,dtype=torch.float64),bias=torch.randn(2,dtype=torch.float64),
              mean=torch.randn(d,dtype=torch.float64),std=torch.rand(d,dtype=torch.float64)+.2)
    packet=dict(binding={'config':{'kind':'token','bias':True}},state={'block':{'w':torch.eye(2)},'head':head})
    result=calibrated_packet(packet,{'a':.3,'b':-.2},{'scope':'validation only'})
    x=torch.randn(11,d,dtype=torch.float64,requires_grad=True)
    original=((x-head['mean'])/head['std'])@head['weight'].T+head['bias']
    h=result['state']['head'];z=((x-h['mean'])/h['std'])@h['weight'].T+h['bias']
    actual=z[:,1]-z[:,0];expected=.3*(original[:,1]-original[:,0])-.2
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    a=torch.autograd.grad(actual.sum(),x,retain_graph=True)[0]
    b=torch.autograd.grad(expected.sum(),x)[0]
    torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
    assert torch.equal(result['state']['block']['w'],packet['state']['block']['w'])


def test_nonpositive_slope_and_nonfinite_data_are_rejected():
    packet=dict(binding={'config':{'kind':'token'}})
    with pytest.raises(ValueError,match='Positive'):
        calibrated_packet(packet,{'a':-1.,'b':0.},{})
    with pytest.raises(ValueError,match='finite'):
        fit_positive_affine([np.nan,1],[0,1])
