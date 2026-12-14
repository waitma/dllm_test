"""Activate pllm; python -m pytest -q THIS_FILE."""
import numpy as np
from scripts.downstream.calibrate_cdr_edit_transition import fit_model,delta_scores


def test_controller_learns_shared_evidence_and_respects_regularization():
    x=np.array([[[1.],[-1.]],[[-1.],[1.]]]*8)
    base=np.zeros((16,2));labels=np.array([0,1]*8);weights=np.ones(16)
    theta=fit_model(x,base,labels,weights,.1,50)
    assert theta[0]>0 and (np.einsum('nvf,f->nv',x,theta).argmax(-1)==labels).all()
    regularized=fit_model(x,base,labels,weights,10.,50)
    assert abs(regularized[0])<abs(theta[0])


def test_delta_scores_equal_macro_record_difference():
    d=dict(base=np.array([[2.,1.],[1.,2.],[2.,1.]]),labels=np.array([0,0,1]),
        owners=np.array([0,0,1]),weights=np.array([.5,.5,1.]),keys=['a','b'])
    np.testing.assert_allclose(delta_scores(d,np.array([0,0,1])),[.5,1.])
