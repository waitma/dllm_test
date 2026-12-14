"""Activate pllm; python -m pytest -q THIS_FILE."""
import numpy as np
from scripts.downstream.recover_cdr_edit_preferences import recover


def test_cross_ratio_cancels_arbitrary_copy_weights():
    p=np.array([.08,.12,.2,.25,.35])
    q=np.tile(p,(5,1));q[np.diag_indices(5)]*=np.array([.2,7.,3.,.8,1.5])
    q/=q.sum(-1,keepdims=True)
    np.testing.assert_allclose(recover(q),p,atol=1e-12)


def test_cross_ratio_is_permutation_equivariant():
    q=np.random.default_rng(1).random((5,5));q/=q.sum(-1,keepdims=True)
    permutation=np.array([3,2,0,4,1])
    np.testing.assert_allclose(recover(q[permutation][:,permutation]),recover(q)[permutation],atol=1e-12)
