"""Activate pllm; run downstream Python -B -m pytest THIS_FILE -q.

Check author-specific probability semantics, residue alignment and raw targets
before launching the four-checkpoint NbBench evaluation.
"""
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, '/project_c20250601/251105016/project/dllm_test')
from scripts.downstream import run_v12_nbbench as driver
from scripts.downstream import verify_v12_nbbench as verifier


def test_author_paratope_scores_are_explicitly_distinct_from_softmax():
    logits = np.array([[100., 2.], [-100., 1.], [0., -1.], [2., -2.]])
    labels = np.array([1, 0, 1, 0])
    scores = driver.metrics('Paratope', labels, logits)
    assert scores['auroc'] != scores['softmax_auroc']
    verifier.same(verifier.independent_metrics('Paratope', labels, logits), scores)


@pytest.mark.parametrize('task', driver.TASKS)
def test_finite_head_loss_and_gradients_for_each_endpoint(task):
    torch.manual_seed(1234)
    head = driver.make_head(task)
    if task == 'Paratope':
        x, y = torch.randn(2, 4, 2560), torch.tensor([[0, 1, 0, -100], [1, 0, 1, 0]])
    else:
        x = torch.randn(4, 2560 if task in ('SARS-CoV-2', 'hIL6') else 1280)
        y = torch.tensor([0., 1., 0., 1.]) if task.startswith('thermo') else torch.tensor([0, 1, 0, 1])
    loss = driver.loss_value(task, head(x), y)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


def test_verification_rejects_reordered_paratope_residues(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, 'frame', lambda *args: dict(targets=[[0, 1], [1]]))
    path = tmp_path / 'prediction.npz'
    np.savez(path, logits=np.zeros((3, 2)), y=[0, 1, 1], row_id=[0, 0, 1], position=[1, 0, 0])
    with pytest.raises(ValueError, match='coordinates'):
        verifier.saved_prediction(path, 'Paratope', 'test')


def test_decimal_temperatures_preserve_exact_fp32_conversion(tmp_path, monkeypatch):
    labels = np.array([71.37, 45.13, 67.89], dtype=np.float64)
    monkeypatch.setattr(driver, 'frame', lambda *args: dict(targets=labels))
    path = tmp_path / 'prediction.npz'
    np.savez(path, logits=np.array([[70.], [46.], [68.]], dtype=np.float32),
             y=labels.astype(np.float32), row_id=np.arange(3), position=[])
    score, rows = verifier.saved_prediction(path, 'thermo-tm', 'test')
    assert rows == 3 and np.isfinite(score['rmse'])
    np.savez(path, logits=np.zeros((3, 1)), y=labels.astype(np.float32)+1., row_id=np.arange(3), position=[])
    with pytest.raises(ValueError, match='labels'):
        verifier.saved_prediction(path, 'thermo-tm', 'test')
