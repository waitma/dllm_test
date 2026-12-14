"""Activate pllm; python -m pytest -q /project_c20250601/251105016/project/dllm_test/scripts/tests/test_edit_refinement.py."""
from types import SimpleNamespace

import pytest
import torch

from downstream.edit_refinement import RefineConfig, choose, refine


class Toy:
    tokenizer = SimpleNamespace(mask_token_id=0, eos_token_id=3)

    def denoise(self, input_ids):
        scores = torch.zeros((*input_ids.shape, 4))
        scores[..., 2] = 5.
        return scores, None


def test_context_and_eos_are_preserved():
    ids = torch.tensor([[1, 1, 3, 1, 1]])
    target = torch.tensor([[False, True, False, True, False]])
    result, trace = refine(Toy(), {'input_ids': ids}, target, allowed_ids=[1, 2], config=RefineConfig())
    assert result.tolist() == [[1, 2, 3, 2, 1]]
    assert ids.tolist() == [[1, 1, 3, 1, 1]] and trace['rows'][0]['edits'] == 2


def test_relative_gain_and_budget_reject_confident_small_changes():
    ids = torch.ones(1, 4, dtype=torch.long)
    target = torch.ones_like(ids, dtype=torch.bool)
    selected = choose(ids, target, ids + 1, torch.tensor([[.51, .9, .8, .7]]),
                      torch.tensor([[.49, .1, .2, .3]]),
                      RefineConfig(threshold=.2, log_odds=.7, per_round=1))
    assert selected.tolist() == [[False, True, False, False]]


def test_eos_rejected_in_target_or_vocabulary():
    with pytest.raises(ValueError, match='excluding EOS'):
        refine(Toy(), {'input_ids': torch.tensor([[3]])}, torch.tensor([[True]]),
               allowed_ids=[1, 2], config=RefineConfig())
    with pytest.raises(ValueError, match='residues only'):
        refine(Toy(), {'input_ids': torch.tensor([[1]])}, torch.tensor([[True]]),
               allowed_ids=[1, 2, 3], config=RefineConfig())


def test_remasking_corrects_copying_with_same_context():
    class Copying(Toy):
        def denoise(self, input_ids):
            scores = torch.zeros((*input_ids.shape, 4))
            prediction = torch.where(input_ids.eq(0), 2, input_ids)
            scores.scatter_(-1, prediction[..., None], 5.)
            return scores, None
    features = {'input_ids': torch.tensor([[3, 1]])}
    target = torch.tensor([[False, True]])
    direct, _ = refine(Copying(), features, target, allowed_ids=[1, 2], config=RefineConfig())
    masked, trace = refine(Copying(), features, target, allowed_ids=[1, 2],
                           config=RefineConfig(remask=True, rounds=1))
    assert direct.tolist() == [[3, 1]] and masked.tolist() == [[3, 2]]
    assert trace['rows'][0]['forward_calls'] == 2
