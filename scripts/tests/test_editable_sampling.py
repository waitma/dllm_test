"""Activate pllm; python -m pytest -q /project_c20250601/251105016/project/dllm_test/scripts/tests/test_editable_sampling.py."""
from types import SimpleNamespace

import pytest
import torch

from downstream.editable_sampling import EditSamplingConfig, sample, transfer_masks


class Toy:
    tokenizer = SimpleNamespace(mask_token_id=0)

    def denoise(self, input_ids, **features):
        scores = torch.zeros((*input_ids.shape, 4))
        scores[..., 1] = 3
        # Draft 1, then change to 2 only after a later target is visible.
        scores[:, 1, 2] = torch.where(input_ids[:, 3].eq(0), 0., 8.)
        return scores, None


def test_local_editing_and_immutable_disjoint_context():
    ids = torch.tensor([[3, 0, 3, 0, 0]])
    target = torch.tensor([[False, True, False, True, False]])
    features = {'input_ids': ids}
    plain, _ = sample(Toy(), features, target, allowed_ids=[1, 2], seeds=[42],
                      config=EditSamplingConfig(edit_threshold=None))
    edited, report = sample(Toy(), features, target, allowed_ids=[1, 2], seeds=[42])
    assert plain.tolist() == [[3, 1, 3, 1, 0]]
    assert edited.tolist() == [[3, 2, 3, 1, 0]]
    assert ids.tolist() == [[3, 0, 3, 0, 0]]
    assert report['rows'][0]['edits'] == 1 and report['rows'][0]['stop_reason'] == 'stable'


def test_simultaneous_updates_and_zero_is_enabled():
    ids, target = torch.tensor([[0, 1, 3]]), torch.tensor([[True, True, False]])
    proposal, p = torch.tensor([[2, 2, 2]]), torch.tensor([[.2, .4, .99]])
    unmask, edits = transfer_masks(ids, target, proposal, p, 0,
                                   EditSamplingConfig(edit_threshold=0.))
    assert unmask.tolist() == [[True, False, False]]
    assert edits.tolist() == [[False, True, False]]
    _, disabled = transfer_masks(ids, target, proposal, p, 0,
                                 EditSamplingConfig(edit_threshold=None))
    assert not disabled.any()


def test_budget_rng_and_allowed_vocabulary():
    ids, target = torch.zeros(2, 5, dtype=torch.long), torch.ones(2, 5, dtype=torch.bool)
    state = torch.random.get_rng_state().clone()
    config = EditSamplingConfig(mask_threshold=1., edit_threshold=0., max_post_steps=3,
                                min_transfer=2, temperature=1.)
    a, report = sample(Toy(), {'input_ids': ids}, target, allowed_ids=[1, 2], seeds=[4, 5], config=config)
    b, _ = sample(Toy(), {'input_ids': ids}, target, allowed_ids=[1, 2], seeds=[4, 5], config=config)
    assert torch.equal(a, b) and torch.equal(state, torch.random.get_rng_state())
    assert report['batch_forward_calls'] <= 6 and all(r['unmasked'] == 5 for r in report['rows'])
    assert ((a == 1) | (a == 2)).all()


@pytest.mark.parametrize('config', [EditSamplingConfig(edit_threshold=-.1),
    EditSamplingConfig(max_post_steps=-1), EditSamplingConfig(min_transfer=0),
    EditSamplingConfig(temperature=float('nan'))])
def test_invalid_config(config):
    with pytest.raises(ValueError):
        config.validate()


def test_reference_letters_rejected():
    with pytest.raises(ValueError, match='hidden'):
        sample(Toy(), {'input_ids': torch.tensor([[1]])}, torch.tensor([[True]]),
               allowed_ids=[1, 2], seeds=[42])


def test_oscillating_edits_obey_post_budget():
    class Oscillating:
        tokenizer = SimpleNamespace(mask_token_id=0)

        def denoise(self, input_ids):
            scores = torch.zeros((*input_ids.shape, 3))
            next_token = torch.where(input_ids.eq(1), 2, 1)
            scores.scatter_(-1, next_token[..., None], 20.)
            return scores, None
    ids, result = sample(Oscillating(), {'input_ids': torch.zeros(1, 3, dtype=torch.long)},
                         torch.ones(1, 3, dtype=torch.bool), allowed_ids=[1, 2], seeds=[0],
                         config=EditSamplingConfig(max_post_steps=3))
    assert result['batch_forward_calls'] == 4 and result['rows'][0]['edits'] == 9
    assert result['rows'][0]['stop_reason'] == 'post_budget' and ids.eq(2).all()


def test_independent_candidate_rng():
    ids, target = torch.zeros(2, 5, dtype=torch.long), torch.ones(2, 5, dtype=torch.bool)
    config = EditSamplingConfig(temperature=1.)
    batch, _ = sample(Toy(), {'input_ids': ids}, target, allowed_ids=[1, 2], seeds=[7, 11], config=config)
    for row, seed in enumerate([7, 11]):
        single, _ = sample(Toy(), {'input_ids': ids[row:row+1]}, target[row:row+1],
                            allowed_ids=[1, 2], seeds=[seed], config=config)
        assert torch.equal(batch[row], single[0])
