"""Activate pllm; CUDA_VISIBLE_DEVICES='' USE_TF=0 python -B -m pytest THIS_FILE -q.

Exercise real CPU checkpoint commits, pruning, optimizer/RNG resume and two ranks.
"""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import torch
import torch.multiprocessing as mp
from safetensors.torch import save_file

from scripts.research.bert_checkpoint_selection import (
    LOSS_TOP3, checkpoint_policy, initialize_selection, record_validation_loss,
    publish_loss_ranking)
from scripts.research.bert_mlm_data import sha
from scripts.research.run_bert_mlm import save_checkpoint, load_checkpoint


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(3))

    def save_pretrained(self, path):
        save_file(self.state_dict(), str(path / 'model.safetensors'))


def training():
    model = Toy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
    noise = torch.Generator().manual_seed(72)
    state = dict(step=0, epoch=0, next_batch=0, seen_records=0, best_step=0, best_score=-1.)
    initialize_selection(state, LOSS_TOP3)
    provenance = dict(run='loss_top3_test', checkpoint_selection=deepcopy(LOSS_TOP3))
    return model, optimizer, scheduler, noise, state, provenance


def advance(model, optimizer, scheduler, state, step):
    if step:
        optimizer.zero_grad(set_to_none=True)
        model.weight.square().sum().backward()
        optimizer.step()
        scheduler.step()
    state.update(step=step, next_batch=step, seen_records=step)


@pytest.fixture
def distributed(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', init_method='file://' + str(tmp_path / 'gloo'),
                                         rank=0, world_size=1)
    try:
        yield tmp_path
    finally:
        torch.distributed.destroy_process_group()
        torch.set_num_threads(previous)


def test_best_three_losses_and_latest_two_are_complete_and_resumable(distributed):
    model, optimizer, scheduler, noise, state, provenance = training()
    for step, loss in enumerate((1.1, .8, .6, .7, .5, 1.5, 1.4)):
        advance(model, optimizer, scheduler, state, step)
        record_validation_loss(state, loss, LOSS_TOP3)
        save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
    assert {p.name for p in distributed.glob('checkpoint-*')} == {
        'checkpoint-2', 'checkpoint-3', 'checkpoint-4', 'checkpoint-5', 'checkpoint-6'}
    ranking = json.loads((distributed / 'best_checkpoints.json').read_text())
    assert [(row['step'], row['loss']) for row in ranking['checkpoints']] == [(4, .5), (2, .6), (3, .7)]
    assert json.loads((distributed / 'best.json').read_text())['step'] == 4
    latest = json.loads((distributed / 'latest.json').read_text())
    assert latest['step'] == 6 and latest['best_step'] == 4 and latest['best_score'] == .5
    for path in distributed.glob('checkpoint-*'):
        receipt = json.loads((path / 'checkpoint_receipt.json').read_text())
        assert {'model.safetensors', 'optimizer.pt', 'scheduler.pt', 'rng_rank0.pt', 'state.json'} <= set(receipt['files'])
        assert all(sha(path / name) == digest for name, digest in receipt['files'].items())
    expected_state, expected_model = deepcopy(state), deepcopy(model.state_dict())
    expected_random = torch.rand(4, generator=noise)
    advance(model, optimizer, scheduler, state, 7)
    restored = load_checkpoint(distributed / 'checkpoint-6', model, optimizer, scheduler, noise, provenance, 0)
    assert restored == expected_state and scheduler.last_epoch == 6
    assert all(torch.equal(v, expected_model[k]) for k, v in model.state_dict().items())
    assert torch.equal(torch.rand(4, generator=noise), expected_random)
    state = restored
    advance(model, optimizer, scheduler, state, 7)
    record_validation_loss(state, .4, LOSS_TOP3)
    save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
    assert [row['step'] for row in json.loads((distributed / 'best_checkpoints.json').read_text())['checkpoints']] == [7, 4, 2]
    assert not (distributed / 'checkpoint-3').exists()


def test_only_fresh_validation_is_ranked_and_initial_zero_is_retained(distributed):
    model, optimizer, scheduler, noise, state, provenance = training()
    record_validation_loss(state, 1., LOSS_TOP3)
    save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
    for step in (1, 2, 3):
        advance(model, optimizer, scheduler, state, step)
        save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
    assert {p.name for p in distributed.glob('checkpoint-*')} == {'checkpoint-0', 'checkpoint-2', 'checkpoint-3'}
    ranking = json.loads((distributed / 'best_checkpoints.json').read_text())['checkpoints']
    assert len(ranking) == 1 and ranking[0]['step'] == 0


def test_ties_duplicate_evaluations_and_probe_tracking_are_separate():
    *_, state, _ = training()
    state.update(probe_best_auroc=.99, probe_best_step=3)
    for step in (0, 1, 2, 3, 3):
        state['step'] = step
        record_validation_loss(state, .5, LOSS_TOP3)
    assert [row['step'] for row in state['best_checkpoints']] == [0, 1, 2]
    assert state['best_score'] == .5 and state['best_metric'] == 'valid/loss'
    assert state['probe_best_auroc'] == .99 and state['probe_best_step'] == 3


@pytest.mark.parametrize('loss', [float('nan'), float('inf'), -1., True])
def test_bad_validation_cannot_change_selection(loss):
    *_, state, _ = training()
    before = deepcopy(state)
    with pytest.raises(ValueError, match='finite and nonnegative'):
        record_validation_loss(state, loss, LOSS_TOP3)
    assert state == before


@pytest.mark.parametrize('change', [dict(mode='max'), dict(metric='train/loss'),
                                  dict(save_top_k=0), dict(keep_latest=True)])
def test_invalid_policy_is_rejected(change):
    with pytest.raises(ValueError, match='selection policy'):
        checkpoint_policy(dict(checkpoint_selection=dict(LOSS_TOP3, **change)))
    assert checkpoint_policy({}) is None


def test_foreign_and_incomplete_checkpoints_are_not_pruned(distributed):
    model, optimizer, scheduler, noise, state, provenance = training()
    record_validation_loss(state, 1., LOSS_TOP3)
    save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
    foreign = distributed / 'checkpoint-999'
    shutil.copytree(distributed / 'checkpoint-0', foreign)
    (foreign / 'run_provenance.json').write_text('{"run":"foreign"}')
    receipt = json.loads((foreign / 'checkpoint_receipt.json').read_text())
    receipt['step'] = 999
    (foreign / 'checkpoint_receipt.json').write_text(json.dumps(receipt))
    incomplete = distributed / 'checkpoint-998'
    incomplete.mkdir()
    for step in range(1, 5):
        advance(model, optimizer, scheduler, state, step)
        record_validation_loss(state, 1. / (step + 1), LOSS_TOP3)
        save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
    assert foreign.is_dir() and incomplete.is_dir()
    assert not (distributed / 'checkpoint-0').exists()
    assert {p.name for p in distributed.glob('checkpoint-*')} == {
        'checkpoint-2', 'checkpoint-3', 'checkpoint-4', 'checkpoint-998', 'checkpoint-999'}


def test_wrong_loss_binding_fails_before_indices_or_files_change(distributed):
    model, optimizer, scheduler, noise, state, provenance = training()
    record_validation_loss(state, 1., LOSS_TOP3)
    save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
    before = sha(distributed / 'best_checkpoints.json')
    state.update(best_checkpoints=[dict(step=0, loss=.1)], best_score=.1, best_loss=.1)
    with pytest.raises(ValueError, match='bound to that checkpoint'):
        publish_loss_ranking(distributed, state, provenance)
    assert sha(distributed / 'best_checkpoints.json') == before
    assert (distributed / 'checkpoint-0').is_dir()


def two_rank_worker(rank, directory):
    root = Path(directory)
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', init_method='file://' + str(root / 'two_rank_gloo'),
                                         rank=rank, world_size=2)
    try:
        model, optimizer, scheduler, noise, state, provenance = training()
        for step in range(5):
            advance(model, optimizer, scheduler, state, step)
            record_validation_loss(state, 1. / (step + 1), LOSS_TOP3)
            save_checkpoint(root, model, optimizer, scheduler, noise, state, provenance, rank, 2)
        restored = load_checkpoint(root / 'checkpoint-4', model, optimizer, scheduler, noise, provenance, rank)
        assert restored['best_step'] == 4 and restored['best_score'] == .2
    finally:
        torch.distributed.destroy_process_group()


def test_two_rank_commit_keeps_complete_rank_rng_and_same_ranking(tmp_path):
    mp.spawn(two_rank_worker, args=(str(tmp_path),), nprocs=2, join=True)
    assert {p.name for p in tmp_path.glob('checkpoint-*')} == {'checkpoint-2', 'checkpoint-3', 'checkpoint-4'}
    receipt = json.loads((tmp_path / 'checkpoint-4/checkpoint_receipt.json').read_text())
    assert receipt['world_size'] == 2 and {'rng_rank0.pt', 'rng_rank1.pt'} <= set(receipt['files'])
