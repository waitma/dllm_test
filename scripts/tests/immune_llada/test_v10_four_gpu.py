"""Test V10 8→4 state migration; activate pllm and run pytest THIS_FILE."""
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.research import resume_bert_v10 as original
from scripts.research import resume_bert_v10_four_gpu as four


def test_global_budget_and_optimizer_configuration_stay_fixed():
    base = dict(training=dict(micro_batch=64, grad_accum=1, global_batch=512,
                              max_steps=300000, learning_rate=1e-4, warmup_steps=15000),
                resume_checkpoint='/old/state')
    plan = four.configuration(base, Path('/new'), 128)
    assert plan['training'] == dict(base['training'], micro_batch=128, grad_accum=1)
    assert base['training']['micro_batch'] == 64
    assert 'resume_checkpoint' not in plan
    fallback = four.configuration(base, Path('/new'), 64)
    assert fallback['training']['grad_accum'] == 2
    assert fallback['training']['micro_batch'] * fallback['training']['grad_accum'] * 4 == 512
    with pytest.raises(ValueError):
        four.configuration(base, Path('/new'), 96)


@pytest.fixture
def checkpoint(tmp_path):
    source = tmp_path / 'original/train/checkpoint-3'
    source.mkdir(parents=True)
    index = tmp_path / 'index.json'
    original.write(index, dict(records=dict(train=10000)))
    old = dict(world_size=8, architecture='airgen_mint_v10', data_index=str(index),
               training=dict(global_batch=512, max_steps=300000, micro_batch=64, grad_accum=1))
    new = deepcopy(old)
    new['world_size'] = 4
    new['training']['micro_batch'] = 128
    for name in ('model.safetensors', 'optimizer.pt', 'scheduler.pt', 'immune_config.json',
                 'research_config.json', 'vocabulary.json', *(f'rng_rank{i}.pt' for i in range(8))):
        (source / name).write_bytes(name.encode())
    original.write(source / 'state.json', dict(step=3, epoch=0, next_batch=3, seen_records=1536,
                                              best_score=.2, best_step=2))
    original.write(source / 'run_provenance.json', old)
    original.write(source / 'checkpoint_receipt.json', dict(status='complete', world_size=8,
        step=3, rank_parameter_sha256=['same'] * 8,
        files={p.name: original.sha(p) for p in source.iterdir()}))
    target = tmp_path / 'four/train/checkpoint-3'
    return source, target, old, new


def test_migration_preserves_parameters_adam_schedule_cursor_and_original_rngs(checkpoint):
    source, target, old, new = checkpoint
    before = {p.name: original.sha(p) for p in source.iterdir()}
    four.migrate(source, target, old, new, original)
    assert four.validate(target, new, original.sha, 4) == original.read(source / 'state.json')
    for name in ('model.safetensors', 'optimizer.pt', 'scheduler.pt', 'state.json'):
        assert original.sha(target / name) == before[name]
    for rank in range(4):
        assert original.sha(target / f'rng_rank{rank}.pt') == before[f'rng_rank{rank}.pt']
    snapshot = target.parent.parent / 'parent_snapshots' / source.name
    assert {p.name: original.sha(p) for p in snapshot.iterdir()} == before
    assert {p.name: original.sha(p) for p in source.iterdir()} == before
    assert not (target / 'rng_rank4.pt').exists()
    assert original.read(target / 'topology_transition.json')['bitwise_equivalent_to_eight_rank_trajectory'] is False
    four.migrate(source, target, old, new, original)


def test_sixteen_to_eight_preserves_all_parent_rank_states(checkpoint):
    source, target, old, new = checkpoint
    old['world_size'], new['world_size'] = 16, 8
    for rank in range(8, 16):
        (source / f'rng_rank{rank}.pt').write_bytes(f'rank-{rank}'.encode())
    original.write(source / 'run_provenance.json', old)
    original.write(source / 'checkpoint_receipt.json', dict(status='complete', world_size=16,
        step=3, rank_parameter_sha256=['same'] * 16,
        files={p.name: original.sha(p) for p in source.iterdir() if p.name != 'checkpoint_receipt.json'}))
    four.migrate(source, target, old, new, original, source_world=16, target_world=8)
    assert four.validate(target, new, original.sha, 8)['step'] == 3
    snapshot = target.parent.parent / 'parent_snapshots' / source.name
    for rank in range(16):
        assert (snapshot / f'rng_rank{rank}.pt').read_bytes() == (source / f'rng_rank{rank}.pt').read_bytes()
        assert (target / f'rng_rank{rank}.pt').exists() == (rank < 8)
    transition = original.read(target / 'topology_transition.json')
    assert transition['previous_world_size'] == 16 and transition['world_size'] == 8
    assert transition['bitwise_equivalent_to_source_trajectory'] is False


@pytest.mark.parametrize('damage', ['optimizer', 'rng', 'cursor', 'provenance'])
def test_transition_rejects_corrupt_or_incompatible_state(checkpoint, damage):
    source, target, old, new = checkpoint
    if damage == 'optimizer':
        (source / 'optimizer.pt').write_bytes(b'bad')
    elif damage == 'rng':
        (source / 'rng_rank7.pt').unlink()
    elif damage == 'cursor':
        state = original.read(source / 'state.json')
        state['next_batch'] = 0
        original.write(source / 'state.json', state)
        receipt = original.read(source / 'checkpoint_receipt.json')
        receipt['files']['state.json'] = original.sha(source / 'state.json')
        original.write(source / 'checkpoint_receipt.json', receipt)
    else:
        old = dict(old, architecture='old_v9')
    with pytest.raises((ValueError, FileNotFoundError)):
        four.migrate(source, target, old, new, original)
