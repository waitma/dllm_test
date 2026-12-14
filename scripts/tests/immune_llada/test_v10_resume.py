"""Validate V10 full-state resume guards; activate pllm and run pytest THIS_FILE."""
import fcntl
import json
import sys

import pytest

from scripts.research import resume_bert_v10 as resume


@pytest.fixture
def committed(tmp_path):
    checkpoint = tmp_path / 'train/checkpoint-3'
    checkpoint.mkdir(parents=True)
    index = tmp_path / 'index.json'
    index.write_text(json.dumps(dict(records=dict(train=10000))))
    plan = dict(data_index=str(index), training=dict(global_batch=512, max_steps=300000))
    expected = dict(architecture='airgen_mint_v10', sources={'frozen': 'sha'}, family_prediction={'size': 183})
    state = dict(step=3, epoch=0, next_batch=3, seen_records=1536, best_score=.5, best_step=2)
    for name in ('model.safetensors', 'optimizer.pt', 'scheduler.pt', 'immune_config.json',
                 'research_config.json', 'vocabulary.json', *(f'rng_rank{i}.pt' for i in range(8))):
        (checkpoint / name).write_bytes(name.encode())
    resume.write(checkpoint / 'state.json', state)
    resume.write(checkpoint / 'run_provenance.json', expected)
    receipt = dict(status='complete', world_size=8, step=3, rank_parameter_sha256=['same'] * 8,
                   files={path.name: resume.sha(path) for path in checkpoint.iterdir()})
    resume.write(checkpoint / 'checkpoint_receipt.json', receipt)
    return tmp_path, checkpoint, plan, expected, state


def test_committed_eight_rank_state(committed):
    run, checkpoint, plan, expected, state = committed
    assert resume.validate_checkpoint(run, checkpoint, plan, expected) == state


@pytest.mark.parametrize('damage', ['rng', 'diverged_rank', 'cursor', 'architecture', 'wrong_run'])
def test_rejects_incompatible_or_partial_state(committed, damage):
    run, checkpoint, plan, expected, state = committed
    receipt = resume.read(checkpoint / 'checkpoint_receipt.json')
    if damage == 'rng':
        (checkpoint / 'rng_rank7.pt').write_bytes(b'changed')
    elif damage == 'diverged_rank':
        receipt['rank_parameter_sha256'][7] = 'different'
        resume.write(checkpoint / 'checkpoint_receipt.json', receipt)
    elif damage == 'cursor':
        state['next_batch'] = 0
        resume.write(checkpoint / 'state.json', state)
        receipt['files']['state.json'] = resume.sha(checkpoint / 'state.json')
        resume.write(checkpoint / 'checkpoint_receipt.json', receipt)
    elif damage == 'architecture':
        expected = dict(expected, architecture='old_v9')
    elif damage == 'wrong_run':
        run = run / 'another_run'
    with pytest.raises(ValueError):
        resume.validate_checkpoint(run, checkpoint, plan, expected)


def test_refuses_concurrent_original_or_resume_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(resume, 'verify_manifest', lambda path: tmp_path)
    monkeypatch.setattr(sys, 'argv', ['resume', '--manifest', str(tmp_path / 'manifest.json')])
    with (tmp_path / 'recovery_launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='Another V10 launch is active'):
            resume.main()


def test_completed_run_is_never_restarted(tmp_path):
    (tmp_path / 'train').mkdir()
    (tmp_path / 'train/COMPLETE.json').write_text('{}')
    with pytest.raises(ValueError, match='already complete'):
        resume.prepare(tmp_path, tmp_path / 'train/checkpoint-300000')
