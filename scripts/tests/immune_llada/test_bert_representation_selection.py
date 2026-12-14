"""Activate pllm; CUDA_VISIBLE_DEVICES='' USE_TF=0 python -B -m pytest THIS_FILE -q.

Verify balanced aggregation, full curves, asynchronous retention and real DDP I/O.
"""
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from scripts.downstream.representation_selection import (
    TASKS, PROTOCOL_SHA256, task_scores, tcrvalid_score, ranked, mean, read, write, sha)
from scripts.research.bert_representation_monitor import (
    make_policy, monitor_policy, pinned_steps, publish_result)
from scripts.research.bert_checkpoint_selection import LOSS_TOP3, record_validation_loss, publish_loss_ranking
from scripts.research.run_bert_mlm import save_checkpoint, load_checkpoint
from scripts.downstream import run_v12_representation_monitor as monitor
from scripts.tests.immune_llada.test_bert_checkpoint_selection import distributed, training, advance

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
TEMPLATE = ROOT / 'output/v12_representation_best_20261111'


def scalar_entries():
    entries = []

    def add(task, setting, metric, value=.5):
        entries.append(dict(task=task, setting=setting, metric=metric, v10_25000=value))

    for task in TASKS:
        if task.startswith('t1-'):
            for setting in ('seen_test', 'seen_independent', 'unseen_independent'):
                for metric in ('auroc_mean', 'auprc_precrec_mean'):
                    add(task, setting, metric)
    for setting in ('few-shot', 'majority', 'zero-shot'):
        for metric in ('auroc', 'auprc_average_precision'):
            add('uptcr', setting, metric)
    for metric in ('accuracy', 'f1_macro', 'mcc'):
        add('specificity', 'five_fold_mean', metric, 0. if metric == 'mcc' else .5)
    for prop in ('AC-SINS_pH7.4', 'HIC', 'PR_CHO', 'Titer', 'Tm2'):
        add('gdp_a1', prop, 'cv_mean_spearman', 0.)
    for protocol in ('row_reference', 'sequence_grouped'):
        for fraction in (.005, .01, .02, .05, .1, .2):
            add('m396', f'{protocol}/{fraction:g}', 'spearman_mean', 0.)
    for metric in ('auroc', 'auprc'):
        add('abag-ridge', 'binding/pooled', metric)
    add('abag-ridge', 'spr/pooled', 'spearman', 0.)
    for shot in (1, 2, 5, 10, 20, 50, 100, 200):
        add('sceptr-paper', f'shot={shot}', 'macro_auroc')
    return entries


def test_tasks_are_equal_weight_and_correlations_normalized():
    entries = scalar_entries()
    assert len(entries) == 61
    assert set(task_scores(entries, .5).values()) == {.5}
    for row in entries:
        if row['task'] == 'm396':
            row['v10_25000'] = 1.
    scores = task_scores(entries, .5)
    assert scores['m396'] == 1.
    assert mean(scores.values()) == pytest.approx(.5 + .5 / 11)


def test_abag_subtasks_are_balanced():
    entries = scalar_entries()
    for row in entries:
        if row['task'] == 'abag-ridge':
            row['v10_25000'] = 1. if row['setting'].startswith('binding') else -1.
    assert task_scores(entries, .5)['abag-ridge'] == .5


@pytest.mark.parametrize('kind', ['missing', 'duplicate', 'extra', 'nan', 'range'])
def test_partial_or_bad_metrics_cannot_rank(kind):
    entries = scalar_entries()
    if kind == 'missing':
        entries.pop()
    elif kind == 'duplicate':
        entries.append(deepcopy(entries[0]))
    elif kind == 'extra':
        entries.append(dict(task='extra', setting='x', metric='auroc', v10_25000=.5))
    else:
        entries[0]['v10_25000'] = float('nan') if kind == 'nan' else 1.01
    with pytest.raises(ValueError):
        task_scores(entries, .5)


def curve_rows():
    return [dict(reference=reference, spike_x=str(noise), fold=str(fold),
        minsize=str(minimum), epsilon=str(radius + 1), well_clustered='100',
        well_clustered_total='100' if noise == 0 else '0', n_clusters='1')
        for reference in ('tcrvalid', 'gliph') for noise in range(6)
        for fold in (range(1) if noise == 0 else range(1, 11))
        for minimum in (2, 3) for radius in range(20)]


def test_full_curve_balances_noise_instead_of_pooling_folds_or_best_radius():
    rows = curve_rows()
    assert len(rows) == 4080
    assert tcrvalid_score(rows) == pytest.approx(1 / 6)
    rows[0].update(well_clustered='', well_clustered_total='0', n_clusters='0')
    assert tcrvalid_score(rows) < 1 / 6


@pytest.mark.parametrize('kind', ['partial', 'duplicate', 'nonempty_nan', 'grid'])
def test_invalid_curves_rejected(kind):
    rows = curve_rows()
    if kind == 'partial':
        rows.pop()
    elif kind == 'duplicate':
        rows.append(deepcopy(rows[0]))
    elif kind == 'nonempty_nan':
        rows[0]['well_clustered'] = ''
    else:
        rows[0]['epsilon'] = '100'
    with pytest.raises(ValueError):
        tcrvalid_score(rows)


def score(step, value):
    return dict(status='complete', selection_scope='benchmark_development',
        selection_used_final_test=True, protocol_sha256=PROTOCOL_SHA256,
        benchmark_contract_sha256='same-fixed-data', step=step, model_sha256=str(step),
        task_scores={task: value for task in TASKS}, overall_score=mean([value] * 11))


def test_rank_requires_full_coverage_same_contract_and_stable_ties():
    assert [row['step'] for row in ranked([score(4, .8), score(3, .9), score(2, .8), score(1, .1)])] == [3, 2, 4]
    broken = score(5, .9)
    broken['task_scores'].pop(TASKS[0])
    with pytest.raises(ValueError):
        ranked([broken])
    broken = dict(score(5, .9), benchmark_contract_sha256='another-data')
    with pytest.raises(ValueError, match='different benchmark'):
        ranked([score(1, .8), broken])


def monitored_training():
    values = training()
    values[-1].update(training=dict(eval_every=1, max_steps=10),
                      representation_monitor=make_policy(TEMPLATE, every_steps=1))
    return values


def result_for(job, value):
    return dict(score(job['step'], value), **{key: job[key] for key in
        ('checkpoint', 'model_sha256', 'checkpoint_receipt_sha256', 'evaluation_run')})


def test_real_saves_keep_overall_winners_loss_winners_latest_and_pending(distributed):
    model, optimizer, scheduler, noise, state, provenance = monitored_training()
    for step in range(11):
        advance(model, optimizer, scheduler, state, step)
        record_validation_loss(state, 1. / (step + 1), LOSS_TOP3)
        save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
        if step == 0:
            assert not list((distributed / 'representation_monitor/requests').glob('*.json'))
            continue
        job = read(distributed / f'representation_monitor/requests/step{step}.json')
        assert step in pinned_steps(distributed, provenance)
        value = {2: .9, 4: .8, 6: .7}.get(step, .1)
        publish_result(distributed, job, result_for(job, value))
    assert {path.name for path in distributed.glob('checkpoint-*')} == {
        f'checkpoint-{step}' for step in (2, 4, 6, 8, 9, 10)}
    assert [row['step'] for row in read(distributed / 'best_representation_checkpoints.json')['checkpoints']] == [2, 4, 6]
    assert read(distributed / 'best_representation.json')['step'] == 2
    assert read(distributed / 'best.json')['step'] == 10
    assert pinned_steps(distributed, provenance) == {2, 4, 6}
    restored = load_checkpoint(distributed / 'checkpoint-2', model, optimizer, scheduler, noise, provenance, 0)
    assert restored['step'] == scheduler.last_epoch == 2


def test_failed_and_pending_requests_survive_loss_pruning(distributed):
    model, optimizer, scheduler, noise, state, provenance = monitored_training()
    for step in range(6):
        advance(model, optimizer, scheduler, state, step)
        record_validation_loss(state, 1. / (step + 1), LOSS_TOP3)
        save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
        if step == 1:
            path = distributed / 'representation_monitor/requests/step1.json'
            write(path, dict(read(path), status='failed'))
    assert (distributed / 'checkpoint-1').exists()
    assert (distributed / 'checkpoint-2').exists()
    assert not (distributed / 'checkpoint-0').exists()


def test_wrong_identity_keeps_pin_and_does_not_publish(distributed):
    model, optimizer, scheduler, noise, state, provenance = monitored_training()
    advance(model, optimizer, scheduler, state, 1)
    record_validation_loss(state, .8, LOSS_TOP3)
    save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
    job = read(distributed / 'representation_monitor/requests/step1.json')
    result = dict(result_for(job, .9), model_sha256='wrong')
    with pytest.raises(ValueError, match='another candidate'):
        publish_result(distributed, job, result)
    assert not (distributed / 'best_representation.json').exists()
    assert pinned_steps(distributed, provenance) == {1}


def test_consumer_routes_requested_checkpoint_and_publishes_only_after_full_suite(distributed, monkeypatch):
    model, optimizer, scheduler, noise, state, provenance = monitored_training()
    write(distributed / 'run_provenance.json', provenance)
    advance(model, optimizer, scheduler, state, 1)
    record_validation_loss(state, .8, LOSS_TOP3)
    save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)
    request = distributed / 'representation_monitor/requests/step1.json'
    job = read(request)
    calls = []

    def invoke(command, **kwargs):
        calls.append(command)
        run = Path(job['evaluation_run'])
        if '--prepare' in command:
            assert command[command.index('--checkpoint') + 1] == job['checkpoint']
            run.mkdir(parents=True)
            write(run / 'plan.json', dict(step=1, model_sha256=job['model_sha256'],
                                         selection_protocol_sha256=PROTOCOL_SHA256))
        else:
            assert not (distributed / 'best_representation.json').exists()
            write(run / 'FINAL_VERIFIED.json', dict(status='success'))

    monkeypatch.setattr(monitor.subprocess, 'run', invoke)
    monkeypatch.setattr(monitor, 'score_run', lambda run: result_for(job, .9))
    assert monitor.consume_one(distributed)
    assert len(calls) == 2 and read(request)['status'] == 'complete'
    assert read(distributed / 'best_representation.json')['step'] == 1
    assert not monitor.consume_one(distributed)


def test_failed_consumer_stops_and_preserves_checkpoint(distributed, monkeypatch):
    model, optimizer, scheduler, noise, state, provenance = monitored_training()
    write(distributed / 'run_provenance.json', provenance)
    advance(model, optimizer, scheduler, state, 1)
    record_validation_loss(state, .8, LOSS_TOP3)
    save_checkpoint(distributed, model, optimizer, scheduler, noise, state, provenance, 0, 1)

    def fail(*args, **kwargs):
        raise RuntimeError('actual model gate failed')

    monkeypatch.setattr(monitor.subprocess, 'run', fail)
    with pytest.raises(RuntimeError, match='model gate failed'):
        monitor.consume_one(distributed)
    request = distributed / 'representation_monitor/requests/step1.json'
    assert read(request)['status'] == 'failed'
    assert pinned_steps(distributed, provenance) == {1}
    assert not (distributed / 'best_representation.json').exists()


@pytest.mark.parametrize('change', [dict(every_steps=0), dict(save_top_k=1),
    dict(selection_used_final_test=False), dict(selection_scope='validation')])
def test_policy_cannot_silently_claim_independent_validation(change):
    *_, provenance = monitored_training()
    provenance['representation_monitor'].update(change)
    with pytest.raises(ValueError):
        monitor_policy(provenance)


def two_rank_worker(rank, directory):
    root = Path(directory)
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', init_method='file://' + str(root / 'gloo_monitor'),
                                         rank=rank, world_size=2)
    try:
        model, optimizer, scheduler, noise, state, provenance = monitored_training()
        for step in range(5):
            advance(model, optimizer, scheduler, state, step)
            record_validation_loss(state, 1. / (step + 1), LOSS_TOP3)
            save_checkpoint(root, model, optimizer, scheduler, noise, state, provenance, rank, 2)
        restored = load_checkpoint(root / 'checkpoint-1', model, optimizer, scheduler, noise, provenance, rank)
        assert restored['step'] == scheduler.last_epoch == 1
    finally:
        torch.distributed.destroy_process_group()


def test_two_rank_commit_enqueues_once_and_keeps_all_rank_rng(tmp_path):
    mp.spawn(two_rank_worker, args=(str(tmp_path),), nprocs=2, join=True)
    requests = list((tmp_path / 'representation_monitor/requests').glob('*.json'))
    assert len(requests) == 4
    assert {path.name for path in tmp_path.glob('checkpoint-*')} == {f'checkpoint-{step}' for step in (1, 2, 3, 4)}
    receipt = read(tmp_path / 'checkpoint-1/checkpoint_receipt.json')
    assert {'rng_rank0.pt', 'rng_rank1.pt'} <= set(receipt['files'])
    assert all(sha(tmp_path / 'checkpoint-1' / name) == value for name, value in receipt['files'].items())
