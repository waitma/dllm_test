"""Tune V8 binding learning rates while inheriting both vocabulary output rows.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --out ABS --action
check --device cpu; --action driver waits for an idle local GPU and resumes the
validation-only search. No teacher, output reset, class-prior initialization,
normalization, added bias, class weighting, resampling, or calibration is used.
Original checkpoints and earlier experiment directories remain read only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from downstream.v8_binding_student import BindingStudent
from scripts.downstream import confirm_v8_binding_tokens as confirmation
from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original

BASE = ROOT / 'output/downstream_generation/bert_v8_binding_improvement_20261029'
MODEL_SHA = '20cf460a01daa1f4673b0687b46eb025ca9733f35c52aaff638eba5dff9f62fa'
TASKS = tuple(blocks.TASKS)
REFERENCE = 'head_1e-04_block_1e-04'


def name_for(head_lr, block_lr):
    return f'head_{head_lr:.0e}_block_{block_lr:.0e}'


def configurations():
    # A local grid plus the old allocation, the two single-group changes, and
    # a conservative common learning rate. The resulting 13 pairs are fixed.
    pairs = [(1e-4, 1e-4), (1e-3, 1e-5), (1e-4, 1e-5), (1e-3, 1e-4)]
    pairs += [(h, b) for h in (3e-5, 1e-4, 3e-4) for b in (3e-5, 1e-4, 3e-4)]
    pairs += [(1e-5, 1e-5)]
    common = dict(kind='token', pool='mask', max_epochs=30, patience=5,
                  batch_size=128, micro_batch=64, min_delta=1e-4,
                  reset=False, normalized=False, bias=False, schedule=False,
                  distillation_weight=0., class_prior_initialization=False,
                  lr_study_source_sha256=original.sha(__file__))
    return {name_for(h, b): dict(common, head_lr=h, block_lr=b) for h, b in pairs}


def inherited_head(train_features, original_weight, config, labels, seed):
    """Clone the original rows without reading features or label statistics."""
    del train_features, labels
    if config.get('kind') != 'token' or config.get('pool') != 'mask':
        raise ValueError('Only the original relation-MASK two-row readout is allowed')
    if any(config.get(k) for k in ('reset', 'normalized', 'bias', 'teacher',
                                   'schedule', 'class_prior_initialization')):
        raise ValueError('The LR-only study forbids readout/target modifications')
    torch.manual_seed(seed)
    weight = original_weight.detach().cpu().float()
    width = weight.shape[1]
    head = controls.Readout(torch.zeros(width), torch.ones(width), weight,
                            kind='token', normalized=False, reset=False, bias=False)
    assert torch.equal(head.weight.detach(), weight) and head.bias is None
    return head


@contextmanager
def strict_readout():
    """Reuse the sealed optimizer with an explicitly statistic-free constructor."""
    previous = controls.construct_head
    controls.construct_head = inherited_head
    try:
        yield
    finally:
        controls.construct_head = previous


def plan_for(out):
    out.mkdir(parents=True, exist_ok=True)
    _, manifest = confirmation.fork_module(BASE)
    paths = [Path(__file__), Path(blocks.__file__), Path(controls.__file__),
             Path(confirmation.__file__), Path(original.__file__),
             ROOT / 'downstream/v8_binding_student.py',
             BASE / 'confirmation_source/seeded_blocks.py']
    cache_receipts = {}
    for fold in (1, 2):
        for task in TASKS:
            folder = cache_folder(task, fold)
            receipt = original.read(folder / 'prefix.json')
            assert (folder / 'prefix.pt').is_file(), folder
            assert receipt['fingerprint']['model_sha256'] == MODEL_SHA
            cache_receipts[str(folder)] = dict(metadata_sha256=original.sha(folder / 'prefix.json'),
                                               prefix_sha256=receipt['sha256'])
    plan = dict(schema='v8.binding.lr_only.v1', model_sha256=MODEL_SHA,
                checkpoint=str(original.REFERENCE / 'checkpoint'), tasks=TASKS,
                configs=configurations(), reference=REFERENCE,
                screen=dict(fold=1, seeds=[1], fits=39),
                confirmation=dict(folds=[1, 2], seeds=[1, 2, 3],
                                  candidates='Global top two screen pairs plus reference; remove duplicates',
                                  additional_fits_max=45),
                selection='Lowest valid CE checkpoint including epoch0; one global LR pair by macro full-forward valid AUROC, CE tie-break',
                scope='Original train/valid only; no benchmark test inference or test-label selection',
                isolation='Same inherited two rows, last block, data, seed, 30ep/patience5, batch128/micro64, AdamW, clip1; only the two LRs vary',
                head='1536 inherited weights; no added bias, statistics, reset, teacher, class weights, resampling, schedule or calibration',
                precision='BF16 backbone forward; FP32 parameters, output projection and loss',
                full_forward_gate=dict(max_abs_margin_difference=.1, mean_abs_margin_difference=.002,
                                       absolute_auroc_difference=.002, absolute_ce_difference=.005,
                                       note='BF16 cached/full batch shapes differ; historical audit has maxabs up to .048. Always select on fresh full-forward validation scores.'),
                cache_receipts=cache_receipts, fork_manifest=manifest,
                sources={str(p): original.sha(p) for p in paths},
                limitation='Three views of one dataset; official training folds overlap; V8 pretraining exposure remains unchanged')
    path = out / 'plan.json'
    normalized = json.loads(json.dumps(plan))
    if path.exists():
        assert original.read(path) == normalized, 'Frozen LR-only plan changed; use a new directory'
    else:
        original.write(path, plan)
    return normalized


def cache_folder(task, fold):
    return BASE / ('gpu' if fold == 1 else 'confirmation/fold_2') / task


def verify_sources(plan):
    assert all(original.sha(p) == digest for p, digest in plan['sources'].items()), 'Execution source changed'


def load_payload(model, identity, task, fold, plan):
    model.eval().requires_grad_(False)
    data = controls.case_data(model, identity, task, fold=fold)
    folder = cache_folder(task, fold)
    receipt = original.read(folder / 'prefix.json')
    expected = plan['cache_receipts'][str(folder)]
    assert original.sha(folder / 'prefix.json') == expected['metadata_sha256']
    assert receipt['fingerprint'] == data['fingerprint']
    assert original.sha(folder / 'prefix.pt') == expected['prefix_sha256']
    payload = torch.load(folder / 'prefix.pt', weights_only=True, map_location='cpu')
    keys = data['ids']
    for key in original.FEATURES:
        assert torch.equal(payload['features'][key].long(), data['tokens'][key][keys].long()), key
    assert torch.equal(payload['query'], data['tokens']['query_position'][keys].long())
    device = next(model.parameters()).device
    payload = {k: ({a: b.to(device) for a, b in value.items()} if isinstance(value, dict) else value.to(device))
               if k not in ('mask', 'mean') else value for k, value in payload.items()}
    del data['tokens'], data['query_hidden']
    return data, payload, receipt


def verify_initial_rows(model, initial, payload, config, labels, seed):
    weights = initial['backbone.transformer.ff_out.weight'][original.token_ids(model)]
    a = inherited_head(payload['mask'], weights, config, np.zeros(len(labels)), seed)
    b = inherited_head(payload['mask'] * 0 + 7, weights, config, np.ones(len(labels)), seed)
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    assert sum(p.numel() for p in a.parameters()) == 1536
    device = next(model.parameters()).device
    vector = payload['mask'][:8].to(device)
    with torch.no_grad():
        assert torch.equal(a.to(device)(vector), F.linear(vector, weights.to(device)))


def verify_fit(model, identity, data, folder, result):
    """Fresh tokenization and all eight blocks on every validation row."""
    assert result['frozen_parameters_verified'] and not result['inference_has_mlp']
    assert not result['teacher_used_only_for_training']
    assert result['inference_head_parameters'] == 1536
    path = folder / 'full_forward_validation.json'
    if path.exists():
        saved = original.read(path)
        assert saved['best_sha256'] == result['best_sha256']
        assert original.sha(folder / 'full_forward_validation.npz') == saved['predictions_sha256']
        return saved
    student = BindingStudent.from_fit(folder, model=model, identity=identity)
    assert student.head.bias is None
    assert student.head.mean.eq(0).all() and student.head.std.eq(1).all()
    pairs = [data['pairs'][int(i)] for i in data['case']['indices']['valid']]
    margin = student.predict_pairs(data['protocol'], pairs, batch_size=32)
    cached = np.load(folder / 'train_valid_predictions.npz')['valid_margin']
    absolute = np.abs(margin - cached)
    difference = float(absolute.max())
    scores = controls.metrics(data['labels']['valid'], margin)
    cached_scores = controls.metrics(data['labels']['valid'], cached)
    auroc_difference = abs(scores['auroc'] - cached_scores['auroc'])
    ce_difference = abs(scores['ce'] - cached_scores['ce'])
    assert difference < .1 and absolute.mean() < .002, (difference, float(absolute.mean()))
    assert auroc_difference < .002 and ce_difference < .005, (auroc_difference, ce_difference)
    np.savez(folder / 'full_forward_validation.npz', margin=margin, label=data['labels']['valid'],
             source_row=data['case']['source_rows']['valid'])
    receipt = dict(status='passed', best_sha256=result['best_sha256'],
                   full_valid=scores, cached_valid=cached_scores,
                   full_vs_cached_max_abs=difference, full_vs_cached_mean_abs=float(absolute.mean()),
                   absolute_auroc_difference=auroc_difference, absolute_ce_difference=ce_difference,
                   best_epoch=result['best']['epoch'],
                   original_rows_inherited=True, added_bias=False, class_prior_used=False,
                   teacher_used=False, predictions_sha256=original.sha(folder / 'full_forward_validation.npz'))
    original.write(path, receipt)
    return receipt


def ranking(records, names):
    values = []
    for name in names:
        rows = [item for item in records if item['name'] == name]
        assert rows and {r['task'] for r in rows} == set(TASKS)
        values.append(dict(name=name, macro_valid_auroc=float(np.mean([r['full_valid']['auroc'] for r in rows])),
                           macro_valid_ce=float(np.mean([r['full_valid']['ce'] for r in rows])),
                           observations=len(rows)))
    return sorted(values, key=lambda r: (-r['macro_valid_auroc'], r['macro_valid_ce'], r['name']))


def execute(out, plan):
    verify_sources(plan)
    gate = original.read(out / 'cpu_check.json')
    assert gate['status'] == 'passed' and gate['plan_sha256'] == original.sha(out / 'plan.json')
    engineering_check(out, 'cuda')
    torch.cuda.empty_cache()
    model, identity = original.load(original.REFERENCE / 'checkpoint', 'cuda')
    assert identity['model_sha256'] == plan['model_sha256']
    initial = original.model_state(model)
    module, _ = confirmation.fork_module(BASE)
    records = []

    def fits(stage, tasks, fold, names, seeds):
        for task in tasks:
            verify_sources(plan)
            model.load_state_dict(initial, strict=True)
            original.write(out / 'status.json', dict(status='loading_verified_prefix', stage=stage,
                           task=task, fold=fold, completed_fits=len(records), pid=os.getpid(), updated_utc=original.now()))
            data, payload, meta = load_payload(model, identity, task, fold, plan)
            for name in names:
                for seed in seeds:
                    config = dict(plan['configs'][name], seed=seed)
                    folder = out / 'fits' / task / f'fold_{fold}' / name / f'seed_{seed}'
                    verify_sources(plan)
                    verify_initial_rows(model, initial, payload, config, data['labels']['train'], seed)
                    original.write(out / 'status.json', dict(status='training', stage=stage, task=task,
                                   fold=fold, name=name, seed=seed, pid=os.getpid(), completed_fits=len(records),
                                   fit_folder=str(folder), updated_utc=original.now()))
                    with strict_readout():
                        result = module.train_student(model, initial, payload, meta, data, config, folder, {})
                    receipt = verify_fit(model, identity, data, folder, result)
                    record = dict(task=task, fold=fold, name=name, seed=seed, folder=str(folder), **receipt)
                    records.append(record)
                    original.write(out / 'observations.json', dict(status='running', observations=records, updated_utc=original.now()))
                    print('LR FIT VERIFIED', task, fold, name, seed, receipt['full_valid'], flush=True)
            del payload, data
            torch.cuda.empty_cache()

    fits('screen', TASKS, 1, list(plan['configs']), [1])
    screen_rank = ranking(records, plan['configs'])
    chosen = list(dict.fromkeys([r['name'] for r in screen_rank[:2]] + [REFERENCE]))
    selection = dict(ranking=screen_rank, confirmation_candidates=chosen, rule=plan['selection'],
                     scope='39 fold1/seed1 full-forward validation observations; no test scoring')
    selection_path = out / 'screen_selection.json'
    if selection_path.exists():
        assert original.read(selection_path) == selection
    else:
        original.write(selection_path, selection)
    fits('confirmation', TASKS, 1, chosen, [2, 3])
    fits('confirmation', TASKS, 2, chosen, [1, 2, 3])
    confirmed = [r for r in records if r['name'] in chosen]
    final_rank = ranking(confirmed, chosen)
    report = dict(status='complete', selected=final_rank[0]['name'], reference=REFERENCE,
                  ranking=final_rank, screen_ranking=screen_rank, observations=records,
                  plan_sha256=original.sha(out / 'plan.json'), total_fits=len(records), test_rows_scored=0,
                  scope='Validation-only LR study; neither test results nor independent-dataset robustness claimed',
                  limitation=plan['limitation'], completed_utc=original.now())
    original.write(out / 'summary.json', report)
    original.write(out / 'status.json', dict(status='complete', total_fits=len(records), updated_utc=original.now()))


def engineering_check(out, device):
    """Check inheritance, label-prior independence, updates, resume and inference."""
    plan = plan_for(out)
    verify_sources(plan)
    torch.set_num_threads(4)
    model, identity = original.load(original.REFERENCE / 'checkpoint', device)
    assert identity['model_sha256'] == MODEL_SHA
    model.eval().requires_grad_(False)
    initial = original.model_state(model)
    data = controls.case_data(model, identity, TASKS[0])
    # Fixed first 16 original training rows, with no label-based sampling.
    chosen = np.arange(16)
    keys = data['case']['indices']['train'][chosen]
    labels = data['labels']['train'][chosen]
    features = {k: data['tokens'][k][keys].to(device=device, dtype=torch.bool if 'mask' in k else torch.long)
                for k in original.FEATURES}
    query = data['tokens']['query_position'][keys].to(device)
    observed = blocks.observed_mask(model, identity, data, keys).to(device)
    captured = []
    hook = model.backbone.transformer.blocks[-1].register_forward_pre_hook(lambda m, args: captured.append(args[0].detach()))
    try:
        with torch.no_grad(), original.autocast(device):
            _, full = model.denoise(**features, output_hidden_states=True)
    finally:
        hook.remove()
    prefix = captured.pop()
    payload = dict(prefix=prefix, features=features, query=query, observed=observed,
                   **{p: blocks.pool(full, features, query, observed, p).float().detach().cpu() for p in ('mask', 'mean')})
    with torch.no_grad():
        assert torch.equal(blocks.forward_block(model, prefix, features), full)
    tiny = dict(rows={'train': np.arange(0, 16, 2), 'valid': np.arange(1, 16, 2)},
                labels={'train': labels[::2], 'valid': labels[1::2]},
                fingerprint=dict(engineering_only=True, model_sha256=MODEL_SHA, fixed_first_train_rows=16))
    assert all(len(np.unique(v)) == 2 for v in tiny['labels'].values())
    config = dict(plan['configs'][REFERENCE], seed=3, max_epochs=2, patience=3, batch_size=8, micro_batch=4)
    verify_initial_rows(model, initial, payload, config, labels, 3)
    module, _ = confirmation.fork_module(BASE)
    folder = out / 'engineering' / device
    meta = dict(sha256='engineering:' + original.sha(__file__))

    class StopAfterEpoch(Exception):
        pass

    def stop_after_first(epoch):
        if epoch == 1:
            raise StopAfterEpoch()

    with strict_readout():
        uninterrupted = module.train_student(model, initial, payload, meta, tiny, config, folder / 'uninterrupted', {})
        resumed_folder = folder / 'resumed'
        if not (resumed_folder / 'last.pt').exists():
            try:
                module.train_student(model, initial, payload, meta, tiny, config, resumed_folder, {}, stop_after_first)
            except StopAfterEpoch:
                pass
            else:
                raise AssertionError('Interruption check did not interrupt')
        resumed = module.train_student(model, initial, payload, meta, tiny, config, resumed_folder, {})
    assert uninterrupted['history'] == resumed['history']
    a = np.load(folder / 'uninterrupted/train_valid_predictions.npz')
    b = np.load(resumed_folder / 'train_valid_predictions.npz')
    assert all(np.array_equal(a[k], b[k]) for k in a.files)
    student = BindingStudent.from_fit(folder / 'uninterrupted', model=model, identity=identity, allow_engineering=True)
    with torch.no_grad():
        margins = student.margins_from_features(features, query, observed)
    difference = float(np.max(np.abs(margins[1::2] - a['valid_margin'])))
    assert difference < (1e-4 if device == 'cpu' else .1), difference
    assert student.head.bias is None and student.head.mean.eq(0).all() and student.head.std.eq(1).all()
    assert uninterrupted['max_preclip_gradient_norms']['block'] > 0
    assert uninterrupted['frozen_parameters_verified'] and uninterrupted['inference_head_parameters'] == 1536
    assert torch.equal(model.backbone.transformer.ff_out.weight.detach().cpu(), initial['backbone.transformer.ff_out.weight'])
    receipt = dict(status='passed', device=device, plan_sha256=original.sha(out / 'plan.json'),
                   original_two_rows_exact=True, flipped_label_prior_does_not_change_initialization=True,
                   feature_statistics_do_not_change_initialization=True, added_bias=False,
                   teacher_used=False, output_head_parameters=1536, resumed_history_and_predictions_exact=True,
                   frozen_parameters_verified=True, last_block_updated=True, full_vs_cached_max_abs=difference,
                   test_rows_scored=0, scope='First 16 training rows only; engineering check', checked_utc=original.now())
    original.write(out / f'{device}_check.json', receipt)
    return receipt


def driver(out):
    plan = plan_for(out)
    gate = original.read(out / 'cpu_check.json')
    assert gate['status'] == 'passed' and gate['plan_sha256'] == original.sha(out / 'plan.json')
    idle = 0
    while idle < 3:
        verify_sources(plan)
        state = blocks.resource_state()
        idle = idle + 1 if not state['compute_apps'] and state['utilization'] < 5 else 0
        original.write(out / 'status.json', dict(status='waiting_for_idle_gpu', pid=os.getpid(), idle_checks=idle, **state))
        print('LR GPU WAIT', json.dumps(state), flush=True)
        if idle < 3:
            time.sleep(20)
    torch.backends.cuda.matmul.allow_tf32 = False
    execute(out, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--action', choices=('prepare', 'check', 'driver'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if not args.out.is_absolute():
        parser.error('--out must be absolute')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == 'prepare':
        print(json.dumps(plan_for(args.out)), flush=True)
    elif args.action == 'check':
        print(json.dumps(engineering_check(args.out, args.device)), flush=True)
    else:
        with (args.out / 'driver.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                driver(args.out)
            except Exception:
                original.write(args.out / 'status.json', dict(status='failed', error=traceback.format_exc(), updated_utc=original.now()))
                raise


if __name__ == '__main__':
    main()
