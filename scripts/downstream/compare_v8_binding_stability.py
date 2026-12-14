"""Compare warmup and CE early stopping on the two small V8 binding tracks.

Activate pllm; use protenix_abtcr/bin/python THIS_FILE --action check --device
cpu with CUDA_VISIBLE_DEVICES=. --action driver runs 48 train/valid-only fits
on one local GPU, retaining both CE and AUROC snapshots inside every last.pt.
Existing checkpoints, prefix caches and historical experiments remain read only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import difflib
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from downstream.v8_binding_student import BindingStudent
from scripts.downstream import confirm_v8_binding_tokens as confirmation
from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original
from scripts.downstream import tune_v8_binding_lr_only as study

PRIOR = ROOT / 'output/downstream_generation/bert_v8_lr_only_20261031'
DEFAULT_OUT = ROOT / 'output/downstream_generation/bert_v8_binding_stability_20261105'
TASKS = ('t1-cdr3ab', 't1-others_cdr3b')
FOLDS = (2, 1)
SEEDS = (2, 1, 3)


def warmup_factor(step, total_steps, fraction):
    if not fraction:
        return 1.
    return min(1., (step + 1) / max(1, math.ceil(fraction * total_steps)))


def patched_source(parent):
    """Make a bounded, reviewable fork without modifying the sealed parent."""
    source = parent.replace('Seed-configurable confirmation fork of the frozen V8 binding pilot.',
                            'Warmup and dual-snapshot fork of the seed-configurable V8 pilot.', 1)

    def replace(before, after):
        nonlocal source
        assert source.count(before) == 1, before
        source = source.replace(before, after, 1)

    replace("    best=dict(epoch=0,valid=v);best_state=state();history=[];bad=0;step=0;first_epoch=1\n",
            "    best=dict(epoch=0,valid=v);best_state=state();history=[];bad=0;step=0;first_epoch=1\n"
            "    initial_valid=v;auc_best=best;auc_best_state=best_state\n")
    replace("        first_epoch=saved['epoch']+1\n",
            "        auc_best,auc_best_state=saved['auc_best'],saved['auc_best_state']\n"
            "        first_epoch=saved['epoch']+1\n")
    replace('        total=0.;epoch_norms=[]\n', '        total=0.;epoch_norms=[];first_lrs=None\n')
    replace("            if config.get('schedule'):\n"
            "                warmup=max(1,int(.1*total_steps))\n"
            "                factor=(step+1)/warmup if step<warmup else .1+.9*.5*(1+math.cos(math.pi*(step-warmup)/max(1,total_steps-warmup)))\n"
            "                for group in optimizer.param_groups:group['lr']=config[group['name']+'_lr']*factor\n",
            "            assert not config.get('schedule'), 'This study uses linear warmup then constant LR'\n"
            "            fraction=config.get('warmup_fraction',0.)\n"
            "            factor=min(1.,(step+1)/max(1,math.ceil(fraction*total_steps))) if fraction else 1.\n"
            "            for group in optimizer.param_groups:group['lr']=config[group['name']+'_lr']*factor\n"
            "            if first_lrs is None:first_lrs={g['name']:g['lr'] for g in optimizer.param_groups}\n")
    replace("                    clipped_fraction=float(np.mean([g['total']>1. for g in epoch_norms])))\n",
            "                    clipped_fraction=float(np.mean([g['total']>1. for g in epoch_norms])),\n"
            "                    first_head_lr=first_lrs['head'],first_block_lr=first_lrs['block'],\n"
            "                    last_head_lr=optimizer.param_groups[0]['lr'],last_block_lr=optimizer.param_groups[1]['lr'])\n")
    replace("        history.append(record)\n",
            "        history.append(record)\n"
            "        if (-valid['auroc'],valid['ce'],epoch)<(-auc_best['valid']['auroc'],auc_best['valid']['ce'],auc_best['epoch']):\n"
            "            auc_best,auc_best_state=record,state()\n")
    replace("            epoch=epoch,best=best,best_state=best_state,history=history,bad=bad,step=step))\n",
            "            epoch=epoch,best=best,best_state=best_state,history=history,bad=bad,step=step,\n"
            "            initial_valid=initial_valid,auc_best=auc_best,auc_best_state=auc_best_state))\n")
    compile(source, '<V8 stability fork>', 'exec')
    return source


def sealed(path, value):
    value = json.loads(json.dumps(value))
    if path.exists():
        assert original.read(path) == value, f'Frozen plan changed: {path}'
    else:
        original.write(path, value)
    return value


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    prior_plan = original.read(PRIOR / 'plan.json')
    report = original.read(PRIOR / 'summary.json')
    assert report['status'] == 'complete' and report['test_rows_scored'] == 0
    assert report['plan_sha256'] == original.sha(PRIOR / 'plan.json')
    study.verify_sources(prior_plan)
    parent_path = study.BASE / 'confirmation_source/seeded_blocks.py'
    parent = parent_path.read_text()
    fork = patched_source(parent)
    folder = out / 'source'
    folder.mkdir(exist_ok=True)
    path = folder / 'stability_blocks.py'
    if path.exists():
        assert path.read_text() == fork, 'Frozen stability fork changed'
    else:
        path.write_text(fork)
        (folder / 'changes.patch').write_text(''.join(difflib.unified_diff(
            parent.splitlines(True), fork.splitlines(True), fromfile=str(parent_path), tofile=str(path))))
    base = prior_plan['configs'][report['selected']]
    assert base['head_lr'] == 1e-4 and base['block_lr'] == 3e-4 and base['max_epochs'] == 30
    configs = {name: base | dict(warmup_fraction=warmup, patience=patience)
               for name, warmup, patience in (
                   ('constant_p5', 0., 5), ('warmup_p5', .1, 5),
                   ('constant_p15', 0., 15), ('warmup_p15', .1, 15))}
    for config in configs.values():
        study.inherited_head(None, torch.zeros(2, 768), config, None, 1)
    sources = prior_plan['sources'] | {str(Path(__file__)): original.sha(__file__), str(path): original.sha(path)}
    bindings = {str(p): original.sha(p) for p in (PRIOR / 'plan.json', PRIOR / 'summary.json')}
    plan = sealed(out / 'plan.json', dict(
        schema='v8.binding.warmup_patience.v1', tasks=TASKS, folds=FOLDS, seeds=SEEDS,
        configs=configs, total_fits=48, parent_selected=report['selected'],
        model_sha256=study.MODEL_SHA, sources=sources, bindings=bindings,
        cache_receipts={str(study.cache_folder(task, fold)): prior_plan['cache_receipts'][str(study.cache_folder(task, fold))]
                        for task in TASKS for fold in FOLDS},
        design='Paired 2x2: 0/10% linear warmup then constant LR; CE patience5/15; all max30 epochs',
        fixed='Original two rows, final block, ordinary CE, batch128/micro64, AdamW, clip1, identical seed/batch order',
        selection='CE controls early stopping; persist CE and AUROC best including epoch0 inside every atomic last.pt',
        failure_flag='At selected snapshot: train AUROC <=0.55 AND train CE >=0.68; retain continuous scores and margin spread',
        comparison='For each snapshot rule, report paired failure/recovery counts, full-valid AUROC mean/SD/min and CE',
        ranking='CE-selected failure count ascending, macro full-valid AUROC descending, macro valid CE ascending',
        scope='Original train/valid only; formal test rows scored=0; no layer-count change',
        precision='Original BF16 backbone, FP32 output and loss; full8-layer fresh validation for both selections',
        baseline_replay='Same epochs and best epoch as previous identical config; history CE tolerance1e-5, AUROC1e-4',
        resource='One local GPU; 30% allocator cap; wait for at least24GiB free; do not stop existing jobs',
        limitation='Two views of one dataset and overlapping training folds; diagnostic flags are not biological quality thresholds; V8 pretraining exposure persists'))
    verify_assets(plan)
    return plan


def verify_assets(plan):
    for path, digest in (plan['sources'] | plan['bindings']).items():
        assert original.sha(path) == digest, f'Frozen source/binding changed: {path}'


def trainer(out):
    path = out / 'source/stability_blocks.py'
    spec = importlib.util.spec_from_file_location('v8_stability_blocks', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def history_core(history):
    additions = {'first_head_lr', 'first_block_lr', 'last_head_lr', 'last_block_lr'}
    return [{key: value for key, value in row.items() if key not in additions} for row in history]


def failure(scores):
    return bool(scores['auroc'] <= .55 and scores['ce'] >= .68)


@torch.inference_mode()
def cached_scores(student, payload, data):
    device = student.device
    margins, scores = {}, {}
    for part, rows in data['rows'].items():
        values = []
        for begin in range(0, len(rows), 64):
            indices = torch.as_tensor(rows[begin:begin + 64], device=device)
            features = {key: value[indices] for key, value in payload['features'].items()}
            hidden = blocks.forward_block(student.model, payload['prefix'][indices], features)
            vector = blocks.pool(hidden, features, payload['query'][indices], payload['observed'][indices], 'mask')
            z = student.head(vector.float()).float()
            values.append((z[:, 1] - z[:, 0]).cpu().numpy())
        margins[part] = np.concatenate(values)
        scores[part] = controls.metrics(data['labels'][part], margins[part])
    return margins, scores


def export_snapshot(model, identity, payload, data, fit_folder, strategy, *, engineering=False):
    folder = fit_folder / 'snapshots' / strategy
    path = folder / 'validation.json'
    if path.exists():
        saved = original.read(path)
        assert original.sha(folder / 'best.pt') == saved['best_sha256']
        assert original.sha(folder / 'predictions.npz') == saved['predictions_sha256']
        return saved
    fit = original.read(fit_folder / 'metrics.json')
    last = torch.load(fit_folder / 'last.pt', map_location='cpu', weights_only=False)
    state_key, best_key = ('best_state', 'best') if strategy == 'ce' else ('auc_best_state', 'auc_best')
    record = last[best_key]
    binding = copy.deepcopy(fit['binding'])
    binding['snapshot_selection'] = dict(strategy=strategy, epoch=record['epoch'])
    packet = dict(binding=binding, state=last[state_key], best=record,
                  token_ids=original.token_ids(model), inference_kind='two vocabulary rows without MLP')
    controls.save_torch(folder / 'best.pt', packet)
    original.write(folder / 'metrics.json', dict(status='complete', binding=binding, best=record,
                   inference_has_mlp=False, best_sha256=original.sha(folder / 'best.pt')))
    student = BindingStudent.from_fit(folder, model=model, identity=identity, allow_engineering=engineering)
    assert student.head.bias is None and student.head.mean.eq(0).all() and student.head.std.eq(1).all()
    margins, scores = cached_scores(student, payload, data)
    for key in ('auroc', 'ce'):
        assert abs(scores['valid'][key] - record['valid'][key]) < 1e-6, (strategy, key)
    if engineering:
        # Compare exactly matching batch/padding shapes on the tiny gate. The
        # fresh-collator input identity was already checked by observed_mask.
        # Formal validation below always uses fresh inputs and the original gate.
        with torch.inference_mode():
            full_all = student.margins_from_features(payload['features'], payload['query'], payload['observed'])
            hidden = blocks.forward_block(model, payload['prefix'], payload['features'])
            vector = blocks.pool(hidden, payload['features'], payload['query'], payload['observed'], 'mask')
            z = student.head(vector.float()).float()
            paired_all = (z[:, 1] - z[:, 0]).cpu().numpy()
        full_margin = full_all[data['rows']['valid']]
        paired_margin = paired_all[data['rows']['valid']]
    else:
        keys = data['case']['indices']['valid']
        pairs = [data['pairs'][int(i)] for i in keys]
        full_margin = student.predict_pairs(data['protocol'], pairs, batch_size=32)
        paired_margin = margins['valid']
    difference = np.abs(full_margin - paired_margin)
    full = controls.metrics(data['labels']['valid'], full_margin)
    paired_scores = controls.metrics(data['labels']['valid'], paired_margin)
    assert difference.max() < .1 and difference.mean() < .002, (difference.max(), difference.mean())
    assert abs(full['auroc'] - paired_scores['auroc']) < .002
    assert abs(full['ce'] - paired_scores['ce']) < .005
    np.savez(folder / 'predictions.npz', train_margin=margins['train'], train_label=data['labels']['train'],
             train_source_row=data['case']['source_rows']['train'], valid_margin=full_margin,
             cached_valid_margin=margins['valid'], paired_valid_margin=paired_margin, valid_label=data['labels']['valid'],
             valid_source_row=data['case']['source_rows']['valid'])
    result = dict(status='passed', strategy=strategy, epoch=record['epoch'], train=scores['train'],
                  cached_valid=scores['valid'], full_valid=full, optimization_failure=failure(scores['train']),
                  engineering_batch_aligned=engineering,
                  full_cached_max_abs=float(difference.max()), full_cached_mean_abs=float(difference.mean()),
                  best_sha256=original.sha(folder / 'best.pt'), predictions_sha256=original.sha(folder / 'predictions.npz'),
                  fit_metrics_sha256=original.sha(fit_folder / 'metrics.json'), checked_utc=original.now())
    original.write(path, result)
    return result


def validate_auc_retention(folder):
    saved = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
    zero = dict(epoch=0, valid=saved['initial_valid'])
    expected = min([zero] + saved['history'], key=lambda r: (-r['valid']['auroc'], r['valid']['ce'], r['epoch']))
    assert saved['auc_best'] == expected, 'Highest validation AUROC snapshot was not retained'
    assert set(saved['auc_best_state']) == {'block', 'head'}
    return saved


def baseline_replay(task, fold, seed, result, folder, plan):
    source = PRIOR / 'fits' / task / f'fold_{fold}' / plan['parent_selected'] / f'seed_{seed}'
    old = original.read(source / 'metrics.json')
    assert result['binding']['data'] == old['binding']['data']
    assert result['best']['epoch'] == old['best']['epoch']
    assert len(result['history']) == len(old['history'])
    ce = max(abs(a['valid']['ce'] - b['valid']['ce']) for a, b in zip(result['history'], old['history']))
    auc = max(abs(a['valid']['auroc'] - b['valid']['auroc']) for a, b in zip(result['history'], old['history']))
    assert ce < 1e-5 and auc < 1e-4, (ce, auc)
    original.write(folder / 'baseline_replay.json', dict(status='passed', source=str(source),
                   source_metrics_sha256=original.sha(source / 'metrics.json'), max_history_ce_difference=ce,
                   max_history_auroc_difference=auc, matching_epochs=True, checked_utc=original.now()))


def engineering_data(model, identity):
    data = controls.case_data(model, identity, TASKS[0])
    chosen = np.arange(16)
    keys = data['case']['indices']['train'][chosen]
    source = data['case']['source_rows']['train'][chosen]
    labels = data['labels']['train'][chosen]
    features = {key: data['tokens'][key][keys].to(next(model.parameters()).device,
                dtype=torch.bool if 'mask' in key else torch.long) for key in original.FEATURES}
    query = data['tokens']['query_position'][keys].to(next(model.parameters()).device)
    observed = blocks.observed_mask(model, identity, data, keys).to(next(model.parameters()).device)
    captured = []
    handle = model.backbone.transformer.blocks[-1].register_forward_pre_hook(lambda m, args: captured.append(args[0].detach()))
    try:
        with torch.no_grad(), original.autocast(next(model.parameters()).device.type):
            _, full = model.denoise(**features, output_hidden_states=True)
    finally:
        handle.remove()
    payload = dict(prefix=captured.pop(), features=features, query=query, observed=observed,
                   **{pool: blocks.pool(full, features, query, observed, pool).float().detach().cpu() for pool in ('mask', 'mean')})
    data['ids'] = keys
    data['rows'] = {'train': np.arange(0, 16, 2), 'valid': np.arange(1, 16, 2)}
    data['labels'] = {part: labels[ix] for part, ix in data['rows'].items()}
    data['case'] = dict(indices={part: keys[ix] for part, ix in data['rows'].items()},
                        source_rows={part: source[ix] for part, ix in data['rows'].items()})
    data['fingerprint'] = dict(engineering_only=True, model_sha256=identity['model_sha256'], first_original_train_rows=16)
    assert all(len(np.unique(value)) == 2 for value in data['labels'].values())
    del data['tokens'], data['query_hidden']
    return data, payload


def check(out, plan, device):
    torch.set_num_threads(4)
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.30)
        torch.cuda.reset_peak_memory_stats()
    model, identity = original.load(original.REFERENCE / 'checkpoint', device)
    assert identity['model_sha256'] == plan['model_sha256']
    initial = original.model_state(model)
    data, payload = engineering_data(model, identity)
    module = trainer(out)
    old_module, _ = confirmation.fork_module(study.BASE)
    base = plan['configs']['constant_p5'] | dict(seed=3, max_epochs=2, patience=3, batch_size=4, micro_batch=2)
    meta = dict(sha256='stability_engineering')
    folder = out / 'engineering' / device
    study.verify_initial_rows(model, initial, payload, base, data['labels']['train'], 3)
    with study.strict_readout():
        reference = old_module.train_student(model, initial, payload, meta, data, base, folder / 'parent_control', {})
        baseline = module.train_student(model, initial, payload, meta, data, base, folder / 'fork_control', {})
    assert reference['history'] == history_core(baseline['history'])
    a = torch.load(folder / 'parent_control/best.pt', map_location='cpu', weights_only=False)
    b = torch.load(folder / 'fork_control/best.pt', map_location='cpu', weights_only=False)
    assert all(torch.equal(a['state'][group][key], b['state'][group][key]) for group in a['state'] for key in a['state'][group])
    warm = base | dict(warmup_fraction=.5)

    class InterruptedForCheck(Exception):
        pass

    def stop(epoch):
        if epoch == 1:
            raise InterruptedForCheck()

    with study.strict_readout():
        uninterrupted = module.train_student(model, initial, payload, meta, data, warm, folder / 'warmup_uninterrupted', {})
        if not (folder / 'warmup_resumed/last.pt').exists():
            try:
                module.train_student(model, initial, payload, meta, data, warm, folder / 'warmup_resumed', {}, stop)
            except InterruptedForCheck:
                pass
            else:
                raise AssertionError('Resume check did not interrupt')
        resumed = module.train_student(model, initial, payload, meta, data, warm, folder / 'warmup_resumed', {})
    assert uninterrupted['history'] == resumed['history']
    first, last = uninterrupted['history'][0], uninterrupted['history'][-1]
    assert first['first_head_lr'] < warm['head_lr'] and first['last_head_lr'] == warm['head_lr']
    assert last['first_head_lr'] == last['last_head_lr'] == warm['head_lr']
    x = validate_auc_retention(folder / 'warmup_uninterrupted')
    y = validate_auc_retention(folder / 'warmup_resumed')
    for key in ('auc_best_state', 'best_state', 'current'):
        assert all(torch.equal(x[key][group][name], y[key][group][name]) for group in x[key] for name in x[key][group])
    for name in ('fork_control', 'warmup_uninterrupted'):
        for strategy in ('ce', 'auroc'):
            export_snapshot(model, identity, payload, data, folder / name, strategy, engineering=True)
    assert baseline['frozen_parameters_verified'] and uninterrupted['frozen_parameters_verified']
    receipt = dict(status='passed', plan_sha256=original.sha(out / 'plan.json'), device=device,
                   parent_control_history_and_weights_exact=True, warmup_then_constant_verified=True,
                   resumed_history_weights_and_auc_retention_exact=True, dual_snapshots_full_inference_passed=True,
                   frozen_parameters_verified=True, original_rows_inherited=True, teacher_used=False,
                   formal_test_rows_scored=0, peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == 'cuda' else 0,
                   checked_utc=original.now())
    original.write(out / f'{device}_check.json', receipt)
    print('ENGINEERING PASSED', device, json.dumps(receipt), flush=True)
    del model, payload, data, initial
    if device == 'cuda':
        torch.cuda.empty_cache()


def aggregate(records, plan, *, complete=False):
    report = dict(status='complete' if complete else 'running', completed_fits=len(records), total_fits=48,
                  formal_test_rows_scored=0, observations=records, recipes={}, updated_utc=original.now())
    index = {(r['task'], r['fold'], r['seed'], r['recipe']): r for r in records}
    for recipe in plan['configs']:
        rows = [r for r in records if r['recipe'] == recipe]
        if not rows:
            continue
        comparisons = {}
        for strategy in ('ce', 'auroc'):
            values = [r['snapshots'][strategy] for r in rows]
            scores = np.array([r['full_valid']['auroc'] for r in values])
            item = dict(observations=len(rows), failures=sum(r['optimization_failure'] for r in values),
                        failure_rate=float(np.mean([r['optimization_failure'] for r in values])),
                        valid_auroc_mean=float(scores.mean()), valid_auroc_sd=float(scores.std(ddof=1)) if len(scores) > 1 else 0.,
                        valid_auroc_min=float(scores.min()), valid_ce_mean=float(np.mean([r['full_valid']['ce'] for r in values])),
                        train_auroc_mean=float(np.mean([r['train']['auroc'] for r in values])))
            paired = [(index[(r['task'], r['fold'], r['seed'], 'constant_p5')]['snapshots'][strategy], r['snapshots'][strategy])
                      for r in rows if (r['task'], r['fold'], r['seed'], 'constant_p5') in index]
            if paired:
                item['paired_to_control'] = dict(observations=len(paired),
                    rescued=sum(a['optimization_failure'] and not b['optimization_failure'] for a, b in paired),
                    new_failures=sum(not a['optimization_failure'] and b['optimization_failure'] for a, b in paired),
                    mean_valid_auroc_delta=float(np.mean([b['full_valid']['auroc'] - a['full_valid']['auroc'] for a, b in paired])))
            comparisons[strategy] = item
        report['recipes'][recipe] = comparisons
    if complete:
        assert len(records) == 48 and all(v['ce']['observations'] == 12 for v in report['recipes'].values())
        report['ranking'] = sorted(plan['configs'], key=lambda name: (
            report['recipes'][name]['ce']['failures'], -report['recipes'][name]['ce']['valid_auroc_mean'],
            report['recipes'][name]['ce']['valid_ce_mean'], name))
        report['limitation'] = plan['limitation']
    return report


def check_paired_history(out, task, fold, seed):
    parent = out / 'fits' / task / f'fold_{fold}' / f'seed_{seed}'
    for first, second in (('constant_p5', 'constant_p15'), ('warmup_p5', 'warmup_p15')):
        a = original.read(parent / first / 'metrics.json')['history']
        b = original.read(parent / second / 'metrics.json')['history']
        assert a == b[:len(a)], 'Patience comparison changed the common optimization trajectory'


def execute(out, plan):
    gate = original.read(out / 'cpu_check.json')
    assert gate['status'] == 'passed' and gate['plan_sha256'] == original.sha(out / 'plan.json')
    while True:
        line = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
        if int(line.strip()) >= 24576:
            break
        original.write(out / 'status.json', dict(status='waiting_for_gpu_memory', pid=os.getpid(), updated_utc=original.now()))
        time.sleep(30)
    check(out, plan, 'cuda')
    model, identity = original.load(original.REFERENCE / 'checkpoint', 'cuda')
    initial = original.model_state(model)
    module = trainer(out)
    records = []
    for fold in plan['folds']:
        for task in plan['tasks']:
            verify_assets(plan)
            model.load_state_dict(initial, strict=True)
            original.write(out / 'status.json', dict(status='loading_verified_prefix', task=task, fold=fold,
                           pid=os.getpid(), completed_fits=len(records), total_fits=48, updated_utc=original.now()))
            data, payload, meta = study.load_payload(model, identity, task, fold, plan)
            for seed in plan['seeds']:
                for recipe, base in plan['configs'].items():
                    verify_assets(plan)
                    config = base | dict(seed=seed)
                    folder = out / 'fits' / task / f'fold_{fold}' / f'seed_{seed}' / recipe
                    original.write(out / 'status.json', dict(status='training', task=task, fold=fold, seed=seed, recipe=recipe,
                                   fit_folder=str(folder), pid=os.getpid(), completed_fits=len(records), total_fits=48,
                                   formal_test_rows_scored=0, updated_utc=original.now()))
                    study.verify_initial_rows(model, initial, payload, config, data['labels']['train'], seed)
                    with study.strict_readout():
                        fitted = module.train_student(model, initial, payload, meta, data, config, folder, {})
                    assert fitted['frozen_parameters_verified'] and fitted['reload_predictions_exact']
                    assert not fitted['inference_has_mlp'] and not fitted['teacher_used_only_for_training']
                    assert fitted['inference_head_parameters'] == 1536
                    validate_auc_retention(folder)
                    if recipe == 'constant_p5':
                        baseline_replay(task, fold, seed, fitted, folder, plan)
                    snapshots = {strategy: export_snapshot(model, identity, payload, data, folder, strategy)
                                 for strategy in ('ce', 'auroc')}
                    record = dict(task=task, fold=fold, seed=seed, recipe=recipe, folder=str(folder),
                                  epochs_run=len(fitted['history']), snapshots=snapshots,
                                  metrics_sha256=original.sha(folder / 'metrics.json'))
                    records.append(record)
                    original.write(out / 'summary.json', aggregate(records, plan))
                    print('FIT VERIFIED', task, fold, seed, recipe, 'complete', len(records), '/48',
                          {s: (v['full_valid']['auroc'], v['optimization_failure']) for s, v in snapshots.items()}, flush=True)
                check_paired_history(out, task, fold, seed)
            del payload, data
            torch.cuda.empty_cache()
    result = aggregate(records, plan, complete=True)
    result['plan_sha256'] = original.sha(out / 'plan.json')
    result['completed_utc'] = original.now()
    original.write(out / 'summary.json', result)
    original.write(out / 'status.json', dict(status='complete', completed_fits=48, total_fits=48,
                   formal_test_rows_scored=0, summary_sha256=original.sha(out / 'summary.json'), updated_utc=original.now()))
    publish_completion(out, result)


def publish_completion(out, result):
    """Update only this run's status markers after all validation fits finish."""
    link = f'[比较汇总]({out}/summary.json)'
    body = f"{original.now()} 四组×两轨×两fold×三seed的48拟合全部完成，CE/AUROC两类快照均经完整前向核验；正式test评分0行。{link}。"
    table = '\n\n| 配方 | CE选模失败数/12 | valid AUROC均值±SD | AUROC选模失败数/12 |\n|---|---:|---:|---:|\n'
    for name, item in result['recipes'].items():
        ce, auc = item['ce'], item['auroc']
        table += f"| {name} | {ce['failures']}/12 | {ce['valid_auroc_mean']:.6f} ± {ce['valid_auroc_sd']:.6f} | {auc['failures']}/12 |\n"
    try:
        for name in ('PROJECT_PROCESS.md', 'downstream/benchmark/EVALUATION_PROCESS.md'):
            path = ROOT / name
            text = path.read_text()
            start = text.index('<!-- v8-binding-stability-live-status -->')
            end = text.index('<!-- /v8-binding-stability-live-status -->', start) + len('<!-- /v8-binding-stability-live-status -->')
            replacement = '<!-- v8-binding-stability-live-status -->\n' + body
            if name.endswith('EVALUATION_PROCESS.md'):
                replacement += table
            replacement += '\n<!-- /v8-binding-stability-live-status -->'
            text = text[:start] + replacement + text[end:]
            if name == 'PROJECT_PROCESS.md':
                import re
                text = re.sub(r'^Last updated \(UTC\):.*$', 'Last updated (UTC): ' + original.now(), text, count=1, flags=re.M)
            path.write_text(text)
        original.write(out / 'publication.json', dict(status='complete', updated_utc=original.now()))
    except Exception:
        original.write(out / 'publication.json', dict(status='needs_doc_sync', error=traceback.format_exc(), updated_utc=original.now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--action', choices=('prepare', 'check', 'driver'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if not args.out.is_absolute():
        parser.error('--out must be absolute')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            torch.set_num_threads(4)
            torch.backends.cuda.matmul.allow_tf32 = False
            plan = prepare(args.out)
            if args.action == 'check':
                check(args.out, plan, args.device)
            elif args.action == 'driver':
                execute(args.out, plan)
        except Exception:
            original.write(args.out / 'status.json', dict(status='failed', error=traceback.format_exc(), updated_utc=original.now()))
            raise


if __name__ == '__main__':
    main()
