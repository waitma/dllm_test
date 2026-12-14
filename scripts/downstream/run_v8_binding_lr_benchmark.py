"""Run the validation-selected, inherited-token V8 recipe on seven task groups.

Activate pllm, then use protenix_abtcr/bin/python THIS_FILE --action check
--device cpu. --action driver runs the CUDA gate and the original 23 cases,
resuming completed fits and last.pt optimizer/RNG states. Existing experiments
are read only; six exactly matching validation fits can be copied and reused.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.special import expit
import torch

from scripts.downstream import confirm_v8_binding_tokens as confirmation
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original
from scripts.downstream import run_v8_binding_full_benchmark as benchmark
from scripts.downstream import tune_v8_binding_lr_only as study

STUDY = ROOT / 'output/downstream_generation/bert_v8_lr_only_20261031'
PARENT = study.BASE
DEFAULT_RUN = ROOT / 'output/downstream_generation/bert_v8_lr_only_full_benchmark_20261101'


def copy_verified(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_name(target.name + '.copying')
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    assert original.sha(source) == original.sha(target), str(target)


def sealed(path, value):
    normalized = json.loads(json.dumps(value))
    if path.exists():
        assert original.read(path) == normalized, f'Frozen asset changed: {path}'
    else:
        original.write(path, normalized)
    return normalized


def prepare(run):
    run.mkdir(parents=True, exist_ok=True)
    report = original.read(STUDY / 'summary.json')
    study_plan = original.read(STUDY / 'plan.json')
    assert report['status'] == 'complete' and report['test_rows_scored'] == 0
    assert report['plan_sha256'] == original.sha(STUDY / 'plan.json')
    study.verify_sources(study_plan)
    names = [row['name'] for row in report['ranking']]
    records = [row for row in report['observations'] if row['name'] in names]
    ranked = study.ranking(records, names)
    assert ranked == report['ranking'] and ranked[0]['name'] == report['selected']
    selected = report['selected']
    config = study_plan['configs'][selected]
    study.inherited_head(None, torch.zeros(2, 768), config, None, 1)
    expected = {(fold, seed) for fold in (1, 2) for seed in (1, 2, 3)}
    for task in study.TASKS:
        rows = [row for row in records if row['name'] == selected and row['task'] == task]
        assert len(rows) == 6 and {(r['fold'], r['seed']) for r in rows} == expected
        for row in rows:
            folder = Path(row['folder'])
            fit = original.read(folder / 'metrics.json')
            assert fit['status'] == 'complete' and fit['frozen_parameters_verified']
            assert not fit['inference_has_mlp'] and not fit['teacher_used_only_for_training']
            assert original.sha(folder / 'best.pt') == row['best_sha256'] == fit['best_sha256']
            assert original.sha(folder / 'full_forward_validation.npz') == row['predictions_sha256']
    inventory_source = PARENT / 'full_benchmark/inventory.json'
    parent_plan = original.read(PARENT / 'full_benchmark/plan.json')
    assert original.sha(inventory_source) == parent_plan['inventory_sha256']
    inventory = original.read(inventory_source)
    assert inventory['status'] == 'passed' and inventory['total_case_fits_per_recipe'] == 23
    assert set(inventory['tasks']) == set(original.TASKS)
    for filename in ('manifest.json', 'seeded_blocks.py'):
        copy_verified(PARENT / 'confirmation_source' / filename, run / 'confirmation_source' / filename)
    copy_verified(inventory_source, run / 'inventory.json')
    selection = sealed(run / 'selection.json', dict(
        selected=selected, config=config, ranking=ranked,
        study_summary_sha256=original.sha(STUDY / 'summary.json'),
        rule='One global LR pair from 18 validation observations; fixed before formal test scoring'))
    sources = dict(parent_plan['sources'])
    for path, digest in study_plan['sources'].items():
        assert path not in sources or sources[path] == digest
        sources[path] = digest
    sources[str(Path(__file__))] = original.sha(__file__)
    sources[str(run / 'confirmation_source/seeded_blocks.py')] = original.sha(run / 'confirmation_source/seeded_blocks.py')
    bindings = {str(path): original.sha(path) for path in (
        STUDY / 'summary.json', STUDY / 'plan.json', run / 'selection.json', run / 'inventory.json',
        run / 'confirmation_source/manifest.json', PARENT / 'full_benchmark/plan.json')}
    plan = sealed(run / 'plan.json', dict(
        schema='v8.binding.lr_only.full_benchmark.v1', tasks=original.TASKS,
        model_sha256=study.MODEL_SHA, selection=selection, sources=sources, bindings=bindings,
        data_sha256=parent_plan['data_sha256'], cases=23, expected_prediction_csvs=63,
        budget='30 epochs/patience5, batch128/micro64, inherited two rows, ordinary CE, constant LR',
        execution='Single local GPU; bounded frozen-prefix streaming; maximum 30% device memory',
        reuse='Only identical data fingerprint, config and original protocol seed; copy verified weights into this run',
        limitations=report['limitation']))
    verify_assets(plan)
    return plan


def verify_assets(plan, include_data=False):
    assets = plan['sources'] | plan['bindings']
    if include_data:
        assets |= plan['data_sha256']
    for path, digest in assets.items():
        assert original.sha(path) == digest, f'Frozen asset changed: {path}'


def reusable(task, fold, seed, config, fingerprint):
    source = STUDY / 'fits' / task / f'fold_{fold}' / original.read(STUDY / 'summary.json')['selected'] / f'seed_{seed}'
    if not (source / 'metrics.json').exists():
        return None
    fit = original.read(source / 'metrics.json')
    assert fit['binding']['data'] == fingerprint
    assert fit['binding']['config'] == config
    assert fit['binding']['teachers'] == {}
    assert fit['status'] == 'complete' and original.sha(source / 'best.pt') == fit['best_sha256']
    return source


def train_case(run, plan, model, identity, initial, data, folder, config, feature_folder):
    model.load_state_dict(initial, strict=True)
    values, receipt = benchmark.vectors(model, identity, data, feature_folder, next(model.parameters()).device.type)
    batch, cache_meta = benchmark.payload(model, identity, data, values, receipt)
    study.verify_initial_rows(model, initial, batch, config, data['labels']['train'], config['seed'])
    del data['tokens'], data['query_hidden']
    module, _ = confirmation.fork_module(run)
    with study.strict_readout():
        fit = module.train_student(model, initial, batch, cache_meta, data, config, folder, {})
    assert fit['frozen_parameters_verified'] and fit['reload_predictions_exact']
    assert not fit['inference_has_mlp'] and not fit['teacher_used_only_for_training']
    assert fit['inference_head_parameters'] == 1536
    assert fit['max_preclip_gradient_norms']['block'] > 0 or len(fit['history']) > 0
    return fit


def audit_evaluation(folder, data, fit, evaluation):
    assert original.sha(folder / 'best.pt') == fit['best_sha256']
    assert fit['binding']['config']['kind'] == 'token' and fit['binding']['teachers'] == {}
    assert evaluation['status'] == 'complete' and evaluation['full_backbone_fresh_inputs']
    assert not evaluation['inference_has_mlp']
    assert set(evaluation['tests']) == set(data['case']['indices']) - {'train', 'valid'}
    checked = 0
    for part, metrics in evaluation['tests'].items():
        path = folder / part / 'predictions.csv'
        assert original.sha(path) == metrics['predictions_sha256']
        frame = pd.read_csv(path)
        for column, values in (
            ('source_row', data['case']['source_rows'][part]),
            ('input_index', data['case']['indices'][part]), ('label', data['case']['labels'][part])):
            assert np.array_equal(frame[column].to_numpy(), values), (part, column)
        scores = original.score(frame.label.to_numpy(), frame.margin.to_numpy())
        for key, value in scores.items():
            assert abs(value - metrics[key]) < 1e-10, (part, key)
        margin = frame.margin.to_numpy()
        ce = float(np.mean(np.logaddexp(0, margin) - frame.label.to_numpy() * margin))
        assert abs(ce - metrics['loss']) < 1e-8
        assert np.allclose(expit(margin), frame.binding_probability.to_numpy(), atol=1e-7)
        checked += len(frame)
    receipt = dict(status='passed', prediction_csvs=len(evaluation['tests']), rows_checked=checked,
                   evaluation_sha256=original.sha(folder / 'evaluation.json'),
                   best_sha256=fit['best_sha256'], checked_utc=original.now())
    original.write(folder / 'verification.json', receipt)
    return receipt


def check(run, plan, device):
    torch.set_num_threads(4)
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.30)
        torch.cuda.reset_peak_memory_stats()
    model, identity = original.load(original.REFERENCE / 'checkpoint', device)
    assert identity['model_sha256'] == plan['model_sha256']
    initial = original.model_state(model)
    data = controls.case_data(model, identity, 't1-others_cdr3b')
    chosen = np.r_[np.flatnonzero(data['labels']['train'] == 0)[:3], np.flatnonzero(data['labels']['train'] == 1)[:3]]
    keys = data['case']['indices']['train'][chosen]
    source_rows = data['case']['source_rows']['train'][chosen]
    data['ids'] = keys[[0, 1, 3, 4]]
    data['rows'] = {'train': np.array([0, 2]), 'valid': np.array([1, 3])}
    data['labels'] = {part: np.array([0, 1]) for part in ('train', 'valid')}
    parts = {'train': np.array([0, 3]), 'valid': np.array([1, 4]), 'engineering_holdout': np.array([2, 5])}
    data['case'] = dict(indices={p: keys[ix] for p, ix in parts.items()},
                        source_rows={p: source_rows[ix] for p, ix in parts.items()},
                        labels={p: np.array([0, 1]) for p in parts})
    data['fingerprint'] = dict(engineering_only=True, model_sha256=identity['model_sha256'], n={'train': 2, 'valid': 2})
    config = plan['selection']['config'] | dict(seed=7, max_epochs=2, patience=3, batch_size=2, micro_batch=2)
    folder = run / 'engineering' / device
    fit = train_case(run, plan, model, identity, initial, data, folder, config, folder / 'features')
    result = benchmark.evaluate_fit(model, identity, data, fit, folder, 'engineering_selection', allow_engineering=True)
    verified = audit_evaluation(folder, data, fit, result)
    receipt = dict(status='passed', plan_sha256=original.sha(run / 'plan.json'),
                   formal_test_rows_scored=0, training_and_full_inference_passed=True,
                   inherited_rows_no_bias_or_teacher=True, verified=verified,
                   peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == 'cuda' else 0,
                   checked_utc=original.now())
    original.write(run / f'{device}_check.json', receipt)
    print('ENGINEERING PASSED', device, json.dumps(receipt), flush=True)
    del model, initial, data
    if device == 'cuda':
        torch.cuda.empty_cache()


def gpu_resources():
    line = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True).strip()
    free, utilization = [int(value.strip()) for value in line.split(',')]
    return dict(free_mib=free, utilization_percent=utilization)


def execute(run, plan):
    verify_assets(plan, include_data=True)
    gate = original.read(run / 'cpu_check.json')
    assert gate['status'] == 'passed' and gate['plan_sha256'] == original.sha(run / 'plan.json')
    while True:
        resources = gpu_resources()
        if resources['free_mib'] >= 24576:
            break
        original.write(run / 'status.json', dict(status='waiting_for_gpu_memory', pid=os.getpid(), **resources, updated_utc=original.now()))
        time.sleep(30)
    check(run, plan, 'cuda')
    model, identity = original.load(original.REFERENCE / 'checkpoint', 'cuda')
    assert identity['model_sha256'] == plan['model_sha256']
    initial = original.model_state(model)
    inventory = original.read(run / 'inventory.json')
    tasks, completed, reused, csvs = {}, 0, 0, 0
    for task in plan['tasks']:
        cases = {}
        for name, metadata in inventory['tasks'][task]['cases'].items():
            verify_assets(plan)
            original.write(run / 'status.json', dict(status='running', pid=os.getpid(), task=task, case=name,
                           completed_cases=completed, total_cases=23, reused_cases=reused,
                           prediction_csvs=csvs, updated_utc=original.now()))
            model.load_state_dict(initial, strict=True)
            fold = int(name[5:]) if name.startswith('fold_') else 1
            data = controls.case_data(model, identity, task, fold=fold)
            assert data['fingerprint']['membership'] == metadata['membership']
            config = plan['selection']['config'] | dict(seed=metadata['seed'])
            folder = run / task / name / plan['selection']['selected']
            source = reusable(task, fold, metadata['seed'], config, data['fingerprint'])
            if source is not None:
                for filename in ('metrics.json', 'best.pt', 'binding.json', 'train_valid_predictions.npz'):
                    copy_verified(source / filename, folder / filename)
                sealed(folder / 'reuse_receipt.json', dict(source=str(source), best_sha256=original.sha(source / 'best.pt'),
                       source_metrics_sha256=original.sha(source / 'metrics.json'), exact_config_and_membership=True))
                fit = original.read(folder / 'metrics.json')
                del data['tokens'], data['query_hidden']
                reused += 1
            else:
                features = PARENT / 'full_benchmark' / task / name / 'features'
                assert (features / 'vectors.npy').is_file(), str(features)
                fit = train_case(run, plan, model, identity, initial, data, folder, config, features)
            evaluation = benchmark.evaluate_fit(model, identity, data, fit, folder, original.sha(run / 'selection.json'))
            verified = audit_evaluation(folder, data, fit, evaluation)
            cases[name] = dict(folder=str(folder), reused=source is not None, evaluation=evaluation, verification=verified)
            completed += 1
            csvs += verified['prediction_csvs']
            print('CASE VERIFIED', task, name, 'reused', source is not None, 'complete', completed, '/23', flush=True)
            del data
            torch.cuda.empty_cache()
        parts = next(iter(cases.values()))['evaluation']['tests']
        aggregate = {part: {key + '_mean': float(np.mean([case['evaluation']['tests'][part][key] for case in cases.values()]))
                           for key in ('auroc', 'auprc_precrec', 'average_precision_sklearn', 'loss')} for part in parts}
        summary = dict(status='complete', task=task, selection=plan['selection'], cases=cases, aggregate=aggregate,
                       model_sha256=identity['model_sha256'], completed_utc=original.now())
        original.write(run / task / 'summary.json', summary)
        tasks[task] = summary
        original.write(run / 'summary.json', dict(status='running', tasks=tasks, completed_cases=completed,
                       prediction_csvs=csvs, updated_utc=original.now()))
    assert len(tasks) == 7 and completed == 23 and reused == 6 and csvs == 63
    original.write(run / 'summary.json', dict(status='complete', tasks=tasks, completed_cases=completed,
                   reused_cases=reused, newly_fitted_cases=completed-reused, prediction_csvs=csvs,
                   selection=plan['selection'], plan_sha256=original.sha(run / 'plan.json'),
                   limitations=plan['limitations'], completed_utc=original.now()))
    original.write(run / 'status.json', dict(status='complete', completed_cases=completed, prediction_csvs=csvs,
                   summary_sha256=original.sha(run / 'summary.json'), updated_utc=original.now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--action', choices=('prepare', 'check', 'driver'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if not args.run.is_absolute():
        parser.error('--run must be absolute')
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            torch.set_num_threads(4)
            torch.backends.cuda.matmul.allow_tf32 = False
            plan = prepare(args.run)
            if args.action == 'check':
                check(args.run, plan, args.device)
            elif args.action == 'driver':
                execute(args.run, plan)
        except Exception:
            original.write(args.run / 'status.json', dict(status='failed', error=traceback.format_exc(), updated_utc=original.now()))
            raise


if __name__ == '__main__':
    main()
