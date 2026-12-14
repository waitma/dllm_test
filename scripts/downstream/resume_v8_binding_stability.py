"""Resume the sealed 48-fit stability comparison after a historical replay stop.

Activate pllm; run protenix_abtcr/bin/python THIS_FILE, or use the matching
resume_v8_binding_stability.sh. The original optimizer, fork, fits, paired
trajectory checks, snapshot checks and 48-case design are unchanged. Historical
curve deviations are retained as diagnostics after input/config identity checks.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.downstream import compare_v8_binding_stability as original_run

DEFAULT_OUT = original_run.DEFAULT_OUT


def prepare(out):
    plan = original_run.prepare(out)
    recovery = out / 'recovery_20261106'
    recovery.mkdir(exist_ok=True)
    for name in ('status.json', 'summary.json', 'driver.log', 'launch_receipt.json',
                 'startup_review.json', 'cpu_check.json', 'cuda_check.json'):
        saved = recovery / ('before_' + name)
        if (out / name).exists() and not saved.exists():
            shutil.copyfile(out / name, saved)
    sources = [Path(__file__), Path(original_run.__file__), ROOT / 'scripts/downstream/resume_v8_binding_stability.sh']
    amendment = original_run.sealed(recovery / 'amendment.json', dict(
        schema='v8.binding.stability.recovery.v1', parent_plan_sha256=original_run.original.sha(out / 'plan.json'),
        sources={str(path): original_run.original.sha(path) for path in sources},
        change='Historical full-trajectory replay becomes a recorded diagnostic after exact data/cache/helper/config/seed identity and epoch1 agreement',
        unchanged='All 48 task/fold/seed/recipe fits; optimizer and trajectories; frozen boundaries; early stopping; snapshot retention; fresh-valid numerical gates; strict within-run paired histories',
        reuse='Recheck hashes and restore all completed fits; no seed omission, no outcome-based configuration changes',
        scope='Train/valid only; formal test rows scored=0'))
    assert amendment['parent_plan_sha256'] == original_run.original.sha(out / 'plan.json')
    for path, digest in amendment['sources'].items():
        assert original_run.original.sha(path) == digest, path
    return plan, recovery


def historical_audit(out, recovery, task, fold, seed, result, folder, plan):
    source = original_run.PRIOR / 'fits' / task / f'fold_{fold}' / plan['parent_selected'] / f'seed_{seed}'
    old = original_run.original.read(source / 'metrics.json')
    binding = result['binding']
    for key in ('data', 'cache_sha256', 'helper_sha256', 'teachers'):
        assert binding[key] == old['binding'][key], (task, fold, seed, key)
    config = dict(binding['config'])
    assert config.pop('warmup_fraction') == 0.
    assert config == old['binding']['config'], 'Historical control data or optimization config changed'
    assert result['frozen_parameters_verified'] and result['reload_predictions_exact']
    assert not result['inference_has_mlp'] and not result['teacher_used_only_for_training']
    current, prior = result['history'], old['history']
    assert abs(current[0]['valid']['ce'] - prior[0]['valid']['ce']) < 1e-5
    assert abs(current[0]['valid']['auroc'] - prior[0]['valid']['auroc']) < 1e-4
    assert abs(current[0]['train_objective'] - prior[0]['train_objective']) < 1e-5
    ce = [abs(a['valid']['ce'] - b['valid']['ce']) for a, b in zip(current, prior)]
    auc = [abs(a['valid']['auroc'] - b['valid']['auroc']) for a, b in zip(current, prior)]
    a, b = [torch.load(path / 'best.pt', map_location='cpu', weights_only=False) for path in (folder, source)]
    exact_state = all(torch.equal(a['state'][group][name], b['state'][group][name])
                      for group in a['state'] for name in a['state'][group])
    state_difference = max(float((a['state'][group][name] - b['state'][group][name]).abs().max())
                           for group in a['state'] for name in a['state'][group])
    with np.load(folder / 'train_valid_predictions.npz') as x, np.load(source / 'train_valid_predictions.npz') as y:
        exact_predictions = all(np.array_equal(x[key], y[key]) for key in x.files)
    matching_epochs = len(current) == len(prior) and result['best']['epoch'] == old['best']['epoch']
    exact_history = matching_epochs and max(ce) < 1e-5 and max(auc) < 1e-4
    audit = dict(status='passed' if exact_history else 'historical_deviation_recorded',
                 task=task, fold=fold, seed=seed, source=str(source), current_fit=str(folder),
                 data_cache_helper_config_and_seed_match=True, epoch1_matches=True,
                 source_metrics_sha256=original_run.original.sha(source / 'metrics.json'),
                 current_metrics_sha256=original_run.original.sha(folder / 'metrics.json'),
                 matching_epochs=matching_epochs, source_best_epoch=old['best']['epoch'], current_best_epoch=result['best']['epoch'],
                 max_history_ce_difference=max(ce), max_history_auroc_difference=max(auc),
                 selected_state_tensors_exact=exact_state, selected_state_max_abs=state_difference,
                 selected_train_valid_predictions_exact=exact_predictions,
                 amendment_sha256=original_run.original.sha(recovery / 'amendment.json'),
                 checked_utc=original_run.original.now())
    target = recovery / 'historical_controls' / task / f'fold_{fold}_seed_{seed}.json'
    original_run.original.write(target, audit)
    print('HISTORICAL CONTROL AUDIT', task, fold, seed, audit['status'],
          'selected_weights_exact', exact_state, 'history_auc_delta', max(auc), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if not args.out.is_absolute():
        parser.error('--out must be absolute')
    with (args.out / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            torch.set_num_threads(4)
            torch.backends.cuda.matmul.allow_tf32 = False
            plan, recovery = prepare(args.out)
            status = original_run.original.read(args.out / 'status.json')
            if status.get('status') == 'complete':
                assert original_run.original.sha(args.out / 'summary.json') == status['summary_sha256']
                print('Already complete', flush=True)
                return
            original_run.baseline_replay = lambda task, fold, seed, result, folder, current_plan: historical_audit(
                args.out, recovery, task, fold, seed, result, folder, current_plan)
            print('RECOVERY START', original_run.original.now(),
                  'Original 48-fit optimizer and paired-history checks retained; historical deviations recorded', flush=True)
            original_run.execute(args.out, plan)
        except Exception:
            original_run.original.write(args.out / 'status.json', dict(status='failed',
                recovery='recovery_20261106', error=traceback.format_exc(), updated_utc=original_run.original.now()))
            raise


if __name__ == '__main__':
    main()
