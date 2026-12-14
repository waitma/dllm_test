"""Run the same 48 binding comparisons with deterministic final-block math.

Activate pllm and run the matching Shell entrypoint. It sets the cuBLAS
workspace before importing torch. A fresh cohort retains all strict within-run
paired-history checks; historical fused-backend results are diagnostic only.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch

from scripts.downstream import compare_v8_binding_stability as comparison

DEFAULT_OUT = ROOT / 'output/downstream_generation/bert_v8_binding_stability_deterministic_20261106'


def install_numerics():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    load = comparison.original.load

    def deterministic_load(*args, **kwargs):
        model, identity = load(*args, **kwargs)
        block = model.backbone.transformer.blocks[-1]
        assert hasattr(block, 'sdpa_backend'), 'Expected the native fixed-chain attention backend selector'
        block.sdpa_backend = 'math'
        return model, identity

    comparison.original.load = deterministic_load


def historical_audit(task, fold, seed, result, folder, plan):
    source = comparison.PRIOR / 'fits' / task / f'fold_{fold}' / plan['parent_selected'] / f'seed_{seed}'
    old = comparison.original.read(source / 'metrics.json')
    for key in ('data', 'cache_sha256', 'helper_sha256', 'teachers'):
        assert result['binding'][key] == old['binding'][key]
    config = dict(result['binding']['config'])
    assert config.pop('warmup_fraction') == 0.
    assert config == old['binding']['config']
    differences = {key: max(abs(a['valid'][key] - b['valid'][key])
                           for a, b in zip(result['history'], old['history'])) for key in ('ce', 'auroc')}
    comparison.original.write(folder / 'historical_backend_audit.json', dict(
        status='diagnostic_only_different_backend', data_and_optimization_config_match=True,
        source=str(source), source_metrics_sha256=comparison.original.sha(source / 'metrics.json'),
        current_metrics_sha256=comparison.original.sha(folder / 'metrics.json'),
        max_shared_history_difference=differences, current_epochs=len(result['history']),
        historical_epochs=len(old['history']), current_best_epoch=result['best']['epoch'],
        historical_best_epoch=old['best']['epoch'], checked_utc=comparison.original.now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if not args.out.is_absolute():
        parser.error('--out must be absolute')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            install_numerics()
            plan = comparison.prepare(args.out)
            source_paths = [Path(__file__), ROOT / 'scripts/downstream/run_v8_binding_stability_deterministic.sh']
            numerics = comparison.sealed(args.out / 'numerics.json', dict(
                schema='v8.binding.stability.deterministic.v1', parent_plan_sha256=comparison.original.sha(args.out / 'plan.json'),
                sources={str(p): comparison.original.sha(p) for p in source_paths},
                final_block_attention='Native sdpa_backend=math for both training and inference',
                deterministic_algorithms=True, cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                torch_version=torch.__version__, frozen_prefix='Original verified prefix caches; first seven blocks unchanged',
                comparison='Fresh48 fits with the same four recipes, data, seeds and strict paired-history gate',
                limitation='Numerical backend differs from the interrupted cohort; no mixed-cohort aggregation or test scoring'))
            for path, digest in numerics['sources'].items():
                assert comparison.original.sha(path) == digest
            verify = comparison.verify_assets

            def verify_all(current_plan):
                verify(current_plan)
                for path, digest in numerics['sources'].items():
                    assert comparison.original.sha(path) == digest, path

            comparison.verify_assets = verify_all
            comparison.baseline_replay = historical_audit
            print('DETERMINISTIC COHORT START', comparison.original.now(), 'fresh48 fits; strict paired histories retained', flush=True)
            comparison.check(args.out, plan, 'cpu')
            comparison.execute(args.out, plan)
        except Exception:
            comparison.original.write(args.out / 'status.json', dict(status='failed',
                error=traceback.format_exc(), updated_utc=comparison.original.now()))
            raise


if __name__ == '__main__':
    main()
