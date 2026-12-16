"""Run complete official V14.2 downstream benchmark suite (10 REPR + 6 NbBench) on a distilled checkpoint.

Fast-first task order:
  gdp_a1 (~30s) -> abag-ridge (~45s) -> sceptr-paper (~2m) ->
  t1-cdr3ab (~2m) -> t1-others_longab (~2m) -> t1-others_cdr3b (~4m) ->
  specificity (~5m) -> m396 (~5m) -> nbbench (6 tasks, ~21m) ->
  t1-cdr3b (~21m) -> uptcr (~22m)

Usage (protenix_abtcr env):
  PYTHONPATH=. /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python \
    scripts/research/distill_v14_2/eval_full_downstream.py \
    --checkpoint /path/to/checkpoint-2100 \
    --out-dir /path/to/downstream/step-2100 \
    --label v14_2_distill_e4_low_2100_clean \
    --tasks all
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from downstream import v13_v14_eval as adapter
from scripts.downstream import run_v13_v14_paper_eval as suite


FAST_FIRST_REPR = (
    'gdp_a1',
    'abag-ridge',
    'sceptr-paper',
    't1-cdr3ab',
    't1-others_longab',
    't1-others_cdr3b',
    'specificity',
    'm396',
    't1-cdr3b',
    'uptcr',
)

ALL_FAST_FIRST = (
    'gdp_a1',
    'abag-ridge',
    'sceptr-paper',
    't1-cdr3ab',
    't1-others_longab',
    't1-others_cdr3b',
    'specificity',
    'm396',
    'nbbench',
    't1-cdr3b',
    'uptcr',
)


def _save_gdp_a1_summary(out_dir: Path, step: int) -> dict | None:
    mpath = out_dir / 'repr/gdp_a1/metrics.json'
    if not mpath.is_file():
        return None
    m = json.loads(mpath.read_text())
    props = m['properties']
    vals = {k: props[k]['legacy_reference']['cv_mean_spearman']
            for k in ('AC-SINS_pH7.4', 'HIC', 'PR_CHO', 'Titer', 'Tm2')}
    summary = {
        'step': step,
        'model_sha256': m['feature_manifest']['model_sha256'],
        'AC-SINS_pH7.4': vals['AC-SINS_pH7.4'],
        'HIC': vals['HIC'],
        'PR_CHO': vals['PR_CHO'],
        'Titer': vals['Titer'],
        'mean4': sum(vals[k] for k in ('AC-SINS_pH7.4', 'HIC', 'PR_CHO', 'Titer')) / 4.0,
        'Tm2': vals['Tm2'],
        'metrics': str(mpath),
    }
    (out_dir / 'gdp_a1_verified.json').write_text(json.dumps(summary, indent=2))
    return summary


def run_eval(checkpoint: Path, out_dir: Path, label: str, tasks: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    repr_dir = out_dir / 'repr'
    nb_dir = out_dir / 'nbbench'

    model, identity = adapter.load_any(checkpoint, device='cpu')
    del model
    step = int(identity['step'])

    if not (repr_dir / 'plan.json').is_file():
        suite._prepare_repr_dir(repr_dir, checkpoint, identity, label)

    expanded: list[str] = []
    for t in tasks:
        if t == 'all':
            expanded.extend(ALL_FAST_FIRST)
        elif t == 'fast':
            expanded.extend(['gdp_a1', 'abag-ridge', 'sceptr-paper', 't1-cdr3ab', 't1-others_longab', 't1-others_cdr3b', 'specificity', 'm396'])
        elif t == 'repr':
            expanded.extend(FAST_FIRST_REPR)
        else:
            expanded.append(t)

    # deduplicate preserving order
    ordered = list(dict.fromkeys(expanded))
    print(f'EVAL_START label={label} step={step} tasks={ordered}', flush=True)

    for task in ordered:
        t0 = time.time()
        if task == 'nbbench':
            if (nb_dir / 'FINAL_VERIFIED.json').is_file():
                fv = json.loads((nb_dir / 'FINAL_VERIFIED.json').read_text())
                if fv.get('status') == 'passed' and int(fv.get('step', -1)) == step:
                    print(f'SKIP_NB {label} (already complete)', flush=True)
                    continue
            if not (nb_dir / 'antigens/COMPLETE.json').is_file():
                suite._prepare_nb_dir(nb_dir, checkpoint, identity)
            suite._run_nbbench(nb_dir, resume_seeds=True)
            print(f'TIMING task=nbbench elapsed_s={time.time() - t0:.1f}', flush=True)
        else:
            assert task in suite.REPR_TASKS, f'Unknown task: {task}'
            suite._run_repr_suite(repr_dir, tasks=(task,))
            if task == 'gdp_a1':
                _save_gdp_a1_summary(out_dir, step)
            if task == 'abag-ridge':
                abag_dir = repr_dir / 'abag-ridge'
                if not (abag_dir / 'fixed_ab_metrics.json').is_file():
                    fixed = adapter.compute_covunibind_fixed_ab(abag_dir)
                    suite.write(abag_dir / 'fixed_ab_metrics.json', fixed)
                    print(f'FIXED_AB binding_auroc={fixed["binding"]["mean"]:.4f} spr_spearman={fixed["spr"]["mean"]:.4f}', flush=True)
            print(f'TIMING task={task} elapsed_s={time.time() - t0:.1f}', flush=True)

    # Check if full 16-task suite is complete
    repr_done = all((repr_dir / t / 'completion.json').is_file() for t in suite.REPR_TASKS)
    nb_done = (nb_dir / 'FINAL_VERIFIED.json').is_file()
    if repr_done and nb_done:
        suite.write(out_dir / 'complete.json', dict(
            step=step,
            model_sha256=identity['model_sha256'],
            representation_tasks=len(suite.REPR_TASKS),
            nbbench_endpoints=len(suite.NB_TASKS),
            fixed_ab=(repr_dir / 'abag-ridge/fixed_ab_metrics.json').is_file(),
            completed_utc=suite.now(),
        ))
    print(f'EVAL_DONE label={label} step={step} repr_done={repr_done} nb_done={nb_done}', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--label', type=str, required=True)
    ap.add_argument('--tasks', nargs='+', default=['all'])
    args = ap.parse_args()
    run_eval(args.checkpoint, args.out_dir, args.label, args.tasks)


if __name__ == '__main__':
    main()
