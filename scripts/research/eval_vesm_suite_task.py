"""Reusable official suite task evaluator (`t1-cdr3ab`, `specificity`, `abag`, `sceptr-paper`) for V12-VESM checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import V12VESMModel
from downstream.v12_airgen_eval import V12Backbone
from scripts.downstream import run_v9_representation_suite as suite

PAPER_DATA_TEMPLATE = ROOT / 'output/downstream_generation/bert_v9_step220000_repr_4gpu_20261031/paper/data'


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run_tasks(ckpt: Path, out: Path, tag: str, step: int, tasks: list[str]) -> dict:
    ckpt = ckpt.resolve()
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ckpt_link = out / 'checkpoint'
    if ckpt_link.is_symlink() or ckpt_link.exists():
        if ckpt_link.is_symlink():
            ckpt_link.unlink()
    if not ckpt_link.exists():
        ckpt_link.symlink_to(ckpt, target_is_directory=True)

    model_sha = _sha256(ckpt / 'model.safetensors')
    plan = {
        'model': tag,
        'step': step,
        'paper_method': tag,
        'checkpoint': str(ckpt),
        'model_sha256': model_sha,
        'tasks': tasks,
    }
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')

    model = V12VESMModel.from_pretrained(ckpt).to('cuda').eval().requires_grad_(False)
    identity = {
        'model': tag,
        'step': step,
        'checkpoint': str(ckpt),
        'model_sha256': model_sha,
        'schema': 'v12_vesm_distill.v1',
    }
    suite.V9Backbone = V12Backbone
    suite.report = lambda run: None

    results: dict = {'tag': tag, 'ckpt': str(ckpt), 'step': step, 'tasks': {}}
    for task in tasks:
        (out / task).mkdir(exist_ok=True)
        if task in ('sceptr-paper', 'tcrvalid-paper'):
            (out / 'paper').mkdir(exist_ok=True)
            pdata = out / 'paper/data'
            if not pdata.exists():
                pdata.symlink_to(PAPER_DATA_TEMPLATE, target_is_directory=True)
            suite.paper(out, task, model, identity)
            if task == 'sceptr-paper':
                m = json.loads((out / 'sceptr-paper/metrics.json').read_text())
                shots = m.get('auroc_by_shot') or {}
                vals = [float(shots[str(k)]) for k in (1, 2, 5, 10, 20, 50, 100, 200)]
                results['tasks'][task] = {
                    'episodes': m.get('episodes'),
                    'mean_8shot_auroc': round(sum(vals) / len(vals), 6),
                    'k200_auroc': round(vals[-1], 6),
                    'shots': {str(k): round(float(shots[str(k)]), 6) for k in (1, 2, 5, 10, 20, 50, 100, 200)},
                }
        elif task == 'abag':
            suite.abag(out, task, model, identity)
            m = json.loads((out / 'abag/metrics.json').read_text())
            results['tasks'][task] = m
        else:
            suite.core(out, task, model, identity)
            if task == 't1-cdr3ab':
                sfiles = list((out / 't1-cdr3ab/protocol_outputs').glob('*/cdr3ab/AS/summary.json'))
                if sfiles:
                    s = json.loads(sfiles[0].read_text())
                    ev = s.get('eval_sets') or {}
                    splits = {k: round(float(ev[k]['local']['auroc_mean']), 6) for k in ('seen_test', 'seen_independent', 'unseen_independent') if k in ev}
                    auprcs = {k: round(float(ev[k]['local']['auprc_precrec_mean']), 6) for k in ('seen_test', 'seen_independent', 'unseen_independent') if k in ev}
                    results['tasks'][task] = {
                        '3split_auroc_mean': round(sum(splits.values()) / max(1, len(splits)), 6),
                        'splits_auroc': splits,
                        'splits_auprc': auprcs,
                    }
            elif task == 'specificity':
                mf = out / 'specificity/metrics.json'
                if mf.is_file():
                    results['tasks'][task] = json.loads(mf.read_text())

    (out / 'vesm_backfill_summary.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2), flush=True)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--step', type=int, default=24000)
    ap.add_argument('--tasks', nargs='+', required=True)
    args = ap.parse_args()
    run_tasks(args.ckpt, args.out_dir, args.tag, args.step, args.tasks)


if __name__ == '__main__':
    main()
