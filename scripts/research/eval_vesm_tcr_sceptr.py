"""Reusable SCEPTR-paper (6,950 shared episodes, 8-shot macro AUROC) evaluator for V12-VESM TCR checkpoints."""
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--step', type=int, default=24000)
    args = ap.parse_args()

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'paper').mkdir(exist_ok=True)
    pdata = out / 'paper/data'
    if not pdata.exists():
        pdata.symlink_to(PAPER_DATA_TEMPLATE, target_is_directory=True)
    (out / 'sceptr-paper').mkdir(exist_ok=True)

    ckpt = args.ckpt.resolve()
    model_sha = _sha256(ckpt / 'model.safetensors')
    plan = {
        'model': args.tag,
        'step': args.step,
        'paper_method': args.tag,
        'checkpoint': str(ckpt),
        'model_sha256': model_sha,
        'tasks': ['sceptr-paper'],
    }
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')

    model = V12VESMModel.from_pretrained(ckpt).to('cuda').eval().requires_grad_(False)
    identity = {
        'model': args.tag,
        'step': args.step,
        'checkpoint': str(ckpt),
        'model_sha256': model_sha,
        'schema': 'v12_vesm_distill.v1',
    }
    suite.V9Backbone = V12Backbone
    suite.report = lambda run: None
    suite.paper(out, 'sceptr-paper', model, identity)

    metrics = json.loads((out / 'sceptr-paper/metrics.json').read_text())
    shots = metrics.get('auroc_by_shot') or {}
    shot_vals = [float(shots[str(k)]) for k in (1, 2, 5, 10, 20, 50, 100, 200)]
    mean8 = sum(shot_vals) / len(shot_vals)
    summary = {
        'tag': args.tag,
        'ckpt': str(ckpt),
        'episodes': metrics.get('episodes'),
        'mean_8shot_auroc': round(mean8, 6),
        'k200_auroc': round(shot_vals[-1], 6),
        'shots': {str(k): round(float(shots[str(k)]), 6) for k in (1, 2, 5, 10, 20, 50, 100, 200)},
    }
    (out / 'sceptr_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
