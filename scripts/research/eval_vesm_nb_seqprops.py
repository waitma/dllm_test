"""Reusable 3-seed NbBench sequence-intrinsic property evaluator (NO binding tasks).

Evaluates ONLY: thermo-seq (Spearman), thermo-tm (Spearman), polyreaction (AUROC)
using the exact official head/seed/validation protocol from scripts/downstream/run_v12_nbbench.py.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import V12VESMModel
from downstream.v12_airgen_eval import V12Backbone
from scripts.downstream import run_v12_nbbench as nb

SEQ_PROP_TASKS = ('thermo-seq', 'thermo-tm', 'polyreaction')
BASELINE_82688 = {
    'thermo-seq': ('spearman', 0.505511),
    'thermo-tm': ('spearman', 0.670704),
    'polyreaction': ('auroc', 0.858218),
}


class _MemFeatures:
    def __init__(self, task: str, vec_map: dict[str, np.ndarray]):
        self.task = task
        self.data = {sp: nb.frame(task, sp) for sp in nb.SPLITS}
        self.arrays = {
            sp: np.stack([vec_map[s] for s in self.data[sp]['sequences']], axis=0)
            for sp in nb.SPLITS
        }

    def batch(self, split: str, indices: list[int]):
        x = torch.from_numpy(self.arrays[split][indices]).cuda()
        y_list = [self.data[split]['targets'][i] for i in indices]
        dtype = torch.float32 if self.task.startswith('thermo') else torch.long
        y = torch.tensor(y_list, dtype=dtype, device='cuda')
        return x, y


def eval_checkpoint(ckpt: Path, out_dir: Path, tag: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = V12VESMModel.from_pretrained(ckpt).to('cuda').eval().requires_grad_(False)
    backbone = V12Backbone(model, {'model': tag, 'step': 0, 'schema': 'v12_vesm_distill.v1'}, batch_size=32)

    seqs = set()
    for t in SEQ_PROP_TASKS:
        for sp in nb.SPLITS:
            seqs.update(nb.frame(t, sp)['sequences'])
    ordered = sorted(seqs)
    vec_map: dict[str, np.ndarray] = {}
    for st in range(0, len(ordered), 32):
        grp = ordered[st:st + 32]
        feats = nb.residue_features(backbone, grp)
        for s, f in zip(grp, feats):
            vec_map[s] = f.mean(0).astype(np.float32, copy=False)
    del model, backbone
    torch.cuda.empty_cache()

    torch.backends.cuda.matmul.allow_tf32 = False
    summary = {'tag': tag, 'ckpt': str(ckpt), 'tasks': {}}
    for task in SEQ_PROP_TASKS:
        features = _MemFeatures(task, vec_map)
        n = len(features.data['train']['sequences'])
        seed_scores = []
        for seed in nb.SEEDS:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            head = nb.make_head(task).cuda()
            groups = [
                {'params': [p for nm, p in head.named_parameters() if nm.endswith('weight')], 'weight_decay': 0.01},
                {'params': [p for nm, p in head.named_parameters() if nm.endswith('bias')], 'weight_decay': 0.0},
            ]
            opt = torch.optim.AdamW(groups, lr=0.005, eps=1e-8)
            epochs = 50
            total = math.ceil(n / 64) * epochs
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: s / 50 if s < 50 else max(0.0, (total - s) / max(1, total - 50))
            )
            update, best, bad, best_state = 0, None, 0, None
            for _ in range(epochs):
                order = np.random.permutation(n)
                for start in range(0, n, 64):
                    head.train()
                    opt.zero_grad(set_to_none=True)
                    ids = order[start:start + 64].tolist()
                    for micro in range(0, len(ids), 32):
                        x, y = features.batch('train', ids[micro:micro + 32])
                        loss = nb.loss_value(task, head(x), y)
                        (loss * (len(ids[micro:micro + 32]) / len(ids))).backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    update += 1
                    if update % 200 == 0 or update == total:
                        pred = nb.predict(head, features, 'val')
                        sc = nb.metrics(task, pred['y'], pred['logits'])
                        val_k = -sc['rmse'] if task.startswith('thermo') else sc['accuracy']
                        if best is None or val_k > best:
                            best, bad = val_k, 0
                            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                        else:
                            bad += 1
                        if bad >= 20:
                            break
                if bad >= 20:
                    break
            head.load_state_dict(best_state)
            pred_te = nb.predict(head, features, 'test')
            seed_scores.append(nb.metrics(task, pred_te['y'], pred_te['logits']))

        metric_key, base_val = BASELINE_82688[task]
        vals = [float(s[metric_key]) for s in seed_scores]
        m_val = float(np.mean(vals))
        s_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary['tasks'][task] = {
            'metric': metric_key,
            'mean': round(m_val, 6),
            'std': round(s_val, 6),
            'baseline_82688': base_val,
            'delta': round(m_val - base_val, 6),
        }
        print(f'[{tag}] {task:14s} {metric_key}={m_val:.4f} ± {s_val:.4f} (base {base_val:.4f}, delta {m_val - base_val:+.4f})', flush=True)

    (out_dir / 'nb_seqprops_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--tag', required=True)
    args = ap.parse_args()
    eval_checkpoint(args.ckpt.resolve(), args.out_dir.resolve(), args.tag)


if __name__ == '__main__':
    main()
