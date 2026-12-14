"""Train V8 binding readout controls on original train/validation rows only.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --out ABS --action cpu.
CUDA_VISIBLE_DEVICES= is recommended for this CPU-only phase. GPU block pilots
reuse the head and scoring helpers, but never benchmark test labels for fitting.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
import torch.nn.functional as F

from scripts.downstream import run_v8_binding_ablation as old

OLD_RUN = ROOT / 'output/downstream_generation/bert_v8_step40000_binding_ablation_20261028'
PILOT_TASKS = ('t1-others_cdr3b', 't1-cdr3ab')


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temp)
    temp.replace(path)


def metrics(labels, margins):
    y = np.asarray(labels, dtype=np.int64)
    m = np.asarray(margins, dtype=np.float64)
    p = expit(m)
    return dict(n=len(y), auroc=float(roc_auc_score(y, m)),
                average_precision=float(average_precision_score(y, m)),
                ce=float(np.mean(np.logaddexp(0, m) - y * m)),
                brier=float(np.mean((p - y) ** 2)),
                accuracy=float(np.mean((m >= 0) == y)),
                mean_binding_probability=float(p.mean()),
                probability_q05_q50_q95=np.quantile(p, [.05, .5, .95]).tolist(),
                score_std=float(m.std()))


def case_data(model, identity, task, fold=1):
    """Bind retained tokens/states to current official membership and raw inputs."""
    protocol, cases, pairs, provenance = old.task_data(task)
    case = cases[f'fold_{fold}'] if task.startswith('t1-') else cases['released']
    folder = OLD_RUN / task
    meta = old.read(folder / 'tokens.json')
    pair_sha = hashlib.sha256(json.dumps(pairs, separators=(',', ':')).encode()).hexdigest()
    assert meta['pairs_sha256'] == pair_sha
    assert meta['model_sha256'] == identity['model_sha256']
    assert old.sha(folder / 'tokens.pt') == meta['sha256']
    tokens = torch.load(folder / 'tokens.pt', weights_only=True, map_location='cpu')
    hidden_meta = old.read(folder / 'query_hidden.json')
    assert hidden_meta['tokens_sha256'] == meta['sha256']
    assert old.sha(folder / 'query_hidden.pt') == hidden_meta['sha256']
    hidden = torch.load(folder / 'query_hidden.pt', weights_only=True, map_location='cpu')
    split_path = folder / 'token_head' / (f'fold_{fold}' if task.startswith('t1-') else 'released') / 'split_indices.npz'
    split = np.load(split_path)
    assert all(np.array_equal(split[p], case['source_rows'][p]) for p in ('train', 'valid'))
    ids = np.unique(np.concatenate([case['indices'][p] for p in ('train', 'valid')]))
    lookup = {int(k): i for i, k in enumerate(ids)}
    rows = {p: np.array([lookup[int(i)] for i in case['indices'][p]], dtype=np.int64) for p in ('train', 'valid')}
    fingerprint = {
        'task': task, 'fold': fold, 'model_sha256': identity['model_sha256'],
        'tokens_sha256': meta['sha256'], 'query_hidden_sha256': hidden_meta['sha256'],
        'pairs_sha256': pair_sha, 'split_sha256': old.sha(split_path),
        'membership': {p: hashlib.sha256(np.stack([case['indices'][p], case['labels'][p]], axis=1).tobytes()).hexdigest() for p in rows},
        'n': {p: len(rows[p]) for p in rows},
        'unique_train_valid_inputs': len(ids),
        'train_valid_shared_inputs': len(set(case['indices']['train']) & set(case['indices']['valid'])),
        'scope': 'Fit and score only original train/valid; full protocol is read to reconstruct cache indices.',
    }
    return dict(protocol=protocol, pairs=pairs, case=case, ids=ids, rows=rows,
                labels={p: case['labels'][p] for p in rows}, tokens=tokens,
                query_hidden=hidden[ids].float(), fingerprint=fingerprint)


class Readout(nn.Module):
    """Two vocabulary rows, optionally with affine normalization; or MLP control."""
    def __init__(self, mean, std, original_weight, kind='token', normalized=False,
                 reset=False, bias=False, prior=.5, dropout=.3):
        super().__init__()
        self.kind, self.normalized = kind, normalized
        self.register_buffer('mean', mean.clone() if normalized else torch.zeros_like(mean))
        self.register_buffer('std', std.clone().clamp_min(1e-6) if normalized else torch.ones_like(std))
        if kind == 'token':
            # Exactly the two selected output rows; no hidden MLP at inference.
            weight = original_weight.detach().float().clone()
            initial_bias = torch.zeros(2)
            if normalized:
                weight *= self.std
                initial_bias = original_weight @ self.mean
            if reset:
                center = weight.mean(0)
                direction = torch.randn_like(center) * (.02 / np.sqrt(len(center)))
                weight = torch.stack([center - direction / 2, center + direction / 2])
                prior_logit = float(np.log(prior / (1 - prior)))
                initial_bias = torch.tensor([-prior_logit / 2, prior_logit / 2])
            self.weight = nn.Parameter(weight)
            self.bias = nn.Parameter(initial_bias) if bias else None
            assert not normalized or bias, 'Preserving a normalized original head requires its affine offset.'
        elif kind == 'mlp':
            self.network = nn.Sequential(nn.Linear(len(mean), 256), nn.ReLU(), nn.Dropout(dropout),
                                         nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))
        else:
            raise ValueError(kind)

    def forward(self, hidden):
        x = (hidden.float() - self.mean) / self.std
        if self.kind == 'token':
            return F.linear(x, self.weight, self.bias)
        s = self.network(x).squeeze(-1)
        return torch.stack([-s / 2, s / 2], dim=-1)


def construct_head(train_features, original_weight, config, labels, seed):
    torch.manual_seed(seed)
    x = train_features.detach().cpu().float()
    # Match the old train-only scaler's float64 accumulation.
    mean = x.double().mean(0).float()
    std = x.double().std(0, unbiased=False).float().clamp_min(1e-6)
    return Readout(mean, std, original_weight.cpu(), kind=config.get('kind', 'token'),
                   normalized=config.get('normalized', False), reset=config.get('reset', False),
                   bias=config.get('bias', False), prior=float(np.clip(np.mean(labels), 1e-5, 1-1e-5)))


@torch.no_grad()
def evaluate_head(head, x, y, batch_size=512):
    head.eval()
    parts = []
    device = next(head.parameters()).device
    for start in range(0, len(x), batch_size):
        z = head(x[start:start+batch_size].to(device))
        parts.append((z[:, 1] - z[:, 0]).cpu().numpy())
    margin = np.concatenate(parts)
    return metrics(y, margin), margin


def fit_head(x, y, original_weight, config, folder, fingerprint, seed=1):
    """CPU control with a fixed validation-only selection rule and saved heads."""
    folder = Path(folder)
    config = dict(config)
    binding = dict(config=config, fingerprint=fingerprint, seed=seed, code_sha256=old.sha(__file__))
    if (folder / 'metrics.json').exists():
        result = old.read(folder / 'metrics.json')
        assert result['status'] == 'complete' and result['binding'] == binding
        assert old.sha(folder / 'head.pt') == result['head_sha256']
        return result
    if (folder / 'binding.json').exists():
        raise RuntimeError(f'Incomplete CPU control exists; preserve before retry: {folder}')
    folder.mkdir(parents=True, exist_ok=True)
    old.write(folder / 'binding.json', binding)
    head = construct_head(x['train'], original_weight, config, y['train'], seed)
    before = {k: v.clone() for k, v in head.state_dict().items()}
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.get('head_lr', .001),
                                  weight_decay=config.get('weight_decay', 0.))
    labels = torch.as_tensor(y['train'], dtype=torch.long)
    rng = np.random.default_rng(seed)
    best, best_state, bad, history = None, None, 0, []
    started = time.monotonic()
    for epoch in range(1, config.get('max_epochs', 200) + 1):
        head.train()
        order = rng.permutation(len(labels))
        total, max_grad = 0., 0.
        for offset in range(0, len(order), config.get('batch_size', 512)):
            batch = order[offset:offset+config.get('batch_size', 512)]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(x['train'][batch]), labels[batch])
            assert torch.isfinite(loss)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            max_grad = max(max_grad, float(norm))
            total += float(loss.detach()) * len(batch)
        valid, _ = evaluate_head(head, x['valid'], y['valid'])
        record = dict(epoch=epoch, train_ce=total/len(labels), valid=valid, max_preclip_grad_norm=max_grad)
        history.append(record)
        if best is None or valid['ce'] < best['valid']['ce'] - 1e-4:
            best, best_state, bad = record, copy.deepcopy(head.state_dict()), 0
            save_torch(folder / 'head.pt', dict(state_dict=best_state, binding=binding, epoch=epoch))
        else:
            bad += 1
        if epoch == 1 or epoch % 10 == 0:
            print(folder.parent.name, folder.name, epoch, 'valid', valid['auroc'], valid['ce'], flush=True)
        old.write(folder / 'status.json', dict(status='training', epoch=epoch, best_epoch=best['epoch'], updated_utc=old.now()))
        if bad >= config.get('patience', 15):
            break
    head.load_state_dict(best_state)
    assert any(not torch.equal(before[k], v) for k, v in best_state.items())
    scores = {}
    predictions = {}
    for part in x:
        scores[part], predictions[part] = evaluate_head(head, x[part], y[part])
    np.savez(folder / 'train_valid_predictions.npz', **{p+'_margin': v for p,v in predictions.items()},
             **{p+'_label': v for p,v in y.items()})
    restored = construct_head(x['train'], original_weight, config, y['train'], seed)
    restored.load_state_dict(torch.load(folder/'head.pt', weights_only=False)['state_dict'])
    _, replay = evaluate_head(restored, x['valid'], y['valid'])
    assert np.array_equal(replay, predictions['valid'])
    result = dict(status='complete', binding=binding, best=best, scores=scores, history=history,
                  head_sha256=old.sha(folder/'head.pt'), reload_predictions_exact=True,
                  head_parameters=sum(p.numel() for p in head.parameters()),
                  elapsed_seconds=time.monotonic()-started, completed_utc=old.now())
    old.write(folder / 'metrics.json', result)
    old.write(folder / 'status.json', dict(status='complete', updated_utc=old.now()))
    return result


def cpu(out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model, identity = old.load(old.REFERENCE/'checkpoint', 'cpu')
    configs = {
        'token_original': dict(kind='token'),
        'token_standardized': dict(kind='token', normalized=True, bias=True),
        'token_reset': dict(kind='token', normalized=True, reset=True, bias=True),
        'mask_mlp': dict(kind='mlp', normalized=True, weight_decay=1e-5),
    }
    plan = dict(tasks=PILOT_TASKS, configs=configs, model=identity, source_sha256=old.sha(__file__),
                defaults=dict(head_lr=.001, max_epochs=200, patience=15, batch_size=512),
                selection='minimum original fold1 valid CE; no new test scoring')
    if (out/'cpu_plan.json').exists():
        assert old.read(out/'cpu_plan.json') == plan
    else:
        old.write(out/'cpu_plan.json', plan)
    weights = model.backbone.transformer.ff_out.weight.detach()[old.token_ids(model)].clone()
    results = {}
    for task in PILOT_TASKS:
        data = case_data(model, identity, task)
        old.write(out/'cpu'/task/'data_binding.json', data['fingerprint'])
        x = {p: data['query_hidden'][data['rows'][p]] for p in ('train', 'valid')}
        results[task] = {}
        for name, config in configs.items():
            results[task][name] = fit_head(x, data['labels'], weights, {**plan['defaults'], **config},
                out/'cpu'/task/name, data['fingerprint'])
            old.write(out/'cpu_summary.json', dict(status='running', tasks=results, updated_utc=old.now()))
        del data
    old.write(out/'cpu_summary.json', dict(status='complete', tasks=results, completed_utc=old.now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--action', choices=['cpu'], required=True)
    args = parser.parse_args()
    if not args.out.is_absolute():
        parser.error('--out must be absolute')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'cpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpu(args.out)


if __name__ == '__main__':
    main()
