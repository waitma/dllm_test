"""Analyze V8 binding confidence on original fold-1 train/validation rows.

Activate pllm, then use protenix_abtcr/bin/python with this absolute script path
and --out NEW_ABSOLUTE_DIRECTORY. This CPU analysis reads retained query-state
caches and output weights; it does not train or evaluate benchmark test rows.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

from scripts.downstream import run_v8_binding_ablation as original

RUN = ROOT / 'output/downstream_generation/bert_v8_step40000_binding_ablation_20261028'
TASKS = ('t1-others_cdr3b', 't1-cdr3ab', 't1-others_longab')


def confidence(labels, logits, relation_ids, mask_id):
    """Separate conditional two-class confidence from full-vocabulary mass."""
    z = logits.double().numpy()
    margin = z[:, relation_ids[1]] - z[:, relation_ids[0]]
    p = expit(margin)
    y = np.asarray(labels, dtype=np.int64)
    assert set(np.unique(y)) == {0, 1}
    full_p = logits.double().softmax(-1).numpy()
    confident = np.maximum(p, 1 - p) >= .9
    error = (p >= .5) != y
    entropy = np.logaddexp(0, margin) - p * margin
    return {
        'n': len(y), 'positive_fraction': float(y.mean()),
        'auroc_margin': float(roc_auc_score(y, margin)),
        'auroc_probability': float(roc_auc_score(y, p)),
        'binary_ce': float(np.mean(np.logaddexp(0, margin) - y * margin)),
        'brier': float(np.mean((p - y) ** 2)),
        'accuracy_at_half': float((~error).mean()),
        'mean_binding_probability': float(p.mean()),
        'probability_quantiles_0_05_50_95_100': np.quantile(p, [0, .05, .5, .95, 1]).tolist(),
        'probability_by_label': {str(i): float(p[y == i].mean()) for i in (0, 1)},
        'fraction_probability_below_point1': float((p < .1).mean()),
        'fraction_probability_above_point9': float((p > .9).mean()),
        'fraction_confidence_at_least_point9': float(confident.mean()),
        'fraction_all_rows_confident_wrong': float((confident & error).mean()),
        'accuracy_among_confident_rows': float((~error[confident]).mean()) if confident.any() else None,
        'mean_binary_entropy_nats': float(entropy.mean()),
        'mean_full_vocab_relation_probability_mass': float(full_p[:, relation_ids].sum(-1).mean()),
        'mean_full_vocab_mask_token_probability': float(full_p[:, mask_id].mean()),
    }


def loss_equivalence():
    """Check algebraic probability/loss equivalence, including input gradients."""
    gen = torch.Generator().manual_seed(20261029)
    h = torch.randn(31, 17, dtype=torch.float64, generator=gen, requires_grad=True)
    w = torch.randn(2, 17, dtype=torch.float64, generator=gen)
    b = torch.randn(2, dtype=torch.float64, generator=gen)
    y = torch.arange(31) % 2
    z = F.linear(h, w, b)
    margin = z[:, 1] - z[:, 0]
    ce = F.cross_entropy(z, y)
    bce = F.binary_cross_entropy_with_logits(margin, y.double())
    ce_grad = torch.autograd.grad(ce, h, retain_graph=True)[0]
    bce_grad = torch.autograd.grad(bce, h)[0]
    errors = {
        'probability_max_abs_error': float((z.softmax(-1)[:, 1] - margin.sigmoid()).abs().max().detach()),
        'loss_abs_error': float((ce - bce).abs().detach()),
        'input_gradient_max_abs_error': float((ce_grad - bce_grad).abs().max()),
        'scope': 'Unweighted hard binary labels, no label smoothing; identical logits and reduction. Separate parameterizations can have different optimizer trajectories.',
    }
    assert max(errors[k] for k in errors if k.endswith('error')) < 1e-12
    return errors


def analyze(model, identity, task):
    _, cases, pairs, _ = original.task_data(task)
    case = cases['fold_1']
    folder = RUN / task
    metadata = original.read(folder / 'query_hidden.json')
    assert metadata['model_sha256'] == identity['model_sha256']
    assert original.sha(folder / 'query_hidden.pt') == metadata['sha256']
    assert original.sha(folder / 'tokens.pt') == metadata['tokens_sha256']
    tokens_meta = original.read(folder / 'tokens.json')
    import hashlib
    import json
    assert hashlib.sha256(json.dumps(pairs, separators=(',', ':')).encode()).hexdigest() == tokens_meta['pairs_sha256']
    hidden = torch.load(folder / 'query_hidden.pt', weights_only=True)
    head = model.backbone.transformer.ff_out
    weights = {'pretrained': (head.weight.detach().float(), None if head.bias is None else head.bias.detach().float())}
    metrics = original.read(folder / 'token_head/fold_1/metrics.json')
    fitted_path = folder / 'token_head/fold_1/best.pt'
    assert metrics['best_sha256'] == original.sha(fitted_path)
    fitted = torch.load(fitted_path, map_location='cpu', weights_only=False)
    assert fitted['plan_sha256'] == original.sha(RUN / 'plan.json')
    split = np.load(folder / 'token_head/fold_1/split_indices.npz')
    assert all(np.array_equal(split[p], case['source_rows'][p]) for p in ('train', 'valid'))
    state = fitted['state_dict']
    weights['fitted_token_head'] = (state['backbone.transformer.ff_out.weight'].float(), state.get('backbone.transformer.ff_out.bias'))
    result = {'task': task, 'n': {}, 'heads': {},
              'readout': 'Retained BF16-forward post-ln_f MASK-position states; FP32 output projection on CPU, not the original BF16 scoring execution.',
              'evidence': {'query_hidden_sha256': metadata['sha256'], 'head_sha256': metrics['best_sha256']}}
    for name, (weight, bias) in weights.items():
        result['heads'][name] = {}
        for part in ('train', 'valid'):
            indices = case['indices'][part]
            assert len(indices) == len(case['labels'][part])
            with torch.no_grad():
                z = F.linear(hidden[indices].float(), weight, bias)
            result['heads'][name][part] = confidence(case['labels'][part], z, original.token_ids(model), model.tokenizer.mask_token_id)
            result['n'][part] = len(indices)
    # The old suite may have removed large feature/head files after scoring.
    old_folder = original.REFERENCE / task / 'protocol_outputs'
    old_metrics = original.read(next(old_folder.rglob('fold_1/seen_test/metrics.json')))
    protocol = old_metrics['model_protocol']
    result['mlp_recipe'] = protocol
    result['mlp_head_artifact_available'] = Path(protocol['head_path']).is_file()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.out.is_absolute():
        parser.error('--out must be absolute')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model, identity = original.load(original.REFERENCE / 'checkpoint', 'cpu')
    original.write(args.out / 'plan.json', {
        'created_utc': original.now(), 'model': identity, 'source_sha256': original.sha(__file__),
        'tasks': TASKS, 'split': 'original fold_1 train/valid only',
        'operations': 'CPU projection and read-only analysis; no training or new test scoring',
    })
    result = {'status': 'running', 'loss_equivalence': loss_equivalence(), 'tasks': {}}
    for task in TASKS:
        item = analyze(model, identity, task)
        result['tasks'][task] = item
        original.write(args.out / (task + '.json'), item)
        for name, head in item['heads'].items():
            v = head['valid']
            print(task, name, {k: v[k] for k in ('n', 'auroc_margin', 'mean_binding_probability', 'fraction_confidence_at_least_point9', 'fraction_all_rows_confident_wrong', 'mean_full_vocab_relation_probability_mass')}, flush=True)
    result.update(status='complete', completed_utc=original.now())
    original.write(args.out / 'summary.json', result)


if __name__ == '__main__':
    main()
