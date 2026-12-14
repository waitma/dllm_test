"""Audit V8 relation-token binding without changing the running experiment.

Activate pllm and use protenix_abtcr/bin/python with this absolute script path
and --out ABSOLUTE_NEW_DIRECTORY. Uses only original train/validation rows for
diagnostic fitting; never chooses settings on benchmark test predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scripts.downstream import run_v8_binding_ablation as original

RUN = ROOT / 'output/downstream_generation/bert_v8_step40000_binding_ablation_20261028'
TASKS = ['t1-others_cdr3b', 't1-cdr3ab', 't1-others_longab']


def score(y, margin):
    margin = np.asarray(margin, dtype=np.float64)
    return dict(auroc=float(roc_auc_score(y, margin)),
                ce=float(np.mean(np.logaddexp(0, margin) - y * margin)),
                accuracy=float(np.mean((margin >= 0) == y)),
                margin_std=float(margin.std()))


def audit(model, identity, task):
    protocol, cases, pairs, provenance = original.task_data(task)
    folder = RUN / task
    case = cases['fold_1']
    tokens = torch.load(folder/'tokens.pt', weights_only=True)
    hidden = torch.load(folder/'query_hidden.pt', weights_only=True)
    metadata = original.read(folder/'tokens.json')
    pair_sha = hashlib.sha256(json.dumps(pairs, separators=(',', ':')).encode()).hexdigest()
    assert metadata['pairs_sha256'] == pair_sha
    assert metadata['model_sha256'] == identity['model_sha256']
    assert original.sha(folder/'tokens.pt') == metadata['sha256']
    assert original.sha(folder/'query_hidden.pt') == original.read(folder/'query_hidden.json')['sha256']
    saved = np.load(folder/'token_head/fold_1/split_indices.npz')
    assert all(np.array_equal(saved[k], v) for k, v in case['source_rows'].items())
    # Independently recover original source rows and compare input tuples/labels.
    from tcr_binding.run_retrained_ours import load_protocol, input_columns
    frames, _ = load_protocol('AS', task[3:])
    train = frames[1]['train']
    columns = input_columns(task[3:])
    for part in ('train', 'valid'):
        rows = train.iloc[case['source_rows'][part]]
        assert np.array_equal(rows.Affinity.to_numpy(), case['labels'][part])
        assert list(rows[columns].astype(str).itertuples(index=False, name=None)) == [pairs[i] for i in case['indices'][part]]
    sample = case['indices']['train'][:8]
    records = [protocol.record(*pairs[i]) for i in sample]
    batch = protocol.collate(records, original.BertBackbone(model, identity).collator,
                             decoder_mask_token_id=model.tokenizer.mask_token_id)
    cached, positions = original.batch_tokens(tokens, sample, 'cpu')
    # Padding can depend on the other records in the collation batch. Compare
    # every attended token and its role/scope/chain/position, not padding bytes.
    for i in range(len(sample)):
        fresh_valid, cache_valid = batch['attention_mask'][i], cached['attention_mask'][i]
        for key in original.FEATURES:
            a, b = batch[key][i][fresh_valid], cached[key][i][cache_valid]
            assert torch.equal(a, b), (key, i, a.tolist(), b.tolist())
        q = batch['relation_target_mask'][i].nonzero()[0, 0]
        assert int(fresh_valid[:q].sum()) == int(cache_valid[:positions[i]].sum())
    assert cached['input_ids'][torch.arange(8), positions].eq(model.tokenizer.mask_token_id).all()
    with torch.no_grad():
        _, h = model.denoise(**cached, output_hidden_states=True)
        fresh = h[torch.arange(8), positions]
        bf16_cache_delta = float((fresh-hidden[sample]).abs().max())
    x = {p: hidden[case['indices'][p]].numpy().copy() for p in ('train', 'valid')}
    y = {p: case['labels'][p].copy() for p in ('train', 'valid')}
    ids = original.token_ids(model)
    w = model.backbone.transformer.ff_out.weight.detach()[ids].clone()
    initial = {p: score(y[p], x[p] @ (w[1]-w[0]).numpy()) for p in x}
    trained = torch.load(folder/'token_head/fold_1/best.pt', weights_only=False)
    fitted_w = trained['state_dict']['backbone.transformer.ff_out.weight'][ids]
    existing_fp32 = {p: score(y[p], x[p] @ (fitted_w[1]-fitted_w[0]).numpy()) for p in x}
    # Estimate information in exactly the cached features, independent of Adam.
    probes = {}
    for kind in ('raw', 'scale_only', 'center_scale'):
        scale = np.maximum(x['train'].std(0), 1e-6) if kind != 'raw' else np.ones(x['train'].shape[1])
        mean = x['train'].mean(0) if kind == 'center_scale' else np.zeros(x['train'].shape[1])
        clf = LogisticRegression(C=1., fit_intercept=kind=='center_scale', max_iter=1500, tol=1e-7)
        clf.fit((x['train']-mean)/scale, y['train'])
        probes[kind] = {p: score(y[p], clf.decision_function((x[p]-mean)/scale)) for p in x}
        probes[kind]['iterations'] = int(clf.n_iter_[0])
    # Deliberately train-only memorization; these are NOT held-out results.
    pick = np.concatenate([np.flatnonzero(y['train']==i)[:16] for i in (0, 1)])
    small_x, small_y = x['train'][pick], y['train'][pick]
    small_scale = np.maximum(small_x.std(0), 1e-6)
    clf = LogisticRegression(C=1e5, fit_intercept=False, max_iter=1500, tol=1e-8)
    clf.fit(small_x/small_scale, small_y)
    memorization = score(small_y, clf.decision_function(small_x/small_scale))
    result = dict(task=task, checked_utc=original.now(), identity=identity,
                  n={p: len(y[p]) for p in y}, data_mapping_verified=True,
                  original_split_indices_match=True, fresh_tokenization_matches_cache=True,
                  query_is_masked_relation=True, fp32_vs_bf16_cached_hidden_max_abs=bf16_cache_delta,
                  mean_hidden_norm=float(np.linalg.norm(x['train'], axis=1).mean()),
                  centered_hidden_norm=float(np.linalg.norm(x['train']-x['train'].mean(0),axis=1).mean()),
                  initial=initial, existing_head_evaluated_fp32=existing_fp32,
                  independent_linear_probes=probes, train_only_32_memorization=memorization,
                  evidence={'tokens_sha256': metadata['sha256'], 'pairs_sha256': pair_sha,
                            'query_hidden_sha256': original.sha(folder/'query_hidden.pt')})
    return result, x, y, w


def adam_control(x, y, w, *, fp32=True, center=False):
    """Same two-logit head/seed/order/LR/budget; centering is a diagnostic control."""
    weight = torch.nn.Parameter(w.clone())
    optimizer = torch.optim.AdamW([weight], lr=.001, weight_decay=0.)
    data = {p: torch.from_numpy(v.copy()) for p, v in x.items()}
    labels = {p: torch.from_numpy(v) for p, v in y.items()}
    # Centering + learned bias expands the original no-bias head by one scalar;
    # label this explicitly rather than presenting it as a bit-exact repair.
    bias = torch.nn.Parameter(torch.zeros(2))
    if center:
        mean = data['train'].mean(0)
        bias.data.copy_(w @ mean)
        data = {p: value-mean for p, value in data.items()}
        optimizer.add_param_group({'params': [bias]})
    generator = np.random.default_rng(1)
    best, history, patience = None, [], 0
    for epoch in range(1, 31):
        order = generator.permutation(len(labels['train']))
        for start in range(0, len(order), 128):
            idx = order[start:start+128]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=not fp32):
                z = F.linear(data['train'][idx], weight, bias if center else None).float()
            loss = F.cross_entropy(z, labels['train'][idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_([weight, bias] if center else [weight], 1.)
            optimizer.step()
        scores = {}
        with torch.no_grad():
            for p in data:
                with torch.autocast('cpu', dtype=torch.bfloat16, enabled=not fp32):
                    z = F.linear(data[p], weight, bias if center else None).float()
                scores[p] = score(y[p], (z[:,1]-z[:,0]).numpy())
        history.append({'epoch': epoch, **scores})
        if best is None or scores['valid']['ce'] < best['valid']['ce']-1e-4:
            best, patience = history[-1], 0
        else:
            patience += 1
        if patience >= 5:
            break
    return dict(best=best, history=history, backend='CPU autocast BF16' if not fp32 else 'CPU FP32',
                learned_bias=center, initialization='original two output rows')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model, identity = original.load(original.REFERENCE/'checkpoint', 'cpu')
    original.write(args.out/'plan.json', dict(created_utc=original.now(), tasks=TASKS,
        source_sha256=original.sha(__file__), original_plan_sha256=original.sha(RUN/'plan.json'),
        model=identity, use='debug only, original train/valid; no test-based tuning',
        unchanged='original model, code, cached inputs and results'))
    results = {}
    for task in TASKS:
        print('AUDIT', task, flush=True)
        result, x, y, w = audit(model, identity, task)
        original.write(args.out/(task+'.json'), result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        controls = {}
        for name, fp32, center in [('bf16',False,False),('fp32',True,False),('centered_fp32',True,True)]:
            controls[name] = adam_control(x,y,w,fp32=fp32,center=center)
            print(task, name, controls[name]['best'], flush=True)
        result['adam_controls'] = controls
        original.write(args.out/(task+'.json'), result)
        results[task] = result
    original.write(args.out/'summary.json', dict(status='complete', tasks=results,
                    completed_utc=original.now(), interpretation='train/validation diagnostics only'))


if __name__ == '__main__':
    main()
