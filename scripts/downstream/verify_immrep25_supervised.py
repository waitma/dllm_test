"""Verify IMMREP25 supervised data isolation, fitted heads and test metrics.

Activate pllm, then protenix_abtcr/bin/python -B THIS_FILE --run ABS_RUN.
Replays the MLP independently and qualifies CUDA TF32 against full FP32.
Never updates the base model or the fitted heads.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import train_immrep25_v12_probe as training
from scripts.downstream.verify_immrep25_v12 import manual_metrics


def forward(head, features, device='cpu'):
    """Explicit affine/ReLU inference, independent of the training helper."""
    weights = {k: v.to(device) for k, v in head['state_dict'].items()}
    scores = []
    for start in range(0, len(features), 4096):
        x = np.asarray(features[start:start+4096], dtype=np.float32)
        x = (x - head['feature_mean']) / head['feature_std']
        x = torch.from_numpy(x).to(device)
        with torch.inference_mode():
            x = F.relu(F.linear(x, weights['0.weight'], weights['0.bias']))
            x = F.relu(F.linear(x, weights['3.weight'], weights['3.bias']))
            x = F.linear(x, weights['6.weight'], weights['6.bias']).squeeze(-1)
            scores.append(torch.sigmoid(x).cpu().numpy())
    return np.concatenate(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=training.RUN)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    torch.set_num_threads(4)
    p = training.check(run)
    read, sha = training.zero.read, training.zero.sha
    fits, results = read(run / 'fit_complete.json'), read(run / 'metrics.json')
    assert fits['plan_sha256'] == results['plan_sha256'] == sha(run / 'plan.json')
    assert results['predictions_sha256'] == sha(run / 'test_predictions.csv')
    assert results['fit_sha256'] == sha(run / 'fit_complete.json')
    assert not fits['backbone_updated'] and not fits['selection_test_labels_used']
    data = training.load_csv(run / 'train_valid.csv')
    test = training.load_csv(run / 'test.csv')
    partitions = {name: [r for r in data if r['partition'] == name] for name in ('train', 'valid')}
    for left, right in ((partitions['train'], partitions['valid']), (data, test)):
        assert not ({r['peptide'] for r in left} & {r['peptide'] for r in right})
        assert not ({training.receptor(r) for r in left} & {training.receptor(r) for r in right})
    assert Counter(r['label'] for r in partitions['train']) == {'1': 25241, '0': 25241}
    assert Counter(r['label'] for r in partitions['valid']) == {'1': 5984, '0': 5984}
    author = training.load_csv(training.RAW / 'iedb_positives_author.csv')
    known = {(r['CDR3a_extended'], r['CDR3b_extended'], r['Peptide'], r['HLA']) for r in author}
    with ZipFile(training.RAW / 'vdjdb-2025-02-21.zip') as z:
        name = next(n for n in z.namelist() if n.endswith('/vdjdb_full.txt'))
        for r in csv.DictReader(io.TextIOWrapper(z.open(name)), delimiter='\t'):
            if r['species'] == 'HomoSapiens' and r['mhc.class'] == 'MHCI':
                known.add((r['cdr3.alpha'], r['cdr3.beta'], r['antigen.epitope'], r['mhc.a']))
    sources = {n: training.load_csv(training.RAW / n) for n in ('iedb_positives.csv', 'vdjdb_positives.csv')}
    by_id = {r['row_id']: r for r in data}
    positives, negatives, anchor_corrections = 0, 0, 0
    for r in data:
        if r['label'] == '0':
            assert training.known_key(r) not in known
            positive = by_id[r['row_id'].removesuffix(':negative')]
            assert positive['label'] == '1' and positive['peptide'] != r['peptide']
            assert all(r[k] == positive[k] for k in ('alpha', 'beta', 'cdr3a', 'cdr3b', 'hla', 'mhc', 'partition'))
            negatives += 1
            continue
        assert training.known_key(r) in known
        filename, index = r['row_id'].split(':')
        original = sources[filename][int(index)]
        for c, name in [('a', 'alpha'), ('b', 'beta')]:
            expected = original['TCR' + c]
            if filename == 'vdjdb_positives.csv':
                original_cdr3 = original['CDR3' + c]
                extended = original['CDR3' + c + '_extended']
                assert r['cdr3' + c] == original_cdr3
                if extended == 'C' + original_cdr3 + 'F' and expected.count(extended) == 1:
                    left, right = expected.split(extended)
                    expected = left + original_cdr3 + right
                    anchor_corrections += 1
            else:
                assert r['cdr3' + c] == original['CDR3' + c + '_extended']
            assert r[name] == expected and r['cdr3' + c] in r[name]
        assert r['peptide'] == original['Peptide'] and r['hla'] == original['HLA']
        positives += 1
    assert positives == negatives
    keys = [(r['alpha'], r['beta'], r['peptide'], r['hla']) for r in data]
    assert len(keys) == len(set(keys))
    original_test = training.zero.rows()
    for i, (r, original) in enumerate(zip(test, original_test)):
        assert r['row_id'] == str(i) and r['label'] == original['label']
        assert r['alpha'] == original['tcra_trimmed'] and r['beta'] == original['tcrb_trimmed']
        assert r['peptide'] == original['peptide'] and r['mhc'] == original['hla_sequence']
    x = np.load(run / 'train_features.npy', mmap_mode='r')
    test_features = np.load(run / 'test_features.npy', mmap_mode='r')
    for part in ('train', 'test'):
        assert read(run / (part + '_features.json'))['sha256'] == sha(run / (part + '_features.npy'))
    mask = np.array([r['partition'] == 'valid' for r in data])
    train_x = np.array(x[~mask], dtype=np.float64)
    mean, std = train_x.mean(0).astype(np.float32), np.maximum(train_x.std(0).astype(np.float32), np.float32(1e-6))
    del train_x
    predictions = training.load_csv(run / 'test_predictions.csv')
    assert len(predictions) == len(test) == 10000
    for i, (pred, row) in enumerate(zip(predictions, test)):
        assert int(pred['row_index']) == i
        assert all(pred[k] == row[k] for k in ('hla', 'peptide', 'label'))
    y = np.array([int(r['label']) for r in test])
    groups = np.array([r['hla'] + '|' + r['peptide'] for r in test])
    replay_errors, cuda_replay_errors, full_precision_errors, independent_scores = [], [], [], []
    if not torch.cuda.is_available():
        raise RuntimeError('One CUDA device is required to qualify the saved TF32 arithmetic')
    for seed in p['head']['seeds']:
        path = run / ('head_seed' + str(seed) + '.pt')
        assert sha(path) == fits['seeds'][str(seed)]['head_sha256']
        packet = torch.load(path, map_location='cpu', weights_only=False)
        head = packet['head']
        assert np.array_equal(head['feature_mean'], mean) and np.array_equal(head['feature_std'], std)
        assert packet['feature_sha256'] == read(run / 'train_features.json')['sha256']
        valid = forward(head, x[mask])
        saved_valid = np.load(run / ('validation_seed' + str(seed) + '.npy'))
        replay_errors.append(float(np.max(np.abs(valid - saved_valid))))
        values = forward(head, test_features)
        saved = np.array([float(r['seed' + str(seed)]) for r in predictions])
        replay_errors.append(float(np.max(np.abs(values - saved))))
        # Reproduce the actual default CUDA high/TF32 path, then show that
        # independent CUDA full-FP32 agrees with CPU. The CPU-vs-TF32 delta
        # is reported, not hidden by replacing predictions or fitted weights.
        for features_, cpu_, saved_ in ((x[mask], valid, saved_valid), (test_features, values, saved)):
            torch.set_float32_matmul_precision('high')
            cuda = forward(head, features_, 'cuda')
            cuda_replay_errors.append(float(np.max(np.abs(cuda - saved_))))
            torch.set_float32_matmul_precision('highest')
            full = forward(head, features_, 'cuda')
            full_precision_errors.append(float(np.max(np.abs(full - cpu_))))
        torch.set_float32_matmul_precision('high')
        independent_scores.append(saved)
    assert max(cuda_replay_errors) < 2e-6
    assert max(full_precision_errors) < 2e-6
    assert max(replay_errors) < 1e-3
    scores = np.mean(independent_scores, axis=0)
    stored_ensemble = np.array([float(r['ensemble']) for r in predictions])
    assert np.max(np.abs(scores - stored_ensemble)) < 1e-12
    metric_errors, pmhc = [], []
    for group in sorted(set(groups)):
        selected = groups == group
        values = manual_metrics(y[selected], scores[selected])
        for key, value in values.items():
            metric_errors.append(abs(value - results['ensemble']['per_epitope'][group][key]))
        pmhc.append(dict(pmhc=group, n=int(selected.sum()), positive=int(y[selected].sum()), **values))
    assert max(metric_errors) < 1e-12
    with (run / 'per_pmhc.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pmhc[0]))
        writer.writeheader()
        writer.writerows(pmhc)
    packet = dict(status='passed', verified_utc=datetime.now(timezone.utc).isoformat(),
        verifier=str(Path(__file__).resolve()), verifier_sha256=sha(__file__),
        plan_sha256=sha(run / 'plan.json'), metrics_sha256=sha(run / 'metrics.json'),
        predictions_sha256=sha(run / 'test_predictions.csv'), fit_sha256=sha(run / 'fit_complete.json'),
        primary_source_corroboration=True, all_positive_lineage_checked=True, positive_records=positives,
        negative_records=negatives, artificial_anchor_corrections_on_retained_chains=anchor_corrections,
        exact_train_validation_test_peptide_and_paired_CDR3_disjoint=True,
        test_single_chain_CDR3_overlap_unique={
            chain: len({r[chain] for r in data} & {r[chain] for r in test})
            for chain in ('cdr3a', 'cdr3b')},
        no_known_positive_used_as_synthetic_negative=True, unique_model_visible_training_inputs=True,
        feature_normalization_train_only=True, independent_cpu_head_replay_max_abs=max(replay_errors),
        cuda_high_tf32_replay_max_abs=max(cuda_replay_errors),
        cuda_full_fp32_vs_cpu_max_abs=max(full_precision_errors),
        numerical_qualification='saved CUDA high/TF32 predictions reproduced; full FP32 CUDA/CPU matched; original predictions unchanged',
        manual_partial_AUC_AP_max_abs=max(metric_errors), all_test_rows_original_and_aligned=True,
        base_checkpoint_unchanged=True,
        limitations=results['limitations'])
    training.zero.write(run / 'verification.json', packet)
    print(json.dumps(dict(status='passed', cpu_vs_saved_tf32=max(replay_errors),
        cuda_tf32_replay=max(cuda_replay_errors), full_fp32_cross_device=max(full_precision_errors),
        metric_max_abs=max(metric_errors))), flush=True)


if __name__ == '__main__':
    main()
