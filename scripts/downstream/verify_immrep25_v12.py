"""Independently verify IMMREP25 predictions and their partial-AUC arithmetic.

Activate pllm, then protenix_abtcr/bin/python -B THIS_FILE --run ABS_RUN.
Uses saved predictions only; no fitting, model updates or GPU execution.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

DEFAULT = Path('/project_c20250601/251105016/project/dllm_test/output/immrep25_v12_82688_zeroshot_20261115')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def manual_metrics(y, scores):
    """Group tied scores, integrate ROC, and apply McClish standardization."""
    order = np.argsort(-scores, kind='stable')
    y, scores = y[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    tp = np.cumsum(y)[ends].astype(float)
    fp = (ends + 1) - tp
    tpr, fpr = np.r_[0., tp / y.sum()], np.r_[0., fp / (len(y) - y.sum())]
    cut = .1
    stop = np.searchsorted(fpr, cut, side='right')
    x = np.r_[fpr[:stop], cut]
    z = np.r_[tpr[:stop], np.interp(cut, fpr[stop-1:stop+1], tpr[stop-1:stop+1])]
    area = np.trapezoid(z, x)
    p_auc = .5 * (1. + (area - .5 * cut**2) / (cut - .5 * cut**2))
    ap = np.sum(np.diff(np.r_[0., tp / y.sum()]) * tp / (ends + 1))
    return dict(auc01=float(p_auc), auroc=float(np.trapezoid(tpr, fpr)), auprc=float(ap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    plan, result = read(run / 'plan.json'), read(run / 'metrics.json')
    receipt = read(run / 'prediction_receipt.json')
    if sha(plan['script']) != plan['script_sha256'] or sha(plan['data']) != plan['data_sha256']:
        raise ValueError('Bound data or runner changed')
    for value in (receipt, result):
        if value['plan_sha256'] != sha(run / 'plan.json') or value['predictions_sha256'] != sha(run / 'predictions.csv'):
            raise ValueError('Prediction/plan identity mismatch')
    for name, expected in plan['inference_files'].items():
        if sha(Path(plan['checkpoint']) / name) != expected:
            raise ValueError('Input checkpoint changed')
    source_audit = read(run / 'training_source_audit.json')
    for file in source_audit['files'].values():
        if sha(file['path']) != file['sha256']:
            raise ValueError('Bound inference source changed')
    with Path(plan['data']).open() as handle:
        data = list(csv.DictReader(handle, delimiter='\t'))
    predictions = list(csv.DictReader((run / 'predictions.csv').open()))
    if len(data) != len(predictions) or len(data) != 10000:
        raise ValueError('Incomplete row coverage')
    for i, (row, pred) in enumerate(zip(data, predictions)):
        if int(pred['row_index']) != i or (row['hla'], row['peptide']) != (pred['hla'], pred['peptide']):
            raise ValueError('Misaligned prediction')
    y = np.array([int(row['label']) for row in data])
    scores = np.array([float(pred['margin']) for pred in predictions])
    groups = np.array([row['hla'] + '|' + row['peptide'] for row in data])
    assert np.isfinite(scores).all()
    per_group, errors = [], []
    for group in sorted(set(groups)):
        mask = groups == group
        values = manual_metrics(y[mask], scores[mask])
        stored = result['metrics']['per_epitope'][group]
        errors.extend(abs(values[key] - stored[key]) for key in values)
        hla, peptide = group.split('|')
        per_group.append(dict(hla=hla, peptide=peptide, n=int(mask.sum()), positive=int(y[mask].sum()), **values))
    for key in ('auc01', 'auroc', 'auprc'):
        expected = np.mean([row[key] for row in per_group])
        errors.append(abs(expected - result['metrics']['macro_' + key]))
    if max(errors) > 1e-12:
        raise ValueError('Manual metric integration differs: ' + str(max(errors)))
    controls = [manual_metrics(y, np.zeros(len(y))), manual_metrics(y, y.astype(float))]
    assert abs(controls[0]['auc01'] - .5) < 1e-12 and abs(controls[1]['auc01'] - 1.) < 1e-12
    with (run / 'per_pmhc.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_group[0]))
        writer.writeheader()
        writer.writerows(per_group)
    exposure = read(run / 'pretraining_exposure.json')
    assert exposure['status'] == 'complete' and len(exposure['shards']) == 260
    assert exposure['index_sha256'] == plan['pretraining_index_sha256']
    cuda = read(run / 'cuda_checks.json')
    assert cuda['status'] == 'passed' and cuda['label_invariant_features_and_scores']
    packet = dict(status='passed', verified_utc=datetime.now(timezone.utc).isoformat(),
        verifier=str(Path(__file__).resolve()), verifier_sha256=sha(__file__),
        plan_sha256=sha(run / 'plan.json'), metrics_sha256=sha(run / 'metrics.json'),
        predictions_sha256=sha(run / 'predictions.csv'), exposure_sha256=sha(run / 'pretraining_exposure.json'),
        per_pmhc_sha256=sha(run / 'per_pmhc.csv'), all_10000_rows_aligned=True,
        manual_roc_tie_grouping_and_partial_integration=True, manual_ap=True,
        metric_max_abs_error=max(errors), metric_control_checks=True,
        unchanged_checkpoint_and_inference_source=True, exact_peptide_exposure=exposure['splits'],
        full_public_release_not_official_private_leaderboard=True,
        limitations=['zero-shot native relation scoring only; no supervised probe or fine-tuning',
                     'no receptor-only or approximate sequence exposure audit'])
    (run / 'verification.json').write_text(json.dumps(packet, indent=2) + '\n')
    print(json.dumps(dict(status='passed', manual_metric_max_abs_error=max(errors))), flush=True)


if __name__ == '__main__':
    main()
