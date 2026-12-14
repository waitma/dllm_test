"""Fit converged linear binding controls and export their two-token weights.

Activate pllm, then use protenix_abtcr/bin/python SCRIPT --run ABS with
CUDA_VISIBLE_DEVICES=. Only original fold-1 train/valid rows are used. Unlike
the earlier single-C L-BFGS probes, this uses Newton-Cholesky, a declared L2
grid, explicit convergence receipts, and independently reloaded token logits.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
import warnings

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F

from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original

STRENGTHS = (1e-5, 1e-4, 1e-3, .01, .1, 1., 10., 100.)


def fit_case(x, y, binding, folder):
    """Select L2 only on validation CE; store all grid outcomes and token export."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(binding=binding, C_grid=STRENGTHS, source_sha256=original.sha(__file__),
                    solver='newton-cholesky', max_iter=200, tol=1e-9,
                    selection='Minimum valid CE among converged fits; no test scoring')
    manifest = json.loads(json.dumps(manifest))
    if (folder/'summary.json').exists():
        saved = original.read(folder/'summary.json')
        assert saved['manifest'] == manifest
        assert original.sha(folder/'two_token_head.pt') == saved['head_sha256']
        return saved
    original.write(folder/'manifest.json', manifest)
    mean = x['train'].mean(0, dtype=np.float64)
    std = x['train'].std(0, dtype=np.float64).clip(1e-6)
    scaled = {p: np.ascontiguousarray((v.astype(np.float64)-mean)/std) for p,v in x.items()}
    candidates, models = [], []
    for strength in STRENGTHS:
        clf = LogisticRegression(C=strength, solver='newton-cholesky', max_iter=200,
                                 tol=1e-9, fit_intercept=True)
        started = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            clf.fit(scaled['train'], y['train'])
        assert np.array_equal(clf.classes_, [0,1])
        margins = {p: clf.decision_function(v) for p,v in scaled.items()}
        # sklearn's binary L2 objective is summed CE + ||w||²/(2*C).
        residual = expit(margins['train'])-y['train']
        grad = np.r_[scaled['train'].T@residual + clf.coef_[0]/strength, residual.sum()]/len(residual)
        bad = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        converged = not bad and int(clf.n_iter_[0]) < 200 and np.max(np.abs(grad)) < 1e-6
        row = dict(C=strength, iterations=int(clf.n_iter_[0]), converged=bool(converged),
                   objective_gradient_max_abs=float(np.max(np.abs(grad))),
                   warnings=[str(w.message) for w in caught],
                   scores={p: controls.metrics(y[p], m) for p,m in margins.items()},
                   elapsed_seconds=time.monotonic()-started)
        candidates.append(row); models.append(clf)
        original.write(folder/'grid_progress.json', dict(manifest=manifest, candidates=candidates))
        print('CONVEX',folder.name,strength,'converged',converged,'valid',row['scores']['valid'],flush=True)
    eligible = [i for i,v in enumerate(candidates) if v['converged']]
    if not eligible:
        raise RuntimeError('No linear fit passed the convergence gate')
    selected = min(eligible, key=lambda i: (candidates[i]['scores']['valid']['ce'], candidates[i]['C']))
    clf = models[selected]
    # A centered two-row vocabulary head represents the same binary function.
    direction = torch.from_numpy(clf.coef_[0].copy())
    offset = torch.tensor(float(clf.intercept_[0]), dtype=torch.float64)
    state = dict(mean=torch.from_numpy(mean), std=torch.from_numpy(std),
                 weight=torch.stack([-direction/2,direction/2]), bias=torch.stack([-offset/2,offset/2]))
    controls.save_torch(folder/'two_token_head.pt', dict(state_dict=state, manifest=manifest,
                        selected_C=STRENGTHS[selected], token_ids=[47,39], inference_has_mlp=False))
    reloaded = torch.load(folder/'two_token_head.pt', map_location='cpu', weights_only=False)['state_dict']
    errors, predictions = {}, {}
    for part, values in x.items():
        ref = clf.decision_function(scaled[part])
        z = F.linear((torch.from_numpy(values).double()-reloaded['mean'])/reloaded['std'],
                     reloaded['weight'], reloaded['bias'])
        margin = (z[:,1]-z[:,0]).numpy()
        error = float(np.max(np.abs(margin-ref)))
        assert error < 1e-9, error
        f = {k:v.float() for k,v in reloaded.items()}
        z32 = F.linear((torch.from_numpy(values).float()-f['mean'])/f['std'], f['weight'],f['bias'])
        m32 = (z32[:,1]-z32[:,0]).numpy()
        assert np.isfinite(m32).all()
        errors[part] = dict(fp64_max_abs=error, fp32_max_abs=float(np.max(np.abs(m32-ref))),
                            fp32_scores=controls.metrics(y[part],m32))
        predictions[part+'_margin'] = ref;predictions[part+'_label'] = y[part]
    np.savez(folder/'train_valid_predictions.npz', **predictions)
    summary = dict(status='complete', manifest=manifest, candidates=candidates, selected=candidates[selected],
                   token_export_errors=errors, inference_has_mlp=False,
                   head_sha256=original.sha(folder/'two_token_head.pt'),
                   predictions_sha256=original.sha(folder/'train_valid_predictions.npz'),completed_utc=original.now())
    original.write(folder/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args=parser.parse_args()
    if not args.run.is_absolute(): parser.error('--run must be absolute')
    torch.set_num_threads(4)
    assert not torch.cuda.is_available(), 'Set CUDA_VISIBLE_DEVICES= for the CPU control'
    out=args.run/'cpu_convex';out.mkdir(parents=True,exist_ok=True)
    with (out/'worker.lock').open('a') as lock, threadpool_limits(limits=4):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model,identity=original.load(original.REFERENCE/'checkpoint','cpu')
        results={}
        for task in controls.PILOT_TASKS:
            data=controls.case_data(model,identity,task)
            x={p:data['query_hidden'][data['rows'][p]].numpy().copy() for p in data['rows']}
            results[task]=fit_case(x,data['labels'],dict(data=data['fingerprint'],
                precision='Original BF16 MASK hidden cache, FP64 convex fit'),out/task)
        original.write(out/'summary.json',dict(status='complete',tasks=results,
                       scope='Two tracks, original fold1 train/valid only, no test scoring',completed_utc=original.now()))


if __name__=='__main__':
    main()
