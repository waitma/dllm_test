"""Compare retained CE/AUROC students and fold validation calibration into tokens.

Activate pllm, then use protenix_abtcr/bin/python SCRIPT --run ABS with
CUDA_VISIBLE_DEVICES=. Wait for the named CPU checkpoint observer, then use
full eight-block inference on original validation rows. Five-fold cross-fitted
calibration is a confidence diagnostic; checkpoint selection already saw this
validation set, so this is not independent benchmark testing.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch

from downstream.v8_binding_calibration import fit_positive_affine,calibrated_packet
from downstream.v8_binding_student import BindingStudent
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import observe_v8_binding_checkpoints as observer
from scripts.downstream import run_v8_binding_ablation as original


def analyze(root):
    out=root/'rank_calibration_cpu';out.mkdir(parents=True,exist_ok=True)
    report=original.read(root/'rank_observer_cpu/observations.json')
    assert report['status']=='complete'
    record=report['fits']['cpu_block_pilot/balanced_raw']
    model,identity=original.load(original.REFERENCE/'checkpoint','cpu')
    data=controls.case_data(model,identity,'t1-others_cdr3b')
    pairs=[data['pairs'][int(i)] for i in data['case']['indices']['valid']]
    labels=data['labels']['valid'];results={}
    for strategy in ('ce_reference','valid_auroc'):
        source=root/'rank_observer_cpu/cpu_block_pilot/balanced_raw'/strategy
        receipt=original.read(source/'metrics.json')
        source_sha=original.sha(source/'best.pt');assert source_sha==receipt['best_sha256']
        packet=torch.load(source/'best.pt',map_location='cpu',weights_only=False)
        original.write(out/'status.json',dict(status='full_forward_validation',pid=os.getpid(),strategy=strategy,updated_utc=original.now()))
        student=BindingStudent.from_fit(source,model=model,identity=identity)
        margins=student.predict_pairs(data['protocol'],pairs,batch_size=16)
        raw=controls.metrics(labels,margins)
        assert abs(raw['auroc']-packet['best']['valid']['auroc'])<.01,'CPU snapshot replay mismatch'
        calibration=fit_positive_affine(margins,labels)
        calibrated=calibrated_packet(packet,calibration,dict(partition='original fold1 validation',
            validation_membership_sha256=data['fingerprint']['membership']['valid'],
            source_best_sha256=source_sha,source_sha256=original.sha(__file__),
            scope='Probability calibration only; positive slope preserves ranking, not a new independent test'))
        folder=out/strategy;folder.mkdir(parents=True,exist_ok=True)
        controls.save_torch(folder/'best.pt',calibrated)
        metrics=dict(status='complete',binding=calibrated['binding'],inference_has_mlp=False,
                     best_sha256=original.sha(folder/'best.pt'),checkpoint_export_only=True)
        original.write(folder/'metrics.json',metrics)
        restored=BindingStudent.from_fit(folder,model=model,identity=identity)
        calibrated_margins=restored.predict_pairs(data['protocol'],pairs,batch_size=16)
        expected=calibration['a']*margins.astype(np.float64)+calibration['b']
        export_error=float(np.max(np.abs(expected-calibrated_margins)))
        assert export_error<2e-4+calibration['a']*1e-4,export_error
        assert sum(p.numel() for p in restored.head.parameters())==1538
        full_calibrated=controls.metrics(labels,calibrated_margins)
        crossfit=np.empty(len(labels),dtype=np.float64);folds=[]
        for fold,(train,valid) in enumerate(StratifiedKFold(5,shuffle=True,random_state=503).split(margins,labels),1):
            fitted=fit_positive_affine(margins[train],labels[train]);crossfit[valid]=fitted['a']*margins[valid]+fitted['b']
            folds.append(dict(fold=fold,fit_n=len(train),evaluate_n=len(valid),parameters=fitted))
        crossfit_scores=controls.metrics(labels,crossfit)
        np.savez(folder/'validation_predictions.npz',margin=margins,calibrated_margin=calibrated_margins,
                 cross_fitted_calibrated_margin=crossfit,label=labels,source_row=data['case']['source_rows']['valid'])
        row=dict(source_epoch=packet['best']['epoch'],source_best_sha256=source_sha,raw_valid=raw,
                 calibrated_valid=full_calibrated,parameters=calibration,export_max_abs=export_error,
                 cross_fitted_confidence={k:crossfit_scores[k] for k in ('ce','brier','mean_binding_probability')},
                 crossfit_folds=folds,head_parameters=1538,inference_has_mlp=False,
                 predictions_sha256=original.sha(folder/'validation_predictions.npz'))
        metrics.update(validation_analysis=row);original.write(folder/'metrics.json',metrics)
        results[strategy]=row
        original.write(out/'summary.json',dict(status='running',strategies=results,updated_utc=original.now()))
        print('RANK CALIBRATION',strategy,'epoch',row['source_epoch'],'AUROC',raw['auroc'],
              'raw CE',raw['ce'],'crossfit CE',crossfit_scores['ce'],flush=True)
    summary=dict(status='complete',strategies=results,observer_coverage=record,
                 model_sha256=identity['model_sha256'],source_sha256=original.sha(__file__),
                 calibration_source_sha256=original.sha(ROOT/'downstream/v8_binding_calibration.py'),
                 scope='Single original fold1 validation; checkpoint selection and calibration use validation, no test scoring',
                 limitations='Cross-fitting isolates calibration fitting only; checkpoint selection already used all validation rows. New folds/seeds and benchmark tests remain required.',
                 completed_utc=original.now())
    original.write(out/'summary.json',summary)
    original.write(out/'status.json',dict(status='complete',updated_utc=original.now()))


def run(root):
    out=root/'rank_calibration_cpu';out.mkdir(parents=True,exist_ok=True)
    receipt=original.read(root/'rank_observer_cpu/launch_receipt.json')
    sources={str(p):original.sha(p) for p in (Path(__file__),ROOT/'downstream/v8_binding_calibration.py',
             ROOT/'downstream/v8_binding_student.py',Path(controls.__file__),Path(observer.__file__))}
    manifest=dict(sources=sources,parent_observer=receipt,scope='CPU validation-only checkpoint/calibration comparison')
    if (out/'manifest.json').exists():assert original.read(out/'manifest.json')==manifest
    else:original.write(out/'manifest.json',manifest)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'summary.json').exists() and original.read(out/'summary.json').get('status')=='complete':
            assert original.read(out/'summary.json')['source_sha256']==original.sha(__file__)
            return
        while True:
            status=original.read(root/'rank_observer_cpu/status.json')
            if status['status']=='complete':break
            if status['status'] in ('failed','parent_exited_before_completion') or not observer.live(receipt,'observe_v8_binding_checkpoints.py'):
                raise RuntimeError('Named CPU checkpoint observer exited before completion')
            original.write(out/'status.json',dict(status='waiting_for_cpu_observer',pid=os.getpid(),observer_pid=receipt['pid'],updated_utc=original.now()))
            time.sleep(20)
        assert all(original.sha(p)==sha for p,sha in sources.items()),'Calibration analysis source changed while queued'
        analyze(root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    torch.set_num_threads(4)
    assert not torch.cuda.is_available(),'Set CUDA_VISIBLE_DEVICES= for this CPU analysis'
    try:run(args.run)
    except Exception:
        original.write(args.run/'rank_calibration_cpu/status.json',dict(status='failed',error=traceback.format_exc(),updated_utc=original.now()))
        raise


if __name__=='__main__':
    main()
