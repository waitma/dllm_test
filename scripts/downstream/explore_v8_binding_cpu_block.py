"""Run a real CPU last-block/two-token pilot while GPU experiments are queued.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --run ABS --threads 8
with CUDA_VISIBLE_DEVICES=. Original others-CDR3beta fold1 train/valid only;
all eight blocks use FP32. The frozen seven-block prefix is cached on CPU, and
only the final block plus two vocabulary rows are updated. No pretraining or
benchmark test scoring occurs. Optimizer/RNG resume is inherited from the pilot.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from downstream.v8_binding_student import BindingStudent
from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original


def run(root,threads):
    out=root/'cpu_block_pilot';out.mkdir(parents=True,exist_ok=True)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model,identity=original.load(original.REFERENCE/'checkpoint','cpu')
        initial=original.model_state(model)
        data=controls.case_data(model,identity,'t1-others_cdr3b')
        config=blocks.configuration('balanced_raw')|dict(max_epochs=30,patience=5,micro_batch=32)
        sources={str(p):original.sha(p) for p in (Path(__file__),Path(blocks.__file__),Path(controls.__file__),
                    ROOT/'downstream/v8_binding_student.py')}
        plan=dict(task='t1-others_cdr3b',fold=1,config=config,identity=identity,threads=threads,sources=sources,
                  data=data['fingerprint'],precision='CPU FP32 all eight blocks, head, loss; FP32 prefix cache on CPU',
                  scope='Full original train6141/valid683; LR pilot, single fold/seed, no benchmark test scoring',
                  budget_note='30 epochs/patience5, distinct from 60/10 GPU matrix; not a precision-only ablation')
        if (out/'plan.json').exists():
            assert original.read(out/'plan.json')==plan,'Frozen CPU pilot plan changed'
        else:
            original.write(out/'plan.json',plan)
        original.write(out/'status.json',dict(status='extracting_frozen_prefix',pid=os.getpid(),updated_utc=original.now()))
        payload,cache_meta=blocks.make_cache(model,identity,data,out/'features','cpu')
        del data['tokens'],data['query_hidden']
        assert all(original.sha(p)==sha for p,sha in sources.items())
        original.write(out/'status.json',dict(status='training',pid=os.getpid(),updated_utc=original.now()))
        result=blocks.train_student(model,initial,payload,cache_meta,data,config,out/'balanced_raw',{})
        assert not result['inference_has_mlp'] and result['frozen_parameters_verified']
        del payload
        original.write(out/'status.json',dict(status='full_forward_validation',pid=os.getpid(),updated_utc=original.now()))
        student=BindingStudent.from_fit(out/'balanced_raw',model=model,identity=identity)
        pairs=[data['pairs'][int(i)] for i in data['case']['indices']['valid']]
        margins=student.predict_pairs(data['protocol'],pairs,batch_size=16)
        np.savez(out/'full_forward_validation.npz',margin=margins,label=data['labels']['valid'],
                 source_row=data['case']['source_rows']['valid'])
        saved=np.load(out/'balanced_raw/train_valid_predictions.npz')
        error=float(np.max(np.abs(margins-saved['valid_margin'])))
        assert error<1e-4,error
        summary=dict(status='complete',plan_sha256=original.sha(out/'plan.json'),full_valid=controls.metrics(data['labels']['valid'],margins),
                     cached_valid=result['scores']['valid'],full_vs_cached_max_abs=error,
                     best_epoch=result['best']['epoch'],best_sha256=result['best_sha256'],
                     inference_has_mlp=False,only_last_block_and_two_rows_updated=True,
                     predictions_sha256=original.sha(out/'full_forward_validation.npz'),completed_utc=original.now())
        original.write(out/'summary.json',summary)
        original.write(out/'status.json',dict(status='complete',updated_utc=original.now()))
        print('CPU BLOCK PILOT COMPLETE',summary,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=8)
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    if args.threads<1:parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    assert not torch.cuda.is_available(),'Set CUDA_VISIBLE_DEVICES= for the CPU pilot'
    run(args.run,args.threads)


if __name__=='__main__':
    main()
