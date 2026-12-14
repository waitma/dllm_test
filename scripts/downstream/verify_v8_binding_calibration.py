"""Check two-token affine export using a real trained last-block snapshot.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --run ABS with
CUDA_VISIBLE_DEVICES=. Atomically copy the running CPU pilot's CE snapshot,
score four original training rows, and verify a known positive affine transform
through full-backbone inference. This is an engineering gate, not performance.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from downstream.v8_binding_calibration import calibrated_packet
from downstream.v8_binding_student import BindingStudent
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import observe_v8_binding_checkpoints as observer
from scripts.downstream import run_v8_binding_ablation as original


def write_packet(folder,packet):
    folder.mkdir(parents=True,exist_ok=True)
    controls.save_torch(folder/'best.pt',packet)
    original.write(folder/'metrics.json',dict(status='complete',binding=packet['binding'],
                   inference_has_mlp=False,best_sha256=original.sha(folder/'best.pt'),engineering_only=True))


def check(root):
    source,source_sha,_=observer.read_atomic(root/'cpu_block_pilot/balanced_raw/last.pt')
    binding=copy.deepcopy(source['binding']);binding['data']['engineering_only']=True
    packet=dict(binding=binding,state=source['best_state'],best=source['best'],token_ids=[47,39],
                inference_kind='two vocabulary rows without MLP')
    out=root/'rank_calibration_cpu/engineering';write_packet(out/'original',packet)
    model,identity=original.load(original.REFERENCE/'checkpoint','cpu')
    assert source['binding']['data']['model_sha256']==identity['model_sha256']
    data=controls.case_data(model,identity,'t1-others_cdr3b')
    chosen=np.r_[np.flatnonzero(data['labels']['train']==0)[:2],np.flatnonzero(data['labels']['train']==1)[:2]]
    pairs=[data['pairs'][int(i)] for i in data['case']['indices']['train'][chosen]]
    student=BindingStudent.from_fit(out/'original',model=model,identity=identity,allow_engineering=True)
    raw=student.predict_pairs(data['protocol'],pairs,batch_size=4)
    calibrated=calibrated_packet(packet,dict(a=.3,b=-.2),dict(scope='Known affine engineering transform, four original train rows'))
    write_packet(out/'calibrated',calibrated)
    restored=BindingStudent.from_fit(out/'calibrated',model=model,identity=identity,allow_engineering=True)
    actual=restored.predict_pairs(data['protocol'],pairs,batch_size=4)
    error=float(np.max(np.abs(actual-(.3*raw-.2))))
    assert error<1e-4,error
    assert sum(p.numel() for p in restored.head.parameters())==1538
    assert all(torch.equal(packet['state']['block'][k],v) for k,v in calibrated['state']['block'].items())
    report=dict(status='passed',source_sha256=original.sha(__file__),calibration_source_sha256=original.sha(ROOT/'downstream/v8_binding_calibration.py'),
                source_training_epoch=source['best']['epoch'],source_last_sha256=source_sha,
                full_eight_block_export_max_abs=error,head_parameters=1538,inference_has_mlp=False,
                last_block_unchanged_by_calibration=True,formal_test_rows_scored=0,
                scope='Known affine transform on four train rows with real trained last-block weights; engineering only',checked_utc=original.now())
    original.write(root/'rank_calibration_cpu/engineering_check.json',report)
    print(report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    torch.set_num_threads(4)
    assert not torch.cuda.is_available(),'Set CUDA_VISIBLE_DEVICES= for the CPU gate'
    check(args.run)


if __name__=='__main__':
    main()
