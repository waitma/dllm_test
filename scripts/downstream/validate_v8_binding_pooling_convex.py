"""Wait for fresh FP32 pooling features, then fit converged two-token controls.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --run ABS with
CUDA_VISIBLE_DEVICES=. This CPU-only worker waits for the specifically recorded
feature extractor and uses its original train/valid membership, never test rows.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys
import time

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts.downstream import explore_v8_binding_convex as convex
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original


def live(receipt):
    path=Path(f"/proc/{receipt['pid']}")
    try:
        fields=(path/'stat').read_text().rsplit(')',1)[1].split()
        return (fields[0]!='Z' and fields[19]==receipt['start_ticks'] and
                'explore_v8_binding_cpu_pooling.py' in (path/'cmdline').read_bytes().decode())
    except (FileNotFoundError,ProcessLookupError):
        return False


def run(root):
    source=root/'cpu_pooling';out=root/'cpu_pooling_convex';out.mkdir(parents=True,exist_ok=True)
    receipt=original.read(source/'launch_receipt.json')
    with (out/'worker.lock').open('a') as lock,threadpool_limits(limits=4):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (source/'features.json').exists():
            if not live(receipt):
                raise RuntimeError('Recorded FP32 feature extractor exited before publishing features')
            original.write(out/'status.json',dict(status='waiting_for_features',pid=os.getpid(),
                           extractor_pid=receipt['pid'],updated_utc=original.now()))
            time.sleep(20)
        feature_receipt=original.read(source/'features.json')
        assert original.sha(source/'features.npy')==feature_receipt['sha256']
        values=np.load(source/'features.npy',mmap_mode='r')
        assert list(values.shape)==feature_receipt['shape']
        model,identity=original.load(original.REFERENCE/'checkpoint','cpu')
        data=controls.case_data(model,identity,'t1-others_cdr3b')
        assert data['fingerprint']==feature_receipt['binding']['data']
        assert identity==feature_receipt['binding']['model']
        results={}
        for index,pool in enumerate(('mask','mean')):
            original.write(out/'status.json',dict(status='fitting',pid=os.getpid(),pool=pool,updated_utc=original.now()))
            x={p:np.array(values[data['rows'][p],index],copy=True) for p in data['rows']}
            results[pool]=convex.fit_case(x,data['labels'],dict(data=data['fingerprint'],pool=pool,
                feature_sha256=feature_receipt['sha256'],source_sha256=original.sha(__file__),
                precision='Same-forward CPU FP32 eight-block states, FP64 convex fit'),out/pool)
        report=dict(status='complete',tasks=results,scope='One track fold1 train/valid, same FP32 states, no test scoring',
                    feature_receipt_sha256=original.sha(source/'features.json'),completed_utc=original.now())
        original.write(out/'summary.json',report)
        original.write(out/'status.json',dict(status='complete',updated_utc=original.now()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    torch.set_num_threads(4)
    assert not torch.cuda.is_available(),'Set CUDA_VISIBLE_DEVICES= for CPU-only controls'
    run(args.run)


if __name__=='__main__':
    main()
