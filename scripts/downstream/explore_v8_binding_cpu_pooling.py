"""Compare MASK versus observed-mean token readouts using fresh CPU FP32 states.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --run ABS with
CUDA_VISIBLE_DEVICES=. Only original others-CDR3beta fold1 train/valid rows are
encoded and fitted. A resumable small feature cache stores final vectors only.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original


def extract(model,identity,data,out):
    binding=dict(data=data['fingerprint'],model=identity,precision='CPU FP32 all eight blocks',
                 source_sha256=original.sha(__file__),block_helper_sha256=original.sha(blocks.__file__),
                 control_helper_sha256=original.sha(controls.__file__))
    final=out/'features.npy';partial=out/'features.partial.npy'
    if final.exists():
        receipt=original.read(out/'features.json')
        assert receipt['binding']==binding and original.sha(final)==receipt['sha256']
        return np.load(final,mmap_mode='r'),receipt
    keys=data['ids'];shape=(len(keys),2,model.config.d_model)
    next_row=0
    if partial.exists():
        state=original.read(out/'extraction_state.json')
        assert state['binding']==binding and state['shape']==list(shape)
        next_row=state['next_row'];values=np.lib.format.open_memmap(partial,mode='r+')
    else:
        values=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=shape)
    observed=blocks.observed_mask(model,identity,data,keys)
    tokens=data['tokens'];started=time.monotonic()
    for start in range(next_row,len(keys),16):
        chosen=keys[start:start+16]
        batch={k:tokens[k][chosen].to(dtype=torch.bool if 'mask' in k else torch.long) for k in original.FEATURES}
        query=tokens['query_position'][chosen].long()
        with torch.inference_mode():
            _,hidden=model.denoise(**batch,output_hidden_states=True)
            values[start:start+len(chosen),0]=blocks.pool(hidden,batch,query,observed[start:start+len(chosen)],'mask').float().numpy()
            values[start:start+len(chosen),1]=blocks.pool(hidden,batch,query,observed[start:start+len(chosen)],'mean').float().numpy()
        values.flush()
        state=dict(status='extracting',pid=os.getpid(),binding=binding,shape=list(shape),
                   next_row=start+len(chosen),total_rows=len(keys),updated_utc=original.now())
        original.write(out/'extraction_state.json',state)
        if start%128==0:print('CPU POOL FEATURES',start+len(chosen),'/',len(keys),'seconds',round(time.monotonic()-started,1),flush=True)
    values.flush();del values
    partial.replace(final)
    receipt=dict(binding=binding,shape=list(shape),sha256=original.sha(final),completed_utc=original.now())
    original.write(out/'features.json',receipt)
    return np.load(final,mmap_mode='r'),receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    torch.set_num_threads(4)
    assert not torch.cuda.is_available(),'Use CUDA_VISIBLE_DEVICES= for this CPU-only control'
    out=args.run/'cpu_pooling';out.mkdir(parents=True,exist_ok=True)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model,identity=original.load(original.REFERENCE/'checkpoint','cpu')
        data=controls.case_data(model,identity,'t1-others_cdr3b')
        values,receipt=extract(model,identity,data,out)
        weights=model.backbone.transformer.ff_out.weight.detach()[original.token_ids(model)].clone()
        results={}
        configs=dict(token_reset=dict(kind='token',normalized=True,reset=True,bias=True),
                     mlp=dict(kind='mlp',normalized=True,weight_decay=1e-5))
        for index,pool in enumerate(('mask','mean')):
            x={p:torch.from_numpy(np.array(values[data['rows'][p],index],copy=True)) for p in ('train','valid')}
            results[pool]={}
            for name,cfg in configs.items():
                results[pool][name]=controls.fit_head(x,data['labels'],weights,
                    dict(head_lr=.001,batch_size=512,max_epochs=200,patience=15,**cfg),
                    out/pool/name,dict(**data['fingerprint'],features_sha256=receipt['sha256'],pool=pool))
        summary=dict(status='complete',tasks=results,scope='One track fold1 train/valid, same fresh CPU FP32 states, no test scoring',
                     feature_receipt_sha256=original.sha(out/'features.json'),completed_utc=original.now())
        original.write(out/'summary.json',summary)
        original.write(out/'extraction_state.json',dict(status='complete',updated_utc=original.now()))


if __name__=='__main__':main()
