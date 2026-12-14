"""Test last-block exclusion of synthetic MASK keys with frozen BERT weights.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --run ABS with
CUDA_VISIBLE_DEVICES=. Reuse the completed CPU pilot's immutable seven-block
prefix, exclude MASK keys inside receptor slots only in the eighth block, and
fit original train/valid readout controls. Relation MASK and actual residues are
preserved. No pretraining, block-weight update, or benchmark test scoring occurs.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys
import traceback

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original


def masked_block(model,prefix,features):
    """Change keys in the final block only, preserving every query and its slot."""
    bias=model._build_attention_biases(features['chain_ids'],features['position_ids'],features['attention_mask'])[('global',)]
    removed=features['attention_mask'].bool() & features['target_slot_mask'].bool() & features['input_ids'].eq(model.tokenizer.mask_token_id)
    if bias is None:
        bias=torch.zeros((len(prefix),1,prefix.shape[1],prefix.shape[1]),dtype=prefix.dtype,device=prefix.device)
    assert bias.is_floating_point()
    bias=bias.masked_fill(removed[:,None,None,:],float('-inf'))
    hidden=model.backbone.transformer.blocks[-1](prefix,bias,features['position_ids'])
    return model.backbone.transformer.ln_f(hidden)


def run(root):
    out=root/'mask_key_control';out.mkdir(parents=True,exist_ok=True)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model,identity=original.load(original.REFERENCE/'checkpoint','cpu')
        data=controls.case_data(model,identity,'t1-others_cdr3b')
        cache=root/'cpu_block_pilot/features';meta=original.read(cache/'prefix.json')
        assert meta['fingerprint']==data['fingerprint']
        assert original.sha(cache/'prefix.pt')==meta['sha256']
        saved=torch.load(cache/'prefix.pt',map_location='cpu',weights_only=True,mmap=True)
        model.eval().requires_grad_(False)
        before={n:v.detach().clone() for n,v in model.state_dict().items()}
        removed=saved['features']['attention_mask'].bool() & saved['features']['target_slot_mask'].bool() & saved['features']['input_ids'].eq(model.tokenizer.mask_token_id)
        assert not (removed & saved['observed']).any(),'Actual observed residues were excluded'
        assert not removed[torch.arange(len(removed)),saved['query']].any(),'Relation query was excluded'
        binding=dict(data=data['fingerprint'],prefix_sha256=meta['sha256'],source_sha256=original.sha(__file__),
                     protocol='Last-block keys: exclude attended receptor-slot MASK only; preserve relation query and real residues',
                     precision='CPU FP32; all BERT weights frozen')
        first={k:v[:4] for k,v in saved['features'].items()}
        with torch.no_grad():
            baseline=blocks.forward_block(model,saved['prefix'][:4],first)
            baseline_vector=blocks.pool(baseline,first,saved['query'][:4],saved['observed'][:4],'mask')
        baseline_error=float((baseline_vector-saved['mask'][:4]).abs().max())
        assert baseline_error<1e-4,baseline_error
        final=out/'vectors.npy';partial=out/'vectors.partial.npy';progress=out/'extraction_state.json'
        n=len(data['ids']);shape=(n,2,model.config.d_model)
        if final.exists():
            receipt=original.read(out/'vectors.json');assert receipt['binding']==binding
            assert original.sha(final)==receipt['sha256'];values=np.load(final,mmap_mode='r')
        else:
            start=0
            if partial.exists():
                state=original.read(progress);assert state['binding']==binding and state['shape']==list(shape)
                start=state['next_row'];values=np.lib.format.open_memmap(partial,mode='r+')
            else:
                values=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=shape)
            for begin in range(start,n,64):
                sl=slice(begin,begin+64);features={k:v[sl] for k,v in saved['features'].items()}
                with torch.no_grad():hidden=masked_block(model,saved['prefix'][sl],features)
                for i,pool in enumerate(('mask','mean')):
                    values[sl,i]=blocks.pool(hidden,features,saved['query'][sl],saved['observed'][sl],pool).float().numpy()
                values.flush()
                original.write(progress,dict(status='extracting',pid=os.getpid(),binding=binding,shape=list(shape),
                               next_row=min(begin+64,n),total_rows=n,updated_utc=original.now()))
                if begin%512==0:print('MASK KEY CONTROL',begin,'/',n,flush=True)
            values.flush();del values;partial.replace(final)
            receipt=dict(binding=binding,shape=list(shape),sha256=original.sha(final),completed_utc=original.now())
            original.write(out/'vectors.json',receipt);values=np.load(final,mmap_mode='r')
        assert all(torch.equal(before[n],v) for n,v in model.state_dict().items())
        weights=model.backbone.transformer.ff_out.weight.detach()[original.token_ids(model)].cpu()
        results={}
        configs=dict(token_reset=dict(kind='token',normalized=True,reset=True,bias=True),
                     mlp=dict(kind='mlp',normalized=True,weight_decay=1e-5))
        for index,pool in enumerate(('mask','mean')):
            x={p:torch.from_numpy(np.array(values[data['rows'][p],index],copy=True)) for p in data['rows']}
            results[pool]={}
            for name,config in configs.items():
                results[pool][name]=controls.fit_head(x,data['labels'],weights,
                    dict(head_lr=.001,batch_size=512,max_epochs=200,patience=15,**config),out/pool/name,
                    dict(data=data['fingerprint'],vectors_sha256=receipt['sha256'],pool=pool,attention=binding['protocol']))
        direction=weights[1]-weights[0]
        raw={}
        for name,features in (('original',saved['mask']),('masked_keys',torch.from_numpy(np.array(values[:,0],copy=True)))):
            raw[name]={p:controls.metrics(data['labels'][p],(features[data['rows'][p]]@direction).numpy()) for p in data['rows']}
        summary=dict(status='complete',tasks=results,raw_pretrained_readout=raw,binding=binding,
                     frozen_weights_verified=True,baseline_replay_max_abs=baseline_error,
                     removed_keys_min_median_max=[int(removed.sum(1).min()),float(removed.sum(1).median()),int(removed.sum(1).max())],
                     scope='One original fold1 train/valid; last-block attention intervention, no BERT-weight update or test scoring',
                     completed_utc=original.now())
        original.write(out/'summary.json',summary)
        original.write(progress,dict(status='complete',updated_utc=original.now()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    torch.set_num_threads(4)
    assert not torch.cuda.is_available(),'Set CUDA_VISIBLE_DEVICES= for CPU-only control'
    try:run(args.run)
    except Exception:
        original.write(args.run/'mask_key_control/status.json',dict(status='failed',error=traceback.format_exc(),updated_utc=original.now()))
        raise


if __name__=='__main__':
    main()
