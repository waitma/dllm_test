"""Recompute frozen BERT prefixes per batch for large binding benchmarks.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --check cpu --run ABS
with CUDA_VISIBLE_DEVICES=. This engineering gate uses four original training
rows, not benchmark performance. The backend avoids keeping N x L x 768 prefix
states in GPU memory; only the last block and two-token head receive gradients.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original


class IndexedField:
    """Keep canonical arrays on CPU, moving only the indexed mini-batch."""
    def __init__(self, tensor, device, dtype):
        if tensor.device.type!='cpu':
            raise ValueError('Streaming fields must reside on CPU')
        self.tensor,self.device,self.dtype=tensor,torch.device(device),dtype

    def __getitem__(self, indices):
        if isinstance(indices,torch.Tensor):
            indices=indices.detach().cpu()
        return self.tensor[indices].to(device=self.device,dtype=self.dtype)


class _PrefixReady(Exception):
    def __init__(self, hidden):
        self.hidden=hidden.detach()


class FrozenPrefix:
    """Stop immediately before the mutable block, retaining no autograd graph."""
    def __init__(self, model, features):
        self.model,self.features=model,features
        self.device=next(model.parameters()).device
        for block in model.backbone.transformer.blocks[:-1]:
            if any(isinstance(m,torch.nn.Dropout) and m.p!=0 for m in block.modules()):
                raise ValueError('Frozen prefix recomputation requires deterministic dropout-free layers')

    def __getitem__(self, indices):
        batch={k:v[indices] for k,v in self.features.items()}
        def capture(module,args):
            raise _PrefixReady(args[0])
        handle=self.model.backbone.transformer.blocks[-1].register_forward_pre_hook(capture)
        try:
            with torch.no_grad(),original.autocast(self.device.type):
                self.model.denoise(**batch,output_hidden_states=True)
        except _PrefixReady as ready:
            assert not ready.hidden.requires_grad
            return ready.hidden
        finally:
            handle.remove()
        raise RuntimeError('BERT did not execute the expected last block')


def streaming_payload(model,features,query,observed,mask_vectors,mean_vectors):
    """Supply the existing optimizer loop with lazy batches and small vectors."""
    device=next(model.parameters()).device
    if set(features)!=set(original.FEATURES):
        raise ValueError('Incomplete canonical input fields')
    fields={k:IndexedField(v,device,torch.bool if 'mask' in k else torch.long) for k,v in features.items()}
    n=len(query)
    if observed.shape!=features['input_ids'].shape or len(observed)!=n:
        raise ValueError('Observed-mask and input dimensions disagree')
    if any(v.shape!=(n,model.config.d_model) for v in (mask_vectors,mean_vectors)):
        raise ValueError('Final vectors must match the canonical local input order')
    return dict(features=fields,prefix=FrozenPrefix(model,fields),
                query=IndexedField(query,device,torch.long),observed=IndexedField(observed,device,torch.bool),
                mask=mask_vectors.cpu(),mean=mean_vectors.cpu())


def check(run,device):
    torch.set_num_threads(4)
    model,identity=original.load(original.REFERENCE/'checkpoint',device)
    initial=original.model_state(model)
    data=controls.case_data(model,identity,'t1-others_cdr3b')
    chosen=np.r_[np.flatnonzero(data['labels']['train']==0)[:2],np.flatnonzero(data['labels']['train']==1)[:2]]
    keys=data['case']['indices']['train'][chosen]
    features={k:data['tokens'][k][keys].cpu().to(dtype=torch.bool if 'mask' in k else torch.long) for k in original.FEATURES}
    query=data['tokens']['query_position'][keys].long()
    observed=blocks.observed_mask(model,identity,data,keys)
    model.eval().requires_grad_(False)
    captured=[]
    handle=model.backbone.transformer.blocks[-1].register_forward_pre_hook(lambda m,a:captured.append(a[0].detach()))
    try:
        batch={k:v.to(device) for k,v in features.items()}
        with torch.no_grad(),original.autocast(device):
            _,full=model.denoise(**batch,output_hidden_states=True)
    finally:
        handle.remove()
    prefix=captured.pop()
    vectors={p:blocks.pool(full,batch,query.to(device),observed.to(device),p).float().cpu() for p in ('mask','mean')}
    payload=streaming_payload(model,features,query,observed,vectors['mask'],vectors['mean'])
    streamed=payload['prefix'][torch.arange(4,device=device)]
    prefix_error=float((streamed-prefix).abs().max())
    assert prefix_error==0, prefix_error
    tiny=dict(rows={'train':np.array([0,2]),'valid':np.array([1,3])},
              labels={'train':np.array([0,1]),'valid':np.array([0,1])},
              fingerprint=dict(engineering_only=True,backend='streaming',model_sha256=identity['model_sha256']))
    folder=run/('streaming_engineering_'+device+'_'+original.sha(__file__)[:12])
    config=blocks.configuration('balanced_raw')|dict(max_epochs=2,patience=3,batch_size=2,micro_batch=2)
    cache_meta=dict(sha256='engineering:'+original.sha(__file__))
    result=blocks.train_student(model,initial,payload,cache_meta,tiny,config,folder,{})
    assert result['max_preclip_gradient_norms']['block']>0
    assert result['frozen_parameters_verified'] and not result['inference_has_mlp']
    assert not model.backbone.transformer.blocks[-1]._forward_pre_hooks
    report=dict(status='passed',identity=identity,source_sha256=original.sha(__file__),
                prefix_full_forward_max_abs=prefix_error,frozen_prefix_no_autograd=True,
                peak_prefix_batch_rows=4,last_block_optimizer_updates=True,
                frozen_parameters_verified=True,reload_predictions_exact=result['reload_predictions_exact'],
                fit_folder=str(folder),scope='Four train rows, two actual update epochs; engineering only',
                checked_utc=original.now())
    original.write(run/('streaming_'+device+'_check.json'),report)
    print(report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--check',choices=('cpu','cuda'),required=True)
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    args.run.mkdir(parents=True,exist_ok=True)
    check(args.run,args.check)


if __name__=='__main__':
    main()
