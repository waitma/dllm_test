"""Validate and queue V8 last-block plus binding-token improvement pilots.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --out ABS --action check
--device cpu. Use --action driver for a local queue that waits for the GPU to be
idle, then trains only original train/validation rows. Benchmark tests are never
scored by this exploratory script. Immutable old runs remain read only.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import redirect_stdout
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as old

TASKS = ('t1-others_cdr3b', 't1-cdr3ab', 't1-others_longab')
VARIANTS = {
    'legacy_fp32': dict(head_lr=.001, block_lr=.00001),
    'balanced_raw': dict(head_lr=.0001, block_lr=.0001),
    'warmup_raw': dict(head_lr=.0001, block_lr=.0001, schedule=True),
    'reset_raw': dict(head_lr=.0001, block_lr=.0001, reset=True, schedule=True),
    'reset_normalized': dict(head_lr=.0001, block_lr=.0001, reset=True, normalized=True, bias=True, schedule=True),
    'mean_token': dict(pool='mean', head_lr=.0001, block_lr=.0001, reset=True, normalized=True, bias=True, schedule=True),
    'distill_mask_mlp': dict(head_lr=.0001, block_lr=.0001, reset=True, normalized=True, bias=True, schedule=True, teacher='mask'),
    'distill_mean_mlp': dict(head_lr=.0001, block_lr=.0001, reset=True, normalized=True, bias=True, schedule=True, teacher='mean'),
    'mean_mlp_frozen': dict(pool='mean', kind='mlp', normalized=True, head_lr=.0001, block_lr=0., warm_start='mean'),
    'mean_mlp_block': dict(pool='mean', kind='mlp', normalized=True, head_lr=.0001, block_lr=.00001, warm_start='mean'),
}


def configuration(name):
    return dict(kind='token', pool='mask', head_lr=.0001, block_lr=.0001,
                max_epochs=60, patience=10, batch_size=128, micro_batch=64,
                min_delta=1e-4, distillation_weight=.5, temperature=2.) | VARIANTS[name]


def binding_plan(out):
    """Freeze this pilot's scope independently of the historical full test run."""
    plan = dict(schema='v8.binding.block_improvement.v1', tasks=TASKS,
                configs={name:configuration(name) for name in VARIANTS},
                sources={str(p):old.sha(p) for p in (Path(__file__), Path(controls.__file__), Path(old.__file__), ROOT/'downstream/v8_family_eval.py')},
                checkpoint=str(old.REFERENCE/'checkpoint'),
                reference_plan_sha256=old.sha(controls.OLD_RUN/'plan.json'),
                selection='Lowest valid CE checkpoint including epoch0; configurations compared on validation only, followed by independent fold confirmation before test.',
                scope='Original fold1 train/valid, no test scoring; three input tracks; all token students have two output rows and no inference MLP.',
                precision='BF16 backbone; FP32 token/MLP projection and loss; final norm frozen',
                teacher='Training-partition predictions only; no teacher network in token student inference.')
    path = out/'gpu_plan.json'
    if path.exists():
        assert old.read(path) == json.loads(json.dumps(plan)), 'Pilot source/plan changed; use a new run directory.'
    else:
        old.write(path, plan)
    return plan


def observed_mask(model, identity, data, keys):
    """Recover true observed positions, independently of token value heuristics."""
    tokens, protocol = data['tokens'], data['protocol']
    width = tokens['input_ids'].shape[1]
    result = torch.zeros((len(keys), width), dtype=torch.bool)
    for start in range(0, len(keys), 128):
        chosen = keys[start:start+128]
        records = [protocol.record(*data['pairs'][int(i)]) for i in chosen]
        fresh = protocol.collate(records, old.BertBackbone(model, identity).collator,
                                 decoder_mask_token_id=model.tokenizer.mask_token_id)
        for j, source in enumerate(chosen):
            actual = tokens['attention_mask'][source].bool()
            visible = fresh['attention_mask'][j].bool()
            for field in old.FEATURES:
                assert torch.equal(tokens[field][source][actual].long(), fresh[field][j][visible].long()), (field, int(source))
            result[start+j, actual] = fresh['residue_mask'][j][visible].bool()
    assert result.any(1).all()
    return result


def pool(hidden, features, query, observed, mode):
    if mode == 'mask':
        return hidden[torch.arange(len(hidden), device=hidden.device), query]
    if mode == 'mean':
        return hidden.float().masked_fill(~observed[...,None], 0.).sum(1) / observed.sum(1,keepdim=True)
    raise ValueError(mode)


def forward_block(model, prefix, features):
    with old.autocast(str(prefix.device).split(':')[0]):
        bias = model._build_attention_biases(features['chain_ids'], features['position_ids'], features['attention_mask'])[('global',)]
        hidden = model.backbone.transformer.blocks[-1](prefix, bias, features['position_ids'])
        return model.backbone.transformer.ln_f(hidden)


def make_cache(model, identity, data, folder, device):
    """Cache only the immutable first seven blocks; the final block is never cached for training."""
    path = folder/'prefix.pt'
    meta_path = folder/'prefix.json'
    if path.exists():
        meta = old.read(meta_path)
        assert meta['fingerprint'] == data['fingerprint'] and old.sha(path) == meta['sha256']
        return torch.load(path, map_location='cpu', weights_only=True), meta
    folder.mkdir(parents=True, exist_ok=True)
    keys = data['ids']
    tokens = data['tokens']
    observed = observed_mask(model, identity, data, keys)
    features = {k:tokens[k][keys].to(dtype=torch.bool if 'mask' in k else torch.long) for k in old.FEATURES}
    query = tokens['query_position'][keys].long()
    assert features['input_ids'][torch.arange(len(keys)),query].eq(model.tokenizer.mask_token_id).all()
    model.eval().requires_grad_(False)
    # A cached prefix is valid only if frozen layers have no stochastic dropout.
    assert all(not isinstance(m, torch.nn.Dropout) or m.p == 0 for b in model.backbone.transformer.blocks[:-1] for m in b.modules())
    captured = []
    hook = model.backbone.transformer.blocks[-1].register_forward_pre_hook(lambda m,args:captured.append(args[0].detach().cpu()))
    prefix = None
    mean = torch.empty(len(keys), model.config.d_model)
    mask = torch.empty_like(mean)
    try:
        for start in range(0,len(keys),32):
            sl = slice(start,start+32)
            batch = {k:v[sl].to(device) for k,v in features.items()}
            with torch.no_grad(), old.autocast(device):
                _, hidden = model.denoise(**batch, output_hidden_states=True)
            frozen = captured.pop()
            if prefix is None:
                prefix = torch.empty((len(keys),*frozen.shape[1:]),dtype=frozen.dtype)
            prefix[sl] = frozen
            mean[sl] = pool(hidden,batch,query[sl].to(device),observed[sl].to(device),'mean').float().cpu()
            mask[sl] = pool(hidden,batch,query[sl].to(device),observed[sl].to(device),'mask').float().cpu()
            if start % 1024 == 0:
                print('PREFIX',folder.name,start,'/',len(keys),flush=True)
    finally:
        hook.remove()
    payload = dict(prefix=prefix, features=features, query=query, observed=observed, mean=mean, mask=mask)
    controls.save_torch(path,payload)
    meta = dict(fingerprint=data['fingerprint'],sha256=old.sha(path),prefix_dtype=str(prefix.dtype),
                shape=list(prefix.shape),cached_blocks=list(range(model.config.n_layers-1)),created_utc=old.now())
    old.write(meta_path,meta)
    return payload,meta


def frozen_audit(model, initial, train_block):
    prefix = f'backbone.transformer.blocks.{model.config.n_layers-1}.'
    changed = []
    for name,value in model.state_dict().items():
        same = torch.equal(value.cpu(),initial[name])
        if not (train_block and name.startswith(prefix)):
            assert same, 'Unexpected frozen tensor update: '+name
        if not same:
            changed.append(name)
    if train_block:
        assert changed, 'Last block was not updated.'
    return changed


def fit_teacher(features, data, original_weight, mode, folder, cache_meta):
    """Rebuild the original MLP with its native Adam/BCE/scaler training code."""
    from tcr_binding.run_retrained_ours import train_head
    binding=dict(data=data['fingerprint'],cache_sha256=cache_meta['sha256'],pool=mode,
                 optimizer='native Adam, BCEWithLogitsLoss, no gradient clipping',
                 architecture='768-256-128-1 ReLU Dropout0.3',source_sha256=old.sha(__file__))
    if (folder/'metrics.json').exists():
        receipt=old.read(folder/'metrics.json')
        assert receipt['binding']==binding and old.sha(folder/'head.pt')==receipt['head_sha256']
        return
    folder.mkdir(parents=True,exist_ok=True)
    joined=np.r_[data['rows']['train'],data['rows']['valid']]
    y=np.r_[data['labels']['train'],data['labels']['valid']]
    valid=np.r_[np.zeros(len(data['labels']['train']),dtype=bool),np.ones(len(data['labels']['valid']),dtype=bool)]
    with (folder/'native_train.log').open('w') as log,redirect_stdout(log):
        native=train_head(features.numpy(),joined,y,seed=1,hidden=256,dropout=.3,
                          learning_rate=.001,weight_decay=1e-5,batch_size=512,
                          max_epochs=200,patience=15,val_fraction=.1,validation_mask=valid)
    cfg=dict(kind='mlp',normalized=True)
    head=controls.construct_head(features[data['rows']['train']],original_weight,cfg,data['labels']['train'],1)
    state={'mean':torch.as_tensor(native['feature_mean']), 'std':torch.as_tensor(native['feature_std'])}
    state.update({'network.'+k:v for k,v in native['state_dict'].items()})
    head.load_state_dict(state)
    predictions={};scores={}
    for part in data['rows']:
        scores[part],predictions[part]=controls.evaluate_head(head,features[data['rows'][part]],data['labels'][part])
    controls.save_torch(folder/'head.pt',dict(state_dict=head.state_dict(),binding=binding,native_training=native))
    np.savez(folder/'train_valid_predictions.npz',**{p+'_margin':m for p,m in predictions.items()},
             **{p+'_label':y for p,y in data['labels'].items()})
    old.write(folder/'metrics.json',dict(status='complete',binding=binding,scores=scores,
              native_best_valid_loss=native['best_val_loss'],epochs_run=native['epochs_run'],
              head_sha256=old.sha(folder/'head.pt'),completed_utc=old.now()))
    print('NATIVE TEACHER',folder.parent.name,mode,scores['valid'],flush=True)


def train_student(model, initial, payload, cache_meta, data, config, folder, teachers, after_checkpoint=None):
    """Real last-block gradients; all teacher targets and normalization are train-only."""
    device = next(model.parameters()).device
    folder.mkdir(parents=True,exist_ok=True)
    fingerprint = dict(data=data['fingerprint'],cache_sha256=cache_meta['sha256'],config=config,
                       code_sha256=old.sha(__file__),helper_sha256=old.sha(controls.__file__),
                       teachers={k:old.sha(v/'head.pt') for k,v in teachers.items()})
    if (folder/'metrics.json').exists():
        result=old.read(folder/'metrics.json')
        assert result['status']=='complete' and result['binding']==fingerprint
        assert old.sha(folder/'best.pt')==result['best_sha256']
        return result
    old.write(folder/'binding.json',fingerprint)
    model.load_state_dict(initial,strict=True)
    model.eval().requires_grad_(False)
    block=model.backbone.transformer.blocks[-1]
    train_block=config['block_lr']>0
    block.requires_grad_(train_block)
    rows={p:torch.as_tensor(v,device=device) for p,v in data['rows'].items()}
    labels={p:torch.as_tensor(v,device=device) for p,v in data['labels'].items()}
    all_x=payload[config['pool']]
    x={p:all_x[data['rows'][p]] for p in rows}
    original_w=model.backbone.transformer.ff_out.weight.detach()[old.token_ids(model)].cpu()
    head=controls.construct_head(x['train'],original_w,config,data['labels']['train'],1).to(device)
    if config.get('warm_start'):
        saved=torch.load(teachers[config['warm_start']]/'head.pt',weights_only=False,map_location='cpu')
        head.load_state_dict(saved['state_dict'])
    groups=[dict(params=list(head.parameters()),lr=config['head_lr'],weight_decay=1e-5 if config['kind']=='mlp' else 0.,name='head')]
    if train_block:
        groups.append(dict(params=list(block.parameters()),lr=config['block_lr'],weight_decay=.01,name='block'))
    optimizer=torch.optim.AdamW(groups)
    teacher_margin=None
    if config.get('teacher'):
        teacher_kind=config['teacher']
        logits=np.load(teachers[teacher_kind]/'train_valid_predictions.npz')
        assert np.array_equal(logits['train_label'],data['labels']['train'])
        teacher_margin=torch.tensor(logits['train_margin'],device=device,dtype=torch.float32).detach()
    frozen_features=payload[config['pool']].to(device) if not train_block else None

    def logits_for(indices):
        if frozen_features is not None:
            return head(frozen_features[indices])
        batch={k:v[indices] for k,v in payload['features'].items()}
        hidden=forward_block(model,payload['prefix'][indices],batch)
        return head(pool(hidden,batch,payload['query'][indices],payload['observed'][indices],config['pool']).float())

    @torch.no_grad()
    def evaluate(part):
        block.eval();head.eval()
        values=[]
        for start in range(0,len(rows[part]),64):
            z=logits_for(rows[part][start:start+64])
            values.append((z[:,1]-z[:,0]).cpu().numpy())
        margins=np.concatenate(values)
        return controls.metrics(data['labels'][part],margins),margins

    def state():
        return dict(block={k:v.detach().cpu().clone() for k,v in block.state_dict().items()},
                    head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()})

    def restore(s):
        block.load_state_dict(s['block']);head.load_state_dict(s['head'])

    rng=np.random.default_rng(1)
    torch.manual_seed(1)
    if device.type=='cuda':torch.cuda.manual_seed_all(1)
    v,_=evaluate('valid')
    best=dict(epoch=0,valid=v);best_state=state();history=[];bad=0;step=0;first_epoch=1
    if (folder/'last.pt').exists():
        saved=torch.load(folder/'last.pt',weights_only=False,map_location='cpu')
        assert saved['binding']==fingerprint
        restore(saved['current']);optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state(saved['cuda_rng'])
        best,best_state,history,bad,step=saved['best'],saved['best_state'],saved['history'],saved['bad'],saved['step']
        first_epoch=saved['epoch']+1
    started=time.monotonic()
    total_steps=config['max_epochs']*math.ceil(len(rows['train'])/config['batch_size'])
    max_gradients=dict(head=0.,block=0.)
    epochs=range(first_epoch,config['max_epochs']+1) if bad<config['patience'] else ()
    for epoch in epochs:
        head.train();block.train(train_block)
        order=rng.permutation(len(rows['train']))
        total=0.;epoch_norms=[]
        for offset in range(0,len(order),config['batch_size']):
            selected=order[offset:offset+config['batch_size']]
            if config.get('schedule'):
                warmup=max(1,int(.1*total_steps))
                factor=(step+1)/warmup if step<warmup else .1+.9*.5*(1+math.cos(math.pi*(step-warmup)/max(1,total_steps-warmup)))
                for group in optimizer.param_groups:group['lr']=config[group['name']+'_lr']*factor
            optimizer.zero_grad(set_to_none=True)
            for micro in range(0,len(selected),config['micro_batch']):
                batch=selected[micro:micro+config['micro_batch']]
                z=logits_for(rows['train'][batch])
                hard=F.cross_entropy(z,labels['train'][batch],reduction='sum')
                loss=hard
                if teacher_margin is not None:
                    temp=config['temperature']
                    target=torch.sigmoid(teacher_margin[batch]/temp)
                    soft=F.binary_cross_entropy_with_logits((z[:,1]-z[:,0])/temp,target,reduction='sum')*temp*temp
                    loss=(1-config['distillation_weight'])*hard+config['distillation_weight']*soft
                loss=loss/len(selected)
                assert torch.isfinite(loss)
                loss.backward();total+=float(loss.detach())*len(selected)
            norms={}
            for group in optimizer.param_groups:
                squares=[p.grad.detach().float().square().sum() for p in group['params'] if p.grad is not None]
                norms[group['name']]=float(torch.stack(squares).sum().sqrt()) if squares else 0.
                max_gradients[group['name']]=max(max_gradients[group['name']],norms[group['name']])
            norm=torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']],1.,error_if_nonfinite=True)
            epoch_norms.append(dict(**norms,total=float(norm)))
            optimizer.step();step+=1
        valid,_=evaluate('valid')
        record=dict(epoch=epoch,train_objective=total/len(order),valid=valid,
                    mean_head_grad_norm=float(np.mean([g['head'] for g in epoch_norms])),
                    mean_block_grad_norm=float(np.mean([g.get('block',0.) for g in epoch_norms])),
                    clipped_fraction=float(np.mean([g['total']>1. for g in epoch_norms])))
        history.append(record)
        if valid['ce']<best['valid']['ce']-config['min_delta']:
            best,best_state,bad=record,state(),0
        else:bad+=1
        controls.save_torch(folder/'last.pt',dict(binding=fingerprint,current=state(),optimizer=optimizer.state_dict(),
            numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None,
            epoch=epoch,best=best,best_state=best_state,history=history,bad=bad,step=step))
        old.write(folder/'status.json',dict(status='training',epoch=epoch,best_epoch=best['epoch'],updated_utc=old.now()))
        print(folder.parent.name,folder.name,'epoch',epoch,'valid',valid['auroc'],valid['ce'],flush=True)
        if after_checkpoint is not None:after_checkpoint(epoch)
        if bad>=config['patience']:break
    restore(best_state)
    scores={};pred={}
    for part in rows:scores[part],pred[part]=evaluate(part)
    # Verify actual updates against the training endpoint, even if epoch0 wins validation.
    final=torch.load(folder/'last.pt',weights_only=False,map_location='cpu')
    restore(final['current'])
    changed=frozen_audit(model,initial,train_block)
    assert max_gradients['head']>0 or first_epoch>1
    assert not train_block or max_gradients['block']>0 or first_epoch>1
    restore(best_state)
    controls.save_torch(folder/'best.pt',dict(binding=fingerprint,state=best_state,best=best,
        token_ids=old.token_ids(model),inference_kind='two vocabulary rows without MLP' if config['kind']=='token' else 'MLP control'))
    np.savez(folder/'train_valid_predictions.npz',**{p+'_margin':m for p,m in pred.items()},
             **{p+'_label':y for p,y in data['labels'].items()})
    # Serialization replay is independent of the in-memory best-state object.
    restore(torch.load(folder/'best.pt',weights_only=False,map_location='cpu')['state'])
    _,replay=evaluate('valid');assert np.array_equal(replay,pred['valid'])
    result=dict(status='complete',binding=fingerprint,best=best,scores=scores,history=history,
                changed_backbone_parameters=changed,frozen_parameters_verified=True,
                max_preclip_gradient_norms=max_gradients,reload_predictions_exact=True,
                inference_head_parameters=sum(p.numel() for p in head.parameters()),
                inference_has_mlp=config['kind']=='mlp',teacher_used_only_for_training=teacher_margin is not None,
                best_sha256=old.sha(folder/'best.pt'),elapsed_seconds=time.monotonic()-started,completed_utc=old.now())
    old.write(folder/'metrics.json',result)
    old.write(folder/'status.json',dict(status='complete',updated_utc=old.now()))
    return result


def training_gate(model, initial, prefix, features, query, observed, full, out):
    """Exercise actual optimizer resume and a teacher-free inference packet."""
    device=next(model.parameters()).device
    folder=out/('engineering_'+device.type+'_'+old.sha(__file__)[:12])
    payload=dict(prefix=prefix,features=features,query=query,observed=observed,
                 mask=pool(full,features,query,observed,'mask').detach().cpu(),
                 mean=pool(full,features,query,observed,'mean').detach().cpu())
    tiny=dict(rows={'train':np.array([0,2]),'valid':np.array([1,3])},
              labels={'train':np.array([0,1]),'valid':np.array([0,1])},
              fingerprint=dict(engineering_only=True,n_train=2,n_valid=2))
    cfg=configuration('balanced_raw') | dict(max_epochs=2,patience=3,batch_size=2,micro_batch=2)
    uninterrupted=train_student(model,initial,payload,{'sha256':'engineering'},tiny,cfg,folder/'uninterrupted',{})
    class InterruptedForCheck(Exception):pass
    def interrupt(epoch):
        if epoch==1:raise InterruptedForCheck()
    interrupted=folder/'resumed'
    if not (interrupted/'last.pt').exists():
        try:train_student(model,initial,payload,{'sha256':'engineering'},tiny,cfg,interrupted,{},interrupt)
        except InterruptedForCheck:pass
        else:raise AssertionError('Resume check failed to interrupt after the first durable epoch.')
    resumed=train_student(model,initial,payload,{'sha256':'engineering'},tiny,cfg,interrupted,{})
    assert uninterrupted['history']==resumed['history'],'Resumed optimizer trajectory differs.'
    a=np.load(folder/'uninterrupted/train_valid_predictions.npz')
    b=np.load(interrupted/'train_valid_predictions.npz')
    assert all(np.array_equal(a[k],b[k]) for k in a.files)
    teacher=folder/'engineering_teacher'
    teacher.mkdir(parents=True,exist_ok=True)
    controls.save_torch(teacher/'head.pt',dict(engineering_only=True))
    np.savez(teacher/'train_valid_predictions.npz',train_margin=np.array([-1.,1.]),train_label=tiny['labels']['train'])
    kd=configuration('distill_mask_mlp') | dict(max_epochs=1,patience=3,batch_size=2,micro_batch=2)
    result=train_student(model,initial,payload,{'sha256':'engineering'},tiny,kd,folder/'distilled',{'mask':teacher})
    assert not result['inference_has_mlp'] and result['inference_head_parameters']==1538
    assert result['teacher_used_only_for_training']
    native=folder/'native_mean_teacher'
    original_w=initial['backbone.transformer.ff_out.weight'][old.token_ids(model)]
    fit_teacher(payload['mean'],tiny,original_w,'mean',native,{'sha256':'engineering'})
    mlp_cfg=configuration('mean_mlp_block') | dict(max_epochs=1,patience=3,batch_size=2,micro_batch=2)
    mlp=train_student(model,initial,payload,{'sha256':'engineering'},tiny,mlp_cfg,folder/'mlp_block',{'mean':native})
    assert mlp['inference_has_mlp'] and mlp['frozen_parameters_verified']
    model.load_state_dict(initial,strict=True)
    return dict(resumed_history_exact=True,resumed_predictions_exact=True,
                distillation_update_passed=True,token_student_inference_parameters=1538,
                token_student_has_no_mlp=True,native_teacher_training_passed=True,
                warm_start_mlp_last_block_passed=True,training_gate=str(folder))


def engineering_check(out, device):
    torch.set_num_threads(4)
    model,identity=old.load(old.REFERENCE/'checkpoint',device)
    initial=old.model_state(model)
    data=controls.case_data(model,identity,TASKS[0])
    chosen=np.r_[np.flatnonzero(data['labels']['train']==0)[:2],np.flatnonzero(data['labels']['train']==1)[:2]]
    keys=data['case']['indices']['train'][chosen]
    observed=observed_mask(model,identity,data,keys).to(device)
    features={k:v[keys].to(device=device,dtype=torch.bool if 'mask' in k else torch.long) for k,v in data['tokens'].items() if k in old.FEATURES}
    query=data['tokens']['query_position'][keys].to(device)
    capture=[]
    hook=model.backbone.transformer.blocks[-1].register_forward_pre_hook(lambda m,args:capture.append(args[0].detach().clone()))
    with torch.no_grad(),old.autocast(device):
        _,full=model.denoise(**features,output_hidden_states=True)
    hook.remove();prefix=capture.pop()
    with torch.no_grad():
        cached=forward_block(model,prefix,features)
    error=float((full-cached).abs().max())
    assert error<1e-4,error
    weights=model.backbone.transformer.ff_out.weight[old.token_ids(model)].detach().cpu()
    stats={}
    for mode in ('mask','mean'):
        x=pool(cached,features,query,observed,mode).float()
        head=controls.construct_head(x.cpu(),weights,dict(kind='token'),[0,0,1,1],1).to(device)
        torch.testing.assert_close(head(x),F.linear(x,weights.to(device)))
        stats[mode]=list(x.shape)
    block=model.backbone.transformer.blocks[-1]
    block.requires_grad_(True)
    head=controls.construct_head(pool(cached,features,query,observed,'mask').cpu(),weights,dict(kind='token',reset=True),[0,0,1,1],1).to(device)
    head_before=head.weight.detach().clone()
    optimizer=torch.optim.AdamW(list(block.parameters())+list(head.parameters()),lr=1e-4)
    hidden=forward_block(model,prefix,features)
    z=head(pool(hidden,features,query,observed,'mask').float())
    loss=F.cross_entropy(z,torch.tensor([0,0,1,1],device=device));loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in block.parameters())
    assert all(p.grad is None for b in model.backbone.transformer.blocks[:-1] for p in b.parameters())
    optimizer.step();changes=frozen_audit(model,initial,True)
    assert not torch.equal(head_before,head.weight)
    # Prove that the standalone two-row packet can be merged into the original
    # vocabulary output layer. The score uses FP32 projection in both paths.
    ids=old.token_ids(model)
    with torch.no_grad():
        model.backbone.transformer.ff_out.weight[ids]=head.weight
        with old.autocast(device):
            _,actual=model.denoise(**features,output_hidden_states=True)
        projected=F.linear(pool(actual,features,query,observed,'mask').float(),
                           model.backbone.transformer.ff_out.weight[ids].float())
        standalone=head(pool(actual,features,query,observed,'mask').float())
    torch.testing.assert_close(projected,standalone,rtol=1e-6,atol=1e-6)
    keep=torch.ones(model.backbone.transformer.ff_out.weight.shape[0],dtype=torch.bool)
    keep[ids]=False
    assert torch.equal(model.backbone.transformer.ff_out.weight.detach().cpu()[keep],initial['backbone.transformer.ff_out.weight'][keep])
    model.load_state_dict(initial,strict=True)
    training=training_gate(model,initial,prefix,features,query,observed,full,out)
    receipt=dict(status='passed',device=device,model=identity,prefix_full_hidden_max_abs=error,
                 pooling_shapes=stats,last_block_nonzero_gradient=True,first_seven_blocks_frozen=True,
                 changed_backbone_parameters=changes,output_rows_actual_update=True,
                 raw_token_packet_merges_into_original_vocabulary=True,unselected_vocabulary_rows_unchanged=True,
                 training_gate=training,
                 source_sha256=old.sha(__file__),helper_sha256=old.sha(controls.__file__),checked_utc=old.now())
    old.write(out/(device+'_engineering_check.json'),receipt)
    return receipt


def pilot(out):
    plan=binding_plan(out)
    gate=old.read(out/'cpu_engineering_check.json')
    assert gate['status']=='passed' and gate['source_sha256']==old.sha(__file__) and gate['helper_sha256']==old.sha(controls.__file__)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    engineering_check(out,'cuda')
    torch.cuda.empty_cache()
    model,identity=old.load(old.REFERENCE/'checkpoint','cuda')
    initial=old.model_state(model)
    results={}
    for task in TASKS:
        model.load_state_dict(initial,strict=True)
        data=controls.case_data(model,identity,task)
        payload,cache_meta=make_cache(model,identity,data,out/'gpu'/task,'cuda')
        weights=model.backbone.transformer.ff_out.weight.detach()[old.token_ids(model)].cpu()
        teachers={}
        for mode in ('mask','mean'):
            teacher_folder=out/'gpu'/task/(mode+'_teacher')
            fit_teacher(payload[mode],data,weights,mode,teacher_folder,cache_meta)
            teachers[mode]=teacher_folder
        del data['tokens'],data['query_hidden']
        payload={k:({a:b.cuda() for a,b in v.items()} if isinstance(v,dict) else v.cuda()) if k not in ('mean','mask') else v for k,v in payload.items()}
        results[task]={}
        for name,cfg in plan['configs'].items():
            old.write(out/'gpu_status.json',dict(status='training',task=task,variant=name,pid=os.getpid(),updated_utc=old.now()))
            results[task][name]=train_student(model,initial,payload,cache_meta,data,cfg,out/'gpu'/task/name,teachers)
            old.write(out/'gpu_summary.json',dict(status='running',tasks=results,updated_utc=old.now()))
        del payload,data
        torch.cuda.empty_cache()
    old.write(out/'gpu_summary.json',dict(status='complete',tasks=results,completed_utc=old.now()))
    old.write(out/'gpu_status.json',dict(status='complete',updated_utc=old.now()))


def resource_state():
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True).strip()
    util=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    return dict(compute_apps=apps,utilization=int(util.splitlines()[0]),observed_utc=old.now())


def driver(out):
    binding_plan(out)
    pid=os.getpid()
    idle=0
    while idle<3:
        state=resource_state()
        idle=idle+1 if not state['compute_apps'] and state['utilization']<5 else 0
        old.write(out/'gpu_status.json',dict(status='waiting_for_idle_gpu',pid=pid,idle_checks=idle,**state))
        print('GPU WAIT',json.dumps(state),flush=True)
        if idle<3:time.sleep(20)
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--out',str(out),'--action','pilot'])
    if result.returncode:
        old.write(out/'gpu_status.json',dict(status='failed',exit_code=result.returncode,updated_utc=old.now()))
        raise SystemExit(result.returncode)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--action',choices=('check','driver','pilot'),required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    if not args.out.is_absolute():parser.error('--out must be absolute')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.action=='check':
        print(json.dumps(engineering_check(args.out,args.device)),flush=True)
    elif args.action=='driver':
        with (args.out/'gpu_driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            driver(args.out)
    else:
        try:pilot(args.out)
        except Exception:
            old.write(args.out/'gpu_status.json',dict(status='failed',error=traceback.format_exc(),updated_utc=old.now()))
            raise


if __name__=='__main__':main()
