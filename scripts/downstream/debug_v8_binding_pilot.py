"""Train/validation-only V8 binding optimizer and corruption diagnostics.

Activate pllm; run with protenix_abtcr/bin/python SCRIPT --out NEW_ABSOLUTE_DIR.
Caches frozen seven-block activations in memory, checks full-forward parity,
and compares two fixed learning-rate allocations on fold 1, never test rows.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import replace
from scripts.downstream import run_v8_binding_ablation as a
from scripts.downstream.debug_v8_binding_ablation import score, RUN


def corruption_diagnostic(model, identity, task, protocol, pairs, case):
    from dllm.pipelines.immune_llada.fixed_chain.v_family import VFamilyCollator
    from dllm.pipelines.immune_llada.fixed_chain.unbinding_mlm import corrupt
    ids = case['indices']['train'][:64]
    records = [protocol.record(*pairs[i]) for i in ids]
    clean = protocol.collate(records, a.BertBackbone(model,identity).collator,
                             decoder_mask_token_id=model.tokenizer.mask_token_id)
    features = {k:v.cuda() for k,v in model.feature_args(clean).items()}
    query = clean['relation_target_mask'].cuda().long().argmax(1)
    observed = clean['residue_mask'].cuda()
    gen = torch.Generator(device='cuda').manual_seed(531)
    random = torch.rand(features['input_ids'].shape,device='cuda',generator=gen)
    outputs = {}
    for rate in (0., .12, .30):
        masked = features['input_ids'].clone()
        masked[observed & (random<rate)] = model.tokenizer.mask_token_id
        with torch.no_grad(), a.autocast('cuda'):
            _, h = model.denoise(**{**features,'input_ids':masked},output_hidden_states=True)
        z = F.linear(h[torch.arange(len(ids),device='cuda'),query].float(),
                     model.backbone.transformer.ff_out.weight[a.token_ids(model)].float())
        margin = (z[:,1]-z[:,0]).detach().cpu()
        outputs[str(rate)] = dict(mean_margin=float(margin.mean()),
            mean_binding_probability=float(margin.sigmoid().mean()),
            margins=margin.tolist(), masked_observed=int((observed & (random<rate)).sum()))
    paired = []
    counts = {}
    collator=VFamilyCollator(model.config,family_spec=model.family_spec)
    for label in ('binding','nonbinding'):
        labelled=[replace(r,labels={'relation':label}) for r in records]
        before=collator(labelled)
        noisy=corrupt(before,model.tokenizer,torch.Generator().manual_seed(531))
        changed=(noisy['input_ids']!=before['input_ids']) & ~before['relation_mask']
        counts[label]=dict(changed_nonrelation_tokens=int(changed.sum()),
            supervised_nonrelation_tokens=int(((noisy['labels']!=-100)&~before['relation_mask']).sum()),
            rows_with_nonrelation_changes=int(changed.any(1).sum()),rows=len(records))
    return dict(task=task,source='first 64 train rows, same masking draws for every label',
                intervention=outputs, actual_pretraining_corruption=counts)


def pilot(model, identity, task, out):
    model.eval().requires_grad_(False)
    protocol,cases,pairs,_=a.task_data(task)
    case=cases['fold_1']
    a.write(out/(task+'_corruption.json'),corruption_diagnostic(model,identity,task,protocol,pairs,case))
    tokens=torch.load(RUN/task/'tokens.pt',weights_only=True)
    keys=sorted(set(case['indices']['train'].tolist()+case['indices']['valid'].tolist()))
    lookup={key:i for i,key in enumerate(keys)}
    rows={p:torch.tensor([lookup[int(k)] for k in case['indices'][p]],device='cuda') for p in ('train','valid')}
    y={p:case['labels'][p] for p in rows}
    labels={p:torch.tensor(y[p],device='cuda') for p in rows}
    features={k:tokens[k][keys].cuda().to(torch.bool if 'mask' in k else torch.long) for k in a.FEATURES}
    query=tokens['query_position'][keys].cuda()
    block=model.backbone.transformer.blocks[-1]
    captured=[]
    hook=block.register_forward_pre_hook(lambda m,inputs:captured.append(inputs[0].detach()))
    prefix=torch.empty((len(keys),features['input_ids'].shape[1],model.config.d_model),device='cuda')
    pooled=[]
    for start in range(0,len(keys),32):
        sl=slice(start,start+32)
        with torch.no_grad(),a.autocast('cuda'):
            _,h=model.denoise(**{k:v[sl] for k,v in features.items()},output_hidden_states=True)
        prefix[sl]=captured.pop()
        if start%1024==0:print(task,'prefix',start,'/',len(keys),flush=True)
    hook.remove()
    selected_initial={n:p.detach().cpu().clone() for n,p in model.named_parameters()
                      if n.startswith('backbone.transformer.blocks.7.') or n.startswith('backbone.transformer.ff_out.')}
    token_ids=a.token_ids(model)

    def forward(idx):
        batch={k:v[idx] for k,v in features.items()}
        with a.autocast('cuda'):
            bias=model._build_attention_biases(batch['chain_ids'],batch['position_ids'],batch['attention_mask'])[('global',)]
            h=block(prefix[idx],bias,batch['position_ids'])
            h=model.backbone.transformer.ln_f(h)
            h=h[torch.arange(len(idx),device='cuda'),query[idx]]
        return F.linear(h.float(),model.backbone.transformer.ff_out.weight[token_ids].float())

    @torch.no_grad()
    def evaluate(part):
        margins=[]
        for start in range(0,len(rows[part]),64):
            z=forward(rows[part][start:start+64])
            margins.append((z[:,1]-z[:,0]).cpu().numpy())
        return score(y[part],np.concatenate(margins))

    probe=rows['train'][:32]
    with torch.no_grad():
        q=forward(probe)
        with a.autocast('cuda'):
            _,h=model.denoise(**{k:v[probe] for k,v in features.items()},output_hidden_states=True)
        z=F.linear(h[torch.arange(len(probe),device='cuda'),query[probe]].float(),model.backbone.transformer.ff_out.weight[token_ids].float())
        error=float((q-z).abs().max())
        assert error<.03,error
    result={'task':task,'split':'fold_1 original train/valid only','n':{p:len(y[p]) for p in y},
            'prefix_full_forward_max_error':error,'variants':{}}
    plan=a.read(RUN/'plan.json')
    for name,head_lr,block_lr in [('original_lr_fp32',.001,.00001),('balanced_lr_fp32',.0001,.0001)]:
        model.load_state_dict(selected_initial,strict=False)
        optimizer,handles,manifest=a.configure(model,'last_block_token_head',{**plan,'head_lr':head_lr,'block_lr':block_lr})
        rng=np.random.default_rng(1)
        best=None;history=[];bad=0
        for epoch in range(1,31):
            model.train()
            order=rng.permutation(len(rows['train']))
            online=0.
            for start in range(0,len(order),128):
                effective=order[start:start+128]
                optimizer.zero_grad(set_to_none=True)
                for m in range(0,len(effective),64):
                    selected=effective[m:m+64]
                    z=forward(rows['train'][selected])
                    loss=F.cross_entropy(z,labels['train'][selected],reduction='sum')/len(effective)
                    loss.backward();online+=float(loss.detach())*len(effective)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
                optimizer.step()
            model.eval()
            s=dict(epoch=epoch,online_train_ce=online/len(order),train=evaluate('train'),valid=evaluate('valid'))
            history.append(s);print(task,name,s,flush=True)
            if best is None or s['valid']['ce']<best['valid']['ce']-1e-4:
                best=s;bad=0
                torch.save({n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad},out/(task+'_'+name+'_best.pt'))
            else:bad+=1
            if bad>=5:break
        for handle in handles:handle.remove()
        result['variants'][name]=dict(best=best,history=history,head_lr=head_lr,block_lr=block_lr,
            readout='FP32 original two vocabulary rows, no added classifier',trainable=manifest)
        a.write(out/(task+'_pilot.json'),result)
    del prefix,features
    torch.cuda.empty_cache()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    model,identity=a.load(a.REFERENCE/'checkpoint','cuda');initial=a.model_state(model)
    a.write(args.out/'plan.json',dict(created_utc=a.now(),identity=identity,source_sha256=a.sha(__file__),
        tasks=['t1-others_cdr3b','t1-cdr3ab'],use='train/valid diagnosis only; no benchmark test access',
        variants=[{'head_lr':.001,'block_lr':.00001},{'head_lr':.0001,'block_lr':.0001}],
        max_epochs=30,patience=5,seed=1,batch_size=128,micro_batch_size=64,precision='BF16 backbone, FP32 output projection'))
    results={}
    for task in ('t1-others_cdr3b','t1-cdr3ab'):
        model.load_state_dict(initial,strict=True)
        results[task]=pilot(model,identity,task,args.out)
    a.write(args.out/'summary.json',dict(status='complete',completed_utc=a.now(),tasks=results))


if __name__=='__main__':main()
