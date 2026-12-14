"""Controlled short H3 continuation from the pinned latest diffusion snapshot.

Activate pllm; python THIS_FILE --run ABS --action prepare|gate|run.
Writes independent local adaptation checkpoints only. This tests short H3
continuation objectives, NOT the historical 58000-step edit-loss contribution.
"""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import load,verified,inputs,write,sha
from scripts.downstream.prepare_cdr_edit_rounds import receptor_key


def digest(s):return hashlib.sha256(s.encode()).hexdigest()


def prepare(args):
    parent=verified(args);folder=args.run/'continuation_control';folder.mkdir(exist_ok=False)
    prior=json.loads((args.run/'cohorts.json').read_text())+json.loads((args.run/'round3_transition/cohorts.json').read_text())
    used={x['group'] for x in prior};audit=json.loads((args.run/'data_audit.json').read_text())
    assert audit['exclusions']['exact_pair_seen_in_training']==0
    source=next(Path(p) for p in audit['files'] if p.endswith('/valid/oas-00000.jsonl'))
    previous=next(Path(p) for p in audit['files'] if p.endswith('/token_valid_disjoint.jsonl'))
    assert sha(source)==audit['files'][str(source)] and sha(previous)==audit['files'][str(previous)]
    old=[json.loads(l)['record'] for l in previous.read_text().splitlines()]
    excluded_h={r['chains'][r['chain_roles'].index('antibody_heavy')] for r in old if 'antibody_heavy' in r['chain_roles']}
    excluded_h3={r['regions']['0']['CDR3'] for r in old if r.get('source')=='oas_paired' and 'regions' in r}
    candidates={}
    for i,line in enumerate(source.read_text().splitlines()):
        r=json.loads(line)
        if r['chain_roles']!=['antibody_heavy','antibody_light']:continue
        h,l=r['chains']
        if len(h)>=167 or len(l)>=135 or not set(h+l)<=set('ACDEFGHIKLMNPQRSTVWY'):continue
        if not all(r.get('regions',{}).get(str(c),{}).get(n) for c in (0,1) for n in ('FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4')):continue
        if h in excluded_h or r['regions']['0']['CDR3'] in excluded_h3:continue
        key=receptor_key(r);candidates[key]=dict(key=key,record=r,source_row=i)
    parents={k:k for k in candidates};seen={}
    def find(k):
        while parents[k]!=k:parents[k]=parents[parents[k]];k=parents[k]
        return k
    for k,item in candidates.items():
        r=item['record'];cluster=ast.literal_eval(r['metadata']['ab_cluster_key'])[0]
        for tag in ['H:'+r['chains'][0],'H3:'+r['regions']['0']['CDR3'],'cluster:'+cluster]:
            if tag in seen:parents[find(k)]=find(seen[tag])
            else:seen[tag]=k
    groups=defaultdict(list)
    for k in sorted(candidates):groups[find(k)].append(k)
    held=[]
    for members in groups.values():
        group=digest('|'.join(sorted(members)))
        if group in used:continue
        k=min(members,key=lambda x:digest('cdr-continuation-record-v1:'+x))
        held.append({**candidates[k],'group':group})
    held.sort(key=lambda x:digest('cdr-continuation-heldout-v1:'+x['group']))
    held=held[:512]
    for i,x in enumerate(held):x.update(mode='H3',case_id=x['key']+':H3',seed=2026102920+i)
    assert len(held)==512 and not {x['group'] for x in held}&used
    # Exclude every visible validation/benchmark heavy or exact H3 from the
    # NEW continuation data. This does not erase historical pretraining exposure.
    all_valid=[json.loads(l) for l in source.read_text().splitlines()]
    forbidden_h={r['chains'][0] for r in all_valid};forbidden_h3={r['regions']['0']['CDR3'] for r in all_valid}
    for r in json.loads((args.run/'sab23/cases.json').read_text()):
        forbidden_h.add(r['gold_h'])
        if r['mode']=='H3':forbidden_h3.add(''.join(r['gold_h'][i] for i in r['mask_h']))
    trainplan=json.loads((ROOT/'output/diffusion_bert287000_cdr_4gpu_wandbfix_20261026/launch/plan.json').read_text())
    index=json.loads(Path(trainplan['data_index']).read_text())
    train_source=next(Path(s['path']) for s in index['shards'] if s['split']=='train' and s['source']=='oas')
    pool={};read=0
    with train_source.open() as stream:
        for i,line in enumerate(stream):
            if i>=65536:break
            read+=1;r=json.loads(line)
            if r['chain_roles']!=['antibody_heavy','antibody_light']:continue
            h,l=r['chains'];h3=r.get('regions',{}).get('0',{}).get('CDR3')
            if not h3 or len(h)>=167 or len(l)>=135 or not set(h+l)<=set('ACDEFGHIKLMNPQRSTVWY'):continue
            if h in forbidden_h or h3 in forbidden_h3:continue
            key=receptor_key(r);pool[key]=dict(key=key,record=r,source_row=i,mode='H3',case_id=key+':H3',seed=20261029)
    train=sorted(pool.values(),key=lambda x:digest('cdr-continuation-train-v1:'+x['key']))[:4096]
    assert len(train)==4096
    write(folder/'train.json',train);write(folder/'heldout.json',held)
    spec=dict(schema='local_cdr_continuation_v1',parent_model_sha=parent['snapshot']['model_sha256'],
        source_sha=sha(__file__),train_sha=sha(folder/'train.json'),heldout_sha=sha(folder/'heldout.json'),
        train_source=str(train_source),train_source_sha=sha(train_source),train_pool_lines=read,
        heldout_source_sha=sha(source),previous_groups_excluded=len(used),
        arms=['mask_only','random_edit','self_edit','self_edit_keep1'],steps=256,batch=16,views=2,
        optimizer=dict(name='AdamW',lr=1e-5,minimum_lr=1e-6,warmup=16,weight_decay=.01,clip=.5),seed=20261029,
        noise='all-mask H3 with probability.75; other.25 all-mask control / uniform-other20AA random.5 complementary / frozen58000 cold-greedy draft; self_edit_keep1 changes keep .1 to1',
        loss='full trained token vocabulary CE; per-record H3 length normalization; masked1/1.05, random/self replaced1/.55 and kept keep/.55; relation hidden but not supervised, same across arms',
        evaluation='all512 fresh groups H3 cold1 and post-T2T argmax; all endpoints only, no best-step choice, FP32 evaluation; compare every arm to unadapted and mask_only with paired99% intervals',
        claim='short task-specific continuation from58000; new CDR edit training, NOT matched original whole-chain edit-loss ablation from BERT; fixed framework/other chain/EOS; no official training changed')
    write(folder/'plan.json',spec);print('CONTINUATION PLAN FROZEN',flush=True)


def make_views(f,target,gold,teacher,allowed,mask_id,arm,generator):
    import torch
    b=len(target);edit=torch.rand(b,generator=generator)<.25
    draw=torch.rand(target.shape,generator=generator)<.5
    random=torch.randint(len(allowed)-1,target.shape,generator=generator)
    clean=gold.cpu();lookup=torch.full((int(allowed.max())+1,),-1,dtype=torch.long)
    lookup[allowed.cpu()]=torch.arange(len(allowed));original=lookup[clean.clamp_max(len(lookup)-1)]
    random+=random.ge(original);random_ids=allowed.cpu()[random]
    ids=[];weights=[]
    for view in range(2):
        canvas=f['input_ids'].clone();weight=target.float()/1.05
        if arm!='mask_only':
            e=edit.to(target.device)[:,None]&target
            if arm=='random_edit':
                replace=(draw if view==0 else ~draw).to(target.device)&e
                canvas[e]=gold[e];canvas[replace]=random_ids.to(target.device)[replace]
                weight[e]=torch.where(replace[e],1/.55,.1/.55)
            else:
                canvas[e]=teacher[e];wrong=canvas.ne(gold)&e
                keep=1. if arm=='self_edit_keep1' else .1
                weight[e]=torch.where(wrong[e],1/.55,keep/.55)
        assert torch.equal(canvas[~target],f['input_ids'][~target])
        ids.append(canvas);weights.append(weight/target.sum(1,keepdim=True))
    return torch.cat(ids),torch.cat(weights)


def evaluate(model,cases,device):
    import torch
    model.eval();allowed=torch.tensor(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),device=device);rows=[]
    with torch.inference_mode():
        for offset in range(0,len(cases),16):
            chunk=cases[offset:offset+16];f,t,gold=inputs(model,chunk,device)
            logits,_=model.denoise(**f);draft=allowed[logits[...,allowed].argmax(-1)]
            ids=f['input_ids'].clone();ids[t]=draft[t]
            logits,_=model.denoise(**{**f,'input_ids':ids});edited=allowed[logits[...,allowed].argmax(-1)]
            for i,c in enumerate(chunk):
                truth=gold[i,t[i]].tolist()
                for name,pred in [('cold1',draft),('post_edit',edited)]:
                    prediction=pred[i,t[i]].tolist();correct=sum(a==b for a,b in zip(prediction,truth))
                    rows.append(dict(case_id=c['case_id'],decoder=name,prediction=prediction,truth=truth,aar=correct/len(truth)))
    return rows


def run(args):
    import numpy as np
    import torch
    from torch.nn import functional as F
    folder=args.run/'continuation_control';plan=json.loads((folder/'plan.json').read_text())
    assert sha(__file__)==plan['source_sha']
    for name in ['train','heldout']:assert sha(folder/f'{name}.json')==plan[name+'_sha']
    model,bridge,parent=load(args);assert parent['snapshot']['model_sha256']==plan['parent_model_sha']
    train=json.loads((folder/'train.json').read_text());held=json.loads((folder/'heldout.json').read_text())
    backup={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    allowed=torch.tensor(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),device=args.device)
    all_rows=[];baseline=evaluate(model,held,args.device)
    write(folder/'unadapted_predictions.json',baseline);all_rows.extend(dict(**x,arm='unadapted') for x in baseline)
    teachers={}
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for offset in range(0,len(train),32):
            chunk=train[offset:offset+32];f,t,_=inputs(model,chunk,args.device)
            logits,_=model.denoise(**f);draft=allowed[logits[...,allowed].argmax(-1)]
            for i,c in enumerate(chunk):teachers[c['key']]=draft[i,t[i]].cpu().tolist()
    write(folder/'frozen_teachers.json',teachers)
    for arm in plan['arms']:
        output=folder/arm
        if (output/'summary.json').exists():
            receipt=json.loads((output/'adaptation_receipt.json').read_text())
            assert receipt['plan_sha']==sha(folder/'plan.json')
            assert sha(output/'checkpoint/model.safetensors')==receipt['model_sha']
            rows=json.loads((output/'predictions.json').read_text());all_rows.extend(dict(**x,arm=arm) for x in rows)
            continue
        output.mkdir(exist_ok=False);start=time.time()
        model.load_state_dict(backup,strict=True);model.train().requires_grad_(True);torch.manual_seed(plan['seed'])
        opt=torch.optim.AdamW(model.parameters(),lr=plan['optimizer']['lr'],weight_decay=.01)
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(plan['seed'])).tolist()
        generator=torch.Generator().manual_seed(plan['seed']);logs=[]
        for step in range(plan['steps']):
            idx=[order[(step*plan['batch']+j)%len(order)] for j in range(plan['batch'])]
            chunk=[train[i] for i in idx];f,t,gold=inputs(model,chunk,args.device)
            teacher=f['input_ids'].clone()
            for i,c in enumerate(chunk):teacher[i,t[i]]=torch.tensor(teachers[c['key']],device=args.device)
            ids,weights=make_views(f,t,gold,teacher,allowed,model.tokenizer.mask_token_id,arm,generator)
            features={k:v.repeat((2,)+(1,)*(v.ndim-1)) for k,v in f.items()};features['input_ids']=ids
            labels=gold.repeat(2,1);selected=t.repeat(2,1)
            progress=max(0,step-plan['optimizer']['warmup'])/max(1,plan['steps']-plan['optimizer']['warmup'])
            lr=1e-6+(1e-5-1e-6)*(1+math.cos(math.pi*progress))/2
            if step<16:lr=1e-5*(step+1)/16
            for group in opt.param_groups:group['lr']=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,_=model.denoise(**features)
                ce=F.cross_entropy(logits[selected].float(),labels[selected],reduction='none')
                loss=(ce*weights[selected]).sum()/len(ids)
            assert torch.isfinite(loss);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True);opt.step()
            logs.append(dict(step=step+1,loss=float(loss.detach()),grad_norm_pre_clip=float(norm),lr=lr))
            if (step+1)%16==0:
                write(output/'train_log.json',logs);print(arm,step+1,'/',plan['steps'],logs[-1],flush=True)
        del opt;model.eval().requires_grad_(False);torch.cuda.empty_cache()
        model.save_pretrained(output/'checkpoint')
        write(output/'adaptation_receipt.json',dict(status='complete',arm=arm,parent_model_sha=plan['parent_model_sha'],
            model_sha=sha(output/'checkpoint/model.safetensors'),steps=plan['steps'],plan_sha=sha(folder/'plan.json'),
            elapsed_seconds=time.time()-start,scope=plan['claim']))
        rows=evaluate(model,held,args.device);write(output/'predictions.json',rows)
        all_rows.extend(dict(**x,arm=arm) for x in rows)
        write(output/'summary.json',dict(status='complete',aar={k:sum(x['aar'] for x in rows if x['decoder']==k)/512 for k in ['cold1','post_edit']}))
    from scripts.downstream.summarize_cdr_edit_evidence import intervals
    by={(x['arm'],x['decoder'],x['case_id']):x['aar'] for x in all_rows};comparisons=[]
    for arm in plan['arms']:
        for reference in ['unadapted','mask_only']:
            for decoder in ['cold1','post_edit']:
                delta=[100*(by[arm,decoder,c['case_id']]-by[reference,decoder,c['case_id']]) for c in held]
                comparisons.append(dict(arm=arm,reference=reference,decoder=decoder,**intervals(delta)))
    write(folder/'summary.json',dict(status='complete',n=512,plan_sha=sha(folder/'plan.json'),comparisons=comparisons,
        claim=plan['claim'],teacher_forward_samples=len(train),training_forward_samples_per_arm=plan['steps']*plan['batch']*2,
        prediction_files={arm:sha(folder/arm/'predictions.json') for arm in plan['arms']}))
    print('CONTINUATION CONTROLS COMPLETE',flush=True)


def gate(args):
    import torch
    from torch.nn import functional as F
    folder=args.run/'continuation_control';plan=json.loads((folder/'plan.json').read_text())
    assert sha(__file__)==plan['source_sha']
    model,bridge,parent=load(args);cases=json.loads((folder/'train.json').read_text())[:16]
    f,t,gold=inputs(model,cases,args.device)
    allowed=torch.tensor(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),device=args.device)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        logits,_=model.denoise(**f);teacher=allowed[logits[...,allowed].argmax(-1)].clone()
    # Inference tensors cannot participate in backward; copy their values.
    teacher=teacher.clone();model.train().requires_grad_(True);reports=[]
    for arm in plan['arms']:
        model.zero_grad(set_to_none=True)
        ids,weights=make_views(f,t,gold,teacher,allowed,model.tokenizer.mask_token_id,arm,torch.Generator().manual_seed(plan['seed']))
        features={k:v.repeat((2,)+(1,)*(v.ndim-1)) for k,v in f.items()};features['input_ids']=ids
        selected=t.repeat(2,1);labels=gold.repeat(2,1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits,_=model.denoise(**features)
            ce=F.cross_entropy(logits[selected].float(),labels[selected],reduction='none')
            loss=(ce*weights[selected]).sum()/len(ids)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
        reports.append(dict(arm=arm,loss=float(loss.detach()),grad_norm_pre_clip=float(norm)))
    write(folder/'gate.json',dict(status='passed',batch_records=16,model_views=32,all_arms_backward_finite=True,
        no_optimizer_step=True,context_and_eos_unchanged=True,reports=reports,source_sha=sha(__file__)))
    print('CONTINUATION CUDA GATE PASSED',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--action',choices=['prepare','gate','run'],required=True);p.add_argument('--device',default='cuda:0')
    args=p.parse_args();assert args.run.is_absolute();globals()[args.action](args)


if __name__=='__main__':main()
