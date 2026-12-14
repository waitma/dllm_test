"""Qualify the actual frozen V10 model on real V9 records without starting a run.

Activate pllm; python -B -m scripts.research.verify_bert_v10 --run ABS --device cuda
Add --profile for three length2048 AdamW steps per candidate microbatch. These
checks do not log to W&B or submit a task; formal eight-rank checks stay required.
"""
import argparse
from contextlib import nullcontext
from copy import deepcopy
import gc
import json
from pathlib import Path

import torch

from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v10_airgen import V10Collator, V10Model, ARCHITECTURE, corrupt
from dllm.pipelines.immune_llada.fixed_chain.v9_bert import V9Collator
from scripts.research.bert_mlm_data import sha, write_json, IndexedPreparedDataset
from scripts.research.bert_mlm_objectives import components
from scripts.research.run_bert_mlm import expected_parameter_count


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--profile',action='store_true')
    args=parser.parse_args()
    run=args.run.resolve()
    plan=json.loads((run/'bundle/plan.json').read_text())
    if (plan['architecture']!=ARCHITECTURE
            or sha(run/'bundle/plan.json')!=json.loads((run/'bundle/direct_launch.json').read_text())['plan_sha256']):
        raise ValueError('V10 plan identity changed')
    for path,digest in plan['sources'].items():
        if sha(path)!=digest:raise ValueError('V10 source changed: '+path)
    reference=json.loads(Path(plan['reference_plan']).read_text())
    if sha(plan['reference_plan'])!=plan['reference_plan_sha256']:
        raise ValueError('Reference V9 plan changed')
    unchanged=['training','budget','objective','recipe','data_index','data_index_sha256',
               'data_dir','family_prediction','smoke_indices','initialization']
    assert all(plan[k]==reference[k] for k in unchanged)
    config=FixedChainConfig(**plan['model'])
    spec=plan['family_prediction']
    dataset=IndexedPreparedDataset(plan['data_index'])
    collator=V10Collator(config,family_spec=spec)
    previous=V9Collator(FixedChainConfig(**reference['model']),family_spec=spec)
    rows=[dataset[i] for i in plan['smoke_indices']]
    selected,groups=[],set()
    for row in rows:
        key=(row.source,row.task_type,row.labels.get('relation'))
        if key not in groups:
            selected.append(row);groups.add(key)
    # Include a train-fitted family label and all selected source/task classes.
    selected=rows[:2]+selected
    for start in range(0,len(rows),16):
        left=previous(rows[start:start+16]);right=collator(rows[start:start+16])
        assert left.keys()==right.keys()
        assert all(torch.equal(left[k],right[k]) for k in left)
        left=corrupt(left,collator.tokenizer,torch.Generator().manual_seed(42000+start))
        right=corrupt(right,collator.tokenizer,torch.Generator().manual_seed(42000+start))
        assert all(torch.equal(left[k],right[k]) for k in left)
    del rows
    torch.manual_seed(plan['training']['seed'])
    device=torch.device(args.device)
    model=V10Model(config,family_spec=spec).to(device)
    assert sum(p.numel() for p in model.parameters())==expected_parameter_count(plan)
    model.backbone.set_activation_checkpointing('whole_layer')
    optimizer=torch.optim.AdamW(model.parameters(),lr=plan['training']['learning_rate'],
        betas=tuple(plan['training']['adam_betas']),eps=plan['training']['adam_epsilon'],
        weight_decay=plan['training']['weight_decay'])
    losses=[]
    for offset in range(0,len(selected),2):
        raw=collator(selected[offset:offset+2])
        batch={k:v.to(device) for k,v in corrupt(raw,model.tokenizer,torch.Generator().manual_seed(42+offset)).items()}
        optimizer.zero_grad(set_to_none=True)
        context=torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext()
        with context:
            result=model(**batch)
            loss=(result['loss_sum']/batch['labels'].ne(-100).sum().clamp_min(1)
                  +model.family_loss_weight*result['family_loss_sum']/batch['family_labels'].ne(-100).sum().clamp_min(1))
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(),plan['training']['gradient_clip'],error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    directory=run/'qualification'
    directory.mkdir(exist_ok=True)
    report=dict(status='passed',device=str(device),plan_sha256=sha(run/'bundle/plan.json'),
        parameters=expected_parameter_count(plan),reference_parameters=75741903,
        byte_identical_v9_collation_and_corruption_records=len(plan['smoke_indices']),
        real_gradient_records=len(selected),real_gradient_groups=len(groups),losses=losses,
        unchanged_plan_fields=unchanged,submitted=False,formal_training_started=False,
        esm_or_bert_pretrained_weights_loaded=False)
    write_json(directory/(args.device+'_checks.json'),report)
    print(json.dumps(report),flush=True)
    del model,optimizer,result,loss,batch,selected,dataset
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    if args.profile:
        if device.type!='cuda':raise ValueError('Memory profiling requires CUDA')
        from scripts.research import profile_bert_mlm as profile
        profile.BertMLMCollator,profile.BertMLMModel,profile.corrupt,_=components(
            plan['objective'],spec,plan['architecture'])
        attempts=[]
        for micro in (64,32,16,8):
            try:
                result=profile.attempt(config,micro,config.max_length,device)
            except torch.cuda.OutOfMemoryError:
                result=dict(status='oom',micro_batch=micro,length=config.max_length)
            attempts.append(result)
            print(json.dumps(result),flush=True)
            gc.collect();torch.cuda.empty_cache()
            if result['status']=='passed':break
        write_json(directory/'single_gpu_profile.json',dict(status=attempts[-1]['status'],
            plan_sha256=sha(run/'bundle/plan.json'),reports=attempts,
            eight_rank_profile_still_required=True,global_batch=plan['training']['global_batch']))
        if attempts[-1]['status']!='passed':raise RuntimeError('No safe V10 microbatch')


if __name__=='__main__':
    main()
