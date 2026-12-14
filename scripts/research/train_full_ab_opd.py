"""In pllm run torchrun --standalone --nproc_per_node=8 -m scripts.research.train_full_ab_opd --out /absolute/run --data /absolute/run/data.
Every global batch makes a new one-step partial fill and a full-parameter AdamW update.
Restart with the same command to resume the unfinished epoch from a complete checkpoint.
"""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from dllm.pipelines.immune_llada.data.records import BioSeqRecord
from scripts.research.bert_mlm_data import CompleteEpochBatchSampler, IndexedPreparedDataset, sha, write_json
from scripts.research.fit_bert_onestep_opd_projection import conditional_targets
from scripts.research.opd_complement import complementary_targets, auxiliary_mass_credit
from scripts.research.opd_edit_gate import edit_log_odds, edit_posterior, load_gate, replacement_kl
from scripts.research.prepare_full_ab_opd import ROLES
from scripts.research.train_bert_onestep_opd import (
    AMINO_ACIDS, OPDRecipe, V141_BERT_77M_DEFAULT, compute_opd_divergence, evaluate,
    load_simple_teacher, load_student_and_data_tools, one_step_state, teacher_predictions, visible_correct_mask,
)
from scripts.research.train_v14_1_bert_ddp import setup_distributed, save_full_checkpoint
from scripts.research.train_v14_1_diffusion_ddp import make_cosine_scheduler

EXTERNAL = ['ophiuchus_ab', 'ablang2', 'igbert', 'dplm_650m', 'esmc_600m']


def antibody_view(records):
    return [BioSeqRecord([c for c in r.chains if c.role in ROLES], 'antibody', r.source, split=r.split)
            for r in records]


class StudentForward(torch.nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, state):
        return self.student.denoise(**self.student.feature_args(state), output_hidden_states=True)


def reduce_sum(vector, world):
    if world > 1:
        dist.all_reduce(vector)
    return vector


def site_weights(mask_sites, error_sites, keep_sites, error_weight=1.):
    """Give masked and visible groups equal budgets, with visible CE frequency-weighted by default."""
    visible_mass = keep_sites + error_weight * error_sites
    groups = max(int(mask_sites > 0) + int(visible_mass > 0), 1)
    return (1 / (groups * max(mask_sites, 1)), error_weight / (groups * max(visible_mass, 1)),
            1 / (groups * max(visible_mass, 1)))


def step_loss(wrapped, native, teachers, inputs, aa, scale, teacher_target='best', gate=None, gate_student=None):
    state, clean, mask, errors = inputs
    z, hidden = wrapped(state)
    query = mask | errors
    keep = visible_correct_mask(state,clean,aa)
    keep_ce = F.cross_entropy(z[keep].float(),clean[keep],reduction='sum')
    split = teacher_target.startswith('split-')
    visible = keep | errors
    scored = (query | visible) if gate is not None else query
    if gate is not None:
        visible_logits = z[visible].float().index_select(1,aa)
    z = z[query].float()
    z_aa = z.index_select(-1, aa)
    objective = z_aa.sum()*0 + scale[3]*keep_ce
    stats = torch.zeros(23 if split else (13 if teacher_target=='best' else 20),device=z.device)
    stats[12] = keep_ce.detach()
    if not scored.any():
        return objective, stats
    labels = clean[query]
    classes = labels[:,None].eq(aa).long().argmax(1)
    wrong = state['input_ids'][query][:,None].eq(aa).long().argmax(1).masked_fill(mask[query],-1)
    with torch.no_grad():
        native_z, native_h = native.denoise(**native.feature_args(state),output_hidden_states=True)
        q, valid = teacher_predictions(teachers,state,mask,scored & ~mask,native.tokenizer)
        native_q = native_z[scored].float().index_select(-1,aa).softmax(-1)
        q = torch.cat((q,native_q[None]))
        valid = torch.cat((valid,torch.ones_like(valid[:1])))
    if gate is not None and visible.any():
        observed = state['input_ids'][visible][:,None].eq(aa)
        with torch.no_grad(), torch.autocast(z.device.type,enabled=False):
            frozen_z = gate_student.denoise(**gate_student.feature_args(state))[0]
            gate_q = frozen_z[visible].float().index_select(1,aa).softmax(-1)[None]
            gate_valid = torch.ones_like(visible[visible])[None]
            if teacher_target=='split-six':
                # The native BERT detector was calibrated with float32 inference.
                frozen_native = native.denoise(**native.feature_args(state))[0]
                native_gate_q = frozen_native[visible].float().index_select(1,aa).softmax(-1)
                at_visible = visible[scored]
                gate_q = torch.cat((gate_q,q[:-1,at_visible],native_gate_q[None]))
                gate_valid = torch.cat((gate_valid,valid[:,at_visible]))
            desired = edit_posterior(gate_q,gate_valid,observed,gate)
        odds = edit_log_odds(visible_logits,observed)
        y = errors[visible].float()
        # CE already includes hard binary supervision. Replacing half its target
        # changes BCE by exactly 0.5 * (y - desired) * odds.
        change = .5 * ((y-desired)*odds).sum()
        objective = objective + scale[3]*change
        stats[20:] = torch.stack((change.detach(),desired.sum(),(desired*y).sum()))
    if not query.any():
        return objective,stats
    with torch.no_grad():
        q,valid=q[:,query[scored]],valid[:,query[scored]]
        if teacher_target=='best':
            target, accepted, weights, *_ = conditional_targets(q,valid,classes,z_aa.detach(),wrong,True)
        else:
            mixed, matched, accepted, weights, details = complementary_targets(q,valid,classes,z_aa.detach(),wrong)
            target = mixed if split or teacher_target=='complement' else matched
            extra,cut=details[:2]
            stats[13:19]=auxiliary_mass_credit(extra,cut).sum((1,2))
            stats[19]=cut.sum(1).gt(1e-8).sum()
    ce = F.cross_entropy(z,labels,reduction='none')
    for group, factor, offset in [(mask[query],scale[0],0),(errors[query],scale[1],2)]:
        use = group & accepted
        if split and offset==2:
            kd = replacement_kl(z_aa[use],target[use],wrong[use])
        else:
            kd = compute_opd_divergence(z_aa[use],target[use],loss_type='forward_kl',temperature=1.)['loss_sum']
        ce_sum = ce[group].sum()
        objective = objective + factor*(ce_sum+kd)
        stats[offset] = ce_sum.detach()
        stats[offset+1] = kd.detach()
    pool = state['residue_mask'].bool() & state['eligible_mask'].bool() & state['attention_mask'].bool()
    active = query.any(1)
    w = pool.float() / pool.sum(1,keepdim=True).clamp_min(1)
    h = (hidden.float()*w[:,:,None]).sum(1)[active]
    t = (native_h.float()*w[:,:,None]).sum(1)[active]
    alignment = ((h-t).square().mean(-1)/t.square().mean(-1).clamp_min(1e-6)).sum()
    stats[4] = alignment.detach()
    stats[5] = accepted.sum()
    stats[6:12] = weights.sum(1)
    return objective+scale[2]*alignment, stats


def latest(out):
    checks = sorted((d for d in (out/'checkpoints').glob('checkpoint-*') if d.name.removeprefix('checkpoint-').isdigit()),
                    key=lambda d:int(d.name.split('-')[-1]))
    if not checks:
        return None
    ckpt = checks[-1]
    for name in ('state.json','optimizer.pt','scheduler.pt','research_config.json','immune_config.json','model.safetensors','vocabulary.json'):
        if not (ckpt/name).is_file():
            raise RuntimeError(f'Incomplete committed checkpoint {ckpt}: {name}')
    return ckpt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--parent',type=Path,default=V141_BERT_77M_DEFAULT)
    parser.add_argument('--native',type=Path,default=V141_BERT_77M_DEFAULT.parent/'checkpoint-62000')
    parser.add_argument('--global-batch',type=int,default=256)
    parser.add_argument('--microbatch',type=int,default=32)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--save-every',type=int,default=250)
    parser.add_argument('--save-at',type=int,nargs='*',default=[],help='Also evaluate and save at these global batch numbers')
    parser.add_argument('--val-every',type=int,default=250)
    parser.add_argument('--valid-size',type=int,default=256)
    parser.add_argument('--seed',type=int,default=20261203)
    parser.add_argument('--teacher-target',choices=['best','matched','complement','split-label','split-student','split-six'],default='best')
    parser.add_argument('--edit-gate',type=Path,help='Frozen detector coefficients fitted on training records')
    parser.add_argument('--lr',type=float,default=1e-5)
    parser.add_argument('--warmup',type=int,default=200)
    parser.add_argument('--yield-to-cloud',action='store_true',help='Local bootstrap: checkpoint and release the writer when distributed training arrives')
    parser.add_argument('--stop-after-batch',type=int,help='Interruption test; save a resumable checkpoint')
    parser.add_argument('--batch-offset',type=int,default=0,help='Skip this many global batches of the seeded training permutation')
    parser.add_argument('--limit-batches',type=int,help='Length of a bounded follow-up phase, with its own cosine schedule')
    args = parser.parse_args()
    if (args.edit_gate is not None) != (args.teacher_target in ('split-student','split-six')):
        parser.error('The two calibrated split modes require --edit-gate')
    if min(args.global_batch,args.microbatch,args.save_every,args.val_every,args.valid_size)<1 or args.workers<0:
        parser.error('Invalid batch, validation or save parameters')
    rank,world,local,device = setup_distributed()
    lanes=math.ceil(args.global_batch/args.microbatch)
    if device.type!='cuda' or args.global_batch%world or lanes%world:
        raise ValueError('Global batch and logical microbatch count must both divide over CUDA ranks')
    if args.yield_to_cloud and world!=1:
        parser.error('Only a single-GPU bootstrap can yield to the distributed writer')
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    handoff=out/'distributed_requested.json'
    if rank==0:
        lock=(out/'training.lock').open('a')
        if world>1:
            write_json(handoff,dict(world=world,unix_time=time.time()))
        if args.yield_to_cloud and handoff.exists():
            return
        fcntl.flock(lock,fcntl.LOCK_EX if world>1 else fcntl.LOCK_EX | fcntl.LOCK_NB)
    if world>1: dist.barrier()
    torch.manual_seed(args.seed)
    index = args.data/'index.json'
    train,valid = (IndexedPreparedDataset(index,split=s) for s in ['train','valid'])
    audit = json.loads((args.data/'audit.json').read_text())
    if len(train)!=audit['counts']['retained'] or sha(index)!=audit['train_index_sha256']:
        raise ValueError('Training index differs from frozen data audit')
    available=math.ceil(len(train)/args.global_batch)-args.batch_offset
    total=available if args.limit_batches is None else args.limit_batches
    if args.batch_offset<0 or not 1<=total<=available:
        parser.error('Training range exceeds the frozen data permutation')
    phase_records=min(total*args.global_batch,len(train)-args.batch_offset*args.global_batch)
    # Keep the original objective when reopening a historical run. New directories use retention supervision.
    old_plan = json.loads((out/'plan.json').read_text()) if (out/'plan.json').exists() else {}
    method = old_plan.get('method','full_bert_conditional_keep_frequency_v3')
    if method not in ('full_bert_conditional_best_v1','full_bert_conditional_keep_v2','full_bert_conditional_keep_frequency_v3'):
        raise ValueError(f'Unknown training objective: {method}')
    retention = method != 'full_bert_conditional_best_v1'
    plan=dict(parent=str(args.parent.resolve()),native=str(args.native.resolve()),teachers=EXTERNAL,
              parent_sha256=sha(args.parent/'model.safetensors'),native_sha256=sha(args.native/'model.safetensors'),
              index_sha256=audit['train_index_sha256'],global_batch=args.global_batch,microbatch=args.microbatch,
              logical_microbatches=lanes,seed=args.seed,lr=args.lr,warmup=args.warmup,valid_size=args.valid_size,
              total_batches=total,records=phase_records,epochs=1,method=method)
    if args.batch_offset or args.limit_batches is not None:
        plan.update(batch_offset=args.batch_offset,source_records=len(train),epochs=None)
    if args.teacher_target!='best':
        plan['teacher_target']=args.teacher_target
    split=args.teacher_target.startswith('split-')
    if split and method!='full_bert_conditional_keep_frequency_v3':
        parser.error('Split gate requires equal weight per visible site')
    if args.edit_gate:
        plan.update(edit_gate_sha256=sha(args.edit_gate),edit_gate_fraction=.5)
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    if rank==0:
        if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=plan:
            raise ValueError('Existing run has a different plan')
        write_json(out/'plan.json',plan)
    ckpt=latest(out)
    state=json.loads((ckpt/'state.json').read_text()) if ckpt else {}
    if state and state['plan_hash']!=fingerprint:
        raise ValueError('Checkpoint and requested plan differ')
    cursor=state.get('batch_cursor',0)
    updates=state.get('optimizer_updates',0)
    seen=state.get('records_seen',0)
    supervised=state.get('records_supervised',0)
    student,collator,_,family=load_student_and_data_tools(ckpt or args.parent, OPDRecipe(),device)
    native,_,_,nf=load_student_and_data_tools(args.native,OPDRecipe(),device)
    if family!='v14_1_bert' or nf!=family or native.config!=student.config:
        raise ValueError('Expected two matching native V14.1 BERTs')
    if (args.parent/'vocabulary.json').read_bytes()!=(args.native/'vocabulary.json').read_bytes():
        raise ValueError('Teacher and student vocabularies differ')
    student.train().requires_grad_(True)
    native.eval().requires_grad_(False)
    aa=torch.tensor(student.tokenizer.encode_residues(AMINO_ACIDS),device=device)
    wrapped=StudentForward(student)
    if world>1:
        wrapped=DistributedDataParallel(wrapped,device_ids=[local],broadcast_buffers=False,find_unused_parameters=True)
    optimizer=torch.optim.AdamW(student.parameters(),lr=args.lr,weight_decay=.01)
    scheduler=make_cosine_scheduler(optimizer,total,args.warmup,min_ratio=.1)
    if ckpt:
        optimizer.load_state_dict(torch.load(ckpt/'optimizer.pt',map_location=device,weights_only=True))
        scheduler.load_state_dict(torch.load(ckpt/'scheduler.pt',map_location='cpu',weights_only=True))
    if cursor==total:
        if seen!=phase_records: raise RuntimeError('Final cursor and record coverage disagree')
        if rank==0:write_json(out/'training_complete.json',dict(checkpoint=str(ckpt),**state))
        if world>1:dist.destroy_process_group()
        return
    teachers=[load_simple_teacher(n,device,bf16=True) for n in EXTERNAL]
    gate=gate_student=None
    if args.edit_gate:
        gate=load_gate(args.edit_gate,args.teacher_target,EXTERNAL+['native_bert'],device)
        gate_student=load_student_and_data_tools(args.parent,OPDRecipe(),device)[0].eval().requires_grad_(False)
    fixed=[]
    if rank==0:
        base=load_student_and_data_tools(args.parent,OPDRecipe(),device)[0] if ckpt else student
        val_rng=torch.Generator(device=device).manual_seed(args.seed+27)
        val_ids=random.Random(args.seed+26).sample(range(len(valid)),min(len(valid),args.valid_size))
        for offset in range(0,len(val_ids),16):
            recs=antibody_view([valid[i] for i in val_ids[offset:offset+16]])
            fixed.append(one_step_state(base,collator(recs),aa,val_rng,.25,.5))
        if ckpt:del base
        if not (out/'initial_validation.json').exists():
            write_json(out/'initial_validation.json',evaluate(student,fixed,include_visible=True))
        print(json.dumps(dict(event='ready',world=world,records=phase_records,cursor=cursor,
                  trainable=sum(p.numel() for p in student.parameters() if p.requires_grad))),flush=True)
    if world>1:dist.barrier()
    sampler=CompleteEpochBatchSampler(len(train),args.global_batch,rank,world,args.seed,0,
                                     start_batch=args.batch_offset+cursor,max_batches=total-cursor)
    loader=DataLoader(train,batch_sampler=sampler,collate_fn=antibody_view,num_workers=args.workers,
                      persistent_workers=args.workers>0)
    attempt=time.time_ns()
    for batch_no,records in enumerate(loader,cursor+1):
        student.train()
        global_n=min(args.global_batch,phase_records-(batch_no-1)*args.global_batch)
        local_lanes=lanes//world
        inputs=[]
        lane_seeds=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            # CompleteEpochBatchSampler takes order[rank::world]. This second stride
            # reconstructs the same logical microbatches on one or eight physical GPUs.
            for i in range(local_lanes):
                group=records[i::local_lanes]
                if not group:
                    raise ValueError('Empty logical microbatch in the final global batch')
                seed=args.seed+(args.batch_offset+batch_no)*lanes+rank+i*world
                lane_seeds.append(seed)
                rng=torch.Generator(device=device).manual_seed(seed)
                inputs.append(one_step_state(student,collator(group),aa,rng,.25,.5))
        counts=torch.zeros(6,dtype=torch.long,device=device)
        counts[0]=len(records)
        for state_batch,clean,mask,errors in inputs:
            query=mask|errors
            keep=visible_correct_mask(state_batch,clean,aa)
            counts[1]+=mask.sum()
            counts[2]+=errors.sum()
            counts[3]+=query.any(1).sum()
            counts[4]+=keep.sum()
            counts[5]+=(query|keep if retention else query).any(1).sum()
        n,nmask,nerr,active,nkeep,supervised_batch=reduce_sum(counts,world).tolist()
        if n!=global_n:raise RuntimeError('Global batch coverage mismatch')
        groups=int(nmask>0)+int(nerr>0)
        if retention:
            wm,we,wk=site_weights(nmask,nerr,nkeep,2. if method=='full_bert_conditional_keep_v2' else 1.)
        else:
            wm,we=[1/(max(groups,1)*max(count,1)) for count in (nmask,nerr)]
            wk=0.
        scale=[world*wm,world*we,world/max(active,1),world*wk]
        metrics=torch.zeros(23 if split else (13 if args.teacher_target=='best' else 20),device=device)
        lr=optimizer.param_groups[0]['lr']
        norm=0.
        if supervised_batch:
            optimizer.zero_grad(set_to_none=True)
            for i,inp in enumerate(inputs):
                torch.manual_seed(lane_seeds[i])
                sync=wrapped.no_sync() if world>1 and i+1<len(inputs) else nullcontext()
                with sync:
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        loss,stats=step_loss(wrapped,native,teachers,inp,aa,scale,args.teacher_target,gate,gate_student)
                    loss.backward()
                metrics+=stats
            norm=float(torch.nn.utils.clip_grad_norm_(student.parameters(),1.,error_if_nonfinite=True))
            optimizer.step()
            scheduler.step()
            updates+=1
        values=reduce_sum(metrics,world).tolist()
        seen+=n
        supervised+=supervised_batch
        state=dict(step=batch_no,batch_cursor=batch_no,optimizer_updates=updates,records_seen=seen,
                   records_supervised=supervised,runtime_world=world,plan_hash=fingerprint,student_family=family,parent_dir=str(args.parent))
        if rank==0:
            mask_loss=(values[0]+values[1])/max(nmask,1)
            error_loss=(values[2]+values[3])/max(nerr,1)
            row=dict(**state,lr=lr,grad_norm=norm,mask_sites=nmask,error_sites=nerr,active_records=active,
                     mask_loss=mask_loss,error_loss=error_loss,alignment=values[4]/max(active,1),
                     visible_correct_sites=nkeep,visible_correct_nll=values[12]/max(nkeep,1),
                     loss=wm*(values[0]+values[1])+we*(values[2]+values[3])+wk*values[12]+values[4]/max(active,1),
                     kd_sites=values[5],teacher_site_weights=dict(zip(EXTERNAL+['native_bert'],values[6:12])),
                     unix_time=time.time(),peak_gib=torch.cuda.max_memory_allocated()/2**30)
            if args.teacher_target!='best':
                row.update(candidate_auxiliary_mass=dict(zip(EXTERNAL+['native_bert'],values[13:19])),
                           candidate_changed_sites=int(values[19]))
            if gate is not None:
                row['loss']+=wk*values[20]
                row.update(soft_edit_probability=values[21]/max(nerr+nkeep,1),
                           soft_edit_probability_on_errors=values[22]/max(nerr,1))
            if batch_no==1 or batch_no%args.val_every==0 or batch_no==total or batch_no in args.save_at:
                row['validation']=evaluate(student,fixed,include_visible=True)
            with (out/f'metrics_{attempt}.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            write_json(out/'progress.json',row)
            if batch_no==1 or batch_no%25==0: print(json.dumps(row),flush=True)
        stop=args.stop_after_batch==batch_no or (args.yield_to_cloud and handoff.exists())
        if batch_no==1 or batch_no%args.save_every==0 or batch_no==total or stop or batch_no in args.save_at:
            ckpt=save_full_checkpoint(out,student,optimizer,scheduler,state,rank,world)
        if stop:break
    if state['batch_cursor']==total:
        if seen!=phase_records:raise RuntimeError('Incomplete training range')
        if rank==0:write_json(out/'training_complete.json',dict(checkpoint=str(ckpt),**state))
    if world>1:dist.destroy_process_group()


if __name__=='__main__':
    main()
