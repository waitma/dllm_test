"""In pllm run python -m scripts.research.train_bert_opd_disagreement --out /absolute/run.

Train two students together so they see exactly the same one-step rollouts and mined pairs.
"""
import argparse
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F
from scripts.research.bert_mlm_data import CompleteEpochBatchSampler, IndexedPreparedDataset, sha, write_json
from scripts.research.train_bert_onestep_opd import (
    AMINO_ACIDS, OPDRecipe, load_simple_teacher, load_student_and_data_tools, one_step_state,
    teacher_predictions, visible_correct_mask,
)
from scripts.research.train_full_ab_opd import EXTERNAL, antibody_view
from scripts.research.train_v14_1_bert_ddp import save_full_checkpoint
from scripts.research.train_v14_1_diffusion_ddp import make_cosine_scheduler

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'output/bert_v141_77m_fullab_six_teacher_opd_20261203'
ARMS=('hard','teacher')
SEED=20261281
read=lambda p:json.loads(p.read_text())


def mine_pairs(q, valid, observed, truth, actor_choice, rng):
    """Flat AA20 probabilities on visible sites. Return matched indices, alternatives and soft edit targets."""
    top_prob,top=q.max(-1)
    strict=(q==top_prob[...,None]).sum(-1)==1
    votes=(top==truth)&valid&strict
    covered=valid.all(0)
    rescue=covered & (observed!=truth) & (actor_choice==observed) & (votes.sum(0)==1)
    propose=valid & strict & (top!=observed)
    traps=covered & (observed==truth) & propose.any(0) & votes.any(0)
    pos=rescue.nonzero().flatten()
    neg=traps.nonzero().flatten()
    count=min(len(pos),len(neg))
    def sample(idx):
        return idx[torch.randperm(len(idx),generator=rng,device=q.device)[:count]]
    pos,neg=sample(pos),sample(neg)
    sites=torch.cat((pos,neg))
    # For a false alarm, pit the teacher's strongest wrong alternative against the original.
    copy=q.gather(2,observed.expand(len(q),-1)[...,None]).squeeze(-1)
    proposal_odds=(top_prob.clamp_min(1e-12).log()-copy.clamp_min(1e-12).log()).masked_fill(~propose,-torch.inf)
    proposer=proposal_odds[:,neg].argmax(0)
    alt=torch.cat((truth[pos],top[proposer,neg]))
    alt_mass=q[:,sites].gather(2,alt.expand(len(q),-1)[...,None]).squeeze(-1)
    edit=alt_mass/(alt_mass+copy[:,sites]).clamp_min(1e-12)
    label=torch.arange(len(sites),device=q.device)<count
    support=torch.where(label,edit,1-edit).masked_fill(~votes[:,sites],-torch.inf)
    teacher=support.argmax(0)
    hint=edit.gather(0,teacher[None]).squeeze(0)
    return sites,alt,label.float(),hint,teacher,proposer


def pair_loss(z,indices,observed,alt,label,hint,arm):
    if not len(indices):
        return z.sum()*0
    margin=z[indices,alt]-z[indices,observed[indices]]
    target=label if arm=='hard' else .5*(label+hint)
    return F.binary_cross_entropy_with_logits(margin,target)


def save_pair(out,models,opts,schedules,state):
    """Publish both arms in one directory rename; a receipt identifies the committed pair."""
    roots=[out,Path('/personal_fast_storage/dllm_test')/out.name]
    for root in roots:
        try:
            root.mkdir(parents=True,exist_ok=True)
            dest=root/f"pair-{state['step']}"
            if not dest.exists():
                with tempfile.TemporaryDirectory(dir=root,prefix='.pair-') as temp:
                    stage=Path(temp)/'commit'
                    for arm in ARMS:
                        save_full_checkpoint(stage/arm,models[arm],opts[arm],schedules[arm],dict(state,arm=arm),0,1)
                    stage.rename(dest)
            paths={arm:str(dest/arm/'checkpoints'/f"checkpoint-{state['step']}") for arm in ARMS}
            for arm,path in paths.items():
                if read(Path(path)/'state.json')!=dict(state,arm=arm):
                    raise ValueError('Checkpoint metadata mismatch')
            write_json(out/'last_pair.json',dict(**state,checkpoints=paths))
            return
        except OSError as exc:
            if root==roots[-1] or exc.errno not in (errno.ENOSPC,errno.EDQUOT):
                raise


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'trainer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=read(SOURCE/'plan.json')
    parent=Path(previous['native'])
    index=SOURCE/'data/index.json'
    data=IndexedPreparedDataset(index,'train')
    assert sha(index)==previous['index_sha256'] and sha(parent/'model.safetensors')==previous['native_sha256']
    steps,batch=64,16
    plan=dict(parent=str(parent),parent_sha256=previous['native_sha256'],steps=steps,batch=batch,
              train_seed=SEED,index_sha256=previous['index_sha256'],teachers=EXTERNAL+['native_bert'],
              lr=3e-6,warmup=8,weight_decay=.01,pair_weight=.25,hint_fraction=.5,script_sha256=sha(Path(__file__)))
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    if (out/'plan.json').exists() and read(out/'plan.json')!=plan:raise ValueError('Run plan changed')
    write_json(out/'plan.json',plan)
    saved=read(out/'last_pair.json') if (out/'last_pair.json').exists() else None
    if saved and saved['plan_hash']!=fingerprint:raise ValueError('Saved pair belongs to a different plan')
    start=saved['step'] if saved else 0
    if start==steps:return
    torch.manual_seed(SEED)
    device=torch.device('cuda')
    def load(path):
        return load_student_and_data_tools(path,OPDRecipe(),device)
    native,collator,_,_=load(parent)
    native.eval().requires_grad_(False)
    aa=torch.tensor(native.tokenizer.encode_residues(AMINO_ACIDS),device=device)
    teachers=[load_simple_teacher(n,device,bf16=True) for n in EXTERNAL]
    models,opts,schedules={},{},{}
    for arm in ARMS:
        path=Path(saved['checkpoints'][arm]) if saved else parent
        models[arm]=load(path)[0].train().requires_grad_(True)
        opts[arm]=torch.optim.AdamW(models[arm].parameters(),lr=plan['lr'],weight_decay=plan['weight_decay'])
        schedules[arm]=make_cosine_scheduler(opts[arm],steps,plan['warmup'],min_ratio=.1)
        if saved:
            opts[arm].load_state_dict(torch.load(path/'optimizer.pt',map_location=device,weights_only=True))
            schedules[arm].load_state_dict(torch.load(path/'scheduler.pt',map_location='cpu',weights_only=True))
    sampler=CompleteEpochBatchSampler(len(data),batch,0,1,SEED,0,start_batch=start,max_batches=steps-start)
    for step,ids in enumerate(sampler,start+1):
        seed=SEED+step
        actor=ARMS[(step-1)%2]
        rng=torch.Generator(device=device).manual_seed(seed)
        raw=collator(antibody_view([data[i] for i in ids]))
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            policy=models[actor].eval()
            state,clean,mask,errors=one_step_state(policy,raw,aa,rng,.25,.5)
            visible=visible_correct_mask(state,clean,aa)|errors
            obs=state['input_ids'][visible][:,None].eq(aa).long().argmax(-1)
            truth=clean[visible][:,None].eq(aa).long().argmax(-1)
            def logits(model):
                return model.denoise(**model.feature_args(state))[0]
            actor_choice=logits(policy)[visible].float().index_select(1,aa).argmax(-1)
            pred,valid=teacher_predictions(teachers,state,mask,visible,native.tokenizer)
            take=visible[mask|visible]
            native_q=logits(native)[visible].float().index_select(1,aa).softmax(-1)
            q=torch.cat((pred[:,take],native_q[None]))
            valid=torch.cat((valid[:,take],torch.ones_like(valid[:1,take])))
            sites,alt,label,hint,support,proposer=mine_pairs(q,valid,obs,truth,actor_choice,rng)
        n=len(proposer)
        row=dict(step=step,records_seen=batch*step,actor=actor,pairs_each=n,
                 rescue_teacher=torch.bincount(support[:n],minlength=len(q)).tolist(),
                 false_alarm_teacher=torch.bincount(proposer,minlength=len(q)).tolist(),
                 mask_sites=int(mask.sum()),error_sites=int(errors.sum()),visible_sites=int(visible.sum()))
        # The only difference between arms on this batch is the binary target in the additional pair loss.
        for arm in ARMS:
            torch.manual_seed(seed)
            model=models[arm].train()
            opts[arm].zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=logits(model).float()
                groups=[F.cross_entropy(z[g],clean[g]) for g in (mask,visible) if g.any()]
                base=torch.stack(groups).mean()
                extra=pair_loss(z[visible].index_select(1,aa),sites,obs,alt,label,hint,arm)
                loss=base+plan['pair_weight']*extra
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opts[arm].step()
            schedules[arm].step()
            row[arm]=dict(loss=float(loss.detach()),pair_loss=float(extra.detach()),grad_norm=float(norm))
        write_json(out/f'batch-{step:03d}.json',row)
        write_json(out/'progress.json',row)
        if step in (1,16,32,64):print(json.dumps(row),flush=True)
        if step in (32,64):
            save_pair(out,models,opts,schedules,dict(step=step,optimizer_updates=step,records_seen=batch*step,
                                                   plan_hash=fingerprint,parent_dir=str(parent)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out.resolve())
