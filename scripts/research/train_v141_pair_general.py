"""In pllm run python -Bu -m scripts.research.train_v141_pair_general train joint_filtered after filter_v141_pair_candidates. Use evaluate for frozen panels and gdpa1 in protenix_abtcr for formal scoring."""
import argparse
import csv
from collections import defaultdict
from dataclasses import replace
import fcntl
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from scripts.research import train_v141_hl_similarity_pilot as base
from scripts.research import train_v141_pair_grpo as grpo
from scripts.research import train_v141_pair_rank_only as rank
from scripts.research.prepare_v141_pair_general import OUT, SEED, BATCH, STEPS
from scripts.research.bert_mlm_data import sha, write_json
from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord

PAIR_WEIGHT = 0.10
SAVE_EVERY = 128
ARMS = ('parent','short_grpo','control','joint')
FILTER_DIR = OUT.parent / 'v141_immunomatch_filter_20261203'


def inputs(name):
    spec = base.read(OUT/'data.json')['sets'][name]
    path = Path(spec['path'])
    assert sha(path) == spec['sha256']
    bundle = base.read(path)
    return [base.validate_prepared_row(r) for r in bundle['records']], bundle['candidates']


def checkpoint(arm):
    if arm == 'parent':
        return base.PARENT
    folder = grpo.OUT if arm == 'short_grpo' else OUT/arm
    ptr = base.read(folder/'latest_checkpoint.json')
    expected = 64 if arm == 'short_grpo' else STEPS
    assert ptr['step'] == expected
    return Path(ptr['path'])


def pairs(records, indices):
    return [replace(records[row[0]], chains=[records[row[0]].chains[0], records[j].chains[1]])
            for row in indices for j in row]


def scores(model, raw, count):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h, l = base.chain_vectors(model, raw)
    return (h*l).sum(1).reshape(-1, count)


def policy(model, raw, allowed=None):
    logits = scores(model, raw, 4)/rank.TEMP
    if allowed is not None:
        # A finite sentinel gives zero mass and keeps exact KL finite on excluded actions.
        logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
    return logits.log_softmax(1)


def load_action_mask():
    manifest = base.read(FILTER_DIR/'filter.json')
    assert manifest['train_sha256'] == base.read(OUT/'data.json')['sets']['train']['sha256']
    scores_path = FILTER_DIR/'scores.npz'
    assert sha(scores_path) == manifest['scores_sha256']
    with np.load(scores_path, allow_pickle=False) as arrays:
        mask = arrays['allowed']
    assert mask.dtype == np.bool_ and mask.shape == (STEPS*BATCH, 4) and mask[:,0].all()
    assert mask[:,1:].sum() == manifest['weak_negative_count']
    return torch.from_numpy(mask).to(base.DEVICE)


def train(arm):
    folder = OUT/arm
    use_pair_loss = arm in ('joint', 'joint_filtered')
    plan = dict(arm=arm, data_sha256=sha(OUT/'data.json'), parent_sha256=sha(base.PARENT/'model.safetensors'),
                parent=str(base.PARENT), steps=STEPS, batch=BATCH, seed=SEED, lr=base.LR, optimizer='fresh AdamW',
                mlm_weight=1., pair_weight=PAIR_WEIGHT if use_pair_loss else 0., group=grpo.GROUP,
                clip=grpo.CLIP, kl=grpo.KL_WEIGHT, temperature=rank.TEMP, starting_step=62000)
    action_mask = None
    if arm == 'joint_filtered':
        action_mask = load_action_mask()
        plan['filter_sha256'] = sha(FILTER_DIR/'filter.json')
    assert plan['parent_sha256']==base.read(base.PARENT_RUN/'complete.json')['model_sha256']
    if (folder/'plan.json').exists() and base.read(folder/'plan.json')!=plan:
        raise ValueError('Frozen plan differs')
    write_json(folder/'plan.json',plan)
    records, candidates = inputs('train')
    assert len(candidates) == STEPS*BATCH and all(len(c)==4 and len(set(c))==4 for c in candidates)
    ptr=folder/'latest_checkpoint.json'
    ckpt=Path(base.read(ptr)['path']) if ptr.exists() else base.PARENT
    start=base.read(ckpt/'state.json')['step'] if ptr.exists() else 0
    if start==STEPS:
        return
    assert start % grpo.ROLLOUT_BATCHES == 0
    model=base.load_model(ckpt).eval()
    collator=base.V141BERTCollator(model.config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=base.LR,betas=(0.9,0.98),weight_decay=0.01)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
    if start:
        optimizer.load_state_dict(torch.load(ckpt/'optimizer.pt',map_location=base.DEVICE,weights_only=True))
        scheduler.load_state_dict(torch.load(ckpt/'scheduler.pt',weights_only=True))
    ref=base.load_model(base.PARENT).eval().requires_grad_(False) if use_pair_loss else None
    log_path=folder/'train.jsonl'
    if log_path.exists():
        lines=log_path.read_text().splitlines()[:start]
        assert [json.loads(x)['step'] for x in lines] == list(range(1,start+1))
        log_path.write_text(''.join(x+'\n' for x in lines))
    with log_path.open('a') as log:
        for group in range(start,STEPS,grpo.ROLLOUT_BATCHES):
            rollout={}
            if ref is not None:
                with torch.no_grad():
                    for t in range(group,group+grpo.ROLLOUT_BATCHES):
                        chunk=candidates[t*BATCH:(t+1)*BATCH]
                        raw=collator(pairs(records,chunk))
                        allowed = None if action_mask is None else action_mask[t*BATCH:(t+1)*BATCH]
                        old=policy(model,raw,allowed)
                        generator=torch.Generator(device=base.DEVICE).manual_seed(SEED+t)
                        rollout[t]=(raw,allowed,policy(ref,raw,allowed),*grpo.sample_rollout(old,generator))
            for t in range(group,group+grpo.ROLLOUT_BATCHES):
                positives=[records[row[0]] for row in candidates[t*BATCH:(t+1)*BATCH]]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    total,n=base.supervised_tokens(model,collator(positives),SEED+t)
                    mlm=total/n
                mlm.backward()
                info=dict(step=t+1,mlm=mlm.item(),targets=n)
                if ref is not None:
                    raw,allowed,reference,actions,advantages,old=rollout[t]
                    pair_loss,kl,ratio=grpo.grpo_loss(policy(model,raw,allowed),reference,actions,advantages,old)
                    (PAIR_WEIGHT*pair_loss).backward()
                    info.update(grpo=pair_loss.item(),kl=kl.item(),sampled_correct=int(actions.eq(0).sum()))
                    if allowed is not None:
                        assert allowed.gather(1, actions).all()
                        info.update(groups_with_negatives=int(allowed[:,1:].any(1).sum()),
                                    groups_with_reward_variation=int(advantages.ne(0).any(1).sum()),
                                    outside_clip=int(((ratio < 1-grpo.CLIP) | (ratio > 1+grpo.CLIP)).sum()))
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                info['grad_norm']=norm.item()
                log.write(json.dumps(info,allow_nan=False)+'\n')
                log.flush()
                if (t+1)%SAVE_EVERY == 0:
                    state=dict(step=t+1,next_batch=t+1,epoch=0,parent_step=62000,seen_records=(t+1)*BATCH)
                    base.save_full_checkpoint(folder,model,optimizer,scheduler,state,0,1)
                    print(arm,'saved',t+1,flush=True)


def titer_association(model, collator, folder):
    # Lock candidate choice using only the chains; use Titer values once all scores are computed.
    with base.DATA.open() as handle:
        source = list(csv.DictReader(handle))
    records = []
    known = defaultdict(set)
    light_index = {}
    for i, row in enumerate(source):
        h, l = row['vh_protein_sequence'], row['vl_protein_sequence']
        known[h].add(l)
        light_index.setdefault(l, i)
        chains = [BioSeqChain(h, base.ROLES[0]), BioSeqChain(l, base.ROLES[1])]
        records.append(BioSeqRecord(chains, 'antibody', 'paired_repertoire'))
    panel = []
    for i, r in enumerate(records):
        h, l = r.sequences
        others = (seq for seq in light_index if seq not in known[h])
        # Prefer equal length, then the most position-wise identical residues. Break ties by sequence.
        ordered = sorted(others, key=lambda seq: (abs(len(l)-len(seq)), -sum(a==b for a,b in zip(l,seq)), seq))
        panel.append([i, *[light_index[seq] for seq in ordered[:7]]])
    mats = [scores(model, collator(pairs(records, panel[i:i+4])), 8).cpu().numpy()
            for i in range(0, len(panel), 4)]
    matrix = np.concatenate(mats)
    titer = np.array([float(r['Titer']) if r['Titer'] else np.nan for r in source])
    valid = np.isfinite(titer)
    assert matrix.shape == (246, 8) and valid.sum() == 239
    margin = matrix[:, 0] - matrix[:, 1:].mean(1)
    np.savez_compressed(folder/'titer_pair_scores.npz', scores=matrix, candidates=panel, ids=[r['antibody_id'] for r in source])
    return dict(n=int(valid.sum()), margin_spearman=float(spearmanr(margin[valid],titer[valid]).statistic),
                positive_cosine_spearman=float(spearmanr(matrix[valid,0],titer[valid]).statistic))


@torch.inference_mode()
def evaluate(arm):
    path=checkpoint(arm)
    model=base.load_model(path).eval()
    collator=base.V141BERTCollator(model.config)
    result=dict(checkpoint=str(path),sha256=sha(path/'model.safetensors'),panels={})
    for name in ('oas','asd'):
        records, candidates=inputs(name)
        matrices=[]
        for i in range(0,len(candidates),4):
            batch=candidates[i:i+4]
            matrices.append(scores(model,collator(pairs(records,batch)),8).cpu())
        mat=torch.cat(matrices)
        assert mat.shape==(512,8) and torch.isfinite(mat).all()
        np.save(OUT/arm/(name+'_scores.npy'),mat.numpy(),allow_pickle=False)
        # A tie with a distractor counts against a top-1 call.
        differences=mat[:,:1]-mat[:,1:]
        ranks=1+(differences<=0).sum(1)
        result['panels'][name]=dict(n=len(ranks),top1=int((ranks==1).sum()),
                                    mrr=(1./ranks).mean().item(),pairwise=(differences>0).float().mean().item(),
                                    gap=differences.mean().item())
    result['titer_pair_association']=titer_association(model,collator,OUT/arm)
    write_json(OUT/arm/'retrieval.json',result)
    print(arm,result,flush=True)


def formal(arm):
    r=base.read(OUT/arm/'retrieval.json')
    if arm in ('parent','short_grpo'):
        previous=base.read(grpo.OUT/'comparison.json')['parent' if arm=='parent' else 'grpo']
        metrics=Path(previous['formal_metrics'])
    else:
        metrics=rank.run_gdpa1(Path(r['checkpoint']),OUT/arm/'formal','v141_bert62k_general_'+arm)
    r.update(gdpa1=rank.property_scores(metrics,r['sha256']),metrics_path=str(metrics))
    write_json(OUT/arm/'result.json',r)


def summarize():
    results = {arm: base.read(OUT/arm/'result.json') for arm in ARMS}
    comparison = {}
    rng = np.random.default_rng(SEED)
    for name in ('oas', 'asd'):
        ranks = {}
        for arm, record in results.items():
            mat = np.load(OUT/arm/(name+'_scores.npy'),allow_pickle=False)
            ranks[arm] = (mat[:, :1] > mat[:, 1:]).all(1).astype(int)
            assert int(ranks[arm].sum()) == record['panels'][name]['top1']
        delta = ranks['joint'] - ranks['control']
        sampled = rng.choice(delta,size=(10000,len(delta)),replace=True).mean(1)
        comparison[name] = dict(top1_diff_pp=100*delta.mean(),
                                paired_anchor_bootstrap_95pct_pp=(100*np.quantile(sampled,[.025,.975])).tolist(),
                                gained=int((delta>0).sum()), lost=int((delta<0).sum()))
    write_json(OUT/'comparison.json',dict(data=str(OUT/'data.json'),arms=results,joint_minus_control=comparison))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['train','evaluate','gdpa1','summary'])
    parser.add_argument('arm',choices=(*ARMS, 'joint_filtered'),nargs='?')
    args=parser.parse_args()
    if args.mode=='summary':
        summarize()
        raise SystemExit(0)
    if args.arm is None:
        parser.error('An arm is required for this mode')
    folder=OUT/args.arm
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=='train':
            if args.arm not in ('control','joint', 'joint_filtered'):
                parser.error('Training arms are control, joint, and joint_filtered')
            train(args.arm)
        elif args.mode=='evaluate':
            evaluate(args.arm)
        else:
            formal(args.arm)
