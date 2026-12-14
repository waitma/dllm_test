"""Verify V8 masking shortcuts and a label-independent corruption candidate.

Activate pllm; run with protenix_abtcr/bin/python SCRIPT --out NEW_ABSOLUTE_DIR.
The candidate is isolated here: no frozen training source or active run changes.
Predictions use only original train rows and the original checkpoint40000.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from scripts.downstream import run_v8_binding_ablation as a


def corrupt_label_independent(batch, tokenizer, generator):
    """Same sequence noise for both labels; negatives keep relation-only MLM loss.

    Family targets are unchanged. Decouple the input-noise mask from the
    supervision eligibility mask; this candidate requires a NEW training recipe.
    """
    from dllm.pipelines.immune_llada.fixed_chain.full_token_mlm import corrupt,excluded_ids
    eligible=batch['attention_mask'].clone()
    for token in excluded_ids(tokenizer):eligible &= batch['input_ids'].ne(token)
    relation=batch['explicit_relation_mask']
    noisy=corrupt({**batch,'eligible_mask':eligible&~relation},tokenizer,generator)
    noisy['eligible_mask']=batch['eligible_mask']
    noisy['labels'].masked_fill_(~batch['eligible_mask'],-100)
    noisy['input_ids'][relation]=tokenizer.mask_token_id
    noisy['labels'][relation]=batch['input_ids'][relation]
    noisy['noise_kind'][relation]=1
    return noisy


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    model,identity=a.load(a.REFERENCE/'checkpoint','cuda')
    from dllm.pipelines.immune_llada.fixed_chain.v_family import VFamilyCollator
    from dllm.pipelines.immune_llada.fixed_chain.unbinding_mlm import corrupt as old_corrupt
    a.write(args.out/'plan.json',dict(created_utc=a.now(),identity=identity,source_sha256=a.sha(__file__),
        purpose='mechanistic train-only intervention, not performance evaluation',seeds=[531,532,533]))
    result={}
    for task in ('t1-others_cdr3b','t1-cdr3ab','t1-others_longab'):
        protocol,cases,pairs,_=a.task_data(task);case=cases['fold_1']
        chosen=np.concatenate([np.flatnonzero(case['labels']['train']==label)[:32] for label in (0,1)])
        indexes=case['indices']['train'][chosen]
        records=[protocol.record(*pairs[i]) for i in indexes]
        batch=protocol.collate(records,a.BertBackbone(model,identity).collator,decoder_mask_token_id=model.tokenizer.mask_token_id)
        features={k:v.cuda() for k,v in model.feature_args(batch).items()}
        query=batch['relation_target_mask'].cuda().long().argmax(1)
        residues=batch['residue_mask'].cuda();receptor=residues&batch['target_slot_mask'].cuda()
        context=residues&~batch['target_slot_mask'].cuda()
        interventions={}
        aa_ids=torch.tensor(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),device='cuda')
        for seed in (531,532,533):
            gen=torch.Generator(device='cuda').manual_seed(seed)
            selected=torch.rand(features['input_ids'].shape,device='cuda',generator=gen)<.12
            replacement=aa_ids[torch.randint(len(aa_ids),features['input_ids'].shape,device='cuda',generator=gen)]
            for name,mask,random_replace in [('clean',torch.zeros_like(residues),False),
                    ('mask_all_observed',selected&residues,False),('mask_peptide',selected&context,False),
                    ('mask_receptor',selected&receptor,False),('random_aa',selected&residues,True)]:
                ids=features['input_ids'].clone();ids[mask]=replacement[mask] if random_replace else model.tokenizer.mask_token_id
                with torch.no_grad(),a.autocast('cuda'):
                    _,h=model.denoise(**{**features,'input_ids':ids},output_hidden_states=True)
                z=F.linear(h[torch.arange(len(records),device='cuda'),query].float(),model.backbone.transformer.ff_out.weight[a.token_ids(model)].float())
                margin=(z[:,1]-z[:,0]).detach().cpu()
                interventions[f'{seed}_{name}']=dict(seed=seed,mode=name,changed_tokens=int((ids!=features['input_ids']).sum()),
                    mean_binding_probability=float(margin.sigmoid().mean()),
                    probability_by_label={str(label):float(margin.sigmoid()[label*32:(label+1)*32].mean()) for label in (0,1)},
                    mean_margin=float(margin.mean()),margins=margin.tolist())
        collator=VFamilyCollator(model.config,family_spec=model.family_spec)
        candidate={};old={}
        for label in ('binding','nonbinding'):
            original=collator([replace(r,labels={'relation':label}) for r in records])
            candidate[label]=corrupt_label_independent(original,model.tokenizer,torch.Generator().manual_seed(531))
            old[label]=old_corrupt(original,model.tokenizer,torch.Generator().manual_seed(531))
        candidate_equal=all(torch.equal(a,b) for a,b in zip(model.feature_args(candidate['binding']).values(),model.feature_args(candidate['nonbinding']).values()))
        assert candidate_equal
        assert (candidate['nonbinding']['labels'][~candidate['nonbinding']['explicit_relation_mask']]==-100).all()
        assert ((candidate['binding']['labels']!=-100)&~candidate['binding']['explicit_relation_mask']).any()
        assert torch.equal(candidate['binding']['family_labels'],candidate['nonbinding']['family_labels'])
        old_different=int((old['binding']['input_ids']!=old['nonbinding']['input_ids']).sum())
        assert old_different>0
        result[task]=dict(source_rows=case['source_rows']['train'][chosen].tolist(),labels=case['labels']['train'][chosen].tolist(),
            interventions=interventions,old_label_dependent_input_difference=old_different,
            candidate_label_invariant_encoder_inputs=candidate_equal,
            candidate_negative_sequence_loss_absent=True,candidate_positive_sequence_loss_present=True,
            candidate_family_targets_unchanged=True)
        a.write(args.out/(task+'.json'),result[task])
        print(task,'old input label difference',old_different,'candidate verified',candidate_equal,flush=True)
        for name in ('clean','mask_all_observed','mask_peptide','mask_receptor','random_aa'):
            print(name,[round(v['mean_binding_probability'],5) for v in interventions.values() if v['mode']==name],flush=True)
    a.write(args.out/'summary.json',dict(status='complete',completed_utc=a.now(),tasks=result))


if __name__=='__main__':main()
