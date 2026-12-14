"""Paired stochastic-draft/refinement evaluation on internal OAS confirmation.

Activate pllm; python THIS_FILE --run ABS_EDIT_ALIGNMENT --action generate.
Activate protenix_abtcr for --action score, then pllm for --action verify.
Uses the first 16 predeclared confirmation keys, eight candidates each; all
postprocessors share the EXACT same stochastic drafts. No external test data.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.explore_edit_alignment import load,sha,write,inputs,precision,POLICIES


def plan(args):
    parent=json.loads((args.run/'plan.json').read_text())
    for path,digest in parent['source_sha'].items():assert sha(path)==digest
    start=parent['calibration_count']
    sources=[Path(__file__),ROOT/'scripts/downstream/debug_pairing_sampler.py',
             ROOT/'scripts/downstream/summarize_pairing_sampler_debug.py']
    spec=dict(parent_plan_sha=sha(args.run/'plan.json'),sources={str(p):sha(p) for p in sources},
        cohort=parent['sample_order'][start:start+16],candidates=8,seed='42+8*parent_sample_index+variant',
        policies=['baseline','post_p50','post_p20','post_margin_cap','post_sequential','remask_control'],
        draft='canonical20AA multinomial temperature1, linear confidence16; fixed reference length/EOS',
        scoring='same ANARCI/ImmunoMatch/chain type/diversity scorer as existing pairing',
        scope='secondary quality/diversity diagnostics; all six prespecified policies, no selection by scores',
        limits='only16 internal confirmation heavy chains; fixed known length; no experimental binding claim')
    out=args.run/'stochastic_pairing';out.mkdir(exist_ok=True)
    if (out/'plan.json').exists():assert json.loads((out/'plan.json').read_text())==spec
    else:write(out/'plan.json',spec)
    return spec,out


def draft(model,features,target,seeds):
    import torch
    from downstream.edit_refinement import probabilities
    allowed=torch.tensor(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),device=target.device)
    ids=features['input_ids'].masked_fill(target,model.tokenizer.mask_token_id)
    rng=[torch.Generator(device=ids.device).manual_seed(s) for s in seeds]
    for step in range(16):
        _,_,_,probs=probabilities(model,features,ids,allowed)
        for row in range(len(ids)):
            pending=(target[row]&ids[row].eq(model.tokenizer.mask_token_id)).nonzero().flatten()
            scores=probs[row,pending]
            pred=torch.multinomial(scores,1,generator=rng[row]).squeeze(-1)
            confidence=scores.gather(1,pred[:,None]).squeeze(-1)
            remaining=int(target[row].sum())*(15-step)//16
            count=len(pending)-remaining
            if count:
                which=confidence.topk(count).indices
                ids[row,pending[which]]=allowed[pred[which]]
    assert not ids[target].eq(model.tokenizer.mask_token_id).any()
    assert torch.equal(ids[~target],features['input_ids'][~target])
    return ids


@__import__('torch').inference_mode()
def generate(args):
    import pandas as pd
    import torch
    from downstream.edit_refinement import refine
    spec,out=plan(args)
    model,bridge,train,samples,selected,parent=load(args)
    start=parent['calibration_count'];chosen=selected[start:start+16]
    allowed=model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')
    handles={};records=defaultdict(list)
    try:
        for policy in spec['policies']:
            folder=out/policy;folder.mkdir(exist_ok=False)
            handles[policy]=(folder/'predictions.jsonl').open('x')
        with bridge.sequence_vocabulary(model),precision(args.device):
            for index,row in enumerate(chosen,start):
                f,target,truth,_=inputs(model,[row]*8,'light',args.device)
                initial=draft(model,f,target,[42+8*index+v for v in range(8)])
                for policy in spec['policies']:
                    if policy=='baseline':
                        ids=initial
                        info=[dict(edits=0,forward_calls=0,trace=[]) for _ in range(8)]
                    else:
                        ids,report=refine(model,{**f,'input_ids':initial},target,
                                          allowed_ids=allowed,config=POLICIES[policy])
                        info=report['rows']
                    for v in range(8):
                        generated=''.join(model.tokenizer.token(int(t)) for t in ids[v,target[v]])
                        heavy,light=row['record']['chains']
                        item=dict(row_index=index,variant_idx=v,key=row['receptor_key'],
                            h_sequence=heavy,raw_l_sequence=light,gen_l_sequence=generated,
                            raw=dict(before=initial[v,target[v]].tolist(),after=ids[v,target[v]].tolist(),
                                     target_positions=target[v].nonzero().flatten().tolist(),
                                     conditions_unchanged=True,sampling=info[v]))
                        handles[policy].write(json.dumps(item)+'\n')
                        records[policy].append({k:v for k,v in item.items() if k!='raw'})
                for handle in handles.values():handle.flush()
                print('STOCHASTIC',index-start+1,'/16',flush=True)
        for policy in spec['policies']:
            folder=out/policy
            pd.DataFrame(records[policy]).to_csv(folder/'generated.csv',index=False)
            write(folder/'generation_receipt.json',dict(status='complete',candidates=128,
                predictions_sha=sha(folder/'predictions.jsonl'),model_sha=parent['model']['model_sha256']))
    finally:
        for handle in handles.values():handle.close()


def score(args):
    spec,out=plan(args)
    sys.path.insert(0,str(ROOT/'downstream/comp_chain/eval_scripts'))
    from scripts.downstream.debug_pairing_sampler import score as existing_score
    for policy in spec['policies']:
        folder=out/policy
        if (folder/'metrics.json').exists():continue
        os.chdir(folder);existing_score(folder)


def verify(args):
    spec,out=plan(args)
    from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
    results=[];baseline=None
    for policy in spec['policies']:
        folder=out/policy
        receipt=json.loads((folder/'generation_receipt.json').read_text())
        assert receipt['predictions_sha']==sha(folder/'predictions.jsonl')
        rows=[json.loads(x) for x in (folder/'predictions.jsonl').read_text().splitlines()]
        assert len(rows)==128 and {r['key'] for r in rows}==set(spec['cohort'])
        if baseline is None:baseline=rows
        d=json.loads((folder/'metrics.json').read_text())
        assert d['total_pairs']==len(rows)
        groups=defaultdict(list)
        for b,r in zip(baseline,rows):
            assert (b['key'],b['variant_idx'])==(r['key'],r['variant_idx'])
            assert b['raw']['before']==r['raw']['before']
            state=dict(zip(r['raw']['target_positions'],r['raw']['before']))
            for step in r['raw']['sampling']['trace']:
                for pos,old,new in zip(step['positions'],step['before'],step['after']):
                    assert state[pos]==old;state[pos]=new
            assert list(state.values())==r['raw']['after']
            assert len(r['gen_l_sequence'])==len(r['raw_l_sequence'])
            groups[r['h_sequence']].append(r['gen_l_sequence'])
        details=d['detailed_results']
        for field,key in [('gen_valid','gen_valid_rate'),('chain_match','overall_chain_match_rate')]:
            assert abs(sum(bool(r[field]) for r in details)/len(rows)-d[key])<1e-10
        scores=json.loads((folder/'immunomatch_scores.json').read_text())['gen_l_sequence']
        assert abs(sum(scores)/len(rows)-d['gen_immunomatch_mean'])<1e-10
        assert abs(sum(independent_diversity(v) for v in groups.values())/len(groups)-d['diversity_mean'])<1e-10
        values={k:d[k] for k in ['gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean']}
        results.append(dict(policy=policy,candidates=len(rows),**values,
            edits=sum(r['raw']['sampling']['edits'] for r in rows),
            mean_forward_calls=16+sum(r['raw']['sampling']['forward_calls'] for r in rows)/len(rows)))
    write(out/'summary.json',dict(status='complete',results=results,updated_utc=datetime.now(timezone.utc).isoformat()))
    write(out/'verification.json',dict(status='passed',same_drafts=True,trace_replay=True,
        candidate_count=128*len(results),metric_aggregates_recomputed=True,
        limitation='ImmunoMatch per-candidate scores reused; aggregates independently recomputed'))
    print(json.dumps(results),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--action',choices=['generate','score','verify'],required=True)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if not args.run.is_absolute():p.error('Absolute run required')
    globals()[args.action](args)


if __name__=='__main__':main()
