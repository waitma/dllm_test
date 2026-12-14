"""Control error density/positions when comparing random and generated errors.

Activate pllm; python THIS_FILE --run ABS_EDIT_ALIGNMENT --action match|summarize.
match replaces exactly the draft's wrong positions with uniform other residues;
all remaining target residues, EOS, and context are identical to that draft.
summarize also reports paired bootstrap intervals over confirmation records.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.explore_edit_alignment import load,inputs,precision,diagnostic,sha,write,TASKS


@__import__('torch').inference_mode()
def match(args):
    import torch
    model,bridge,train,samples,selected,plan=load(args)
    from dllm.pipelines.immune_llada.fixed_chain.full_token_mlm import FullTokenMLMModel
    assert sha(Path(plan['parent'])/'model.safetensors')==plan['parent_sha']
    parent=FullTokenMLMModel.from_pretrained(Path(plan['parent'])).to(args.device).eval().requires_grad_(False)
    baseline={}
    for line in (args.run/'outcomes.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['policy']=='baseline':baseline[row['task'],row['key']]=row
    allowed=model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')
    lookup={token:i for i,token in enumerate(allowed)}
    match_plan=dict(parent_plan_sha=sha(args.run/'plan.json'),source_sha=sha(__file__),
        seed=20261029,scope='same exact wrong positions/counts and correct residues; only wrong-token identities change')
    write(args.run/'matched_noise_plan.json',match_plan)
    with (args.run/'matched_noise.jsonl').open('x') as stream,bridge.sequence_vocabulary(model), \
         bridge.sequence_vocabulary(parent),precision(args.device):
        for task in TASKS:
            for offset in range(0,len(selected),16):
                rows=selected[offset:offset+16]
                f,t,gold,_=inputs(model,rows,task,args.device)
                noisy=f['input_ids'].clone()
                splits=['calibration' if i<plan['calibration_count'] else 'confirmation'
                        for i in range(offset,offset+len(rows))]
                for i,row in enumerate(rows):
                    b=baseline[task,row['receptor_key']]
                    assert b['target_positions']==t[i].nonzero().flatten().tolist()
                    old=torch.tensor(b['after'],device=t.device)
                    clean=gold[i,t[i]]
                    values=clean.clone()
                    rng=torch.Generator().manual_seed(int(row['receptor_key'][:8],16)+20261029)
                    for pos in old.ne(clean).nonzero().flatten().tolist():
                        original=lookup[int(clean[pos])]
                        replacement=int(torch.randint(len(allowed)-1,(),generator=rng))
                        replacement+=replacement>=original
                        values[pos]=allowed[replacement]
                    assert torch.equal(values.ne(clean),old.ne(clean))
                    noisy[i,t[i]]=values
                for name,which in [('diffusion32500',model),('bert287000',parent)]:
                    diagnostic(stream,which,name,f,noisy,t,gold,rows,task,splits,'matched_uniform')
                stream.flush()
    summarize(args)


def summarize(args):
    import numpy as np
    plan=json.loads((args.run/'matched_noise_plan.json').read_text())
    assert sha(__file__)==plan['source_sha'] and sha(args.run/'plan.json')==plan['parent_plan_sha']
    grouped=defaultdict(list)
    for filename in ('diagnostics.jsonl','matched_noise.jsonl'):
        for line in (args.run/filename).read_text().splitlines():
            r=json.loads(line)
            if r['split']!='confirmation' or r['noise'] not in ('own_draft','matched_uniform'):continue
            grouped[r['model'],r['task'],r['noise']].append(r)
    table=[]
    for (model,task,noise),rows in grouped.items():
        wrong=corrected=right=damaged=0
        for r in rows:
            for b,a,g in zip(r['before'],r['after'],r['truth']):
                if b!=g:wrong+=1;corrected+=a==g
                else:right+=1;damaged+=a!=g
        table.append(dict(model=model,task=task,noise=noise,n=len(rows),wrong=wrong,right=right,
            corrected=corrected,damaged=damaged,correction_rate=corrected/wrong,
            harm_rate=damaged/right))
    for model in ('diffusion32500','bert287000'):
        for task in TASKS:
            a,b=[next(r for r in table if r['model']==model and r['task']==task and r['noise']==noise)
                 for noise in ('own_draft','matched_uniform')]
            assert a['wrong']==b['wrong'] and a['right']==b['right']
    outcomes=defaultdict(dict)
    for line in (args.run/'outcomes.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['split']=='confirmation':
            outcomes[r['task'],r['policy']][r['key']]=sum(a==g for a,g in zip(r['after'],r['truth']))/len(r['truth'])
    rng=np.random.default_rng(20261029)
    intervals=[]
    for task in TASKS:
        for a,b in [('joint_edit','baseline'),('joint_edit','joint_m2t')]:
            keys=sorted(outcomes[task,a]);diff=np.array([outcomes[task,a][k]-outcomes[task,b][k] for k in keys])*100
            values=diff[rng.integers(0,len(diff),size=(10000,len(diff)))].mean(1)
            intervals.append(dict(task=task,comparison=a+' minus '+b,n=len(keys),
                mean_percentage_points=float(diff.mean()),
                descriptive_percentile95=[float(x) for x in np.quantile(values,[.025,.975])]))
    result=dict(status='passed',matched_error_positions_and_counts=True,results=table,
        bootstrap=intervals,bootstrap_scope='10000 paired record resamples, seed20261029; exploratory, '
        'no multiplicity/homology adjustment and no external validation',
        matched_predictions_sha=sha(args.run/'matched_noise.jsonl'))
    write(args.run/'matched_noise_summary.json',result)
    print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--action',choices=['match','summarize'],required=True)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if not args.run.is_absolute():p.error('Absolute run required')
    globals()[args.action](args)


if __name__=='__main__':main()
