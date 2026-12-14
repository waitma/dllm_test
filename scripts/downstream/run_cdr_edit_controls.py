"""Additional frozen-budget controls and exact AirGen external baseline.

Activate pllm; python THIS_FILE --run ABS --action budget|external.
Requires selection.json already frozen. No hyperparameters are chosen here.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import load,verified,write,sha,confirm_configs,cases_for,execute,inputs,Oracle,autocast,module


def control_plan(args):
    verified(args)
    spec=dict(selection_sha=sha(args.run/'selection.json'),source_sha=sha(__file__),
        external='Exact AirGen argmax2 baseline plus cold1 and frozen selected/matched/llada_q; all60 SAb23x6 loops FP32',
        budget='H3 confirmation128; selected and matched edit toggles plus bracketed noedit candidate counts; no selection on results')
    path=args.run/'controls_plan.json'
    if path.exists():assert json.loads(path.read_text())==spec
    else:write(path,spec)
    return spec


def budget(args):
    control_plan(args);model,bridge,plan=load(args)
    configs=confirm_configs(args)
    for index in (1,2):
        candidate=configs[f'selected{index}'];k=candidate['candidates'];groups=candidate['groups']
        # Candidate repair costs K-1 extra forwards. Grouped scoring costs
        # groups*K; for LOO the cost per candidate depends on loop length, so
        # use K and K+1 to bracket rather than pretending to match exactly.
        lower=k if groups=='loo' else k+(k-1)//groups
        for count in sorted({lower,lower+1}):
            configs[f'budget{index}_noedit_k{count}']={**candidate,'edit_context':False,'candidates':count}
    execute(args,'budget',cases_for(args,{'confirm'},['H3']),configs,model,bridge)


def external(args):
    import torch
    from downstream.cdr_edit_search import sample
    from scripts.downstream.run_editable_generation import cdr_inputs
    control_plan(args);model,bound,plan=load(args)
    evaluator=module(ROOT/'output/downstream_generation/diffusion_cdr_v7_75m_best32500_20261028/airgen_evaluate.py','_cdr_exact_external')
    rows,files=evaluator.records('sab23');cases=[]
    for i,row in enumerate(rows):
        mode=row['mode'][3].upper()+row['mode'][4]
        cases.append({**row,'mode':mode,'group':row['key'],'case_id':'sab23:'+row['key']+':'+mode,'seed':20261029+i})
    configs=confirm_configs(args)
    configs={k:v for k,v in configs.items() if k in ('baseline','llada_q','selected1','matched1')}
    configs['baseline']=dict(kind='exact_airgen',steps=2)
    configs['cold1']=dict(kind='baseline')
    folder=args.run/'sab23';folder.mkdir(exist_ok=False)
    write(folder/'cases.json',cases);write(folder/'configs.json',configs);write(args.run/'external_files.json',files)
    scores=defaultdict(list);physical=0;start=time.time()
    with (folder/'predictions.jsonl').open('x') as stream,(folder/'queries.jsonl').open('x') as queries, \
         bound.sequence_vocabulary(model),torch.inference_mode():
        for offset in range(0,len(cases),16):
            chunk=cases[offset:offset+16]
            f,target,gold,virtual,vtarget,maps=cdr_inputs(model,chunk)
            f={k:v.to(args.device) for k,v in f.items()};target=target.to(args.device);gold=gold.to(args.device)
            for name,config in configs.items():
                oracle=Oracle(model,f,target,chunk,queries);oracle.config_name=name
                if name=='baseline':
                    decoder=evaluator.decoder(model,f,maps);original=decoder.net
                    def net(input_ids,chain_ids):
                        native=f['input_ids'].clone()
                        for i,mapping in enumerate(maps):
                            vi,ni=zip(*mapping);native[i,list(ni)]=input_ids[i,list(vi)]
                        assert torch.equal(native[~target],f['input_ids'][~target])
                        # Preserve actual raw logits and exact AirGen commits.
                        output=original(input_ids,chain_ids);oracle.calls+=1
                        for i,c in enumerate(chunk):
                            oracle.counts[i]+=1
                            queries.write(json.dumps(dict(case_id=c['case_id'],config=name,purpose='exact_airgen',
                                target_ids=native[i,target[i]].tolist(),scored_offsets=[],
                                context_sha=hashlib.sha256(native[i,~target[i]].cpu().numpy().tobytes()).hexdigest()))+'\n')
                        return output
                    decoder.net=net
                    batch={k:v.to(args.device) for k,v in virtual.items()}
                    pred,_=decoder.generate(batch,max_iter=2,temperature=1.,
                        partial_masks=~vtarget.to(args.device)&batch['input_ids'].ne(decoder.bos_id),
                        sampling_strategy='argmax',cfg_scale=0.)
                    result=f['input_ids'].clone()
                    for i,mapping in enumerate(maps):
                        for vi,ni in mapping:result[i,ni]=pred[i,vi]
                    report=dict(kind='exact_airgen',accepted=[])
                else:
                    result,report=sample(oracle,f['input_ids'],target,model.tokenizer.mask_token_id,config,[c['seed'] for c in chunk])
                physical+=oracle.calls
                assert torch.equal(result[~target],f['input_ids'][~target])
                for i,c in enumerate(chunk):
                    prediction=result[i,target[i]].tolist();truth=gold[i,target[i]].tolist()
                    correct=sum(a==b for a,b in zip(prediction,truth));length=len(truth)
                    item=dict(case_id=c['case_id'],mode=c['mode'],group=c['group'],config=name,
                        prediction=prediction,truth=truth,correct=correct,length=length,aar=correct/length,
                        forwards=oracle.counts[i],decision=dict(kind=report['kind']),
                        context_sha=hashlib.sha256(f['input_ids'][i,~target[i]].cpu().numpy().tobytes()).hexdigest())
                    stream.write(json.dumps(item)+'\n');scores[name,c['mode']].append(item)
            stream.flush();queries.flush()
            write(folder/'status.json',dict(phase='running',cases_completed=offset+len(chunk),cases=len(cases)))
            print('SAB23',offset+len(chunk),'/',len(cases),flush=True)
    results=[]
    for (name,mode),members in scores.items():
        results.append(dict(config=name,mode=mode,n=len(members),aar=sum(r['aar'] for r in members)/len(members),
            mean_forwards=sum(r['forwards'] for r in members)/len(members),
            correct=sum(r['correct'] for r in members),tokens=sum(r['length'] for r in members)))
    write(folder/'summary.json',dict(status='complete',results=results,elapsed_seconds=time.time()-start,model_calls=physical,
        prediction_sha=sha(folder/'predictions.jsonl'),query_sha=sha(folder/'queries.jsonl')))
    write(folder/'status.json',dict(phase='complete'))


def audit(args):
    import numpy as np
    control_plan(args)
    folder=args.run/'budget';summary=json.loads((folder/'summary.json').read_text())
    assert sha(folder/'predictions.jsonl')==summary['prediction_sha']
    assert sha(folder/'queries.jsonl')==summary['query_sha']
    rows=[json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines()]
    by=defaultdict(dict);counts=defaultdict(int);contexts={}
    for row in rows:
        assert row['correct']==sum(a==b for a,b in zip(row['prediction'],row['truth']))
        by[row['config']][row['case_id']]=row;contexts[row['case_id']]=row['context_sha']
    for line in (folder/'queries.jsonl').open():
        q=json.loads(line);assert q['context_sha']==contexts[q['case_id']]
        assert all(q['target_ids'][i]==32 for i in q['scored_offsets'])
        counts[q['case_id'],q['config']]+=1
    assert all(counts[r['case_id'],r['config']]==r['forwards'] for r in rows)
    comparisons=[];rng=np.random.default_rng(20261029)
    for name,items in by.items():
        for reference in ['baseline','selected1','selected2']:
            keys=sorted(items);delta=np.array([items[k]['aar']-by[reference][k]['aar'] for k in keys])*100
            boots=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(1)
            comparisons.append(dict(config=name,reference=reference,delta_pp=float(delta.mean()),
                record95ci_pp=np.quantile(boots,[.025,.975]).tolist()))
    write(args.run/'budget_audit.json',dict(status='passed',predictions=len(rows),costs_recomputed=True,
        masked_scores_checked=True,comparisons=comparisons,
        scope='Bracketing actual forward costs, not exact compute equality; exploratory unadjusted intervals'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--action',choices=['budget','external','audit'],required=True);p.add_argument('--device',default='cuda:0')
    args=p.parse_args();assert args.run.is_absolute();globals()[args.action](args)


if __name__=='__main__':main()
