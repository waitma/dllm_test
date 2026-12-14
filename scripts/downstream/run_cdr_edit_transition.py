"""Run a fresh, precommitted CDR H3 edit-transition exploration.

Activate pllm; python THIS_FILE --run ABS --action prepare|development|
select|confirmation|audit. Run development before select, then confirmation.
The parent run's checkpoint and prior source receipts remain unchanged.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import load,inputs,Oracle,autocast,write,sha,verified
from downstream.cdr_edit_transition import configs,collect,predict


def prepare(args):
    parent=verified(args);folder=args.run/'round3_transition'
    audit=json.loads((folder/'data_audit.json').read_text())
    assert audit['status']=='passed' and sha(folder/'cohorts.json')==audit['cohorts_sha']
    spec=dict(schema='cdr_transition_v1',model_sha=parent['snapshot']['model_sha256'],
        cohort_sha=sha(folder/'cohorts.json'),audit_sha=sha(folder/'data_audit.json'),
        sources={str(p):sha(p) for p in [Path(__file__),ROOT/'downstream/cdr_edit_transition.py']},
        configs=configs(),margin=.25,precision='bf16',batch=16,max_forward_batch=24,
        development=512,confirmation=512,mode='H3',
        query='cold greedy draft; full20AA single-site substitutions and LOO mask at prior top1-top2 margin<=.25; outside-CDR unchanged',
        select='highest development macro AAR among edit families; ties lower perturbation strength then name; also freeze best masked control; no parameter tuning on confirmation',
        claim='heuristic cross-residue kernels, not exact likelihood; inference-use comparison cannot isolate training edit loss',
        success='positive heldout macro AAR improvement with paired-record 95% interval above zero; report all frozen comparisons and failure if absent')
    path=folder/'plan.json'
    if path.exists():assert json.loads(path.read_text())==spec
    else:write(path,spec)
    print('TRANSITION PLAN FROZEN',flush=True)


def plan_for(args):
    folder=args.run/'round3_transition';plan=json.loads((folder/'plan.json').read_text())
    for path,digest in plan['sources'].items():assert sha(path)==digest,path
    assert sha(folder/'cohorts.json')==plan['cohort_sha']
    assert verified(args)['snapshot']['model_sha256']==plan['model_sha']
    return folder,plan


def execute(args,stage):
    import numpy as np
    import torch
    folder,plan=plan_for(args)
    if stage=='development':candidates=plan['configs']
    else:
        selection=json.loads((folder/'selection.json').read_text())
        assert selection['plan_sha']==sha(folder/'plan.json')
        candidates={k:plan['configs'][k] for k in ['baseline',selection['edit'],selection['masked']]}
    cases=[]
    for row in json.loads((folder/'cohorts.json').read_text()):
        if row['split']!=stage:continue
        cases.append({**row,'mode':'H3','case_id':row['key']+':H3'})
    output=folder/stage;output.mkdir(exist_ok=False);write(output/'configs.json',candidates)
    model,bridge,parent=load(args);start=time.time();scores=defaultdict(list);costs=[];calls=0
    with (output/'predictions.jsonl').open('x') as stream,(output/'queries.jsonl').open('x') as queries, \
         bridge.sequence_vocabulary(model),torch.inference_mode(),autocast(args):
        for offset in range(0,len(cases),plan['batch']):
            chunk=cases[offset:offset+plan['batch']];f,target,gold=inputs(model,chunk,args.device)
            oracle=Oracle(model,f,target,chunk,queries,max_batch=plan['max_forward_batch'])
            oracle.config_name='shared_transition_cache'
            prior,base,active=collect(oracle,f['input_ids'],target,model.tokenizer.mask_token_id,plan['margin'])
            calls+=oracle.calls;costs.extend(oracle.counts)
            allowed=oracle.allowed.sort().values.cpu().numpy();cached=[]
            for i,c in enumerate(chunk):
                pos=target[i].nonzero().flatten().tolist();local={p:j for j,p in enumerate(pos)}
                selected=[{**r,'position':local[r['position']]} for r in active if r['owner']==i]
                p=prior[i,pos];truth=gold[i,target[i]].tolist()
                cached.append(dict(case_id=c['case_id'],positions=pos,prior=p,
                    active=selected,allowed=allowed,forwards=oracle.counts[i]))
                for name,config in candidates.items():
                    pred=allowed[predict(p,selected,config)].tolist()
                    correct=sum(x==y for x,y in zip(pred,truth))
                    item=dict(case_id=c['case_id'],group=c['group'],config=name,prediction=pred,truth=truth,
                        correct=correct,length=len(truth),aar=correct/len(truth),forwards=oracle.counts[i],
                        active=len(selected))
                    stream.write(json.dumps(item)+'\n');scores[name].append(item)
            # Object cache is local trusted output only; never accepts user pickle.
            np.savez_compressed(output/f'cache-{offset:04d}.npz',rows=np.array(cached,dtype=object))
            stream.flush();queries.flush()
            write(output/'status.json',dict(status='running',completed=offset+len(chunk),total=len(cases)))
            print(stage,offset+len(chunk),'/',len(cases),flush=True)
    result=dict(status='complete',stage=stage,n=len(cases),model_sha=plan['model_sha'],
        results=[dict(config=k,aar=sum(x['aar'] for x in rs)/len(rs),correct=sum(x['correct'] for x in rs),
            tokens=sum(x['length'] for x in rs)) for k,rs in scores.items()],
        shared_cache_mean_forwards=sum(costs)/len(costs),model_calls=calls,elapsed_seconds=time.time()-start,
        prediction_sha=sha(output/'predictions.jsonl'),query_sha=sha(output/'queries.jsonl'),
        costs='every configuration shares the entire cache; baseline alone requires1 forward, masked control can skip substitutions')
    write(output/'summary.json',result);write(output/'status.json',dict(status='complete'))


def select(args):
    folder,plan=plan_for(args);summary=json.loads((folder/'development/summary.json').read_text())
    assert summary['status']=='complete'
    order=sorted(summary['results'],key=lambda r:(-r['aar'],-plan['configs'][r['config']].get('weight',0),r['config']))
    edit=next(r for r in order if plan['configs'][r['config']]['kind'] not in ['baseline','masked'])
    masked=next(r for r in order if plan['configs'][r['config']]['kind']=='masked')
    selection=dict(plan_sha=sha(folder/'plan.json'),development_sha=sha(folder/'development/summary.json'),
        edit=edit['config'],masked=masked['config'],development_edit=edit,development_masked=masked,
        status='frozen before confirmation; negative candidates remain diagnostic')
    path=folder/'selection.json'
    if path.exists():assert json.loads(path.read_text())==selection
    else:write(path,selection)
    print(json.dumps(selection),flush=True)


def audit(args):
    import numpy as np
    folder,plan=plan_for(args);selection=json.loads((folder/'selection.json').read_text())
    reports={}
    for stage in ['development','confirmation']:
        output=folder/stage;summary=json.loads((output/'summary.json').read_text())
        assert sha(output/'predictions.jsonl')==summary['prediction_sha']
        assert sha(output/'queries.jsonl')==summary['query_sha']
        by=defaultdict(dict)
        for line in (output/'predictions.jsonl').read_text().splitlines():
            r=json.loads(line);assert r['correct']==sum(x==y for x,y in zip(r['prediction'],r['truth']))
            by[r['config']][r['case_id']]=r
        rng=np.random.default_rng(20261029);comparisons=[]
        for name,items in by.items():
            keys=sorted(items)
            assert len(keys)==512
            for ref in ['baseline',selection['masked']]:
                delta=np.array([items[k]['aar']-by[ref][k]['aar'] for k in keys])*100
                boot=delta[rng.integers(len(keys),size=(10000,len(keys)))].mean(1)
                comparisons.append(dict(config=name,reference=ref,delta_pp=float(delta.mean()),
                    paired_record95ci_pp=np.quantile(boot,[.025,.975]).tolist()))
        # Verify each intervention against the initial visible draft, only
        # one target position changes and every state is enumerated once.
        query_by=defaultdict(list)
        for line in (output/'queries.jsonl').open():
            q=json.loads(line);query_by[q['case_id']].append(q)
        for case_id,qs in query_by.items():
            draft=qs[1]['target_ids'];assert len(qs)==by['baseline'][case_id]['forwards']
            assert len({q['context_sha'] for q in qs})==1
            seen=defaultdict(set);duplicates=0
            for q in qs[2:]:
                changed=[i for i,(a,b) in enumerate(zip(draft,q['target_ids'])) if a!=b]
                if not changed and (output/'cache_repair_receipt.json').exists():
                    assert q['purpose']=='transition_single_site_intervention'
                    duplicates+=1;continue
                assert len(changed)==1
                i=changed[0];state=q['target_ids'][i];assert state not in seen[i];seen[i].add(state)
            assert all(len(s)==20 and 32 in s for s in seen.values())
            if (output/'cache_repair_receipt.json').exists():
                receipt=json.loads((output/'cache_repair_receipt.json').read_text())
                assert duplicates==sum(x['case_id']==case_id for x in receipt['repairs'])
        reports[stage]=dict(comparisons=comparisons,queries_verified=True,n=len(query_by))
    primary=next(r for r in reports['confirmation']['comparisons'] if r['config']==selection['edit'] and r['reference']=='baseline')
    write(folder/'audit.json',dict(status='passed',reports=reports,
        verified_improvement=primary['paired_record95ci_pp'][0]>0,
        note='Unadjusted exploratory intervals; one preselected edit method in untouched confirmation; no training causality claim'))
    print(json.dumps(primary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--action',choices=['prepare','development','select','confirmation','audit'],required=True)
    args=p.parse_args();assert args.run.is_absolute()
    if args.action in ['development','confirmation']:execute(args,args.action)
    else:globals()[args.action](args)


if __name__=='__main__':main()
