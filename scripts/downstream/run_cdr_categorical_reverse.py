"""Compare native categorical reverse edit and equal-budget MASK ensembles.

Activate pllm; python THIS_FILE --run ABS --action prepare|development|select|
confirmation|audit. Fixed62500, steps4/chains4, new512 connected groups.
"""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import verified,load,inputs,Oracle,write,sha
from scripts.downstream.cdr_fresh_groups import select_groups,HISTORICAL
from downstream.cdr_categorical_reverse import collect,configurations,decode

SALT='cdr-native-categorical-reverse-20261031:'


def prepare(args):
    parent=verified(args);out=args.run/'categorical_reverse';out.mkdir(exist_ok=False)
    rows,bindings=select_groups(args.run,512,SALT);write(out/'confirmation.json',rows)
    source=HISTORICAL/'round3_transition/cohorts.json'
    dev=[x for x in json.loads(source.read_text()) if x['split']=='development'];assert len(dev)==512
    write(out/'development.json',dev)
    paths=[Path(__file__),ROOT/'downstream/cdr_categorical_reverse.py',ROOT/'scripts/downstream/cdr_fresh_groups.py',
        ROOT/'scripts/downstream/summarize_cdr_edit_evidence.py',source]
    plan=dict(schema='cdr_native_categorical_reverse_v1',utc=datetime.now(timezone.utc).isoformat(),
        model_sha=parent['snapshot']['model_sha256'],sources={str(p):sha(p) for p in paths},data_bindings=bindings,
        development_sha=sha(out/'development.json'),confirmation_sha=sha(out/'confirmation.json'),configs=configurations(),
        steps=4,chains=4,precision='fp32',batch=16,n=512,prior_groups_excluded=5888,
        noise='native25-residues+EOS uniform mixing Qbar(alpha)=alpha I+(1-alpha)/26; alpha0/.25/.5/.75/1; equivalent uniform-other replacement rho=(1-alpha)*25/26, within embeddable part of trained noise range',
        reverse='mixture over canonical20 x0 of exact q(xs|xt,x0), raw or inverse keep/replace-weighted predicted x0 posterior at known schedule rho; initial26-uniform; intermediate EOS allowed only inside target, final canonical20; immutable framework/condition-chain/true EOS',
        mask='matched4 trajectories x4 queries; categorical clean draws, commit most confident quarter of remaining MASK canvas per step; average per-token last-still-masked posterior rather than self-visible probabilities',
        aggregation='average final edit x0 posteriors or last-masked posteriors across4 chains; development-only cold mixing0/.25/.5/.75/.9; no target labels in sampler',
        selection='freeze one winner each raw_reverse/loss_reverse/mask_ensemble by development macroAAR, tie higher cold anchor then name; also same-anchor raw for loss control',
        success='five primary99% paired-record10000 bootstrap contrasts: each3 families vs cold1; loss vs same-anchor raw; loss vs best MASK; seed20261029, no confirmation tuning/optional stopping',
        costs='shared cold1+3families*4chains*4queries=49 sample-forwards/case; standalone family17 incl cold anchor, baseline1; all completed/padded query rows billed',
        caveat='model lacks time conditioning; original edit trained whole-chain rather than CDR-only. Exact transition algebra is not proof of learned posterior accuracy or quality; inference controls do not establish historical edit-loss causality',
        reference='https://papers.neurips.cc/paper_files/paper/2021/file/958c530554f78bcd8e97125b70e6973d-Paper.pdf eq3; posterior-mixture sampler adapted locally')
    write(out/'plan.json',plan);print('CATEGORICAL PLAN FROZEN',flush=True)


def verify(args):
    out=args.run/'categorical_reverse';plan=json.loads((out/'plan.json').read_text())
    assert verified(args)['snapshot']['model_sha256']==plan['model_sha']
    for p,d in {**plan['sources'],**plan['data_bindings']}.items():assert sha(p)==d,p
    for stage in ['development','confirmation']:assert sha(out/(stage+'.json'))==plan[stage+'_sha']
    return out,plan


def execute(args,stage):
    import torch
    out,plan=verify(args);rows=json.loads((out/(stage+'.json')).read_text())
    cases=[{**c,'mode':'H3','case_id':c['key']+':H3'} for c in rows];configs=plan['configs'];assert len(cases)==512
    if stage=='confirmation':
        selection=json.loads((out/'selection.json').read_text());assert selection['plan_sha']==sha(out/'plan.json')
        configs={k:configs[k] for k in ['baseline']+selection['selected']}
        write(out/'confirmation_open.json',dict(utc=datetime.now(timezone.utc).isoformat(),selection_sha=sha(out/'selection.json')))
    result=out/stage;result.mkdir(exist_ok=False);write(result/'configs.json',configs)
    model,_,_=load(args)
    from dllm.pipelines.immune_llada.fixed_chain.model import RESIDUES
    allowed=torch.tensor(sorted(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')),device=args.device)
    noise_ids=torch.tensor(sorted([*model.tokenizer.encode_residues(RESIDUES),model.tokenizer.eos_token_id]),device=args.device)
    stats=defaultdict(list);start=time.time()
    with (result/'predictions.jsonl').open('x') as stream,(result/'queries.jsonl').open('x') as queries,torch.inference_mode():
        for offset in range(0,len(cases),16):
            chunk=cases[offset:offset+16];f,t,gold=inputs(model,chunk,args.device)
            oracle=Oracle(model,f,t,chunk,queries)
            prior,values=collect(oracle,f['input_ids'],t,model.tokenizer.mask_token_id,[c['seed'] for c in chunk],noise_ids,
                steps=plan['steps'],chains=plan['chains'],keep=model.recipe['keep_weight'],offset=model.recipe['reciprocal_offset'])
            assert oracle.counts==[49]*len(chunk);cache=[]
            for i,c in enumerate(chunk):
                row=dict(case_id=c['case_id'],allowed=allowed.cpu().numpy(),prior=prior[i,t[i]][:,allowed].cpu().numpy(),
                    **{k:v[i,t[i]][:,allowed].cpu().numpy() for k,v in values.items()})
                cache.append(row);truth=gold[i,t[i]].tolist()
                for name,config in configs.items():
                    pred=row['allowed'][decode(row,config)].tolist();correct=sum(a==b for a,b in zip(pred,truth))
                    x=dict(case_id=c['case_id'],group=c['group'],config=name,prediction=pred,truth=truth,
                        length=len(truth),correct=correct,aar=correct/len(truth),shared_forwards=oracle.counts[i])
                    stream.write(json.dumps(x)+'\n');stats[name].append(x['aar'])
            np.savez_compressed(result/f'cache-{offset:04d}.npz',rows=np.array(cache,dtype=object))
            stream.flush();queries.flush();write(result/'status.json',dict(status='running',completed=offset+len(chunk),total=len(cases)))
            if (offset+len(chunk))%64==0:print(stage,offset+len(chunk),'/512',flush=True)
    write(result/'summary.json',dict(status='complete',n=len(cases),results={k:float(np.mean(v)) for k,v in stats.items()},
        shared_sample_forwards=49*len(cases),elapsed_seconds=time.time()-start,prediction_sha=sha(result/'predictions.jsonl'),query_sha=sha(result/'queries.jsonl')))


def select(args):
    out,plan=verify(args);summary=json.loads((out/'development/summary.json').read_text());choices={}
    for kind in ['raw_reverse','loss_reverse','mask_ensemble']:
        names=[k for k,c in plan['configs'].items() if c['kind']==kind]
        choices[kind]=min(names,key=lambda k:(-summary['results'][k],-plan['configs'][k]['anchor'],k))
    matched='raw_reverse_a'+str(plan['configs'][choices['loss_reverse']]['anchor'])
    selected=sorted(set(list(choices.values())+[matched]))
    write(out/'selection.json',dict(status='frozen_before_confirmation',plan_sha=sha(out/'plan.json'),choices=choices,
        selected=selected,matched_raw=matched,development_aar={k:summary['results'][k] for k in selected+['baseline']},
        utc=datetime.now(timezone.utc).isoformat()))
    print('SELECTED',json.dumps(choices),flush=True)


def audit(args):
    import torch
    from scripts.downstream.summarize_cdr_edit_evidence import intervals
    out,plan=verify(args);rows,bindings=select_groups(args.run,512,SALT)
    assert rows==json.loads((out/'confirmation.json').read_text()) and bindings==plan['data_bindings']
    model,_,_=load(args)
    from dllm.pipelines.immune_llada.fixed_chain.model import RESIDUES
    selection=json.loads((out/'selection.json').read_text());vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup={v:i for i,v in enumerate(vocab)}
    canonical={lookup[a] for a in 'ACDEFGHIKLMNPQRSTVWY'};noise={lookup[a] for a in RESIDUES}|{lookup['<eos>']};reports={}
    for stage in ['development','confirmation']:
        result=out/stage;summary=json.loads((result/'summary.json').read_text());configs=json.loads((result/'configs.json').read_text())
        assert summary['prediction_sha']==sha(result/'predictions.jsonl') and summary['query_sha']==sha(result/'queries.jsonl')
        cases={c['key']+':H3':c for c in json.loads((out/(stage+'.json')).read_text())};by=defaultdict(dict);cache={}
        for line in (result/'predictions.jsonl').open():
            x=json.loads(line);c=cases[x['case_id']];truth=[lookup[a] for a in c['record']['regions']['0']['CDR3']]
            assert x['truth']==truth and set(x['prediction'])<=canonical and x['length']==len(truth)
            assert x['correct']==sum(a==b for a,b in zip(x['prediction'],truth)) and x['aar']==x['correct']/len(truth)
            assert x['case_id'] not in by[x['config']];by[x['config']][x['case_id']]=x
        for path in sorted(result.glob('cache-*.npz')):
            for row in np.load(path,allow_pickle=True)['rows']:
                key=row['case_id'];assert key not in cache;cache[key]=row
                assert row['allowed'].tolist()==sorted(canonical)
                for name,config in configs.items():assert row['allowed'][decode(row,config)].tolist()==by[name][key]['prediction']
        assert set(cache)==set(cases) and all(set(v)==set(cases) for v in by.values())
        queries=defaultdict(list)
        for line in (result/'queries.jsonl').open():
            q=json.loads(line);queries[q['case_id']].append(q)
        assert set(queries)==set(cases)
        for key,qs in queries.items():
            assert len(qs)==49 and len({q['context_sha'] for q in qs})==1
            assert set(qs[0]['target_ids'])=={lookup['<mask>']}
            for family in ['raw_reverse','loss_reverse','mask_ensemble']:
                group=[q for q in qs if q['purpose'].startswith(family+':')];assert len(group)==16
                for q in group:
                    if family=='mask_ensemble':
                        assert set(q['target_ids'])<=canonical|{lookup['<mask>']}
                        assert q['scored_offsets']==[i for i,x in enumerate(q['target_ids']) if x==lookup['<mask>']]
                    else:assert set(q['target_ids'])<=noise and not q['scored_offsets']
        keys=sorted(cases);pairs=[(v,'baseline') for v in selection['choices'].values()]
        pairs += [(selection['choices']['loss_reverse'],selection['matched_raw']),
            (selection['choices']['loss_reverse'],selection['choices']['mask_ensemble'])]
        contrasts=[dict(config=a,reference=b,**intervals([100*(by[a][k]['aar']-by[b][k]['aar']) for k in keys])) for a,b in pairs]
        reports[stage]=dict(status='passed',comparisons=contrasts,truth_context_noisy_state_family_and_all_predictions_replayed=True)
    # Full first-batch native FP32 RNG/model replay; all49 queries billed.
    cases=json.loads((out/'confirmation.json').read_text())[:16]
    cases=[{**c,'mode':'H3','case_id':c['key']+':H3'} for c in cases]
    f,t,_=inputs(model,cases,args.device);allowed=torch.tensor(sorted(canonical),device=args.device)
    noise_ids=torch.tensor(sorted(noise),device=args.device)
    with (out/'reload_queries.jsonl').open('w') as stream,torch.inference_mode():
        oracle=Oracle(model,f,t,cases,stream)
        p,values=collect(oracle,f['input_ids'],t,model.tokenizer.mask_token_id,[c['seed'] for c in cases],noise_ids,
            steps=4,chains=4,keep=model.recipe['keep_weight'],offset=model.recipe['reciprocal_offset'])
        for i,c in enumerate(cases):
            for name,value in dict(prior=p,**values).items():assert np.array_equal(value[i,t[i]][:,allowed].cpu().numpy(),cache[c['case_id']][name])
    success=[c['config'] for c in reports['confirmation']['comparisons'] if c['reference']=='baseline' and c['ci99_pp'][0]>0]
    write(out/'audit.json',dict(status='passed',stages=reports,successful_vs_cold1=success,fp32_first16_full_rng_replay_exact=True,audit_sample_forwards=49*16))
    print(json.dumps(reports['confirmation']),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--action',choices=['prepare','development','select','confirmation','audit'],required=True)
    args=p.parse_args();assert args.run.is_absolute()
    if args.action in ['development','confirmation']:execute(args,args.action)
    else:globals()[args.action](args)


if __name__=='__main__':main()
