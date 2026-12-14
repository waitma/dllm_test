"""Compare soft distribution feedback with matched hard-token CDR rollouts.

Activate pllm; python THIS_FILE --run ABS --action prepare|gate|evaluate|audit.
All settings are fixed before evaluation; no development winner is selected.
"""
import argparse
import ast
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
from downstream.cdr_soft_feedback import configurations,sample,embedding_feedback

SALT='cdr-soft-distribution-feedback-20261031:'


def cohorts(run,history_paths):
    proposals,bindings=select_groups(run,4527,SALT)
    previous=run/'categorical_reverse/confirmation.json'
    used={x['group'] for x in json.loads(previous.read_text())};assert len(used)==512
    proposals=[x for x in proposals if x['group'] not in used];assert len(proposals)==4015
    heavy=set();h3=set();cluster=set()
    for path in history_paths:
        for x in json.loads(path.read_text()):
            if x.get('gold_h'):heavy.add(x['gold_h'])
            if x.get('mode') in ['cdrh3','H3'] and x.get('mask_h'):
                h3.add(''.join(x['gold_h'][i] for i in x['mask_h']))
            if x.get('h_cluster'):cluster.add(str(x['h_cluster']))
    # Propagate historical exposure through every full-H/H3/cluster link, so
    # a previously tested non-representative also excludes its entire group.
    audit=json.loads((HISTORICAL/'data_audit.json').read_text())
    source=next(Path(p) for p in audit['files'] if p.endswith('/valid/oas-00000.jsonl'))
    assert sha(source)==audit['files'][str(source)]
    tags=[]
    for line in source.read_text().splitlines():
        x=json.loads(line)
        tags.append((x['chains'][0],x['regions']['0']['CDR3'],ast.literal_eval(x['metadata']['ab_cluster_key'])[0]))
    while True:
        before=(len(heavy),len(h3),len(cluster))
        for h,c,k in tags:
            if h in heavy or c in h3 or k in cluster:heavy.add(h);h3.add(c);cluster.add(k)
        if before==(len(heavy),len(h3),len(cluster)):break
    fresh=[];historical=[]
    for x in proposals:
        r=x['record'];k=ast.literal_eval(r['metadata']['ab_cluster_key'])[0]
        exposed=r['chains'][0] in heavy or r['regions']['0']['CDR3'] in h3 or k in cluster
        (historical if exposed else fresh).append(x)
    assert fresh and len(historical)>=1024
    cases=[{**x,'split':'historically_unseen'} for x in fresh]
    cases += [{**x,'split':'historical_diagnostic'} for x in historical[:1024]]
    bindings.update({str(p):sha(p) for p in history_paths+[previous]})
    return cases,bindings,dict(historically_unseen=len(fresh),historical_diagnostic=1024,
        prior_current_study_groups_excluded=6400,historical_exposed_remaining_groups=len(historical),
        history_is_fullH_H3_heavy_cluster_transitive_closure=True)


def prepare(args):
    parent=verified(args);out=args.run/'soft_feedback';out.mkdir(exist_ok=False)
    history=sorted((ROOT/'output/downstream_generation').glob('cdr_*/rows.json'))
    assert len(history)>=4
    cases,bindings,counts=cohorts(args.run,history);write(out/'cases.json',cases)
    sources=[Path(__file__),ROOT/'downstream/cdr_soft_feedback.py',ROOT/'scripts/downstream/cdr_fresh_groups.py',
        ROOT/'scripts/downstream/summarize_cdr_edit_evidence.py']
    plan=dict(schema='cdr_soft_distribution_feedback_v1',utc=datetime.now(timezone.utc).isoformat(),
        model_step=parent['snapshot']['step'],model_sha=parent['snapshot']['model_sha256'],
        sources={str(p):sha(p) for p in sources},data_bindings=bindings,history_paths=[str(p) for p in history],
        cases_sha=sha(out/'cases.json'),counts=counts,configs=configurations(),precision='fp32',batch=16,
        input='softmax(logits/T) @ native token embedding table; replace token component before unchanged role/scope embeddings; interpolate with MASK at strengths.5/1; context outside H3 exact',
        progressive='four passes, same prior-confidence fixed position order in hard/soft; freeze each committed posterior, carry its argmax or expected embedding into later passes; uncommitted sites remain MASK',
        refine='four passes; all H3 probabilities from previous pass become hard argmax or soft expected embeddings; final argmax only at end',
        selection='none; all17 settings fixed before any evaluation. Primary T1/strength1 for both schedules; temperature.5/2 and strength.5 are predeclared sensitivity checks, not test-selected defaults',
        primary='historically_unseen cohort only: soft_progressive_T1_s1 vs matched hard and cold1; soft_refine_T1_s1 vs matched hard and cold1. Four paired99% percentile bootstrap10000, seed20261029; report all fixed variants',
        historical='old soft/ablation OAS samples overlap current valid. Explicit historical diagnostic1024, never pooled into primary or called an independent new test; earlier new-group claims were relative to20261029+ cohorts only',
        costs='shared cold1+16variants*3 extra passes=49 sample-forwards/case; standalone each variant4, cold1; gate/reload cost separate',
        caveat='soft token inputs were not used in original training; inference representation test on fixed62500, cannot isolate historical edit-training causality; no homology-unseen pretraining claim')
    write(out/'plan.json',plan);print('SOFT FEEDBACK FROZEN',json.dumps(counts),flush=True)


def verify(args):
    out=args.run/'soft_feedback';plan=json.loads((out/'plan.json').read_text())
    assert verified(args)['snapshot']['model_sha256']==plan['model_sha']
    for p,d in {**plan['sources'],**plan['data_bindings']}.items():assert sha(p)==d,p
    assert sha(out/'cases.json')==plan['cases_sha']
    return out,plan


class FeedbackOracle:
    """Record the actual native input distribution and each target posterior."""
    def __init__(self,model,features,target,cases,stream=None):
        import torch
        self.model,self.features,self.target,self.cases=model,features,target,cases
        self.base=Oracle(model,features,target,cases,None)
        self.allowed=self.base.allowed.sort().values
        self.owner=torch.arange(len(cases),device=target.device)
        self.stream=stream;self.events=[[] for _ in cases];self.config='cold1'

    def __call__(self,ids,active=None,weights=None,strength=1.,step=0):
        import hashlib
        import torch
        if active is None:active=torch.zeros_like(self.target)
        assert not (active&~self.target).any()
        assert torch.equal(ids[~self.target],self.features['input_ids'][~self.target])
        if weights is None:
            probabilities=self.base(ids,self.owner,purpose=self.config)
        else:
            with embedding_feedback(self.model,ids,active,weights,strength) as calls:
                probabilities=self.base(ids,self.owner,purpose=self.config)
                assert calls==[1]
        for i,c in enumerate(self.cases):
            pos=self.target[i];w=np.zeros((int(pos.sum()),len(self.allowed)),dtype=np.float32)
            if weights is not None:w=weights[i,pos][:,self.allowed].cpu().numpy()*active[i,pos,None].cpu().numpy()
            event=dict(config=self.config,step=step,target_ids=ids[i,pos].cpu().numpy(),
                active=active[i,pos].cpu().numpy(),weights=w,strength=strength,
                posterior=probabilities[i,pos][:,self.allowed].cpu().numpy(),
                context_sha=hashlib.sha256(ids[i,~pos].cpu().numpy().tobytes()).hexdigest())
            self.events[i].append(event)
            if self.stream:
                self.stream.write(json.dumps(dict(case_id=c['case_id'],config=self.config,step=step,
                    context_sha=event['context_sha'],active_offsets=np.flatnonzero(event['active']).tolist(),
                    weights_sha=hashlib.sha256(w.tobytes()).hexdigest(),posterior_sha=hashlib.sha256(event['posterior'].tobytes()).hexdigest()))+'\n')
        return probabilities


def gate(args):
    import copy
    import torch
    out,plan=verify(args);model,_,_=load(args)
    rows=json.loads((HISTORICAL/'round3_transition/cohorts.json').read_text())
    cases=[{**c,'mode':'H3','case_id':c['key']+':H3'} for c in rows if c['split']=='development'][:16]
    f,t,_=inputs(model,cases,args.device);changed=copy.deepcopy(cases)
    for c in changed:
        h=c['record']['regions']['0'];h['CDR3']='A'*len(h['CDR3'])
        c['record']['chains'][0]=''.join(h[n] for n in ['FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4'])
    ff,tt,_=inputs(model,changed,args.device)
    assert torch.equal(t,tt) and all(torch.equal(v,ff[k]) for k,v in f.items())
    oracle=FeedbackOracle(model,f,t,cases)
    with torch.inference_mode():
        prior=oracle(f['input_ids']);draft=f['input_ids'].clone();draft[t]=prior.argmax(-1)[t]
        hard=oracle(draft);weights=torch.nn.functional.one_hot(draft,prior.shape[-1]).float()
        onehot=oracle(draft,t,weights,1.);assert torch.equal(onehot,hard)
        zero=oracle(draft,t,weights,0.);assert torch.equal(zero,prior)
    assert not model.backbone.transformer.wte._forward_hooks
    write(out/'gate.json',dict(status='passed',onehot_matches_native_hard_exact=True,zero_strength_matches_MASK_exact=True,
        features_invariant_under_gold_substitution=True,hooks_removed=True,sample_forwards=64,
        plan_sha=sha(out/'plan.json')))
    print('REAL SOFT EMBEDDING GATE PASSED',flush=True)


def evaluate(args):
    import torch
    out,plan=verify(args);g=json.loads((out/'gate.json').read_text());assert g['status']=='passed' and g['plan_sha']==sha(out/'plan.json')
    result=out/'evaluation';result.mkdir(exist_ok=False)
    cases=json.loads((out/'cases.json').read_text());model,_,_=load(args);start=time.time();scores=defaultdict(lambda:defaultdict(list))
    with (result/'predictions.jsonl').open('x') as stream,(result/'queries.jsonl').open('x') as queries,torch.inference_mode():
        for offset in range(0,len(cases),16):
            chunk=cases[offset:offset+16];f,t,gold=inputs(model,chunk,args.device);oracle=FeedbackOracle(model,f,t,chunk,queries)
            prior=oracle(f['input_ids']);cache=[dict(case_id=c['case_id'],allowed=oracle.allowed.cpu().numpy()) for c in chunk]
            for name,config in plan['configs'].items():
                oracle.config=name
                p=sample(oracle,f['input_ids'],t,prior,config)
                for i,c in enumerate(chunk):
                    pred=p[i,t[i]].argmax(-1).tolist();truth=gold[i,t[i]].tolist();correct=sum(a==b for a,b in zip(pred,truth))
                    x=dict(case_id=c['case_id'],group=c['group'],split=c['split'],config=name,prediction=pred,truth=truth,
                        length=len(truth),correct=correct,aar=correct/len(truth))
                    stream.write(json.dumps(x)+'\n');scores[c['split']][name].append(x['aar'])
            assert oracle.base.counts==[49]*len(chunk) and not model.backbone.transformer.wte._forward_hooks
            for i in range(len(chunk)):cache[i]['events']=oracle.events[i]
            np.savez_compressed(result/f'cache-{offset:04d}.npz',rows=np.array(cache,dtype=object))
            stream.flush();queries.flush();write(result/'status.json',dict(status='running',completed=offset+len(chunk),total=len(cases)))
            if offset%128==0:print('SOFT',offset+len(chunk),'/',len(cases),flush=True)
    write(result/'summary.json',dict(status='complete',n=len(cases),scores={split:{k:float(np.mean(v)) for k,v in cells.items()} for split,cells in scores.items()},
        sample_forwards=49*len(cases),elapsed_seconds=time.time()-start,prediction_sha=sha(result/'predictions.jsonl'),query_sha=sha(result/'queries.jsonl')))


def replay(row,config,name):
    """Independent NumPy replay of every hard/soft feedback distribution."""
    allowed=row['allowed'];initial=row['events'][0];prior=initial['posterior'];length=len(prior)
    if config['kind']=='baseline':return allowed[prior.argmax(-1)].tolist()
    events=[e for e in row['events'] if e['config']==name];assert len(events)==3
    assert [e['step'] for e in events]==[1,2,3]
    order=np.argsort(-prior.max(-1),kind='stable');bank=prior.copy();ids=np.full(length,32,dtype=np.int64);committed=np.zeros(length,dtype=bool)
    if config['kind']=='progressive':
        chosen=order[:length-length*3//4];bank[chosen]=prior[chosen];ids[chosen]=allowed[prior[chosen].argmax(-1)];committed[chosen]=True
    posterior=prior
    for step,event in enumerate(events,1):
        if config['kind']=='refine':bank=posterior;committed[:]=True;ids=allowed[bank.argmax(-1)]
        if config['representation']=='hard':weights=np.eye(len(allowed),dtype=np.float32)[bank.argmax(-1)]
        else:
            weights=bank**(1/config['temperature']);weights/=weights.sum(-1,keepdims=True)
        weights*=committed[:,None]
        assert np.array_equal(event['target_ids'],ids) and np.array_equal(event['active'],committed)
        np.testing.assert_allclose(event['weights'],weights,atol=2e-7,rtol=2e-6)
        assert event['strength']==config['strength'];posterior=event['posterior']
        assert np.isfinite(posterior).all() and np.allclose(posterior.sum(-1),1,atol=1e-6)
        if config['kind']=='progressive':
            total=length-length*(3-step)//4;chosen=order[int(committed.sum()):total]
            bank[chosen]=posterior[chosen];ids[chosen]=allowed[posterior[chosen].argmax(-1)];committed[chosen]=True
    return (allowed[bank.argmax(-1)] if config['kind']=='progressive' else allowed[posterior.argmax(-1)]).tolist()


def audit(args):
    import torch
    from scripts.downstream.summarize_cdr_edit_evidence import intervals
    out,plan=verify(args);cases,bindings,counts=cohorts(args.run,[Path(p) for p in plan['history_paths']])
    assert cases==json.loads((out/'cases.json').read_text()) and bindings==plan['data_bindings'] and counts==plan['counts']
    result=out/'evaluation';summary=json.loads((result/'summary.json').read_text())
    assert summary['prediction_sha']==sha(result/'predictions.jsonl') and summary['query_sha']==sha(result/'queries.jsonl')
    bycase={c['case_id']:c for c in cases};by=defaultdict(dict);vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup={v:i for i,v in enumerate(vocab)}
    for line in (result/'predictions.jsonl').open():
        x=json.loads(line);c=bycase[x['case_id']];truth=[lookup[a] for a in c['record']['regions']['0']['CDR3']]
        assert x['truth']==truth and x['split']==c['split'] and x['group']==c['group'] and x['length']==len(truth)
        assert x['correct']==sum(a==b for a,b in zip(x['prediction'],truth)) and x['aar']==x['correct']/len(truth)
        assert x['case_id'] not in by[x['config']];by[x['config']][x['case_id']]=x
    cached={}
    for path in sorted(result.glob('cache-*.npz')):
        for row in np.load(path,allow_pickle=True)['rows']:
            key=row['case_id'];assert key not in cached;cached[key]=row
            assert len(row['events'])==49 and len({e['context_sha'] for e in row['events']})==1
            assert row['allowed'].tolist()==sorted(lookup[a] for a in 'ACDEFGHIKLMNPQRSTVWY')
            for name,config in plan['configs'].items():assert replay(row,config,name)==by[name][key]['prediction']
    assert set(cached)==set(bycase) and all(set(v)==set(bycase) for v in by.values())
    query_count=sum(1 for _ in (result/'queries.jsonl').open());assert query_count==49*len(cases)==summary['sample_forwards']
    pairs=[]
    for kind in ['progressive','refine']:
        soft=f'soft_{kind}_t1.0_s1.0'
        pairs.extend([(soft,f'hard_{kind}_s1.0'),(soft,'cold1')])
    comparisons={}
    for split in ['historically_unseen','historical_diagnostic']:
        keys=sorted(k for k,c in bycase.items() if c['split']==split)
        comparisons[split]=[dict(config=a,reference=b,n=len(keys),**intervals([100*(by[a][k]['aar']-by[b][k]['aar']) for k in keys])) for a,b in pairs]
    # Reload the full first batch with all17 settings and identical batch shape.
    model,_,_=load(args);chunk=cases[:16];f,t,_=inputs(model,chunk,args.device);oracle=FeedbackOracle(model,f,t,chunk)
    with torch.inference_mode():
        prior=oracle(f['input_ids'])
        for name,config in plan['configs'].items():
            oracle.config=name;p=sample(oracle,f['input_ids'],t,prior,config)
            for i,c in enumerate(chunk):assert p[i,t[i]].argmax(-1).tolist()==by[name][c['case_id']]['prediction']
    for i,c in enumerate(chunk):
        expected=cached[c['case_id']]['events'];actual=oracle.events[i];assert len(actual)==len(expected)
        for a,b in zip(actual,expected):
            for field in ['target_ids','active','weights','posterior']:assert np.array_equal(a[field],b[field]),field
    write(out/'audit.json',dict(status='passed',counts=counts,comparisons=comparisons,
        all_feedback_weights_states_predictions_and_truths_replayed=True,first16_full_FP32_probabilities_exact=True,
        primary_successful=[x for x in comparisons['historically_unseen'] if x['ci99_pp'][0]>0],audit_sample_forwards=784))
    print(json.dumps(dict(counts=counts,comparisons=comparisons)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--action',choices=['prepare','gate','evaluate','audit'],required=True);args=p.parse_args();assert args.run.is_absolute();globals()[args.action](args)


if __name__=='__main__':main()
