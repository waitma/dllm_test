"""Evaluate train-bank CDR priors with matched edit and masked-critic controls.

Activate pllm; python THIS_FILE --run ABS --action prepare|development|select|
confirmation|audit. Bank/cohorts must first be created by prepare_cdr_retrieval.
Gold is used only after all inference/cache construction for record scoring.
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
from scripts.downstream.run_cdr_edit_rounds import load,verified,inputs,Oracle,write,sha
from downstream.cdr_retrieval import ALPHABET,encode_visible,nearest,profile,configurations,decode


def prepare(args):
    parent=verified(args);folder=args.run/'retrieval_search';audit=json.loads((folder/'data_audit.json').read_text())
    assert audit['status']=='passed'
    spec=dict(schema='cdr_retrieval_edit_v1',parent_model_sha=parent['snapshot']['model_sha256'],
        sources={str(p):sha(p) for p in [Path(__file__),ROOT/'downstream/cdr_retrieval.py']},
        audit_sha=sha(folder/'data_audit.json'),bank_sha=audit['bank_sha'],
        development_sha=audit['development_sha'],confirmation_sha=audit['confirmation_sha'],configs=configurations(),
        context='visible H prefix reverse-aligned to hole and H suffix forward-aligned; full observed light; no target letters or query metadata, fixed explicit length',
        neighbors='same H3 length; H-prefix mismatches +4 H-suffix mismatches +.25 L mismatches; deterministic key ties; unique loop sequences; top256',
        candidates='top6 unique bank loops, cyclic padding only if fewer; no-neighbor cases retain cold1 in every method',
        selection='best macro AAR in each of5 families profile/critic/critic_edit/raw_edit/bank4; ties lower evidence weight then name; matched edit switches and noeditK5/K6 cost brackets frozen before confirmation',
        precision='fp32',batch=16,primary='fresh512 H3, paired-record99% intervals vs same original58000 cold1; do not tune on confirmation',
        costs='shared cache: cold1 +4 T2T repairs +6x3 raw masked critics +4x3 repaired critics, max35 sample-forwards/case; profile-only production1 plus CPU bank lookup; log actual padded/active queries',
        scope='retrieval-augmented inference uses a bank from original training split; no weight updates or training edit-loss attribution; no homology-unseen claim')
    write(folder/'plan.json',spec);print('RETRIEVAL PLAN FROZEN',flush=True)


def verify(args):
    folder=args.run/'retrieval_search';plan=json.loads((folder/'plan.json').read_text())
    assert verified(args)['snapshot']['model_sha256']==plan['parent_model_sha']
    for p,digest in plan['sources'].items():assert sha(p)==digest,p
    for name in ['development','confirmation']:assert sha(folder/(name+'.json'))==plan[name+'_sha']
    assert sha(folder/'bank.npz')==plan['bank_sha'] and sha(folder/'data_audit.json')==plan['audit_sha']
    return folder,plan


def execute(args,stage):
    import torch
    from downstream.cdr_edit_search import masked_distribution
    folder,plan=verify(args);cases=json.loads((folder/(stage+'.json')).read_text())
    cases=[{**c,'mode':'H3','case_id':c['key']+':H3'} for c in cases];assert len(cases)==512
    if stage=='development':configs=plan['configs']
    else:
        choice=json.loads((folder/'selection.json').read_text());assert choice['plan_sha']==sha(folder/'plan.json')
        configs={k:plan['configs'][k] for k in ['baseline']+choice['selected_and_controls']}
        write(folder/'confirmation_open.json',dict(utc=datetime.now(timezone.utc).isoformat(),selection_sha=sha(folder/'selection.json')))
    out=folder/stage;out.mkdir(exist_ok=False);write(out/'configs.json',configs)
    model,bridge,parent=load(args);allowed=torch.tensor(sorted(model.tokenizer.encode_residues(ALPHABET)),device=args.device)
    order=[ALPHABET.index(model.tokenizer.token(int(i))) for i in allowed];bank=dict(np.load(folder/'bank.npz'))
    score=defaultdict(list);costs=[];physical=0;start=time.time();gate=False
    with (out/'predictions.jsonl').open('x') as stream,(out/'queries.jsonl').open('x') as queries,torch.inference_mode():
        for offset in range(0,len(cases),16):
            chunk=cases[offset:offset+16];f,t,gold=inputs(model,chunk,args.device);b=len(chunk);s=f['input_ids'].shape[1]
            oracle=Oracle(model,f,t,chunk,queries);oracle.config_name='retrieval_shared_cache'
            owner=torch.arange(b,device=args.device);p0=oracle(f['input_ids'],owner,purpose='cold_prior')
            base=f['input_ids'].clone();base[t]=p0.argmax(-1)[t]
            candidates=base[:,None].expand(-1,6,-1).clone();details=[]
            for i,c in enumerate(chunk):
                h,l=encode_visible(c['record']);length=int(t[i].sum());idx,dist=nearest(bank,h,l,length)
                loops=[str(x) for x in bank['loops'][idx]]
                for j in range(6):
                    if loops:candidates[i,j,t[i]]=torch.tensor(model.tokenizer.encode_residues(loops[j%len(loops)]),device=args.device)
                profiles={f'{k}:{tau}':profile(loops,dist,length,k,tau)[:,order] for k in [16,64,256] for tau in [1.,4.,16.]}
                details.append(dict(available=bool(loops),profiles=profiles,neighbor_keys=bank['keys'][idx].tolist(),distances=dist.tolist(),
                    neighbor_source_rows=bank['source_rows'][idx].tolist()))
            flat=candidates.reshape(-1,s);own6=owner.repeat_interleave(6);t6=t.repeat_interleave(6,0)
            raw=masked_distribution(oracle,flat,t6,own6,model.tokenizer.mask_token_id,3).reshape(b,6,s,-1)
            flat4=candidates[:,:4].reshape(-1,s);own4=owner.repeat_interleave(4);t4=t.repeat_interleave(4,0)
            repaired_p=oracle(flat4,own4,purpose='retrieved_cdr_t2t_repair').reshape(b,4,s,-1)
            repaired=flat4.clone();repaired[t4]=repaired_p.reshape(-1,s,repaired_p.shape[-1]).argmax(-1)[t4]
            edited=masked_distribution(oracle,repaired,t4,own4,model.tokenizer.mask_token_id,3).reshape(b,4,s,-1)
            cache=[];physical+=oracle.calls;costs.extend(oracle.counts)
            for i,c in enumerate(chunk):
                base_prob=p0[i,t[i]][:,allowed].cpu().numpy()
                actual4=candidates[i,:4][:,t[i]]
                empirical=torch.nn.functional.one_hot(actual4,num_classes=p0.shape[-1]).float().mean(0)[:,allowed].cpu().numpy()
                row=dict(case_id=c['case_id'],allowed=allowed.cpu().numpy(),prior=base_prob,bank4=empirical,
                    critics=[raw[i,:k].mean(0)[t[i]][:,allowed].cpu().numpy() for k in [4,5,6]],
                    critic_edit=edited[i].mean(0)[t[i]][:,allowed].cpu().numpy(),
                    raw_edit=repaired_p[i].mean(0)[t[i]][:,allowed].cpu().numpy(),forwards=oracle.counts[i],**details[i])
                cache.append(row);truth=gold[i,t[i]].tolist()
                for name,config in configs.items():
                    predicted=row['allowed'][decode(row,config)].tolist();correct=sum(a==b for a,b in zip(predicted,truth))
                    item=dict(case_id=c['case_id'],config=name,prediction=predicted,truth=truth,correct=correct,length=len(truth),
                        aar=correct/len(truth),shared_forwards=oracle.counts[i],available=row['available'])
                    stream.write(json.dumps(item)+'\n');score[name].append(item)
            np.savez_compressed(out/f'cache-{offset:04d}.npz',rows=np.array(cache,dtype=object))
            if not gate:
                # Actual feature parity when gold H3 letters are replaced.
                import copy
                changed=copy.deepcopy(chunk[:2])
                for c in changed:
                    h=c['record']['regions']['0'];h['CDR3']='A'*len(h['CDR3'])
                    c['record']['chains'][0]=''.join(h[n] for n in ['FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4'])
                ff,tt,_=inputs(model,changed,args.device);original,ot,_=inputs(model,chunk[:2],args.device)
                assert torch.equal(tt,ot) and all(torch.equal(v,original[k]) for k,v in ff.items())
                assert all(all(np.array_equal(x,y) for x,y in zip(encode_visible(a['record']),encode_visible(c['record']))) for a,c in zip(changed,chunk[:2]))
                write(folder/'gate.json',dict(status='passed',native_feature_parity_under_gold_substitution=True,
                    retrieval_features_do_not_read_target=True,all_model_query_frameworks_and_eos_preserved=True,native_id_ties=True))
                gate=True
            stream.flush();queries.flush();write(out/'status.json',dict(status='running',completed=offset+len(chunk),total=512))
            print(stage,offset+len(chunk),'/512',flush=True)
    write(out/'summary.json',dict(status='complete',n=512,results=[dict(config=k,aar=sum(x['aar'] for x in rs)/512) for k,rs in score.items()],
        mean_shared_forwards=sum(costs)/512,model_calls=physical,elapsed_seconds=time.time()-start,
        fallback_cases=sum(not x['available'] for x in score['baseline']),prediction_sha=sha(out/'predictions.jsonl'),query_sha=sha(out/'queries.jsonl')))


def select(args):
    folder,plan=verify(args);summary=json.loads((folder/'development/summary.json').read_text());selected=[];ledger={}
    for kind in ['profile','critic','critic_edit','raw_edit','bank4']:
        options=[x for x in summary['results'] if plan['configs'][x['config']]['kind']==kind
            or (kind=='profile' and plan['configs'][x['config']]['kind']=='profile_gate')]
        choice=sorted(options,key=lambda x:(-x['aar'],plan['configs'][x['config']]['weight'],x['config']))[0]
        selected.append(choice['config']);ledger[kind]=choice
    controls=set(selected)
    for kind in ['critic_edit','raw_edit']:
        w=plan['configs'][ledger[kind]['config']]['weight']
        if kind=='raw_edit':controls.add(f'bank4_w{w}')
        else:
            for k in [4,5,6]:controls.add(f'critic_k{k}_w{w}')
    write(folder/'selection.json',dict(status='frozen_before_confirmation',selected=selected,selected_and_controls=sorted(controls),
        development_winners=ledger,plan_sha=sha(folder/'plan.json'),utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(ledger),flush=True)


def audit(args):
    from scripts.downstream.summarize_cdr_edit_evidence import intervals
    folder,plan=verify(args);selection=json.loads((folder/'selection.json').read_text());reports={}
    vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup={v:i for i,v in enumerate(vocab)}
    bank=dict(np.load(folder/'bank.npz'));bykey={str(k):i for i,k in enumerate(bank['keys'])}
    for stage in ['development','confirmation']:
        out=folder/stage;summary=json.loads((out/'summary.json').read_text())
        assert sha(out/'predictions.jsonl')==summary['prediction_sha'] and sha(out/'queries.jsonl')==summary['query_sha']
        cases=json.loads((folder/(stage+'.json')).read_text());bycase={c['key']+':H3':c for c in cases}
        truths={k:[lookup[a] for a in c['record']['regions']['0']['CDR3']] for k,c in bycase.items()}
        by=defaultdict(dict)
        for line in (out/'predictions.jsonl').open():
            x=json.loads(line);assert x['truth']==truths[x['case_id']]
            assert x['correct']==sum(a==b for a,b in zip(x['prediction'],x['truth'])) and abs(x['aar']-x['correct']/x['length'])<1e-12
            by[x['config']][x['case_id']]=x
        configs=json.loads((out/'configs.json').read_text());contexts={};counts=defaultdict(int)
        for line in (out/'queries.jsonl').open():
            q=json.loads(line);k=q['case_id'];contexts.setdefault(k,q['context_sha']);assert contexts[k]==q['context_sha']
            assert all(q['target_ids'][i]==32 for i in q['scored_offsets']);counts[k]+=1
        for path in sorted(out.glob('cache-*.npz')):
            for row in np.load(path,allow_pickle=True)['rows']:
                k=row['case_id'];assert row['forwards']==counts[k]
                a,b=encode_visible(bycase[k]['record']);ids,dist=nearest(bank,a,b,len(truths[k]))
                assert bank['keys'][ids].tolist()==row['neighbor_keys'] and np.array_equal(dist,np.array(row['distances']))
                assert all(len(bank['loops'][bykey[n]])==len(truths[k]) for n in row['neighbor_keys'])
                for name,config in configs.items():assert row['allowed'][decode(row,config)].tolist()==by[name][k]['prediction']
        keys=sorted(by['baseline']);comparisons=[]
        for name,items in by.items():
            for ref in ['baseline']:
                delta=[100*(items[k]['aar']-by[ref][k]['aar']) for k in keys]
                comparisons.append(dict(config=name,reference=ref,**intervals(delta)))
        if stage=='confirmation':
            for kind in ['critic_edit','raw_edit']:
                name=selection['development_winners'][kind]['config'];w=plan['configs'][name]['weight']
                refs=[f'bank4_w{w}'] if kind=='raw_edit' else [f'critic_k{k}_w{w}' for k in [4,5,6]]
                for ref in refs:
                    delta=[100*(by[name][k]['aar']-by[ref][k]['aar']) for k in keys]
                    comparisons.append(dict(config=name,reference=ref,**intervals(delta)))
        reports[stage]=dict(status='passed',comparisons=comparisons,bank_neighbors_replayed=True,source_truths_replayed=True,costs_and_masked_scores_checked=True)
    write(folder/'audit.json',dict(status='passed',stages=reports,successful=[x['config'] for x in reports['confirmation']['comparisons']
        if x['reference']=='baseline' and x['config'] in selection['selected'] and x['ci99_pp'][0]>0]))
    print(json.dumps(reports['confirmation']),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--action',choices=['prepare','development','select','confirmation','audit'],required=True);args=p.parse_args()
    if args.action in ['development','confirmation']:execute(args,args.action)
    else:globals()[args.action](args)


if __name__=='__main__':main()
