"""Explore label-free CDR context-contrast sampling on the original58000 model.

Activate pllm; python THIS_FILE --run ABS --action prepare|development|select|
confirmation|audit. Four native model queries/cache case, no weight updates.
"""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import load,verified,inputs,write,sha
from downstream.cdr_context_contrast import configurations,decode,other_chain_mask


def prepare(args):
    plan=verified(args);folder=args.run/'context_contrast';folder.mkdir(exist_ok=False)
    dev=args.run/'round3_transition/cohorts.json'
    held=args.run/'extended_1024/continuation_control/heldout.json'
    spec=dict(schema='cdr_context_contrast_v1',model_sha=plan['snapshot']['model_sha256'],
        sources={str(p):sha(p) for p in [Path(__file__),ROOT/'downstream/cdr_context_contrast.py']},
        development=str(dev),development_sha=sha(dev),confirmation=str(held),confirmation_sha=sha(held),
        configs=configurations(),precision='fp32',batch=16,mode='H3',
        protocol='original full context preserved in every returned sequence; auxiliary other-chain target slots including EOS replaced by MASK, matching single-chain context hiding',
        selection='best development macro AAR in each of4 families; tie smaller absolute strength then name; freeze before confirmation; negative winners remain diagnostic',
        costs='4 shared native forward samples per case; production baseline1,cold_cfg2,edit_mix2,context residual/gate4',
        success='fresh confirmation512, paired-record99% intervals vs cold1 for4 families; no confirmation tuning',
        separation='same new confirmation groups as extended training control, but different original frozen58000 model and inference-only methods; do not attribute to training edit loss')
    write(folder/'plan.json',spec);print('CONTEXT-CONTRAST PLAN FROZEN',flush=True)


def verify(args):
    folder=args.run/'context_contrast';plan=json.loads((folder/'plan.json').read_text())
    for p,digest in plan['sources'].items():assert sha(p)==digest,p
    for name in ['development','confirmation']:assert sha(plan[name])==plan[name+'_sha']
    assert verified(args)['snapshot']['model_sha256']==plan['model_sha']
    return folder,plan


def execute(args,stage):
    import numpy as np
    import torch
    folder,plan=verify(args)
    rows=json.loads(Path(plan[stage]).read_text())
    if stage=='development':rows=[r for r in rows if r['split']=='development']
    cases=[{**r,'mode':'H3','case_id':r['key']+':H3'} for r in rows];assert len(cases)==512
    if stage=='development':configs=plan['configs']
    else:
        selection=json.loads((folder/'selection.json').read_text());assert selection['plan_sha']==sha(folder/'plan.json')
        configs={k:plan['configs'][k] for k in ['baseline']+selection['selected']}
        write(folder/'confirmation_open.json',dict(utc=datetime.now(timezone.utc).isoformat(),selection_sha=sha(folder/'selection.json')))
    out=folder/stage;out.mkdir(exist_ok=False);write(out/'configs.json',configs)
    model,bridge,parent=load(args);start=time.time();scores=defaultdict(list);gate=False
    allowed=torch.tensor(sorted(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')),device=args.device)
    with (out/'predictions.jsonl').open('x') as stream,(out/'queries.jsonl').open('x') as queries,torch.inference_mode():
        for offset in range(0,len(cases),16):
            chunk=cases[offset:offset+16];f,t,gold=inputs(model,chunk,args.device)
            null_mask=other_chain_mask(f,t);assert null_mask.any(1).all()
            def query(ids,label,is_null):
                expected=f['input_ids'];outside=~(t|null_mask) if is_null else ~t
                assert torch.equal(ids[outside],expected[outside])
                if is_null:assert ids[null_mask].eq(model.tokenizer.mask_token_id).all()
                logits,_=model.denoise(**{**f,'input_ids':ids})
                p=logits[...,allowed].float().log_softmax(-1);assert torch.isfinite(p).all()
                for i,c in enumerate(chunk):
                    queries.write(json.dumps(dict(case_id=c['case_id'],purpose=label,target_ids=ids[i,t[i]].tolist(),
                        other_chain_hidden=is_null,other_slots=int(null_mask[i].sum()),
                        framework_sha=sha_bytes(ids[i,~(t[i]|null_mask[i])].cpu().numpy().tobytes()),
                        other_chain_sha=sha_bytes(ids[i,null_mask[i]].cpu().numpy().tobytes())))+'\n')
                return p
            p0=query(f['input_ids'],'cold_conditional',False)
            pnull=query(f['input_ids'].masked_fill(null_mask,model.tokenizer.mask_token_id),'cold_without_other_chain',True)
            draft=f['input_ids'].clone();draft[t]=allowed[p0.argmax(-1)][t]
            q=query(draft,'edit_conditional',False)
            qnull=query(draft.masked_fill(null_mask,model.tokenizer.mask_token_id),'edit_without_other_chain',True)
            cache=[]
            for i,c in enumerate(chunk):
                values=[v[i,t[i]].cpu() for v in [p0,pnull,q,qnull]]
                item=dict(case_id=c['case_id'],allowed=allowed.cpu().numpy(),logprobs=[v.numpy() for v in values])
                cache.append(item);truth=gold[i,t[i]].tolist()
                for name,config in configs.items():
                    indices=decode(*values,config);prediction=allowed.cpu()[indices].tolist()
                    correct=sum(a==b for a,b in zip(prediction,truth));aar=correct/len(truth)
                    result=dict(case_id=c['case_id'],config=name,prediction=prediction,truth=truth,aar=aar,correct=correct,length=len(truth))
                    stream.write(json.dumps(result)+'\n');scores[name].append(result)
            np.savez_compressed(out/f'cache-{offset:04d}.npz',rows=np.array(cache,dtype=object))
            if not gate:
                # Check auxiliary hiding against the exact bound training corruption.
                from scripts.research.diffusion_continuation_objective import DiffusionEditCollator,corrupt
                batch=DiffusionEditCollator(model.config)([c['record'] for c in chunk[:2]])
                for seed in range(100):
                    noisy=corrupt(batch,model.tokenizer,torch.Generator().manual_seed(seed),model.recipe,
                        mode='single',ratio=.5,edit=True,paired=False,mask_scope='chain')
                    if noisy['active_population'][null_mask[:2].cpu()].sum()==0:break
                else:raise AssertionError('Could not verify trained single-chain mode')
                assert noisy['input_ids'][null_mask[:2].cpu()].eq(model.tokenizer.mask_token_id).all()
                write(folder/'gate.json',dict(status='passed',native_training_null_layout_matched=True,
                    native_tie_order=True,output_context_and_eos_preserved=True,auxiliary_other_chain_hiding_explicit=True))
                gate=True
            stream.flush();queries.flush();write(out/'status.json',dict(status='running',completed=offset+len(chunk),total=512))
            print(stage,offset+len(chunk),'/512',flush=True)
    write(out/'summary.json',dict(status='complete',n=512,results=[dict(config=k,aar=sum(x['aar'] for x in rs)/512) for k,rs in scores.items()],
        model_sha=plan['model_sha'],shared_forwards=2048,elapsed_seconds=time.time()-start,
        predictions_sha=sha(out/'predictions.jsonl'),queries_sha=sha(out/'queries.jsonl')))


def sha_bytes(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()


def select(args):
    folder,plan=verify(args);summary=json.loads((folder/'development/summary.json').read_text())
    chosen=[];ledger={}
    for family in ['cold_cfg','edit_mix','edit_residual','gated_edit']:
        options=[r for r in summary['results'] if plan['configs'][r['config']]['kind']==family]
        best=sorted(options,key=lambda x:(-x['aar'],abs(plan['configs'][x['config']].get('strength',0)),x['config']))[0]
        chosen.append(best['config']);ledger[family]=best
    write(folder/'selection.json',dict(status='frozen_before_confirmation',selected=chosen,development_winners=ledger,
        plan_sha=sha(folder/'plan.json'),development_sha=sha(folder/'development/summary.json'),utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(ledger),flush=True)


def audit(args):
    import numpy as np
    import torch
    from scripts.downstream.summarize_cdr_edit_evidence import intervals
    folder,plan=verify(args);reports={}
    vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup={v:i for i,v in enumerate(vocab)}
    for stage in ['development','confirmation']:
        out=folder/stage;summary=json.loads((out/'summary.json').read_text())
        assert sha(out/'predictions.jsonl')==summary['predictions_sha'] and sha(out/'queries.jsonl')==summary['queries_sha']
        rows=json.loads(Path(plan[stage]).read_text())
        if stage=='development':rows=[r for r in rows if r['split']=='development']
        truth={r['key']+':H3':[lookup[a] for a in r['record']['regions']['0']['CDR3']] for r in rows}
        by=defaultdict(dict);config=json.loads((out/'configs.json').read_text())
        for line in (out/'predictions.jsonl').open():
            r=json.loads(line);assert r['truth']==truth[r['case_id']]
            assert r['correct']==sum(a==b for a,b in zip(r['prediction'],r['truth']))
            assert abs(r['aar']-r['correct']/r['length'])<1e-12
            by[r['config']][r['case_id']]=r
        for path in sorted(out.glob('cache-*.npz')):
            for row in np.load(path,allow_pickle=True)['rows']:
                values=[torch.from_numpy(v) for v in row['logprobs']]
                assert list(row['allowed'])==sorted(row['allowed'])
                for name,c in config.items():
                    pred=row['allowed'][decode(*values,c).numpy()].tolist()
                    assert pred==by[name][row['case_id']]['prediction']
        qs=defaultdict(list)
        for line in (out/'queries.jsonl').open():
            q=json.loads(line);qs[q['case_id']].append(q)
        assert len(qs)==512
        for key,rows in qs.items():
            assert len(rows)==4 and len({r['framework_sha'] for r in rows})==1
            assert [r['other_chain_hidden'] for r in rows]==[False,True,False,True]
            assert rows[0]['target_ids']==rows[1]['target_ids'] and rows[2]['target_ids']==rows[3]['target_ids']
            assert rows[0]['other_chain_sha']==rows[2]['other_chain_sha'] and rows[1]['other_chain_sha']==rows[3]['other_chain_sha']
        keys=sorted(by['baseline']);comparisons=[]
        for name,items in by.items():
            delta=[100*(items[k]['aar']-by['baseline'][k]['aar']) for k in keys]
            comparisons.append(dict(config=name,**intervals(delta)))
        reports[stage]=dict(status='passed',n=512,comparisons=comparisons,cached_predictions_and_truth_replayed=True,queries_verified=True)
    write(folder/'audit.json',dict(status='passed',stages=reports,
        successful=[x['config'] for x in reports['confirmation']['comparisons'] if x['ci99_pp'][0]>0]))
    print(json.dumps(reports['confirmation']),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--action',choices=['prepare','development','select','confirmation','audit'],required=True);p.add_argument('--device',default='cuda:0')
    args=p.parse_args();assert args.run.is_absolute()
    if args.action in ['development','confirmation']:execute(args,args.action)
    else:globals()[args.action](args)


if __name__=='__main__':main()
