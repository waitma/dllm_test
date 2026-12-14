"""Qualify optimized CDR inference against frozen full-method predictions.

Activate pllm; python THIS_FILE --run ABS --stage development|confirm|sab23.
Compares predictions, not labels. Qualification passes only after all three
sets agree exactly; FP32 is used for SAb23 as in the external evaluation.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import load,inputs,Oracle,autocast,write,sha


def main():
    import torch
    from downstream.cdr_edit_efficient import sample
    from scripts.downstream.generate_cdr_edit import build_inputs
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--stage',choices=['development','confirm','sab23'],required=True)
    p.add_argument('--device',default='cuda:0');args=p.parse_args()
    model,bridge,plan=load(args)
    choice=json.loads((args.run/'selection.json').read_text())['selected'][0];config=choice['config']
    if config['kind']!='ensemble' or config['groups']!='loo':raise ValueError('Frozen winner not eligible for this optimization')
    stage='round2' if args.stage=='development' else args.stage
    cases=json.loads((args.run/stage/'cases.json').read_text())
    cases=[c for c in cases if c['mode']=='H3']
    if args.stage=='development':cases=cases[:16]
    name=choice['name'] if stage=='round2' else 'selected1'
    reference={}
    for line in (args.run/stage/'predictions.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['config']==name:reference[r['case_id']]=r
    details=[];start=time.time()
    with bridge.sequence_vocabulary(model),torch.inference_mode(),autocast(args,external=stage=='sab23'):
        for offset in range(0,len(cases),16):
            chunk=cases[offset:offset+16];f,target,_=inputs(model,chunk,args.device)
            oracle=Oracle(model,f,target,chunk,None)
            result,meta=sample(oracle,f['input_ids'],target,model.tokenizer.mask_token_id,config,[c['seed'] for c in chunk])
            for i,c in enumerate(chunk):
                expected=reference[c['case_id']];actual=result[i,target[i]].tolist()
                details.append(dict(case_id=c['case_id'],same=actual==expected['prediction'],
                    full_forwards=expected['forwards'],optimized_forwards=oracle.counts[i]))
        if args.stage=='development':
            # Qualify the public no-gold frontend against the research layout.
            chunk=cases[:2];example=[]
            for c in chunk:
                r=c['record'];h,l=r['chains'];region=r['regions']['0']
                begin=sum(len(region[n]) for n in ['FR1','CDR1','FR2','CDR2','FR3']);end=begin+len(region['CDR3'])
                example.append(dict(id=c['key'],heavy=h[:begin]+'X'*(end-begin)+h[end:],light=l,
                    targets=[dict(chain='heavy',start=begin,end=end,name='H3')]))
            user_f,user_t,_=build_inputs(model,example,args.device)
            original_f,original_t,_=inputs(model,chunk,args.device)
            assert torch.equal(user_t,original_t) and all(torch.equal(v,original_f[k]) for k,v in user_f.items())
            write(args.run/'frontend_gate.json',dict(status='passed',real_weight_feature_parity=True,
                no_gold_required=True,examples=len(example),source_sha=sha(ROOT/'scripts/downstream/generate_cdr_edit.py')))
    report=dict(status='passed' if all(r['same'] for r in details) else 'prediction_mismatch',
        stage=args.stage,config=config,n=len(details),details=details,
        mean_full_forwards=sum(r['full_forwards'] for r in details)/len(details),
        mean_optimized_forwards=sum(r['optimized_forwards'] for r in details)/len(details),
        elapsed_seconds=time.time()-start,optimizer_sha=sha(ROOT/'downstream/cdr_edit_efficient.py'))
    write(args.run/f'efficiency_{args.stage}.json',report)
    reports=[]
    for stage in ['development','confirm','sab23']:
        path=args.run/f'efficiency_{stage}.json'
        if path.exists():reports.append(json.loads(path.read_text()))
    result=dict(status='passed' if len(reports)==3 and all(r['status']=='passed' for r in reports) else 'incomplete',
        config=config,model_sha=plan['snapshot']['model_sha256'],sets=[{k:v for k,v in r.items() if k!='details'} for r in reports],
        limitation='Exact prediction equivalence qualified on these sets; deterministic arithmetic argument applies to pruning/deduplication, while future CUDA batch shapes can introduce numerical differences')
    write(args.run/'efficiency_qualification.json',result)
    print(json.dumps({k:v for k,v in report.items() if k!='details'}),flush=True)


if __name__=='__main__':main()
