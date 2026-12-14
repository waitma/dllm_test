"""Repair archived native-ID tie interventions, preserving every raw query.

Activate pllm; python THIS_FILE --run ABS --stage development|confirmation.
Reuses valid old matrix entries, queries only the provably missing states,
and reorders matrices by native ID. Never chooses parameters from heldout.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import load,inputs,Oracle,autocast,write,sha
from scripts.downstream.run_cdr_edit_transition import plan_for
from downstream.cdr_edit_transition import predict


def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--stage',choices=['development','confirmation'],required=True);p.add_argument('--device',default='cuda:0')
    args=p.parse_args();folder,plan=plan_for(args);stage=args.stage
    old=args.run/'round3_transition_tie_audit_rejected'/stage;out=folder/stage;out.mkdir(exist_ok=False)
    if stage=='development':configs=plan['configs']
    else:
        opening=json.loads((folder/'confirmation_open.json').read_text())
        for path,digest in opening['files'].items():assert sha(folder/path)==digest
        choice=json.loads((folder/'selection.json').read_text())
        configs={k:plan['configs'][k] for k in ['baseline',choice['edit'],choice['masked']]}
    write(out/'configs.json',configs)
    cases={x['key']+':H3':dict(**x,mode='H3',case_id=x['key']+':H3')
        for x in json.loads((folder/'cohorts.json').read_text()) if x['split']==stage}
    vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup={v:i for i,v in enumerate(vocab)}
    old_summary=json.loads((old/'summary.json').read_text())
    shutil.copy2(old/'queries.jsonl',out/'queries.jsonl')
    model,bridge,parent=load(args);repairs=[];scores=defaultdict(list);costs=[];calls=0;start=time.time();cache_shas={}
    with (out/'queries.jsonl').open('a') as queries,(out/'predictions.jsonl').open('x') as stream, \
         bridge.sequence_vocabulary(model),torch.inference_mode(),autocast(args):
        for path in sorted(old.glob('cache-*.npz')):
            rows=np.load(path,allow_pickle=True)['rows'].tolist();cache_shas[path.name]=sha(path)
            chunk=[cases[x['case_id']] for x in rows];f,t,_=inputs(model,chunk,args.device)
            oracle=Oracle(model,f,t,chunk,queries,max_batch=24);oracle.config_name='shared_transition_cache'
            base=f['input_ids'].clone()
            interventions=[]
            for i,row in enumerate(rows):
                allowed=row['allowed'];native_order=np.argsort(allowed)
                native_prediction=allowed[native_order[row['prior'][:,native_order].argmax(-1)]]
                base[i,t[i]]=torch.tensor(native_prediction,device=args.device)
                for index,site in enumerate(row['active']):
                    pos=site['position'];wrong=int(site['prior'].argmax())
                    actual=int(np.flatnonzero(allowed==native_prediction[pos])[0])
                    if wrong!=actual:interventions.append((i,index,pos,wrong,actual))
            for offset in range(0,len(interventions),24):
                batch=interventions[offset:offset+24]
                owners=torch.tensor([x[0] for x in batch],device=args.device);ids=base[owners].clone()
                for j,(i,index,pos,wrong,actual) in enumerate(batch):ids[j,rows[i]['positions'][pos]]=int(rows[i]['allowed'][wrong])
                probs=oracle(ids,owners,purpose='transition_tie_missing_state_repair')
                for j,(i,index,pos,wrong,actual) in enumerate(batch):
                    row=rows[i];absolute=row['positions'][pos];allowed=torch.tensor(row['allowed'],device=args.device)
                    row['active'][index]['matrix'][wrong]=probs[j,absolute,allowed].cpu().numpy()
                    repairs.append(dict(case_id=row['case_id'],target_offset=pos,
                        missing_input_id=int(row['allowed'][wrong]),actual_draft_id=int(row['allowed'][actual])))
            calls+=oracle.calls
            for i,row in enumerate(rows):
                order=np.argsort(row['allowed']);row['allowed']=row['allowed'][order];row['prior']=row['prior'][:,order]
                for site in row['active']:
                    site['prior']=site['prior'][order];site['masked']=site['masked'][order]
                    site['matrix']=site['matrix'][order][:,order]
                row['forwards']+=oracle.counts[i];costs.append(row['forwards'])
                truth=[lookup[a] for a in cases[row['case_id']]['record']['regions']['0']['CDR3']]
                for name,config in configs.items():
                    pred=row['allowed'][predict(row['prior'],row['active'],config)].tolist()
                    correct=sum(a==b for a,b in zip(pred,truth))
                    item=dict(case_id=row['case_id'],group=cases[row['case_id']]['group'],config=name,
                        prediction=pred,truth=truth,correct=correct,length=len(truth),aar=correct/len(truth),
                        forwards=row['forwards'],active=len(row['active']))
                    stream.write(json.dumps(item)+'\n');scores[name].append(item)
            np.savez_compressed(out/path.name,rows=np.array(rows,dtype=object))
            stream.flush();queries.flush();print('REPAIRED',stage,path.name,len(repairs),flush=True)
    write(out/'cache_repair_receipt.json',dict(status='passed',source_sha=sha(__file__),original_folder=str(old),
        original_cache_sha=cache_shas,repairs=repairs,additional_forward_samples=len(repairs),
        context='original native-ID greedy draft retained; only missing tied input state queried; all columns/rows reordered by native IDs',
        original_raw_queries_preserved=True,heldout_not_used_for_selection=True))
    write(out/'summary.json',dict(status='complete',stage=stage,n=len(cases),model_sha=plan['model_sha'],
        results=[dict(config=k,aar=sum(x['aar'] for x in rs)/512,correct=sum(x['correct'] for x in rs),
            tokens=sum(x['length'] for x in rs)) for k,rs in scores.items()],
        shared_cache_mean_forwards=sum(costs)/512,model_calls=old_summary['model_calls']+calls,
        elapsed_seconds=old_summary['elapsed_seconds']+time.time()-start,
        prediction_sha=sha(out/'predictions.jsonl'),query_sha=sha(out/'queries.jsonl'),
        costs='original full cache including duplicate tied queries plus billed missing-state repairs; no costs omitted'))
    write(out/'status.json',dict(status='complete'))
    print('TIE REPAIR COMPLETE',stage,len(repairs),flush=True)


if __name__=='__main__':main()
