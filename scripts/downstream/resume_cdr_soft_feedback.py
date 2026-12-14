"""Resume frozen soft-feedback evaluation with batched audit-array transfers.

Activate pllm; python THIS_FILE --run ABS. Preserves original source/plan and
valid cache prefix. Proves exact first-batch equality before computing any new
cases. Only query logging changes; all native model calls stay unchanged.
"""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import run_cdr_soft_feedback as original
from downstream.cdr_soft_feedback import embedding_feedback,sample
from scripts.downstream.run_cdr_edit_rounds import load,inputs,write,sha


class BatchedFeedbackOracle(original.FeedbackOracle):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        ids=self.features['input_ids'].cpu().numpy();target=self.target.cpu().numpy()
        self.lengths=target.sum(-1).tolist()
        self.contexts=[hashlib.sha256(a[~m].tobytes()).hexdigest() for a,m in zip(ids,target)]

    def __call__(self,ids,active=None,weights=None,strength=1.,step=0):
        import torch
        if active is None:active=torch.zeros_like(self.target)
        assert not (active&~self.target).any()
        assert torch.equal(ids[~self.target],self.features['input_ids'][~self.target])
        if weights is None:probabilities=self.base(ids,self.owner,purpose=self.config)
        else:
            with embedding_feedback(self.model,ids,active,weights,strength) as calls:
                probabilities=self.base(ids,self.owner,purpose=self.config);assert calls==[1]
        # Same values as the original recorder, transferred once per field,
        # rather than dozens of small synchronous transfers per model call.
        all_ids=ids[self.target].cpu().numpy()
        all_active=active[self.target].cpu().numpy()
        all_p=probabilities[self.target][:,self.allowed].cpu().numpy()
        all_w=np.zeros_like(all_p)
        if weights is not None:all_w=weights[self.target][:,self.allowed].cpu().numpy()*all_active[:,None]
        cursor=0
        for i,c in enumerate(self.cases):
            end=cursor+self.lengths[i]
            event=dict(config=self.config,step=step,target_ids=all_ids[cursor:end].copy(),active=all_active[cursor:end].copy(),
                weights=all_w[cursor:end].copy(),strength=strength,posterior=all_p[cursor:end].copy(),context_sha=self.contexts[i])
            self.events[i].append(event);cursor=end
            if self.stream:
                self.stream.write(json.dumps(dict(case_id=c['case_id'],config=self.config,step=step,
                    context_sha=event['context_sha'],active_offsets=np.flatnonzero(event['active']).tolist(),
                    weights_sha=hashlib.sha256(event['weights'].tobytes()).hexdigest(),
                    posterior_sha=hashlib.sha256(event['posterior'].tobytes()).hexdigest()))+'\n')
        assert cursor==len(all_ids)
        return probabilities


def run(args):
    import torch
    folder,plan=original.verify(args);out=folder/'evaluation';cases=json.loads((folder/'cases.json').read_text())
    assert not (out/'summary.json').exists()
    archive=folder/'logging_recovery';archive.mkdir(exist_ok=False)
    # Archive original source as well as its immutable hash binding.
    for source in [Path(original.__file__),ROOT/'downstream/cdr_soft_feedback.py',folder/'plan.json']:
        shutil.copy2(source,archive/source.name)
    for name in ['predictions.jsonl','queries.jsonl','status.json']:
        if (out/name).exists():shutil.copy2(out/name,archive/name)
    if (folder/'driver.log').exists():shutil.copy2(folder/'driver.log',archive/'driver.log')
    cached={};cursor=0
    for path in sorted(out.glob('cache-*.npz')):
        try:
            rows=np.load(path,allow_pickle=True)['rows']
            assert int(path.stem.split('-')[1])==cursor
            assert [r['case_id'] for r in rows]==[c['case_id'] for c in cases[cursor:cursor+len(rows)]]
            assert all(len(r['events'])==49 for r in rows)
        except Exception:
            path.rename(archive/path.name);continue
        for row in rows:cached[row['case_id']]=row
        cursor+=len(rows)
    assert cursor and cursor%16==0
    recovery=dict(utc=datetime.now(timezone.utc).isoformat(),parent_plan_sha=sha(folder/'plan.json'),source_sha=sha(__file__),
        preserved_records=cursor,total=len(cases),reason='Batch query-array transfers; numerical sampler and frozen plan unchanged',
        interrupted_unfinished_batch_forwards_upper_bound=49*16,parity_sample_forwards=49*16,
        selection='No outcome-based choice. Restore all complete cache records; exact first16 trace/probability parity required before new cases.')
    write(folder/'logging_recovery_plan.json',recovery)
    model,_,_=load(args);chunk=cases[:16];f,t,_=inputs(model,chunk,args.device)
    oracle=BatchedFeedbackOracle(model,f,t,chunk)
    with torch.inference_mode():
        prior=oracle(f['input_ids'])
        for name,config in plan['configs'].items():
            oracle.config=name;sample(oracle,f['input_ids'],t,prior,config)
    for i,c in enumerate(chunk):
        expected=cached[c['case_id']]['events'];actual=oracle.events[i];assert len(actual)==len(expected)==49
        for a,b in zip(actual,expected):
            for field in ['target_ids','active','weights','posterior']:assert np.array_equal(a[field],b[field]),field
            for field in ['config','step','context_sha','strength']:assert a[field]==b[field],field
    write(folder/'logging_equivalence.json',dict(status='passed',records=16,sample_forwards=784,
        original_source_preserved=True,all49_queries_inputs_weights_and_FP32_posteriors_exact=True,
        new_source_sha=sha(__file__),parent_plan_sha=sha(folder/'plan.json')))
    print('BATCHED LOGGING EXACT; RESUMING',cursor,'/',len(cases),flush=True)
    vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup={v:i for i,v in enumerate(vocab)}
    scores=defaultdict(lambda:defaultdict(list));started=time.time()
    with (out/'predictions.jsonl').open('w') as stream,(out/'queries.jsonl').open('w') as queries,torch.inference_mode():
        # Rebuild only the serialization of the completed, preserved prefix.
        for c in cases[:cursor]:
            row=cached[c['case_id']];truth=[lookup[a] for a in c['record']['regions']['0']['CDR3']]
            for name,config in plan['configs'].items():
                prediction=original.replay(row,config,name);correct=sum(a==b for a,b in zip(prediction,truth))
                x=dict(case_id=c['case_id'],group=c['group'],split=c['split'],config=name,prediction=prediction,truth=truth,
                    length=len(truth),correct=correct,aar=correct/len(truth))
                stream.write(json.dumps(x)+'\n');scores[c['split']][name].append(x['aar'])
            for e in row['events']:
                queries.write(json.dumps(dict(case_id=c['case_id'],config=e['config'],step=e['step'],context_sha=e['context_sha'],
                    active_offsets=np.flatnonzero(e['active']).tolist(),weights_sha=hashlib.sha256(e['weights'].tobytes()).hexdigest(),
                    posterior_sha=hashlib.sha256(e['posterior'].tobytes()).hexdigest()))+'\n')
        stream.flush();queries.flush()
        for offset in range(cursor,len(cases),16):
            chunk=cases[offset:offset+16];f,t,gold=inputs(model,chunk,args.device)
            oracle=BatchedFeedbackOracle(model,f,t,chunk,queries);prior=oracle(f['input_ids'])
            rows=[dict(case_id=c['case_id'],allowed=oracle.allowed.cpu().numpy()) for c in chunk]
            for name,config in plan['configs'].items():
                oracle.config=name;p=sample(oracle,f['input_ids'],t,prior,config)
                for i,c in enumerate(chunk):
                    prediction=p[i,t[i]].argmax(-1).tolist();truth=gold[i,t[i]].tolist();correct=sum(a==b for a,b in zip(prediction,truth))
                    x=dict(case_id=c['case_id'],group=c['group'],split=c['split'],config=name,prediction=prediction,truth=truth,
                        length=len(truth),correct=correct,aar=correct/len(truth))
                    stream.write(json.dumps(x)+'\n');scores[c['split']][name].append(x['aar'])
            assert oracle.base.counts==[49]*len(chunk) and not model.backbone.transformer.wte._forward_hooks
            for i in range(len(chunk)):rows[i]['events']=oracle.events[i]
            np.savez_compressed(out/f'cache-{offset:04d}.npz',rows=np.array(rows,dtype=object))
            stream.flush();queries.flush();write(out/'status.json',dict(status='running',completed=offset+len(chunk),total=len(cases)))
            if (offset+len(chunk))%64==0:print('SOFT RESUMED',offset+len(chunk),'/',len(cases),flush=True)
    write(out/'summary.json',dict(status='complete',n=len(cases),scores={s:{k:float(np.mean(v)) for k,v in cells.items()} for s,cells in scores.items()},
        sample_forwards=49*len(cases),resumed_from=cursor,resume_elapsed_seconds=time.time()-started,
        extra_parity_forwards=784,interrupted_forwards_upper_bound=784,
        prediction_sha=sha(out/'predictions.jsonl'),query_sha=sha(out/'queries.jsonl')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--device',default='cuda:0')
    run(parser.parse_args())
