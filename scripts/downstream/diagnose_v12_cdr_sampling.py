"""Activate pllm, then run with protenix_abtcr/bin/python -B this file.

Controlled native CADD diagnosis: full H3 argmax64 and a frozen stochastic
trace panel. Consume the original categorical draws even under argmax so
continuous noise uses identical RNG offsets. Never pass labels to the model.
"""
import json
import hashlib
import sys
from pathlib import Path
from contextlib import contextmanager, nullcontext
from statistics import mean
ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import torch
from scripts.downstream import evaluate_v12_generation_benchmark as b
from downstream.v12_diffusion_eval import load, SamplingControl
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample
RUN=ROOT/'output/diagnostics/v12_cdr_sampling_cause_20261119'
BASE=ROOT/'output/downstream_generation/v12_diffusion18000_generation_benchmark_20261119'
ONE=ROOT/'output/downstream_generation/v12_diffusion18000_one_step_cdr_20261119'

@contextmanager
def proposals(greedy, rng):
    original=torch.multinomial
    def choose(probabilities, num_samples, **kwargs):
        draw=original(probabilities,num_samples,**kwargs)
        rng.append(hashlib.sha256(kwargs["generator"].get_state().cpu().numpy().tobytes()).hexdigest())
        return probabilities.argmax(-1,keepdim=True) if greedy else draw
    torch.multinomial=choose
    try: yield
    finally: torch.multinomial=original

class Trace(SamplingControl):
    def __init__(self,model,enabled,scope,gold):
        super().__init__(model,enabled)
        self.scope=scope;self.gold=gold;self.previous=None;self.steps=[];self.noises=[]
        self.totals=[dict(n=0,correct=0,argmax_correct=0,expected_correct=0.,non_argmax=0,selected_probability=0.,max_probability=0.,no_commit_steps=0) for _ in range(len(scope))]
    def committed(self,ids):
        if self.previous is None:return
        prior,mask,prob=self.previous
        changed=mask & ids.ne(self.tokenizer.mask_token_id)
        assert torch.equal(ids[self.scope & ~mask],prior[self.scope & ~mask]),'Revised committed token'
        top=prob.argmax(-1)
        step=[]
        for i,d in enumerate(self.totals):
            use=changed[i];n=int(use.sum())
            if not n:d['no_commit_steps']+=1
            c=int(ids[i,use].eq(self.gold[i,use]).sum())
            a=int(top[i,use].eq(self.gold[i,use]).sum())
            pg=prob[i,use].gather(-1,self.gold[i,use,None]).sum().item()
            sampled=prob[i,use].gather(-1,ids[i,use,None]).sum().item()
            maximum=prob[i,use].max(-1).values.sum().item() if n else 0.
            d['n']+=n;d['correct']+=c;d['argmax_correct']+=a;d['expected_correct']+=pg
            d['non_argmax']+=int(ids[i,use].ne(top[i,use]).sum())
            d['selected_probability']+=sampled;d['max_probability']+=maximum
            step.append(dict(n=n,correct=c,argmax_correct=a,expected_correct=pg))
        self.steps.append(step)
    def denoise_continuous(self,features,state,mask):
        self.committed(features['input_ids'])
        logits=super().denoise_continuous(features,state,mask)
        allowed=torch.zeros(logits.shape[-1],dtype=torch.bool,device=logits.device)
        allowed[self.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')]=True
        prob=logits.float().masked_fill(~allowed,float('-inf')).softmax(-1)
        self.previous=(features['input_ids'].clone(),mask.clone(),prob)
        return logits

def infer(model,rows,mode,seed,task,greedy):
    features,scope,refs=b.input_cdr(model,rows)
    device=next(model.parameters()).device
    features={k:v.to(device) for k,v in features.items()};scope=scope.to(device)
    gold=torch.zeros_like(features['input_ids'])
    for i,ref in enumerate(refs):gold[i,scope[i]]=torch.tensor(model.tokenizer.encode_residues(ref),device=device)
    observer=Trace(model,mode=='continuous_on',scope,gold)
    rng=[]
    precision=torch.autocast('cuda',dtype=torch.bfloat16) if task=='kong' else nullcontext()
    with torch.inference_mode(),precision,proposals(greedy,rng):
        result=sample(observer,features,scope,steps=64,seed=seed,temperature=1.,estimator='weighted',algorithm='entropy',allow_eos=False)
        observer.committed(result['input_ids'])
    assert torch.equal(result['input_ids'][~scope],features['input_ids'][~scope])
    ids=result['input_ids'].cpu();mask=scope.cpu()
    pred=[]
    for i,(row,ref) in enumerate(zip(rows,refs)):
        seq=''.join(model.tokenizer.token(t) for t in ids[i,mask[i]].tolist())
        assert len(seq)==len(ref)==observer.totals[i]['n']
        assert observer.totals[i]['correct']==sum(a==c for a,c in zip(seq,ref))
        pred.append(dict(key=row['key'],row=row['row'],fold=row['fold'],reference=ref,sequence=seq,aar=sum(a==c for a,c in zip(seq,ref))/len(ref),trace=observer.totals[i],forward_calls=len(observer.steps),seed=seed,rng_sha256=hashlib.sha256("".join(rng).encode()).hexdigest()))
    return pred

def main():
    RUN.mkdir(parents=True,exist_ok=True)
    b.verify(BASE)
    data={};files={}
    for task in ('kong','sab23'):
        rows,h=b.reader().records(task)
        data[task]=[r for r in rows if r['mode']=='cdrh3'];files.update(h)
        assert all('antigen' not in r for r in data[task])
    sources=[Path(__file__),Path(b.__file__),ROOT/'downstream/v12_diffusion_eval.py',ROOT/'dllm/pipelines/immune_llada/fixed_chain/v12_diffusion.py']
    plan=dict(checkpoint_sha256=b.EXPECTED_SHA,step=18000,steps=64,full_counts={k:len(v) for k,v in data.items()},panel='Kong first original 32-row batch per fold; all SAb23H2 H3',configs=['argmax_full_on','argmax_full_off','stochastic_panel_on','stochastic_panel_off'],rng='Always consume native multinomial even if choosing argmax',source_sha256={str(p):b.sha(p) for p in sources},data_sha256=files)
    if (RUN/'plan.json').exists():assert b.read(RUN/'plan.json')==plan
    else:b.write(RUN/'plan.json',plan)
    model,identity=load(b.SNAPSHOT);b.write(RUN/'identity.json',identity)
    for greedy in (False,True):
      for task,rows in data.items():
       batches=list(b.units(task,rows))
       if not greedy and task=='kong':batches=[v for v in batches if v[0].endswith('_00000')]
       baseline={mode:{(r['fold'],r['row']):r for r in map(json.loads,(BASE/mode/task/'predictions.jsonl').read_text().splitlines()) if r['mode']=='cdrh3'} for mode in b.MODES}
       for mode in b.MODES:
        config=('argmax_full_' if greedy else 'stochastic_panel_')+mode.removeprefix('continuous_')
        out=RUN/config/task;out.mkdir(parents=True,exist_ok=True);predictions=[]
        for index,(name,batch,seed) in enumerate(batches):
            path=out/'batches'/f'{name}.json'
            if path.exists():
                saved=b.read(path);assert saved['plan_sha256']==b.sha(RUN/'plan.json');pred=saved['records']
            else:
                pred=infer(model,batch,mode,seed,task,greedy)
                if not greedy:
                    for p in pred:assert p['sequence']==baseline[mode][p['fold'],p['row']]['sequence'],'Native replay mismatch'
                b.write(path,dict(records=pred,plan_sha256=b.sha(RUN/'plan.json')))
            predictions.extend(pred)
            b.write(RUN/'status.json',dict(status='running',config=config,task=task,completed=index+1,total=len(batches),updated_utc=b.now()))
        (out/'predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in predictions))
        groups={f:[p for p in predictions if p['fold']==f] for f in sorted({p['fold'] for p in predictions})}
        def macro(field):
            return mean(mean(p['trace'][field]/len(p['reference']) for p in group) for group in groups.values())*100
        aar=macro('correct')
        metrics=dict(aar_percent=aar,airgen_aar_percent=aar if task=='kong' else round(aar/100,4)*100,n=len(predictions),same_prefix_argmax_percent=macro('argmax_correct'),same_prefix_expected_sample_percent=macro('expected_correct'),non_argmax_percent=macro('non_argmax'),mean_no_commit_steps=mean(p['trace']['no_commit_steps'] for p in predictions),mean_forward_calls=mean(p['forward_calls'] for p in predictions),native_replay_exact=not greedy,checkpoint_sha256=b.EXPECTED_SHA)
        b.write(out/'metrics.json',metrics);print(config,task,json.dumps(metrics),flush=True)
    for group in ('source_sha256','data_sha256'):
        for p,h in plan[group].items():assert b.sha(p)==h
    b.write(RUN/'COMPLETE.json',dict(status='success',updated_utc=b.now(),artifacts={str(p):b.sha(p) for p in RUN.glob('*/*/metrics.json')},plan_sha256=b.sha(RUN/'plan.json')))
    b.write(RUN/'status.json',dict(status='success',updated_utc=b.now()))

if __name__=='__main__':main()
