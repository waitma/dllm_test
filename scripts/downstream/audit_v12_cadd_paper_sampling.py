"""Activate pllm; run with protenix_abtcr/bin/python -B this_file.

Paper/code-guided, frozen-checkpoint H3 diagnostics. Separates continuous
estimator from token proposals and temperature, retaining original seeds.
No training, native sampler edits, antigen inputs, or production defaults.
"""
import sys,json,hashlib
from pathlib import Path
from statistics import mean
from contextlib import contextmanager,nullcontext
ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import torch
from scripts.downstream import evaluate_v12_generation_benchmark as b
from downstream.v12_diffusion_eval import load,SamplingControl
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample
RUN=ROOT/'output/diagnostics/v12_cadd_paper_audit_20261119'
BASE=ROOT/'output/downstream_generation/v12_diffusion18000_generation_benchmark_20261119'
REF=ROOT/'output/reference_sources/ml_cadd_paper_audit_20261119'
CONFIGS={
 'hard_t1':dict(estimator='argmax',temperature=1.,continuous=True,greedy=False),
 'soft_t01':dict(estimator='weighted',temperature=.1,continuous=True,greedy=False),
 'hard_t01':dict(estimator='argmax',temperature=.1,continuous=True,greedy=False),
 'off_t01':dict(estimator='weighted',temperature=.1,continuous=False,greedy=False),
 'hard_greedy':dict(estimator='argmax',temperature=1.,continuous=True,greedy=True),
}
@contextmanager
def proposals(greedy):
 original=torch.multinomial
 def choose(p,n,**kw):
  draw=original(p,n,**kw)
  return p.argmax(-1,keepdim=True) if greedy else draw
 torch.multinomial=choose
 try:yield
 finally:torch.multinomial=original

def run_batch(model,rows,seed,task,config):
 features,scope,refs=b.input_cdr(model,rows);device=next(model.parameters()).device
 features={k:v.to(device) for k,v in features.items()};target=scope.to(device)
 precision=torch.autocast('cuda',dtype=torch.bfloat16) if task=='kong' else nullcontext()
 with torch.inference_mode(),precision,proposals(config['greedy']):
  result=sample(SamplingControl(model,config['continuous']),features,target,steps=64,seed=seed,temperature=config['temperature'],estimator=config['estimator'],algorithm='entropy',allow_eos=False)
 assert torch.equal(result['input_ids'][~target],features['input_ids'][~target])
 ids=result['input_ids'].cpu();out=[]
 for j,(row,ref) in enumerate(zip(rows,refs)):
  seq=''.join(model.tokenizer.token(t) for t in ids[j,scope[j]].tolist())
  assert len(seq)==len(ref) and set(seq)<=set('ACDEFGHIKLMNPQRSTVWY')
  out.append(dict(key=row['key'],fold=row['fold'],row=row['row'],reference=ref,sequence=seq,seed=seed))
 return out

def score(pred):
 folds={f:[] for f in sorted({p['fold'] for p in pred})}
 for p in pred:folds[p['fold']].append(sum(a==c for a,c in zip(p['reference'],p['sequence']))/len(p['reference']))
 return mean(mean(x) for x in folds.values())*100

def main():
 RUN.mkdir(parents=True,exist_ok=True);b.verify(BASE)
 data={};files={}
 for task in ('kong','sab23'):
  rows,hs=b.reader().records(task);files.update(hs)
  data[task]=[r for r in rows if r['mode']=='cdrh3'];assert all('antigen' not in r for r in data[task])
 sources=[Path(__file__),Path(b.__file__),ROOT/'dllm/pipelines/immune_llada/fixed_chain/v12_diffusion.py',ROOT/'downstream/v12_diffusion_eval.py']
 reference=b.read(REF/'manifest.json')
 for name,record in reference['files'].items():assert b.sha(REF/name)==record['sha256']
 plan=dict(checkpoint_sha256=b.EXPECTED_SHA,step=18000,steps=64,configs=CONFIGS,counts={k:len(v) for k,v in data.items()},source_sha256={str(p):b.sha(p) for p in sources},data_sha256=files,reference_manifest_sha256=b.sha(REF/'manifest.json'),official_commit=reference['commit'],scope='Full H3; native entropy schedule; original batches/seeds/precision. Local code-setting transfer, NOT paper task or training reproduction.')
 if (RUN/'plan.json').exists():assert b.read(RUN/'plan.json')==plan
 else:b.write(RUN/'plan.json',plan)
 model,identity=load(b.SNAPSHOT);b.write(RUN/'identity.json',identity)
 # Gate actual native default against saved predictions before any new settings.
 rows=list(b.units('kong',data['kong']))[0];name,batch,seed=rows
 default=dict(estimator='weighted',temperature=1.,continuous=True,greedy=False)
 replay=run_batch(model,batch,seed,'kong',default)
 old={(p['fold'],p['row']):p for p in map(json.loads,(BASE/'continuous_on/kong/predictions.jsonl').read_text().splitlines()) if p['mode']=='cdrh3'}
 assert all(p['sequence']==old[p['fold'],p['row']]['sequence'] for p in replay)
 b.write(RUN/'preflight.json',dict(status='passed',native_default_exact_replay=len(replay),source_parity=True,checkpoint_sha256=b.EXPECTED_SHA))
 for name,config in CONFIGS.items():
  for task,rows in data.items():
   out=RUN/name/task;out.mkdir(parents=True,exist_ok=True);pred=[]
   batches=list(b.units(task,rows))
   for index,(unit,batch,seed) in enumerate(batches):
    path=out/'batches'/f'{unit}.json'
    if path.exists():
     saved=b.read(path);assert saved['plan_sha256']==b.sha(RUN/'plan.json');records=saved['records']
    else:
     records=run_batch(model,batch,seed,task,config);b.write(path,dict(records=records,plan_sha256=b.sha(RUN/'plan.json')))
    pred.extend(records)
    b.write(RUN/'status.json',dict(status='running',config=name,task=task,completed=index+1,total=len(batches),updated_utc=b.now()))
   assert len(pred)==len(rows)
   (out/'predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in pred))
   aar=score(pred)
   metrics=dict(aar_percent=aar,airgen_aar_percent=aar if task=='kong' else round(aar/100,4)*100,n=len(pred),config=config,steps=64,checkpoint_sha256=b.EXPECTED_SHA,predictions_sha256=b.sha(out/'predictions.jsonl'))
   b.write(out/'metrics.json',metrics);print(name,task,json.dumps(metrics),flush=True)
 for group in ('source_sha256','data_sha256'):
  for p,h in plan[group].items():assert b.sha(p)==h
 b.write(RUN/'COMPLETE.json',dict(status='success',updated_utc=b.now(),artifacts={str(p):b.sha(p) for p in RUN.glob('*/*/metrics.json')},plan_sha256=b.sha(RUN/'plan.json')))
 b.write(RUN/'status.json',dict(status='success',updated_utc=b.now()))

if __name__=='__main__':main()
