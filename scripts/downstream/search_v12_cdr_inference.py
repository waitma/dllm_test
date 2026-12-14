"""Activate pllm; run THIS_FILE prepare|check|screen|full for native CDR search.

Inference parameters only. Original readers, target masks, seeds, batch sizes,
precision and AAR aggregation. Immutable checkpoints and atomic batch recovery.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import statistics
import sys
import traceback

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
BASE=ROOT/'output/downstream_generation/v12_diffusion18000_generation_benchmark_20261119'
SHARED=ROOT/'output/downstream_generation/v12_standard_inference_search_20261119'
RUN=ROOT/'output/downstream_generation/v12_cdr_inference_search_20261119'
SETTINGS=[(1,1.,False,True),(1,1.,True,True),(16,.1,True,False),
          (32,.1,True,False),(64,.1,True,False),(64,.1,False,False),
          (64,1.,True,True),(64,1.,True,False)]
CONFIGS={f'ck{ck}_s{s}_t{t:g}_{"on" if on else "off"}_{"argmax" if greedy else "sample"}':
         dict(checkpoint=ck,steps=s,temperature=t,continuous=on,greedy=greedy)
         for ck in (10000,18000,24000) for s,t,on,greedy in SETTINGS}


def datasets():
    reader=b.reader();data={};hashes={}
    for task in ('kong','sab23'):
        data[task],h=reader.records(task);hashes.update(h)
        assert all('antigen' not in row for row in data[task])
    return data,hashes


def task_units(task,rows,stage):
    values=list(b.units(task,rows))
    # Preserve whole original batches, their position-dependent seeds and padding.
    return [u for u in values if task=='sab23' or stage=='full' or u[0].endswith('_00000')]


def prepare():
    b.verify(BASE)
    data,hashes=datasets()
    sources=b.read(BASE/'plan.json')['source_sha256'].copy()
    sources[str(Path(__file__))]=b.sha(Path(__file__))
    snaps=b.read(SHARED/'snapshots.json')
    for snap in snaps.values():
        for name,digest in snap['files'].items():assert b.sha(Path(snap['snapshot'])/name)==digest
    plan=dict(configs=CONFIGS,sources=sources,data=hashes,snapshots_sha256=b.sha(SHARED/'snapshots.json'),
              screen_units={t:[(name,len(rows),seed) for name,rows,seed in task_units(t,data[t],'screen')] for t in data},
              full_counts={t:len(rows) for t,rows in data.items()},
              protocol='Native sample/entropy/weighted; unchanged conditions; original seeds and full batches; Kong bf16, SAb fp32; original macro-fold AAR and SAb rounding.',
              selection='Per dataset top2 by unrounded equal-CDR macro AAR, plus H3 winner if distinct; ties use configuration name. Full evaluation covers every original CDR mode and record.',
              limitations='Exploratory benchmark tuning. Best tested, not global optimum or independent test generalization. Multistep argmax uses existing argmax_proposals, which does not consume multinomial RNG draws.')
    # JSON normalizes tuples to lists.
    plan=json.loads(json.dumps(plan))
    if (RUN/'plan.json').exists():assert b.read(RUN/'plan.json')==plan
    else:b.write(RUN/'plan.json',plan)


def verify():
    plan=b.read(RUN/'plan.json')
    assert plan['configs']==CONFIGS
    for group in ('sources','data'):
        for path,digest in plan[group].items():assert b.sha(path)==digest,path
    assert b.sha(SHARED/'snapshots.json')==plan['snapshots_sha256']
    return plan


def infer(model,features,scope,config,seed,fp32=False):
    import torch
    from downstream.v12_diffusion_eval import SamplingControl
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample
    device=next(model.parameters()).device
    features={k:v.to(device) for k,v in features.items()};scope=scope.to(device)
    precision=nullcontext() if fp32 else torch.autocast('cuda',dtype=torch.bfloat16)
    with torch.inference_mode(),precision,b.argmax_proposals(config['greedy']):
        result=sample(SamplingControl(model,config['continuous']),features,scope,
                      steps=config['steps'],temperature=config['temperature'],seed=seed,
                      estimator='weighted',algorithm='entropy',allow_eos=False)
    assert torch.equal(result['input_ids'][~scope],features['input_ids'][~scope])
    return result['input_ids'].cpu()


def generate(model,task,rows,seed,config):
    features,scope,refs=b.input_cdr(model,rows)
    ids=infer(model,features,scope,config,seed,fp32=task=='sab23')
    output=[]
    for j,(row,ref) in enumerate(zip(rows,refs)):
        seq=''.join(model.tokenizer.token(t) for t in ids[j,scope[j]].tolist())
        assert len(seq)==len(ref) and set(seq)<=set('ACDEFGHIKLMNPQRSTVWY')
        output.append(dict(mode=row['mode'],fold=row['fold'],row=row['row'],key=row['key'],
                           reference=ref,sequence=seq,batch_seed=seed,conditions_unchanged=True))
    return output


def check():
    from downstream.v12_diffusion_eval import load
    import torch
    verify();data,_=datasets();model,identity=load(SHARED/'checkpoints/18000')
    assert torch.cuda.device_count()==1
    gates={}
    for task in data:
        name,rows,seed=next(b.units(task,data[task]))
        for tag,steps,enabled,greedy in [('baseline',64,True,False),('one_step',1,False,True)]:
            config=dict(steps=steps,temperature=1.,continuous=enabled,greedy=greedy)
            pred=generate(model,task,rows,seed,config)
            if tag=='baseline':path=BASE/'continuous_on'/task/'predictions.jsonl'
            else:path=ROOT/'output/downstream_generation/v12_diffusion18000_one_step_cdr_20261119/continuous_off/argmax'/task/'predictions.jsonl'
            old=[json.loads(line) for line in path.read_text().splitlines()][:len(rows)]
            keys=('mode','fold','row','key','reference','sequence','batch_seed')
            assert [{k:v[k] for k in keys} for v in pred]==[{k:v[k] for k in keys} for v in old]
            gates[task+'/'+tag]=len(pred)
        assert len(generate(model,task,rows,seed,CONFIGS['ck18000_s16_t0.1_on_sample']))==len(rows)
    b.write(RUN/'preflight.json',dict(status='passed',identity=identity,exact_replay=gates,
            low_temperature_cuda_checks=2,plan_sha256=b.sha(RUN/'plan.json'),updated_utc=b.now()))


def metrics(rows,predictions,task):
    key=lambda row:(row['mode'],row['fold'],row['row'])
    assert list(map(key,rows))==list(map(key,predictions))
    values={}
    for row,pred in zip(rows,predictions):
        ref=''.join(row['gold_'+k][i] for k in ('h','l') for i in row['mask_'+k])
        assert ref==pred['reference'] and row['key']==pred['key']
        assert len(ref)==len(pred['sequence']) and set(pred['sequence'])<=set('ACDEFGHIKLMNPQRSTVWY')
        values[key(row)]=sum(a==b for a,b in zip(ref,pred['sequence']))/len(ref)
    assert len(values)==len(rows)
    result={}
    for cdr in b.reader().MODES[task]:
        vals=[v for (m,f,r),v in values.items() if m==cdr]
        folds=[statistics.mean(v for (m,f,r),v in values.items() if m==cdr and f==fold)*100
               for fold in sorted({f for m,f,r in values if m==cdr})]
        mean=statistics.mean(folds) if task=='kong' else statistics.mean(vals)*100
        result[cdr]=dict(airgen_aar_percent=mean if task=='kong' else round(statistics.mean(vals),4)*100,
                        unrounded_aar_percent=mean,n_sequences=len(vals),fold_means=folds,
                        airgen_sd=statistics.pstdev(folds) if task=='kong' else round(statistics.pstdev(vals),4)*100)
    return dict(modes=result,selection_macro_aar=statistics.mean(v['unrounded_aar_percent'] for v in result.values()),
                prediction_count=len(predictions))


def execute(stage):
    import torch
    from downstream.v12_diffusion_eval import load
    verify();assert b.read(RUN/'preflight.json')['plan_sha256']==b.sha(RUN/'plan.json')
    data,_=datasets();selection=None
    if stage=='full':
        selection=b.read(RUN/'selection.json');assert selection['screen_summary_sha256']==b.sha(RUN/'screen_summary.json')
    completed={};model=None;current=None
    for name,config in CONFIGS.items():
        tasks=[t for t in data if stage=='screen' or name in selection['names'][t]]
        for task in tasks:
            out=RUN/stage/name/task;out.mkdir(parents=True,exist_ok=True)
            if (out/'VERIFIED.json').exists():
                proof=b.read(out/'VERIFIED.json');assert proof['plan_sha256']==b.sha(RUN/'plan.json')
                for path,digest in proof['artifacts'].items():assert b.sha(path)==digest
                completed[name+'/'+task]=b.read(out/'metrics.json');continue
            if current!=config['checkpoint']:
                if model is not None:del model
                torch.cuda.empty_cache();model,identity=load(SHARED/'checkpoints'/str(config['checkpoint']));current=config['checkpoint']
                b.write(RUN/f'identity_{current}.json',identity)
            units=task_units(task,data[task],stage);predictions=[];truth=[]
            for i,(unit,rows,seed) in enumerate(units):
                path=out/'batches'/(unit+'.json')
                if path.exists():
                    saved=b.read(path);assert saved['plan_sha256']==b.sha(RUN/'plan.json');pred=saved['records']
                else:
                    pred=generate(model,task,rows,seed,config)
                    b.write(path,dict(records=pred,plan_sha256=b.sha(RUN/'plan.json')))
                predictions.extend(pred);truth.extend(rows)
                b.write(RUN/'status.json',dict(status='running',stage=stage,config=name,task=task,units_completed=i+1,units_total=len(units),cells_completed=len(completed),updated_utc=b.now()))
                if (i+1)%10==0:print(stage,name,task,i+1,'/',len(units),flush=True)
            m=metrics(truth,predictions,task)
            m.update(configuration=config,checkpoint_sha256=b.read(SHARED/'snapshots.json')[str(current)]['files']['model.safetensors'],
                     task=task,scope=stage,plan_sha256=b.sha(RUN/'plan.json'))
            (out/'predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in predictions));b.write(out/'metrics.json',m)
            if stage=='full':assert len(predictions)==len(data[task])
            b.write(out/'VERIFIED.json',dict(status='passed',plan_sha256=b.sha(RUN/'plan.json'),
                    artifacts={str(out/f):b.sha(out/f) for f in ('predictions.jsonl','metrics.json')},complete_original_coverage=stage=='full',updated_utc=b.now()))
            completed[name+'/'+task]=m;b.write(RUN/(stage+'_partial_summary.json'),completed)
    verify();b.write(RUN/(stage+'_summary.json'),completed)
    if stage=='screen':
        selected={}
        for task in data:
            names=sorted(CONFIGS,key=lambda n:(-completed[n+'/'+task]['selection_macro_aar'],n))[:2]
            h3=sorted(CONFIGS,key=lambda n:(-completed[n+'/'+task]['modes']['cdrh3']['unrounded_aar_percent'],n))[0]
            selected[task]=names if h3 in names else names+[h3]
        b.write(RUN/'selection.json',dict(names=selected,screen_summary_sha256=b.sha(RUN/'screen_summary.json'),updated_utc=b.now()))
    b.write(RUN/(stage+'_COMPLETE.json'),dict(status='passed',cells=list(completed),plan_sha256=b.sha(RUN/'plan.json'),updated_utc=b.now()))
    b.write(RUN/'status.json',dict(status=stage+' complete',updated_utc=b.now()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','check','screen','full'));args=parser.parse_args()
    try:
        if args.action=='prepare':prepare()
        elif args.action=='check':check()
        else:execute(args.action)
    except BaseException:
        b.write(RUN/'failure.json',dict(action=args.action,traceback=traceback.format_exc(),updated_utc=b.now()));raise
