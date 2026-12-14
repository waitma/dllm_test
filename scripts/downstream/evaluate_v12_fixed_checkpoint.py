"""Activate pllm; use protenix_abtcr Python: THIS_FILE --run ABS prepare|run.

Full existing generation benchmarks at previously selected fixed settings.
Only the checkpoint changes; original generators, seeds and scorers are reused.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
from scripts.downstream import search_v12_cdr_inference as cdr
from scripts.downstream import search_v12_standard_inference as pair
from scripts.downstream import search_v12_conditional_inference as cond
from downstream import v12_diffusion_eval as adapter
BEST=ROOT/'output/downstream_generation/v12_standard_inference_search_20261119/verification/best_settings.json'
TASKS=('kong','sab23','chimera-imgt','tcr-benchmark14','tcr-held20','pairing')


def prepare(run):
    model,identity=adapter.load(run/'checkpoint','cpu')
    best=b.read(BEST)['settings'];data,hashes=cdr.datasets();other,h=cond.datasets();hashes.update(h)
    hashes[str(b.PAIR_DATA)]=b.sha(b.PAIR_DATA)
    sources=adapter.audit_source(run/'checkpoint')
    for m in (b,cdr,pair,cond,adapter):sources[str(Path(m.__file__))]=b.sha(m.__file__)
    sources[str(Path(__file__))]=b.sha(__file__)
    # Bind scorer dependencies already covered by the historical benchmark.
    sources.update(b.read(cdr.BASE/'plan.json')['source_sha256'])
    configs={t:dict(best[t]['primary']['configuration'],checkpoint=identity['step']) for t in TASKS}
    plan=dict(identity=identity,configs=configs,sources=sources,data=hashes,
        baselines={t:best[t]['primary']['verified_metrics'] for t in TASKS},
        baseline_hashes={t:b.sha(best[t]['primary']['verified_metrics']) for t in TASKS},
        best_settings_sha256=b.sha(BEST),scope='Full original six tasks, same settings/seeds/batches; checkpoint only change; no hyperparameter search',
        counts={**{t:len(v) for t,v in data.items()},**{t:len(v) for t,v in other.items()},'pairing':500})
    if (run/'plan.json').exists():assert b.read(run/'plan.json')==plan
    else:b.write(run/'plan.json',plan)
    b.write(run/'snapshots.json',{str(identity['step']):dict(snapshot=str(run/'checkpoint'),files=b.read(run/'checkpoint/checkpoint_receipt.json')['files'])})
    print(json.dumps(dict(prepared=str(run),step=identity['step'],counts=plan['counts'])),flush=True)


def verify(run):
    p=b.read(run/'plan.json')
    for group in ('sources','data'):
        for name,digest in p[group].items():assert b.sha(name)==digest,name
    assert b.sha(BEST)==p['best_settings_sha256']
    for t,path in p['baselines'].items():assert b.sha(path)==p['baseline_hashes'][t]
    return p


def run_all(run):
    import torch
    import pandas as pd
    p=verify(run);ph=b.sha(run/'plan.json');model,identity=adapter.load(run/'checkpoint')
    assert identity==p['identity']
    data,_=cdr.datasets();other,_=cond.datasets();data.update(other)
    data['pairing']=pd.read_csv(b.PAIR_DATA,keep_default_na=False).to_dict('records')
    results={}
    for task in TASKS:
        out=run/task;out.mkdir(exist_ok=True);config=p['configs'][task]
        if (out/'VERIFIED.json').exists():
            proof=b.read(out/'VERIFIED.json');assert proof['plan_sha256']==ph
            for path,digest in proof['artifacts'].items():assert b.sha(path)==digest
            results[task]=b.read(out/'metrics.json');continue
        truth=[];predictions=[]
        units=list(b.units(task,data[task])) if task in ('kong','sab23') else [(f'{i:05d}',[row],42+8*i) for i,row in enumerate(data[task])]
        for i,(name,rows,seed) in enumerate(units):
            path=out/'batches'/(name+'.json')
            if path.exists():
                saved=b.read(path);assert saved['plan_sha256']==ph;pred=saved['records']
            else:
                if task in ('kong','sab23'):pred=cdr.generate(model,task,rows,seed,config)
                elif task=='pairing':pred=pair.generate(model,rows[0],i,config)
                else:pred=cond.generate(model,task,rows[0],i,config)
                b.write(path,dict(plan_sha256=ph,records=pred))
            truth.extend(rows);predictions.extend(pred)
            b.write(run/'status.json',dict(status='running',task=task,units_completed=i+1,units_total=len(units),updated_utc=b.now()))
            if (i+1)%10==0 or i+1==len(units):print(task,i+1,'/',len(units),flush=True)
        assert len(truth)==p['counts'][task]
        (out/'predictions.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in predictions))
        if task in ('kong','sab23'):m=cdr.metrics(truth,predictions,task)
        elif task=='pairing':
            pair.RUN=run;pair.score(out,data[task],list(range(500)),config);m=b.read(out/'metrics.json')
        else:m=cond.score(task,truth,predictions)
        m.update(task=task,configuration=config,checkpoint_sha256=identity['model_sha256'],plan_sha256=ph,full_original_coverage=True)
        b.write(out/'metrics.json',m)
        b.write(out/'VERIFIED.json',dict(status='passed',plan_sha256=ph,full_original_coverage=True,artifacts={str(out/f):b.sha(out/f) for f in ['predictions.jsonl','metrics.json']},updated_utc=b.now()))
        results[task]=m;b.write(run/'partial_summary.json',results)
    verify(run);b.write(run/'summary.json',results)
    b.write(run/'COMPLETE.json',dict(status='passed',tasks=list(results),plan_sha256=ph,summary_sha256=b.sha(run/'summary.json'),updated_utc=b.now()))
    b.write(run/'status.json',dict(status='complete',updated_utc=b.now()))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True);ap.add_argument('action',choices=['prepare','run']);a=ap.parse_args()
    for kind in ('kappa','lambda'):os.environ['IMMUNOMATCH_'+kind.upper()+'_PATH']=str(ROOT/'data/downstream/immunomatch'/('immunomatch-'+kind))
    try:prepare(a.run) if a.action=='prepare' else run_all(a.run)
    except BaseException:
        b.write(a.run/'failure.json',dict(traceback=traceback.format_exc(),updated_utc=b.now()));raise
