"""Run all seven binding task groups after validation-only recipe confirmation.

Activate pllm, then use protenix_abtcr/bin/python SCRIPT --run ABS --action check
--device cpu with CUDA_VISIBLE_DEVICES=. The engineering check uses six original
training records only. --action driver waits for the recorded confirmation job
and idle GPU, freezes a global validation-selected recipe plus its control, and
runs the original 23 cases per recipe. It never changes BERT pretraining assets.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from downstream.v8_binding_student import BindingStudent
from scripts.downstream import confirm_v8_binding_tokens as confirmation
from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original
from scripts.downstream import v8_binding_streaming as streaming


def select_recipes(report):
    """One choice across tasks, with all six fold/seed validation observations."""
    if report.get('status')!='complete':
        raise ValueError('Confirmation is incomplete')
    configs=report['selection']['configs']
    if len(configs)!=2:
        raise ValueError('Expected exactly the two confirmed recipes')
    expected={(fold,seed) for fold in (1,2) for seed in (1,2,3)}
    ranking=[]
    for name,config in configs.items():
        if config['kind']!='token' or config['block_lr']<=0:
            raise ValueError('Full benchmark accepts last-block/two-token students only')
        aggregate=report['aggregate'][name]
        if set(aggregate)!=set(blocks.TASKS):
            raise ValueError('Incomplete confirmation task coverage')
        values=[]
        for task in blocks.TASKS:
            rows=aggregate[task]['values']
            if len(rows)!=6 or {(v['fold'],v['seed']) for v in rows}!=expected:
                raise ValueError('Incomplete confirmation fold/seed coverage')
            if any(not math.isfinite(v['auroc']) or not 0<=v['auroc']<=1 or
                   not math.isfinite(v['ce']) or v['ce']<0 for v in rows):
                raise ValueError('Invalid confirmation scores')
            values.extend(rows)
        ranking.append(dict(name=name,macro_valid_auroc=float(np.mean([v['auroc'] for v in values])),
                            macro_valid_ce=float(np.mean([v['ce'] for v in values]))))
    ranking.sort(key=lambda r:(-r['macro_valid_auroc'],r['macro_valid_ce'],r['name']))
    return dict(selected=ranking[0]['name'],control=ranking[1]['name'],ranking=ranking,configs=configs,
                rule='One global recipe from all 18 full-forward confirmation validation observations; no test selection')


def selection(run):
    source=run/'confirmation/summary.json'
    result=select_recipes(original.read(source))
    result['confirmation_sha256']=original.sha(source)
    path=run/'full_benchmark/selection.json'
    if path.exists():
        assert original.read(path)==result,'Final validation selection changed'
    else:
        original.write(path,result)
    return result


def vectors(model,identity,data,folder,device):
    """Persist final MASK/mean vectors only; never materialize the full prefix."""
    folder.mkdir(parents=True,exist_ok=True)
    binding=dict(data=data['fingerprint'],identity=identity,precision='BF16 body/FP32 pooling' if device=='cuda' else 'FP32',
                 source_sha256=original.sha(__file__),streaming_sha256=original.sha(streaming.__file__))
    final=folder/'vectors.npy';meta=folder/'vectors.json';partial=folder/'vectors.partial.npy';state=folder/'progress.json'
    if final.exists():
        receipt=original.read(meta)
        assert receipt['binding']==binding and original.sha(final)==receipt['sha256']
        return np.load(final,mmap_mode='r'),receipt
    n=len(data['ids']);shape=(n,2,model.config.d_model);start=0
    if partial.exists():
        progress=original.read(state)
        assert progress['binding']==binding and progress['shape']==list(shape)
        start=progress['next_row'];values=np.lib.format.open_memmap(partial,mode='r+')
    else:
        values=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=shape)
        original.write(state,dict(binding=binding,shape=list(shape),next_row=0))
    assert list(values.shape)==list(shape)
    observed=blocks.observed_mask(model,identity,data,data['ids'])
    model.eval().requires_grad_(False)
    for begin in range(start,n,32):
        keys=data['ids'][begin:begin+32]
        batch={k:data['tokens'][k][keys].to(device=device,dtype=torch.bool if 'mask' in k else torch.long)
               for k in original.FEATURES}
        query=data['tokens']['query_position'][keys].to(device=device,dtype=torch.long)
        with torch.no_grad(),original.autocast(device):
            _,hidden=model.denoise(**batch,output_hidden_states=True)
        for i,pool in enumerate(('mask','mean')):
            values[begin:begin+len(keys),i]=blocks.pool(hidden,batch,query,observed[begin:begin+len(keys)].to(device),pool).float().cpu().numpy()
        values.flush()
        original.write(state,dict(binding=binding,shape=list(shape),next_row=begin+len(keys),updated_utc=original.now()))
        if begin%1024==0:print('FINAL VECTORS',folder.parent.name,begin,'/',n,flush=True)
    values.flush();del values
    partial.replace(final)
    receipt=dict(binding=binding,shape=list(shape),sha256=original.sha(final),completed_utc=original.now())
    original.write(meta,receipt)
    return np.load(final,mmap_mode='r'),receipt


def payload(model,identity,data,values,receipt):
    """Keep only CPU canonical inputs and final vectors between mini-batches."""
    keys=data['ids']
    observed=blocks.observed_mask(model,identity,data,keys)
    features={k:data['tokens'][k][keys].cpu() for k in original.FEATURES}
    query=data['tokens']['query_position'][keys].long().cpu()
    result=streaming.streaming_payload(model,features,query,observed,
        torch.from_numpy(np.array(values[:,0],copy=True)),torch.from_numpy(np.array(values[:,1],copy=True)))
    cache_meta=dict(sha256=hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest(),
                    backend='Recompute immutable first seven blocks per mini-batch',
                    feature_sha256=receipt['sha256'],streaming_sha256=original.sha(streaming.__file__))
    return result,cache_meta


def evaluation_binding(data,fit,selection_sha):
    case=data['case']
    return dict(data=data['fingerprint'],best_sha256=fit['best_sha256'],selection_sha256=selection_sha,
                test_membership={part:hashlib.sha256(np.stack([case['source_rows'][part],ix,case['labels'][part]],1).tobytes()).hexdigest()
                                 for part,ix in case['indices'].items() if part not in ('train','valid')},
                adapter_sha256=original.sha(ROOT/'downstream/v8_binding_student.py'),source_sha256=original.sha(__file__))


def evaluate_fit(model,identity,data,fit,folder,selection_sha,*,allow_engineering=False):
    """Score fresh full-backbone inputs after the fit and recipe have been fixed."""
    if fit.get('status')!='complete':
        raise ValueError('Training is incomplete')
    if fit['inference_has_mlp']:
        raise ValueError('An MLP cannot stand in for the two-token student')
    if data['fingerprint'].get('engineering_only') and not allow_engineering:
        raise ValueError('Engineering rows cannot enter the benchmark')
    binding=evaluation_binding(data,fit,selection_sha)
    path=folder/'evaluation.json'
    if path.exists():
        saved=original.read(path);assert saved['status']=='complete' and saved['binding']==binding
        for part,score in saved['tests'].items():
            assert original.sha(folder/part/'predictions.csv')==score['predictions_sha256']
        return saved
    student=BindingStudent.from_fit(folder,model=model,identity=identity,allow_engineering=allow_engineering)
    case=data['case']
    valid_pairs=[data['pairs'][int(i)] for i in case['indices']['valid']]
    valid_margin=student.predict_pairs(data['protocol'],valid_pairs,batch_size=32)
    full_valid=controls.metrics(case['labels']['valid'],valid_margin)
    np.savez(folder/'full_forward_validation.npz',margin=valid_margin,label=case['labels']['valid'],
             source_row=case['source_rows']['valid'])
    tests={}
    for part,indices in case['indices'].items():
        if part in ('train','valid'):continue
        pairs=[data['pairs'][int(i)] for i in indices]
        margins=student.predict_pairs(data['protocol'],pairs,batch_size=32)
        ce=float(np.mean(np.logaddexp(0,margins.astype(np.float64))-case['labels'][part]*margins))
        tests[part]=original.save_predictions(folder,part,case,margins,ce)
    result=dict(status='complete',binding=binding,full_valid=full_valid,cached_valid=fit['scores']['valid'],tests=tests,
                inference_has_mlp=False,full_backbone_fresh_inputs=True,completed_utc=original.now())
    original.write(path,result)
    return result


def case_fits(run,model,identity,initial,data,folder,configs,selection_sha):
    module,_=confirmation.fork_module(run)
    model.load_state_dict(initial,strict=True)
    values,receipt=vectors(model,identity,data,folder/'features',next(model.parameters()).device.type)
    batch,cache_meta=payload(model,identity,data,values,receipt)
    original_w=model.backbone.transformer.ff_out.weight.detach()[original.token_ids(model)].cpu()
    teachers={}
    for mode in sorted({cfg['teacher'] for cfg in configs.values() if cfg.get('teacher')}):
        teacher=folder/(mode+'_teacher')
        module.fit_teacher(batch[mode],data,original_w,mode,teacher,cache_meta)
        teachers[mode]=teacher
    del data['tokens'],data['query_hidden']
    results={}
    for recipe,config in configs.items():
        fitted=module.train_student(model,initial,batch,cache_meta,data,config,folder/recipe,teachers)
        results[recipe]=evaluate_fit(model,identity,data,fitted,folder/recipe,selection_sha,
                                    allow_engineering=bool(data['fingerprint'].get('engineering_only')))
    return results


def execute(run,plan):
    gate=original.read(run/'full_benchmark/cpu_execution_check.json')
    assert gate['status']=='passed' and gate['source_sha256']==original.sha(__file__)
    chosen=selection(run);selection_sha=original.sha(run/'full_benchmark/selection.json')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    # Exercise vectors, streaming gradients, packet restoration and CSV scoring
    # with CUDA before touching any formal benchmark fit or test partition.
    check(run,'cuda')
    assert all(original.sha(p)==sha for p,sha in plan['data_sha256'].items()),'Frozen benchmark data changed'
    model,identity=original.load(original.REFERENCE/'checkpoint','cuda')
    assert identity['model_sha256']==plan['model_sha256']
    initial=original.model_state(model);inventory=original.read(run/'full_benchmark/inventory.json');tasks={}
    for task in plan['tasks']:
        task_results={name:{} for name in chosen['configs']}
        for case_name,case_meta in inventory['tasks'][task]['cases'].items():
            assert all(original.sha(p)==sha for p,sha in plan['sources'].items()),'Frozen execution source changed'
            model.load_state_dict(initial,strict=True)
            fold=int(case_name[5:]) if case_name.startswith('fold_') else 1
            data=controls.case_data(model,identity,task,fold=fold)
            assert data['fingerprint']['membership']==case_meta['membership']
            configs={name:dict(config,seed=case_meta['seed']) for name,config in chosen['configs'].items()}
            original.write(run/'full_benchmark/status.json',dict(status='training',pid=os.getpid(),task=task,case=case_name,updated_utc=original.now()))
            results=case_fits(run,model,identity,initial,data,run/'full_benchmark'/task/case_name,configs,selection_sha)
            for name,result in results.items():task_results[name][case_name]=result
            del data;torch.cuda.empty_cache()
        aggregate={}
        for name,cases in task_results.items():
            parts=next(iter(cases.values()))['tests'].keys()
            assert list(cases)==list(inventory['tasks'][task]['cases'])
            aggregate[name]={part:{key+'_mean':float(np.mean([case['tests'][part][key] for case in cases.values()]))
                for key in ('auroc','auprc_precrec','average_precision_sklearn')} for part in parts}
            aggregate[name]['cases_complete']=list(cases)
        tasks[task]=dict(cases=task_results,variants=aggregate)
        original.write(run/'full_benchmark'/task/'summary.json',dict(status='complete',task=task,selection=chosen,
                       model_sha256=identity['model_sha256'],**tasks[task],completed_utc=original.now()))
        original.write(run/'full_benchmark/summary.json',dict(status='running',tasks=tasks,selection=chosen,updated_utc=original.now()))
    assert len(tasks)==7 and sum(len(t['cases'][chosen['selected']]) for t in tasks.values())==23
    report=dict(status='complete',tasks=tasks,selection=chosen,plan_sha256=original.sha(run/'full_benchmark/plan.json'),
                model_sha256=identity['model_sha256'],fits_per_recipe=23,
                caveat='Validation-selected recipes only; overlapping confirmation folds and original pretraining exposure limitations remain.',
                completed_utc=original.now())
    original.write(run/'full_benchmark/summary.json',report)
    original.write(run/'full_benchmark/status.json',dict(status='complete',updated_utc=original.now()))
    return report


def process_live(receipt):
    try:
        p=Path(f"/proc/{receipt['pid']}");fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        return (fields[0]!='Z' and fields[19]==receipt['start_ticks'] and
                'confirm_v8_binding_tokens.py' in (p/'cmdline').read_bytes().decode())
    except (FileNotFoundError,ProcessLookupError):return False


def plan_for(run):
    inventory=original.read(run/'full_benchmark/inventory.json')
    assert inventory['status']=='passed' and inventory['total_case_fits_per_recipe']==23
    gate=original.read(run/'full_benchmark/cpu_execution_check.json')
    assert gate['status']=='passed' and gate['source_sha256']==original.sha(__file__)
    sources={str(p):original.sha(p) for p in (Path(__file__),Path(streaming.__file__),Path(controls.__file__),
        Path(blocks.__file__),Path(confirmation.__file__),ROOT/'downstream/v8_binding_student.py',run/'confirmation_source/seeded_blocks.py')}
    parent_sources=original.read(run/'gpu_plan.json')['sources']
    legacy=original.read(run/'launch_receipt.json')['legacy_assets_verified']
    assert all(original.sha(p)==sha for p,sha in (parent_sources|legacy).items()),'Original benchmark asset changed'
    sources.update(parent_sources)
    sources.update({p:sha for p,sha in legacy.items() if p.endswith('.py')})
    result=dict(tasks=original.TASKS,sources=sources,model_sha256=inventory['model_sha256'],
                data_sha256={p:sha for p,sha in legacy.items() if not p.endswith('.py')},
                inventory_sha256=original.sha(run/'full_benchmark/inventory.json'),
                parent=original.read(run/'confirmation_launch_receipt.json'),
                scope='Seven original task groups; T1 five folds and UpTCR released partitions, 23 cases per recipe',
                selection_rule='Two confirmed recipes; one globally selected by 18 validation observations before any test scoring',
                execution='Single GPU sequential, first seven blocks recomputed frozen per mini-batch; no full prefix GPU cache',
                output='Independent downstream packets and original-source-row test CSVs, no pretraining changes')
    path=run/'full_benchmark/plan.json'
    if path.exists():assert original.read(path)==result,'Frozen full benchmark plan changed'
    else:original.write(path,result)
    return result


def driver(run):
    plan=plan_for(run)
    while True:
        path=run/'confirmation/summary.json'
        if path.exists() and original.read(path).get('status')=='complete':break
        status=original.read(run/'confirmation_status.json')
        if status['status']=='failed' or not process_live(plan['parent']):
            raise RuntimeError('Recorded confirmation job failed or exited before completion')
        original.write(run/'full_benchmark/status.json',dict(status='waiting_for_confirmation',pid=os.getpid(),
                       parent_pid=plan['parent']['pid'],updated_utc=original.now()))
        time.sleep(30)
    selection(run)
    idle=0
    while idle<3:
        resource=blocks.resource_state()
        idle=idle+1 if not resource['compute_apps'] and resource['utilization']<5 else 0
        original.write(run/'full_benchmark/status.json',dict(status='waiting_for_idle_gpu',pid=os.getpid(),**resource))
        if idle<3:time.sleep(20)
    assert all(original.sha(p)==sha for p,sha in plan['sources'].items()),'Source changed while queued'
    execute(run,plan)


def check(run,device):
    """Exercise the full training/scoring path on original training records only."""
    torch.set_num_threads(4)
    model,identity=original.load(original.REFERENCE/'checkpoint',device);initial=original.model_state(model)
    data=controls.case_data(model,identity,'t1-others_cdr3b')
    chosen=np.r_[np.flatnonzero(data['labels']['train']==0)[:3],np.flatnonzero(data['labels']['train']==1)[:3]]
    keys=data['case']['indices']['train'][chosen];original_rows=data['case']['source_rows']['train'][chosen]
    data['ids']=keys[[0,1,3,4]]
    data['rows']={'train':np.array([0,2]),'valid':np.array([1,3])}
    data['labels']={'train':np.array([0,1]),'valid':np.array([0,1])}
    parts={'train':np.array([0,3]),'valid':np.array([1,4]),'engineering_holdout':np.array([2,5])}
    data['case']={'indices':{p:keys[ix] for p,ix in parts.items()},'source_rows':{p:original_rows[ix] for p,ix in parts.items()},
                  'labels':{p:np.array([0,1]) for p in parts}}
    data['fingerprint']=dict(engineering_only=True,model_sha256=identity['model_sha256'],n={'train':2,'valid':2})
    config=blocks.configuration('balanced_raw')|dict(seed=7,max_epochs=2,patience=3,batch_size=2,micro_batch=2)
    folder=run/'full_benchmark'/('engineering_'+device+'_'+original.sha(__file__)[:12])
    results=case_fits(run,model,identity,initial,data,folder,{'engineering_token':config},'engineering_selection')
    result=results['engineering_token'];assert set(result['tests'])=={'engineering_holdout'}
    assert result['full_backbone_fresh_inputs'] and not result['inference_has_mlp']
    report=dict(status='passed',source_sha256=original.sha(__file__),streaming_sha256=original.sha(streaming.__file__),
                training_and_scoring_complete=True,formal_test_rows_scored=0,scope='Six original train rows; engineering only',
                results_path=str(folder/'engineering_token/evaluation.json'),checked_utc=original.now())
    original.write(run/'full_benchmark'/('cpu_execution_check.json' if device=='cpu' else 'cuda_execution_check.json'),report)
    print(report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--action',choices=('check','driver'),required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    (args.run/'full_benchmark').mkdir(parents=True,exist_ok=True)
    with (args.run/'full_benchmark/driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if args.action=='check':check(args.run,args.device)
            else:driver(args.run)
        except Exception:
            original.write(args.run/'full_benchmark/status.json',dict(status='failed',error=traceback.format_exc(),updated_utc=original.now()))
            raise


if __name__=='__main__':
    main()
