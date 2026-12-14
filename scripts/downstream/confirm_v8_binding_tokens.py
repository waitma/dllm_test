"""Confirm validation-selected token recipes on two folds and three student seeds.

Activate pllm, then use protenix_abtcr/bin/python SCRIPT --run ABS --action driver.
The queue waits for the specific inference audit and idle GPU, selects a token
recipe using only full-forward fold-1 validation, and performs paired repeated
fits. No benchmark test split is scored here.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import importlib.util
import json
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
from scripts.downstream import explore_v8_binding_blocks as original_blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original


def fork_module(run):
    manifest=original.read(run/'confirmation_source/manifest.json')
    source=run/'confirmation_source/seeded_blocks.py'
    assert original.sha(source)==manifest['fork_sha256']
    assert original.sha(controls.__file__)==manifest['helper_sha256']
    spec=importlib.util.spec_from_file_location('v8_seeded_confirmation',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module,manifest


def choose_recipes(run):
    """Choose globally, never one recipe per task or based on test performance."""
    audit=original.read(run/'full_inference_audit/summary.json')
    if audit['status']!='complete':raise RuntimeError('Full inference audit is incomplete')
    plan=original.read(run/'gpu_plan.json')
    ranked=[]
    for name,config in plan['configs'].items():
        if config['kind']!='token' or config['block_lr']<=0:continue
        values=[audit['tasks'][t][name]['full_valid'] for t in original_blocks.TASKS]
        assert all(not audit['tasks'][t][name]['inference_has_mlp'] for t in original_blocks.TASKS)
        ranked.append(dict(name=name,macro_valid_auroc=float(np.mean([v['auroc'] for v in values])),
                           macro_valid_ce=float(np.mean([v['ce'] for v in values]))))
    ranked.sort(key=lambda v:(-v['macro_valid_auroc'],v['macro_valid_ce'],v['name']))
    winner=ranked[0]['name']
    control='balanced_raw' if winner!='balanced_raw' else ranked[1]['name']
    selection=dict(scope='Global full-forward validation-only selection, no test scoring',
                   selected=winner,control=control,ranking=ranked,
                   configs={n:plan['configs'][n] for n in (winner,control)},
                   full_audit_sha256=original.sha(run/'full_inference_audit/summary.json'),
                   gpu_plan_sha256=original.sha(run/'gpu_plan.json'))
    path=run/'confirmation/selection.json'
    if path.exists():assert original.read(path)==selection
    else:original.write(path,selection)
    return selection,audit


def repeated_fits(run):
    module,manifest=fork_module(run)
    gate=original.read(run/'confirmation/cpu_engineering_check.json')
    assert gate['status']=='passed' and gate['source_sha256']==manifest['fork_sha256']
    assert gate['training_gate']['resumed_history_exact']
    selection,initial_audit=choose_recipes(run)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    model,identity=original.load(original.REFERENCE/'checkpoint','cuda')
    initial=original.model_state(model)
    results={}
    for fold,seeds in ((1,(2,3)),(2,(1,2,3))):
        fold_key=f'fold_{fold}'
        results[fold_key]={}
        for task in original_blocks.TASKS:
            model.load_state_dict(initial,strict=True)
            data=controls.case_data(model,identity,task,fold=fold)
            cache_folder=run/'gpu'/task if fold==1 else run/'confirmation'/fold_key/task
            payload,cache_meta=module.make_cache(model,identity,data,cache_folder,'cuda')
            original_w=model.backbone.transformer.ff_out.weight.detach()[original.token_ids(model)].cpu()
            teachers={}
            for mode in ('mask','mean'):
                folder=cache_folder/(mode+'_teacher')
                if fold==1:
                    receipt=original.read(folder/'metrics.json')
                    assert receipt['status']=='complete' and receipt['binding']['data']==data['fingerprint']
                    assert receipt['binding']['cache_sha256']==cache_meta['sha256']
                    assert original.sha(folder/'head.pt')==receipt['head_sha256']
                else:
                    module.fit_teacher(payload[mode],data,original_w,mode,folder,cache_meta)
                teachers[mode]=folder
            del data['tokens'],data['query_hidden']
            payload={k:({a:b.cuda() for a,b in v.items()} if isinstance(v,dict) else v.cuda())
                     if k not in ('mean','mask') else v for k,v in payload.items()}
            results[fold_key][task]={}
            for recipe,base_config in selection['configs'].items():
                results[fold_key][task][recipe]={}
                for seed in seeds:
                    config=dict(base_config,seed=seed)
                    folder=run/'confirmation'/fold_key/task/recipe/f'seed_{seed}'
                    original.write(run/'confirmation_status.json',dict(status='training',pid=os.getpid(),fold=fold,
                                   task=task,recipe=recipe,seed=seed,updated_utc=original.now()))
                    result=module.train_student(model,initial,payload,cache_meta,data,config,folder,teachers)
                    assert not result['inference_has_mlp']
                    student=BindingStudent.from_fit(folder,model=model,identity=identity)
                    pairs=[data['pairs'][int(i)] for i in data['case']['indices']['valid']]
                    margins=student.predict_pairs(data['protocol'],pairs,batch_size=32)
                    full_valid=controls.metrics(data['labels']['valid'],margins)
                    np.savez(folder/'full_forward_validation.npz',margin=margins,label=data['labels']['valid'],
                             source_row=data['case']['source_rows']['valid'])
                    receipt=dict(best_sha256=result['best_sha256'],full_valid=full_valid,
                                 cached_valid=result['scores']['valid'],inference_has_mlp=False,
                                 source_sha256=original.sha(__file__),adapter_sha256=original.sha(ROOT/'downstream/v8_binding_student.py'))
                    original.write(folder/'full_forward_validation.json',receipt)
                    results[fold_key][task][recipe][str(seed)]=receipt
                    original.write(run/'confirmation/summary.json',dict(status='running',selection=selection,
                                    tasks=results,updated_utc=original.now()))
                    print('CONFIRM',fold,task,recipe,seed,full_valid,flush=True)
                    del student
            del data,payload
            torch.cuda.empty_cache()
    aggregate={}
    for recipe in selection['configs']:
        aggregate[recipe]={}
        for task in original_blocks.TASKS:
            values=[dict(fold=1,seed=1,**initial_audit['tasks'][task][recipe]['full_valid'])]
            for fold in (1,2):
                for seed,receipt in results[f'fold_{fold}'][task][recipe].items():
                    values.append(dict(fold=fold,seed=int(seed),**receipt['full_valid']))
            assert len(values)==6
            aggregate[recipe][task]=dict(values=values,mean_auroc=float(np.mean([v['auroc'] for v in values])),
                sample_sd_auroc=float(np.std([v['auroc'] for v in values],ddof=1)),
                mean_ce=float(np.mean([v['ce'] for v in values])))
    report=dict(status='complete',selection=selection,tasks=results,aggregate=aggregate,
                source_sha256=original.sha(__file__),fork_manifest=manifest,
                limitation='Two official training folds overlap in data; repeats measure split/optimization robustness, not independent datasets. No test scoring.',
                completed_utc=original.now())
    original.write(run/'confirmation/summary.json',report)
    original.write(run/'confirmation_status.json',dict(status='complete',updated_utc=original.now()))
    return report


def live(receipt):
    try:
        path=Path(f"/proc/{receipt['pid']}")
        stat=(path/'stat').read_text();fields=stat[stat.rfind(')')+2:].split()
        cmd=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode()
        return fields[19]==receipt['start_ticks'] and 'verify_v8_binding_inference.py' in cmd
    except (FileNotFoundError,ProcessLookupError):return False


def driver(run):
    fork_module(run)
    receipt=original.read(run/'inference_audit_launch_receipt.json')
    sources={str(p):original.sha(p) for p in (Path(__file__),ROOT/'downstream/v8_binding_student.py',run/'confirmation_source/seeded_blocks.py')}
    plan=dict(scope='Two selected pure-token recipes, same three tasks, folds1/2, student seeds1/2/3; 30 new paired fits plus existing fold1 seed1.',
              sources=sources,parent_audit_pid=receipt['pid'],parent_audit_start_ticks=receipt['start_ticks'],
              selection_rule='Top global macro full-validation AUROC among token students; balanced_raw control unless it wins, then runner-up.',
              tests='No benchmark test scoring; native teachers retain seed1 to isolate student seed variation.')
    path=run/'confirmation/plan.json'
    if path.exists():assert original.read(path)==plan
    else:original.write(path,plan)
    while True:
        summary=run/'full_inference_audit/summary.json'
        if summary.exists() and original.read(summary)['status']=='complete':break
        status=original.read(run/'inference_audit_status.json')
        if status['status']=='failed':raise RuntimeError('Full-forward audit failed; inspect it before confirmation')
        if not live(receipt):raise RuntimeError('The named inference-audit driver disappeared before completion')
        original.write(run/'confirmation_status.json',dict(status='waiting_for_full_inference_audit',pid=os.getpid(),
                       audit_pid=receipt['pid'],observed_utc=original.now()))
        print('WAIT FOR FULL INFERENCE AUDIT',receipt['pid'],status['status'],flush=True)
        time.sleep(30)
    idle=0
    while idle<3:
        resource=original_blocks.resource_state()
        idle=idle+1 if not resource['compute_apps'] and resource['utilization']<5 else 0
        original.write(run/'confirmation_status.json',dict(status='waiting_for_idle_gpu',pid=os.getpid(),**resource))
        if idle<3:time.sleep(20)
    assert all(original.sha(p)==sha for p,sha in sources.items()),'Confirmation sources changed while queued'
    repeated_fits(run)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--action',choices=('driver','confirm'),required=True)
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    (args.run/'confirmation').mkdir(parents=True,exist_ok=True)
    with (args.run/'confirmation/driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if args.action=='driver':driver(args.run)
            else:repeated_fits(args.run)
        except Exception:
            original.write(args.run/'confirmation_status.json',dict(status='failed',error=traceback.format_exc(),updated_utc=original.now()))
            raise


if __name__=='__main__':main()
