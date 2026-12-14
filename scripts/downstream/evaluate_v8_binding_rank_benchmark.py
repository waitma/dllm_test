"""Evaluate retained AUROC checkpoints and calibrated two-token output heads.

Activate pllm, then use protenix_abtcr/bin/python SCRIPT --run ABS --action
check --device cpu with CUDA_VISIBLE_DEVICES=. --action driver waits for the
recorded full benchmark and observer, then for idle GPU. Two confirmed recipes
are ranked using confirmation validation only. Four fixed checkpoint/calibration
policies are evaluated on all original 23 cases per recipe, without new training.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from downstream.v8_binding_calibration import calibrated_packet,fit_positive_affine
from downstream.v8_binding_student import BindingStudent
from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import observe_v8_binding_checkpoints as observer
from scripts.downstream import run_v8_binding_ablation as original
from scripts.downstream import run_v8_binding_full_benchmark as benchmark

POLICIES=('ce_raw','ce_calibrated','auroc_raw','auroc_calibrated')


def require_coverage(record):
    """Fail explicitly if the highest historical epoch's weights were missed."""
    if not record.get('matches_best_known_auroc'):
        raise ValueError('Observer missed the historical AUROC checkpoint; do not silently substitute another epoch')
    retained=record['auroc_selected'];known=record['best_known_from_history']
    if retained!=known or retained['epoch'] not in record['retained_epochs']:
        raise ValueError('Observer AUROC coverage and retained checkpoint disagree')
    return retained


def choose_rank_recipe(configs,values):
    """Use precisely 18 confirmation validation observations per recipe."""
    if len(configs)!=2 or set(values)!=set(configs):
        raise ValueError('Expected both confirmed recipes')
    expected={(task,fold,seed) for task in blocks.TASKS for fold in (1,2) for seed in (1,2,3)}
    ranking=[]
    for name,config in configs.items():
        if config['kind']!='token' or config['block_lr']<=0:
            raise ValueError('An MLP cannot replace the last-block/two-token student')
        rows=values[name]
        if len(rows)!=18 or {(r['task'],r['fold'],r['seed']) for r in rows}!=expected:
            raise ValueError('Incomplete confirmation fold/seed coverage')
        scores=np.array([[r['valid']['auroc'],r['valid']['ce']] for r in rows])
        if not np.isfinite(scores).all() or not ((scores[:,0]>=0)&(scores[:,0]<=1)&(scores[:,1]>=0)).all():
            raise ValueError('Invalid confirmation validation scores')
        ranking.append(dict(name=name,macro_valid_auroc=float(scores[:,0].mean()),macro_valid_ce=float(scores[:,1].mean())))
    ranking.sort(key=lambda r:(-r['macro_valid_auroc'],r['macro_valid_ce'],r['name']))
    return dict(selected=ranking[0]['name'],control=ranking[1]['name'],configs=configs,ranking=ranking,
                rule='Global mean of 18 fresh full-forward AUROC-checkpoint confirmation validations; raw CE/name tie break, no test selection')


def export_packet(folder,packet):
    folder.mkdir(parents=True,exist_ok=True)
    controls.save_torch(folder/'best.pt',packet)
    receipt=dict(status='complete',binding=packet['binding'],best=packet['best'],
                 best_sha256=original.sha(folder/'best.pt'),inference_has_mlp=False,checkpoint_export_only=True)
    original.write(folder/'metrics.json',receipt)
    return receipt


def predict_two_heads(student,calibrated,protocol,pairs,batch_size=32):
    """Evaluate the actual two exported heads on one full-backbone forward."""
    if student.config['kind']!='token' or calibrated.config['kind']!='token':
        raise ValueError('Both inference heads must contain two vocabulary rows')
    if student.model is not calibrated.model or student.config['pool']!=calibrated.config['pool']:
        raise ValueError('Two heads require identical backbone and pooling')
    collected=[]
    def capture(module,args,output):
        with torch.inference_mode(),torch.autocast(student.device.type,enabled=False):
            logits=calibrated.head(args[0].float()).float()
        collected.append((logits[:,1]-logits[:,0]).cpu().numpy())
    handle=student.head.register_forward_hook(capture)
    try:
        raw=student.predict_pairs(protocol,pairs,batch_size=batch_size)
    finally:
        handle.remove()
    values=np.concatenate(collected) if collected else np.empty(0,dtype=np.float32)
    if len(values)!=len(raw):raise ValueError('Calibrated head did not cover the same input rows')
    return raw,values


def analyze_snapshot(model,identity,data,source,folder,selection_sha,*,score_tests,allow_engineering=False):
    """Fit calibration on original validation only, then score fixed partitions."""
    engineering=bool(data['fingerprint'].get('engineering_only'))
    if engineering and not allow_engineering:raise ValueError('Engineering records cannot enter the formal benchmark')
    source_receipt=original.read(source/'metrics.json')
    source_sha=original.sha(source/'best.pt')
    if source_sha!=source_receipt['best_sha256']:raise ValueError('Source checkpoint SHA changed')
    packet=torch.load(source/'best.pt',map_location='cpu',weights_only=False)
    if packet['binding']!=source_receipt['binding'] or source_receipt.get('inference_has_mlp'):
        raise ValueError('Source receipt and inference architecture disagree with the checkpoint')
    if packet['binding']['data']!=data['fingerprint']:raise ValueError('Original fit membership differs from validation/scoring data')
    if packet['binding']['config']['kind']!='token' or packet['binding']['config']['block_lr']<=0:
        raise ValueError('Expected a learned last block and two-token output')
    context=dict(data=data['fingerprint'],source_sha256=source_sha,selection_sha256=selection_sha,
                 source_code_sha256=original.sha(__file__),score_tests=score_tests,
                 test_membership=benchmark.evaluation_binding(data,{'best_sha256':source_sha},selection_sha)['test_membership'] if score_tests else {})
    saved=folder/'analysis.json'
    if saved.exists():
        result=original.read(saved)
        if result['context']!=context or result['status']!='complete':raise ValueError('Stored rank evaluation binding changed')
        for policy in ('raw','calibrated'):
            path=folder/policy;receipt=original.read(path/'metrics.json')
            assert original.sha(path/'best.pt')==receipt['best_sha256']
            assert original.sha(path/'validation_predictions.npz')==result['validation_sha256'][policy]
            for part,score in result['tests'][policy].items():
                assert original.sha(path/part/'predictions.csv')==score['predictions_sha256']
        return result
    raw_folder=folder/'raw';export_packet(raw_folder,packet)
    student=BindingStudent.from_fit(raw_folder,model=model,identity=identity,allow_engineering=allow_engineering)
    case=data['case'];labels=case['labels']['valid']
    valid_pairs=[data['pairs'][int(i)] for i in case['indices']['valid']]
    margins=student.predict_pairs(data['protocol'],valid_pairs,batch_size=32)
    raw_metrics=controls.metrics(labels,margins)
    calibration=fit_positive_affine(margins,labels)
    new=calibrated_packet(packet,calibration,dict(partition='original validation only',
        membership_sha256=data['fingerprint'].get('membership',{}).get('valid'),
        source_best_sha256=source_sha,selection_sha256=selection_sha,source_code_sha256=original.sha(__file__),
        scope='Checkpoint selection and calibration use validation; held-out test labels never fit either output head'))
    cal_folder=folder/'calibrated';export_packet(cal_folder,new)
    calibrated=BindingStudent.from_fit(cal_folder,model=model,identity=identity,allow_engineering=allow_engineering)
    assert all(torch.equal(v,new['state']['block'][k]) for k,v in packet['state']['block'].items())
    repeated,cal_values=predict_two_heads(student,calibrated,data['protocol'],valid_pairs)
    replay_error=float(np.max(np.abs(margins-repeated)))
    expected=calibration['a']*margins.astype(np.float64)+calibration['b']
    affine_error=float(np.max(np.abs(expected-cal_values)))
    tolerance=3e-4+abs(calibration['a'])*1e-4
    assert replay_error<3e-4 and affine_error<tolerance,(replay_error,affine_error)
    valid_metrics={'raw':raw_metrics,'calibrated':controls.metrics(labels,cal_values)}
    validation_sha={}
    for policy,values in (('raw',margins),('calibrated',cal_values)):
        path=folder/policy/'validation_predictions.npz'
        np.savez(path,margin=values,label=labels,source_row=case['source_rows']['valid'],input_index=case['indices']['valid'])
        validation_sha[policy]=original.sha(path)
    tests={'raw':{},'calibrated':{}}
    if score_tests:
        for part,indices in case['indices'].items():
            if part in ('train','valid'):continue
            pairs=[data['pairs'][int(i)] for i in indices]
            raw,cal=predict_two_heads(student,calibrated,data['protocol'],pairs)
            error=float(np.max(np.abs(cal-(calibration['a']*raw.astype(np.float64)+calibration['b']))))
            assert error<tolerance,(part,error)
            for policy,values in (('raw',raw),('calibrated',cal)):
                metrics=controls.metrics(case['labels'][part],values)
                tests[policy][part]=original.save_predictions(folder/policy,part,case,values,metrics['ce'])
                tests[policy][part].update(confidence_metrics=metrics,affine_export_max_abs=error)
    result=dict(status='complete',context=context,source_epoch=packet['best']['epoch'],
                valid=valid_metrics,calibration=calibration,validation_sha256=validation_sha,tests=tests,
                full_backbone_fresh_inputs=True,calibrated_head_evaluated=True,
                replay_max_abs=replay_error,affine_export_max_abs=affine_error,
                inference_has_mlp=False,calibrated_head_parameters=sum(p.numel() for p in calibrated.head.parameters()),
                completed_utc=original.now())
    original.write(saved,result)
    return result


def confirmation_selection(run,model,identity,observations):
    report=original.read(run/'confirmation/summary.json');assert report['status']=='complete'
    configs=report['selection']['configs'];values={name:[] for name in configs}
    for task in blocks.TASKS:
        for fold in (1,2):
            data=controls.case_data(model,identity,task,fold=fold)
            for seed in (1,2,3):
                for name in configs:
                    relative=(Path('gpu')/task/name if (fold,seed)==(1,1) else
                              Path('confirmation')/f'fold_{fold}'/task/name/f'seed_{seed}')
                    record=observations['fits'][str(relative)];require_coverage(record)
                    source=run/'rank_observer_chain'/relative/'valid_auroc'
                    result=analyze_snapshot(model,identity,data,source,
                        run/'rank_benchmark/confirmation'/f'fold_{fold}'/task/name/f'seed_{seed}',
                        original.sha(run/'confirmation/selection.json'),score_tests=False)
                    values[name].append(dict(task=task,fold=fold,seed=seed,valid=result['valid']['raw'],
                                             source_epoch=result['source_epoch'],source_sha256=result['context']['source_sha256']))
            del data
    chosen=choose_rank_recipe(configs,values)
    chosen.update(observations=values,confirmation_sha256=original.sha(run/'confirmation/summary.json'),
                  policies=POLICIES,selected_policy='auroc_calibrated',
                  limitations='Overlapping folds; the two candidate recipes came from CE-selected pilot fits. Calibration changes confidence, not ranking.')
    path=run/'rank_benchmark/selection.json'
    # JSON serialization changes tuples into lists.
    chosen['policies']=list(chosen['policies'])
    if path.exists():assert original.read(path)==chosen,'Frozen rank selection changed'
    else:original.write(path,chosen)
    return chosen


def execute(run,plan):
    observed=original.read(run/'rank_observer_chain/observations.json');assert observed['status']=='complete'
    original.write(run/'rank_benchmark/status.json',dict(status='checking_cuda',pid=os.getpid(),updated_utc=original.now()))
    check(run,'cuda')
    model,identity=original.load(original.REFERENCE/'checkpoint','cuda')
    assert identity['model_sha256']==plan['model_sha256']
    chosen=confirmation_selection(run,model,identity,observed)
    selection_sha=original.sha(run/'rank_benchmark/selection.json');tasks={}
    inventory=original.read(run/'full_benchmark/inventory.json')
    for task in original.TASKS:
        cases={name:{} for name in chosen['configs']}
        for case_name,case_meta in inventory['tasks'][task]['cases'].items():
            assert all(original.sha(p)==sha for p,sha in plan['sources'].items()),'Frozen rank-evaluation source changed'
            fold=int(case_name[5:]) if case_name.startswith('fold_') else 1
            data=controls.case_data(model,identity,task,fold=fold)
            assert data['fingerprint']['membership']==case_meta['membership']
            for name in chosen['configs']:
                relative=Path('full_benchmark')/task/case_name/name
                record=observed['fits'][str(relative)];require_coverage(record)
                original.write(run/'rank_benchmark/status.json',dict(status='scoring',pid=os.getpid(),task=task,
                               case=case_name,recipe=name,updated_utc=original.now()))
                result={}
                for selection,prefix in (('ce_reference','ce'),('valid_auroc','auroc')):
                    source=run/'rank_observer_chain'/relative/selection
                    analysis=analyze_snapshot(model,identity,data,source,run/'rank_benchmark'/task/case_name/name/selection,
                                              selection_sha,score_tests=True)
                    for output in ('raw','calibrated'):result[prefix+'_'+output]=analysis['tests'][output]
                cases[name][case_name]=result
            del data;torch.cuda.empty_cache()
        variants={}
        for name,entries in cases.items():
            variants[name]={}
            for policy in POLICIES:
                parts=next(iter(entries.values()))[policy]
                variants[name][policy]={part:{metric+'_mean':float(np.mean([r[policy][part][metric] for r in entries.values()]))
                    for metric in ('auroc','auprc_precrec','average_precision_sklearn','loss')} for part in parts}
        tasks[task]=dict(cases=cases,variants=variants)
        original.write(run/'rank_benchmark'/task/'summary.json',dict(status='complete',task=task,**tasks[task],selection=chosen))
        original.write(run/'rank_benchmark/summary.json',dict(status='running',tasks=tasks,selection=chosen))
    assert len(tasks)==7 and sum(len(t['cases'][chosen['selected']]) for t in tasks.values())==23
    original.write(run/'rank_benchmark/summary.json',dict(status='complete',tasks=tasks,selection=chosen,
        plan_sha256=original.sha(run/'rank_benchmark/plan.json'),model_sha256=identity['model_sha256'],
        fits_per_recipe=23,new_training=False,inference_has_mlp=False,
        limitations='Original pretraining exposure remains; no test-driven recipe/policy selection or automatic RESULTS publication.',
        completed_utc=original.now()))
    original.write(run/'rank_benchmark/status.json',dict(status='complete',updated_utc=original.now()))


def plan_for(run):
    parent_plan=original.read(run/'full_benchmark/plan.json')
    sources={**parent_plan['sources'],**{str(p):original.sha(p) for p in (Path(__file__),
        ROOT/'downstream/v8_binding_calibration.py',Path(observer.__file__))}}
    gate=original.read(run/'rank_benchmark/cpu_execution_check.json')
    assert gate['status']=='passed' and gate['source_sha256']==original.sha(__file__)
    result=dict(sources=sources,model_sha256=parent_plan['model_sha256'],
        parent_benchmark=original.read(run/'full_benchmark/launch_receipt.json'),
        parent_observer=original.read(run/'rank_observer_chain/launch_receipt.json'),
        inventory_sha256=original.sha(run/'full_benchmark/inventory.json'),
        data_sha256=parent_plan['data_sha256'],policies=list(POLICIES),
        selection='Rank the same two recipes on all 18 AUROC-checkpoint confirmation validations before new test scoring',
        scope='All seven task groups, original 23 cases per recipe; validate calibration then test fixed exported heads',
        new_training=False,requires_exact_historical_auroc_coverage=True)
    path=run/'rank_benchmark/plan.json'
    if path.exists():assert original.read(path)==result,'Frozen rank evaluation plan changed'
    else:original.write(path,result)
    return result


def driver(run):
    plan=plan_for(run)
    parents=(('full_benchmark',plan['parent_benchmark'],'run_v8_binding_full_benchmark.py'),
             ('rank_observer_chain',plan['parent_observer'],'observe_v8_binding_checkpoints.py'))
    for folder,receipt,command in parents:
        while True:
            status=original.read(run/folder/'status.json')
            if status['status']=='complete':break
            if status['status'] in ('failed','parent_exited_before_completion') or not observer.live(receipt,command):
                raise RuntimeError('Recorded '+folder+' exited before completion')
            original.write(run/'rank_benchmark/status.json',dict(status='waiting_for_'+folder,pid=os.getpid(),
                           parent_pid=receipt['pid'],updated_utc=original.now()))
            time.sleep(30)
    idle=0
    while idle<3:
        resource=blocks.resource_state()
        idle=idle+1 if not resource['compute_apps'] and resource['utilization']<5 else 0
        original.write(run/'rank_benchmark/status.json',dict(status='waiting_for_idle_gpu',pid=os.getpid(),**resource))
        if idle<3:time.sleep(20)
    assert all(original.sha(p)==sha for p,sha in plan['sources'].items())
    assert all(original.sha(p)==sha for p,sha in plan['data_sha256'].items())
    assert original.sha(run/'full_benchmark/inventory.json')==plan['inventory_sha256']
    execute(run,plan)


def check(run,device):
    """Real learned block, original train rows only, no formal test scoring."""
    model,identity=original.load(original.REFERENCE/'checkpoint',device)
    source=run/'full_benchmark'/('engineering_cpu_'+original.sha(benchmark.__file__)[:12])/'engineering_token'
    packet=torch.load(source/'best.pt',map_location='cpu',weights_only=False)
    data=controls.case_data(model,identity,'t1-others_cdr3b')
    chosen=np.r_[np.flatnonzero(data['labels']['train']==0)[:3],np.flatnonzero(data['labels']['train']==1)[:3]]
    keys=data['case']['indices']['train'][chosen];rows=data['case']['source_rows']['train'][chosen]
    parts={'train':np.array([0,3]),'valid':np.array([1,4]),'engineering_holdout':np.array([2,5])}
    data['case']=dict(indices={p:keys[ix] for p,ix in parts.items()},source_rows={p:rows[ix] for p,ix in parts.items()},
                      labels={p:np.array([0,1]) for p in parts})
    data['fingerprint']=copy.deepcopy(packet['binding']['data'])
    folder=run/'rank_benchmark'/('engineering_'+device+'_'+original.sha(__file__)[:12])
    result=analyze_snapshot(model,identity,data,source,folder,'engineering',score_tests=True,allow_engineering=True)
    assert result['inference_has_mlp'] is False and result['calibrated_head_parameters']==1538
    assert set(result['tests']['raw'])=={'engineering_holdout'}
    calibrated=BindingStudent.from_fit(folder/'calibrated',model=model,identity=identity,allow_engineering=True)
    pairs=[data['pairs'][int(i)] for i in data['case']['indices']['engineering_holdout']]
    replay=calibrated.predict_pairs(data['protocol'],pairs,batch_size=32)
    import pandas as pd
    saved=pd.read_csv(folder/'calibrated/engineering_holdout/predictions.csv').margin.to_numpy()
    error=float(np.max(np.abs(replay-saved)))
    assert error<5e-4,error
    changed=dict(data)
    changed['case']={**data['case'],'labels':{**data['case']['labels'],
        'engineering_holdout':1-data['case']['labels']['engineering_holdout']}}
    permuted=analyze_snapshot(model,identity,changed,source,folder/'heldout_label_permutation',
                             'engineering',score_tests=True,allow_engineering=True)
    assert permuted['calibration']==result['calibration'],'Held-out labels affected validation calibration'
    report=dict(status='passed',source_sha256=original.sha(__file__),formal_test_rows_scored=0,
                actual_trained_block=True,inference_has_mlp=False,independent_calibrated_full_forward_max_abs=error,
                heldout_label_permutation_preserved_calibration=True,
                results_path=str(folder/'analysis.json'),checked_utc=original.now())
    original.write(run/'rank_benchmark'/f'{device}_execution_check.json',report)
    print(report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--action',choices=('check','driver'),required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    (args.run/'rank_benchmark').mkdir(parents=True,exist_ok=True)
    with (args.run/'rank_benchmark/driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if args.action=='check':check(args.run,args.device)
            else:driver(args.run)
        except Exception:
            original.write(args.run/'rank_benchmark/status.json',dict(status='failed',error=traceback.format_exc(),updated_utc=original.now()))
            raise


if __name__=='__main__':main()
