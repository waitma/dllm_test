"""Verify complete-backbone inference for saved V8 binding student packets.

Activate pllm; use protenix_abtcr/bin/python SCRIPT --run ABS --action check
--device cpu. ``--action driver`` waits for the specific live pilot, then for
idle GPU, and audits all completed validation predictions without test scoring.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from downstream.v8_binding_student import BindingStudent
from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original


def check(run,device):
    """Test independent restoration with only best.pt and its completion JSON."""
    torch.set_num_threads(4)
    model,identity=original.load(original.REFERENCE/'checkpoint',device)
    initial=original.model_state(model)
    gate=original.read(run/'cpu_engineering_check.json')
    source=Path(gate['training_gate']['training_gate'])
    data=controls.case_data(model,identity,'t1-others_cdr3b')
    selected=np.r_[np.flatnonzero(data['labels']['train']==0)[:2],np.flatnonzero(data['labels']['train']==1)[:2]]
    keys=data['case']['indices']['train'][selected]
    observed=blocks.observed_mask(model,identity,data,keys)
    features={k:v[keys] for k,v in data['tokens'].items() if k in original.FEATURES}
    query=data['tokens']['query_position'][keys]
    pairs=[data['pairs'][int(i)] for i in keys]
    output=run/'inference_checks'/device
    receipts={}
    for name,src in (('raw',source/'uninterrupted'),('normalized_distilled',source/'distilled')):
        folder=output/name
        folder.mkdir(parents=True,exist_ok=True)
        for filename in ('best.pt','metrics.json'):
            shutil.copy2(src/filename,folder/filename)
        assert {p.name for p in folder.iterdir()}=={'best.pt','metrics.json'}
        model.load_state_dict(initial,strict=True)
        student=BindingStudent.from_fit(folder,model=model,identity=identity,allow_engineering=True)
        saved=np.load(src/'train_valid_predictions.npz')
        expected=np.empty(4,dtype=np.float32)
        expected[[0,2]]=saved['train_margin'];expected[[1,3]]=saved['valid_margin']
        canonical=student.margins_from_features(features,query,observed)
        fresh=student.predict_pairs(data['protocol'],pairs,batch_size=4)
        single=student.predict_pairs(data['protocol'],pairs,batch_size=1)
        errors=dict(canonical_vs_training=float(np.max(np.abs(canonical-expected))),
                    fresh_vs_training=float(np.max(np.abs(fresh-expected))),
                    batch4_vs_single=float(np.max(np.abs(fresh-single))))
        assert max(errors.values())<.002,errors
        captured=[]
        hook=student.head.register_forward_pre_hook(lambda m,args:captured.append(args[0].detach().clone()))
        actual=student.predict_pairs(data['protocol'],pairs,batch_size=4)
        hook.remove()
        vector=torch.cat(captured)
        weight,bias=student.folded_token_affine()
        with torch.no_grad():
            vocabulary=student.model.backbone.transformer.ff_out.weight.detach().clone()
            vocab_bias=torch.zeros(vocabulary.shape[0],device=student.device)
            ids=original.token_ids(student.model)
            vocabulary[ids]=weight;vocab_bias[ids]=bias
            z=F.linear(vector.float(),vocabulary,vocab_bias)[:,ids]
            folded=(z[:,1]-z[:,0]).cpu().numpy()
        export_error=float(np.max(np.abs(folded-actual)))
        assert export_error<.002,export_error
        receipts[name]=dict(errors=errors,folded_vocabulary_max_abs=export_error,
                            portable_files=['best.pt','metrics.json'],teacher_files_available_in_package=False,
                            inference_head_parameters=sum(p.numel() for p in student.head.parameters()),
                            full_backbone_used=True,hidden_cache_loaded_for_inference=False)
    result=dict(status='passed',device=device,checks=receipts,model=identity,
                scope='Four training rows, actual fitted engineering packets; inference engineering only, not benchmark performance.',
                sources={str(p):original.sha(p) for p in (Path(__file__),ROOT/'downstream/v8_binding_student.py')},
                checked_utc=original.now())
    original.write(run/(device+'_full_inference_check.json'),result)
    return result


def audit(run,device):
    """Independently rescore all original validation rows with fresh collation."""
    summary=original.read(run/'gpu_summary.json')
    if summary['status']!='complete':raise RuntimeError('Pilot is not complete')
    torch.set_num_threads(4)
    if device=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    model,identity=original.load(original.REFERENCE/'checkpoint',device)
    initial=original.model_state(model)
    out=run/'full_inference_audit'
    results={}
    for task in blocks.TASKS:
        model.load_state_dict(initial,strict=True)
        data=controls.case_data(model,identity,task)
        source_indices=data['case']['indices']['valid']
        pairs=[data['pairs'][int(i)] for i in source_indices]
        results[task]={}
        for name in blocks.VARIANTS:
            fit=run/'gpu'/task/name
            receipt=original.read(fit/'metrics.json')
            assert receipt['binding']['data']==data['fingerprint']
            model.load_state_dict(initial,strict=True)
            student=BindingStudent.from_fit(fit,model=model,identity=identity,allow_mlp_control=True)
            margins=student.predict_pairs(data['protocol'],pairs,batch_size=32)
            cached=np.load(fit/'train_valid_predictions.npz')
            assert np.array_equal(cached['valid_label'],data['labels']['valid'])
            scores=controls.metrics(data['labels']['valid'],margins)
            old_scores=controls.metrics(cached['valid_label'],cached['valid_margin'])
            difference=margins-cached['valid_margin']
            row=dict(full_valid=scores,cached_valid=old_scores,
                     score_max_abs=float(np.max(np.abs(difference))),
                     score_mean_abs=float(np.mean(np.abs(difference))),
                     absolute_auroc_difference=abs(scores['auroc']-old_scores['auroc']),
                     best_sha256=receipt['best_sha256'],inference_has_mlp=receipt['inference_has_mlp'],
                     scope='Fresh raw train/valid protocol input, full eight-block inference, no teacher',
                     architecture_selection_note='Use these full-forward validation scores before confirming a recipe.')
            folder=out/task/name;folder.mkdir(parents=True,exist_ok=True)
            np.savez(folder/'validation_predictions.npz',margin=margins,label=data['labels']['valid'],
                     source_row=data['case']['source_rows']['valid'])
            original.write(folder/'metrics.json',row)
            results[task][name]=row
            print('INFERENCE AUDIT',task,name,scores['auroc'],scores['ce'],'cached maxabs',row['score_max_abs'],flush=True)
            original.write(out/'summary.json',dict(status='running',tasks=results,updated_utc=original.now()))
    result=dict(status='complete',tasks=results,
                gpu_plan_sha256=original.sha(run/'gpu_plan.json'),
                source_sha256=original.sha(__file__),adapter_sha256=original.sha(ROOT/'downstream/v8_binding_student.py'),
                scope='Validation-only inference audit; no model selection on test and no benchmark test scoring.',
                completed_utc=original.now())
    original.write(out/'summary.json',result)
    original.write(run/'inference_audit_status.json',dict(status='complete',updated_utc=original.now()))
    return result


def process_matches(pid,start_ticks):
    try:
        path=Path(f'/proc/{pid}')
        stat=(path/'stat').read_text();fields=stat[stat.rfind(')')+2:].split()
        command=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode()
        return fields[19]==start_ticks and 'explore_v8_binding_blocks.py' in command
    except (FileNotFoundError,ProcessLookupError):return False


def driver(run):
    receipt=original.read(run/'launch_receipt.json')
    source_sha=original.sha(__file__)
    adapter_sha=original.sha(ROOT/'downstream/v8_binding_student.py')
    while True:
        summary_path=run/'gpu_summary.json'
        if summary_path.exists() and original.read(summary_path)['status']=='complete':break
        status=original.read(run/'gpu_status.json')
        if status['status']=='failed':raise RuntimeError('Pilot failed; inspect its error before recovery')
        if not process_matches(receipt['driver_pid'],receipt['driver_start_ticks']):
            raise RuntimeError('Pilot driver is no longer live and its full summary is incomplete')
        original.write(run/'inference_audit_status.json',dict(status='waiting_for_pilot',pid=os.getpid(),
                         pilot_pid=receipt['driver_pid'],observed_utc=original.now()))
        print('WAIT FOR PILOT',receipt['driver_pid'],status['status'],flush=True)
        time.sleep(30)
    idle=0
    while idle<3:
        resource=blocks.resource_state()
        idle=idle+1 if not resource['compute_apps'] and resource['utilization']<5 else 0
        original.write(run/'inference_audit_status.json',dict(status='waiting_for_idle_gpu',pid=os.getpid(),**resource))
        if idle<3:time.sleep(20)
    assert original.sha(__file__)==source_sha and original.sha(ROOT/'downstream/v8_binding_student.py')==adapter_sha
    original.write(run/'inference_audit_status.json',dict(status='running',pid=os.getpid(),updated_utc=original.now()))
    audit(run,'cuda')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--action',choices=('check','audit','driver'),required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    if args.action=='check':print(json.dumps(check(args.run,args.device)),flush=True)
    elif args.action=='audit':audit(args.run,args.device)
    else:
        with (args.run/'inference_audit.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:driver(args.run)
            except Exception as e:
                original.write(args.run/'inference_audit_status.json',dict(status='failed',error=repr(e),updated_utc=original.now()))
                raise


if __name__=='__main__':main()
