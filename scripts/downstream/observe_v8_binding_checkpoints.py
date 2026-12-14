"""Preserve validation-AUROC checkpoints without changing live training jobs.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --run ABS --target cpu
or --target chain with CUDA_VISIBLE_DEVICES=. Read atomic last.pt checkpoints
from a specifically recorded live job. Save separate CE and observed-AUROC
student packets; never edit the trainer, optimizer, original checkpoints or test
scores. Coverage explicitly indicates if a better past epoch was already lost.
"""
from __future__ import annotations

import argparse
import copy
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
import torch

from downstream.v8_binding_student import validate_packet
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import run_v8_binding_ablation as original


def better(a,b):
    return (-a['valid']['auroc'],a['valid']['ce'],a['epoch']) < (-b['valid']['auroc'],b['valid']['ce'],b['epoch'])


def live(receipt,command):
    pid=receipt.get('driver_pid',receipt.get('pid'))
    expected=str(receipt.get('driver_start_ticks',receipt.get('start_ticks')))
    try:
        path=Path(f'/proc/{pid}');fields=(path/'stat').read_text().rsplit(')',1)[1].split()
        return fields[0]!='Z' and fields[19]==expected and command in (path/'cmdline').read_bytes().decode()
    except (FileNotFoundError,ProcessLookupError):return False


def read_atomic(path):
    """Hash the same open inode that was loaded, even during an atomic rename."""
    with path.open('rb') as stream:
        stat=os.fstat(stream.fileno())
        value=torch.load(stream,map_location='cpu',weights_only=False)
        stream.seek(0);digest=hashlib.sha256()
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return value,digest.hexdigest(),(stat.st_ino,stat.st_mtime_ns,stat.st_size)


def save_student(folder,source,state,record,strategy,source_sha,source_path):
    binding=copy.deepcopy(source['binding'])
    binding['checkpoint_selection_observer']=dict(strategy=strategy,source_epoch=record['epoch'],
        source_last_sha256=source_sha,source_fit=str(source_path.parent),observer_sha256=original.sha(__file__),
        scope='Validation-only choice among physically retained epochs; training trajectory unchanged')
    packet=dict(binding=binding,state=state,best=record,token_ids=[47,39],inference_kind='two vocabulary rows without MLP')
    metrics=dict(status='complete',binding=binding,best=record,inference_has_mlp=False,
                 training_was_not_modified=True,checkpoint_export_only=True,
                 selection_strategy=strategy,completed_utc=original.now())
    validate_packet(packet,metrics,{'model_sha256':source['binding']['data']['model_sha256']},[47,39])
    folder.mkdir(parents=True,exist_ok=True)
    controls.save_torch(folder/'best.pt',packet)
    metrics['best_sha256']=original.sha(folder/'best.pt')
    original.write(folder/'metrics.json',metrics)


def observe(path,run,out,prior=None):
    source,source_sha,stamp=read_atomic(path)
    binding=source['binding'];config=binding['config']
    if binding['data'].get('engineering_only') or config.get('kind')!='token' or config['block_lr']<=0:
        return None,stamp
    assert binding['data']['model_sha256']==original.read(original.REFERENCE/'plan.json')['model_sha256']
    assert binding['helper_sha256']==original.sha(controls.__file__),'Readout source changed'
    assert source['history'][-1]['epoch']==source['epoch']
    current=source['history'][-1];ce=source['best']
    for record in (current,ce):
        assert math.isfinite(record['valid']['auroc']) and 0<=record['valid']['auroc']<=1
        assert math.isfinite(record['valid']['ce'])
    relative=path.parent.relative_to(run)
    folder=out/relative
    result=copy.deepcopy(prior) if prior else dict(observed_epochs=[],weight_epochs_seen=[])
    if 'ce_reference' not in result or ce['epoch']!=result['ce_reference']['epoch']:
        save_student(folder/'ce_reference',source,source['best_state'],ce,'original validation CE',source_sha,path)
        result['ce_reference']=ce
    available=[(current,source['current'])]
    if ce['epoch']>0:available.append((ce,source['best_state']))
    for record,state in available:
        if record['epoch'] not in result['weight_epochs_seen']:result['weight_epochs_seen'].append(record['epoch'])
        if 'auroc_selected' not in result or better(record,result['auroc_selected']):
            save_student(folder/'valid_auroc',source,state,record,'best observed validation AUROC; CE tie break',source_sha,path)
            result['auroc_selected']=record
    if current['epoch'] not in result['observed_epochs']:result['observed_epochs'].append(current['epoch'])
    historical=min(source['history'],key=lambda r:(-r['valid']['auroc'],r['valid']['ce'],r['epoch']))
    result.update(source_fit=str(path.parent),latest_epoch=source['epoch'],best_known_from_history=historical,
        matches_best_known_auroc=result['auroc_selected']['epoch']==historical['epoch'],
        history_epochs_never_seen=sorted(set(r['epoch'] for r in source['history'])-set(result['weight_epochs_seen'])),
        retained_epochs=sorted({result['ce_reference']['epoch'],result['auroc_selected']['epoch']}),
        source_last_sha256=source_sha,updated_utc=original.now())
    original.write(folder/'observation.json',result)
    print('CHECKPOINT OBSERVER',relative,'epoch',current['epoch'],'CE best',ce['epoch'],
          'AUC best retained',result['auroc_selected']['epoch'],'coverage',result['matches_best_known_auroc'],flush=True)
    return result,stamp


def run(root,target):
    out=root/('rank_observer_'+target);out.mkdir(parents=True,exist_ok=True)
    if target=='cpu':
        parent=root/'cpu_block_pilot/launch_receipt.json';summary=root/'cpu_block_pilot/summary.json'
        roots=[root/'cpu_block_pilot'];command='explore_v8_binding_cpu_block.py'
    else:
        parent=root/'full_benchmark/launch_receipt.json';summary=root/'full_benchmark/summary.json'
        roots=[root/'gpu',root/'confirmation',root/'full_benchmark'];command='run_v8_binding_full_benchmark.py'
    receipt=original.read(parent);manifest=dict(source_sha256=original.sha(__file__),parent=receipt,target=target)
    if (out/'manifest.json').exists():assert original.read(out/'manifest.json')==manifest
    else:original.write(out/'manifest.json',manifest)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        results=original.read(out/'observations.json')['fits'] if (out/'observations.json').exists() else {}
        stamps={}
        while True:
            for folder in roots:
                for path in folder.rglob('last.pt'):
                    stat=path.stat();stamp=(stat.st_ino,stat.st_mtime_ns,stat.st_size)
                    if stamps.get(str(path))==stamp:continue
                    key=str(path.parent.relative_to(root))
                    result,stamp=observe(path,root,out,results.get(key));stamps[str(path)]=stamp
                    if result is not None:results[key]=result
            original.write(out/'observations.json',dict(status='observing',fits=results,manifest=manifest,updated_utc=original.now()))
            complete=summary.exists() and original.read(summary).get('status')=='complete'
            if complete or not live(receipt,command):
                status='complete' if complete else 'parent_exited_before_completion'
                original.write(out/'status.json',dict(status=status,pid=os.getpid(),fits=len(results),updated_utc=original.now()))
                original.write(out/'observations.json',dict(status=status,fits=results,manifest=manifest,completed_utc=original.now()))
                return
            original.write(out/'status.json',dict(status='observing',pid=os.getpid(),fits=len(results),
                           parent_pid=receipt.get('driver_pid',receipt.get('pid')),updated_utc=original.now()))
            time.sleep(2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--target',choices=('cpu','chain'),required=True)
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    torch.set_num_threads(2)
    assert not torch.cuda.is_available(),'Use CUDA_VISIBLE_DEVICES= for the read-only observer'
    try:run(args.run,args.target)
    except Exception:
        original.write(args.run/('rank_observer_'+args.target)/'status.json',dict(status='failed',error=traceback.format_exc(),updated_utc=original.now()))
        raise


if __name__=='__main__':
    main()
