"""Repeat the completed FP32 CPU block/token pilot with student seeds 2 and 3.

Activate pllm, then use protenix_abtcr/bin/python SCRIPT --run ABS --threads 8
with CUDA_VISIBLE_DEVICES=. Reuse the SHA-bound fold1 FP32 frozen prefix and
the validated seeded trainer. Keep the original 30-epoch/CE-patience5 budget;
capture every epoch synchronously, then audit both selected token checkpoints
and calibration with fresh full-eight-block validation. No test scoring occurs.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys
import traceback

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from scripts.downstream import confirm_v8_binding_tokens as confirmation
from scripts.downstream import evaluate_v8_binding_rank_benchmark as rank
from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import observe_v8_binding_checkpoints as observer
from scripts.downstream import run_v8_binding_ablation as original


def run(root,threads):
    out=root/'cpu_block_confirmation';observed=root/'rank_observer_cpu_confirmation'
    out.mkdir(parents=True,exist_ok=True);observed.mkdir(parents=True,exist_ok=True)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        baseline=original.read(root/'cpu_block_pilot/plan.json')
        assert original.read(root/'cpu_block_pilot/summary.json')['status']=='complete'
        module,fork=confirmation.fork_module(root)
        config=baseline['config'];assert (config['max_epochs'],config['patience'])==(30,5)
        assert config['kind']=='token' and config['pool']=='mask' and config['block_lr']>0
        sources={str(p):original.sha(p) for p in (Path(__file__),Path(rank.__file__),Path(observer.__file__),
            Path(blocks.__file__),Path(controls.__file__),Path(confirmation.__file__),
            ROOT/'downstream/v8_binding_student.py',ROOT/'downstream/v8_binding_calibration.py',
            root/'confirmation_source/seeded_blocks.py')}
        plan=dict(seeds=[2,3],baseline_seed=1,config=config,data=baseline['data'],sources=sources,
            baseline_plan_sha256=original.sha(root/'cpu_block_pilot/plan.json'),fork_manifest=fork,threads=threads,
            checkpoint_selection='Retain CE and every-epoch AUROC; same CE stopping budget as completed CPU seed1',
            calibration='Original validation only; two output rows and two biases, no MLP',
            scope='Single original others-CDR3beta fold1, student-seed repeats, no independent test or GPU precision claim')
        path=out/'plan.json'
        if path.exists():assert original.read(path)==plan,'Frozen CPU repeat plan changed'
        else:original.write(path,plan)
        model,identity=original.load(original.REFERENCE/'checkpoint','cpu');initial=original.model_state(model)
        data=controls.case_data(model,identity,baseline['task'],fold=baseline['fold'])
        assert data['fingerprint']==baseline['data']
        original.write(out/'status.json',dict(status='loading_verified_frozen_prefix',pid=os.getpid(),updated_utc=original.now()))
        # Keep the original cache loader and its SHA/data/source gates intact.
        payload,cache_meta=blocks.make_cache(model,identity,data,root/'cpu_block_pilot/features','cpu')
        del data['tokens'],data['query_hidden']
        coverage=original.read(observed/'observations.json')['fits'] if (observed/'observations.json').exists() else {}
        results={}
        for seed in plan['seeds']:
            assert all(original.sha(p)==sha for p,sha in sources.items()),'CPU repeat source changed'
            folder=out/f'seed_{seed}';relative=str(folder.relative_to(root))
            def checkpoint(epoch):
                record,_=observer.observe(folder/'last.pt',root,observed,coverage.get(relative))
                assert record is not None
                coverage[relative]=record
                original.write(observed/'observations.json',dict(status='observing',fits=coverage,updated_utc=original.now()))
                original.write(out/'status.json',dict(status='training',pid=os.getpid(),seed=seed,epoch=record['latest_epoch'],updated_utc=original.now()))
            original.write(out/'status.json',dict(status='training',pid=os.getpid(),seed=seed,updated_utc=original.now()))
            fit=module.train_student(model,initial,payload,cache_meta,data,dict(config,seed=seed),folder,{},after_checkpoint=checkpoint)
            assert fit['frozen_parameters_verified'] and not fit['inference_has_mlp']
            checkpoint(fit['best']['epoch'])
            rank.require_coverage(coverage[relative])
            strategies={}
            for strategy in ('ce_reference','valid_auroc'):
                original.write(out/'status.json',dict(status='full_forward_validation',pid=os.getpid(),seed=seed,
                               strategy=strategy,updated_utc=original.now()))
                strategies[strategy]=rank.analyze_snapshot(model,identity,data,observed/relative/strategy,
                    folder/'validation_audit'/strategy,original.sha(path),score_tests=False)
            results[str(seed)]=strategies
            original.write(out/'summary.json',dict(status='running',seeds=results,updated_utc=original.now()))
        first=original.read(root/'rank_calibration_cpu/summary.json');assert first['status']=='complete'
        aggregate={}
        for strategy in ('ce_reference','valid_auroc'):
            values=[dict(seed=1,auroc=first['strategies'][strategy]['raw_valid']['auroc'],
                         raw_ce=first['strategies'][strategy]['raw_valid']['ce'],
                         calibrated_ce=first['strategies'][strategy]['calibrated_valid']['ce'])]
            values.extend(dict(seed=int(seed),auroc=result[strategy]['valid']['raw']['auroc'],
                               raw_ce=result[strategy]['valid']['raw']['ce'],
                               calibrated_ce=result[strategy]['valid']['calibrated']['ce']) for seed,result in results.items())
            aggregate[strategy]=dict(values=values,mean_auroc=float(np.mean([v['auroc'] for v in values])),
                sample_sd_auroc=float(np.std([v['auroc'] for v in values],ddof=1)))
        original.write(observed/'observations.json',dict(status='complete',fits=coverage,completed_utc=original.now()))
        original.write(out/'summary.json',dict(status='complete',seeds=results,aggregate=aggregate,
            plan_sha256=original.sha(path),model_sha256=identity['model_sha256'],inference_has_mlp=False,
            formal_test_rows_scored=0,limitations=plan['scope'],completed_utc=original.now()))
        original.write(out/'status.json',dict(status='complete',updated_utc=original.now()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=8)
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('--run must be absolute')
    if args.threads<1:parser.error('--threads must be positive')
    assert not torch.cuda.is_available(),'Set CUDA_VISIBLE_DEVICES= for CPU-only confirmation'
    torch.set_num_threads(args.threads)
    try:run(args.run,args.threads)
    except Exception:
        original.write(args.run/'cpu_block_confirmation/status.json',dict(status='failed',error=traceback.format_exc(),updated_utc=original.now()))
        raise


if __name__=='__main__':main()
