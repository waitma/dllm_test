"""Compare matched CPU MASK-token students with and without mean-MLP targets.

Activate pllm, then run protenix_abtcr/bin/python SCRIPT --run ABS --threads 8
with CUDA_VISIBLE_DEVICES=. Reuse the verified FP32 fold1 prefix and native
train-only-scaled MLP teacher. Both students use the same seeded last-block
trainer, initialization, schedule and 30-epoch/patience10 budget. Teacher soft
targets enter training only; exported students contain no MLP. No test scoring.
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
import torch

from scripts.downstream import confirm_v8_binding_tokens as confirmation
from scripts.downstream import evaluate_v8_binding_rank_benchmark as rank
from scripts.downstream import explore_v8_binding_blocks as blocks
from scripts.downstream import explore_v8_binding_readouts as controls
from scripts.downstream import observe_v8_binding_checkpoints as observer
from scripts.downstream import run_v8_binding_ablation as original


def run(root,threads):
    out=root/'cpu_distillation_control';observed=root/'rank_observer_cpu_distillation'
    out.mkdir(parents=True,exist_ok=True);observed.mkdir(parents=True,exist_ok=True)
    with (out/'worker.lock').open('a') as lock:
        baseline=original.read(root/'cpu_block_pilot/plan.json')
        assert original.read(root/'cpu_block_pilot/summary.json')['status']=='complete'
        module,fork=confirmation.fork_module(root)
        gate=original.read(root/'confirmation/cpu_engineering_check.json')
        assert gate['status']=='passed' and gate['source_sha256']==fork['fork_sha256']
        assert gate['training_gate']['distillation_update_passed'] and gate['training_gate']['token_student_has_no_mlp']
        configs={name:blocks.configuration(name)|dict(max_epochs=30,patience=10,micro_batch=32,seed=1)
                 for name in ('reset_normalized','distill_mean_mlp')}
        assert configs['reset_normalized']=={k:v for k,v in configs['distill_mean_mlp'].items() if k!='teacher'},'Unmatched student recipes'
        sources={str(p):original.sha(p) for p in (Path(__file__),Path(rank.__file__),Path(observer.__file__),
            Path(blocks.__file__),Path(controls.__file__),Path(confirmation.__file__),
            ROOT/'downstream/v8_binding_student.py',ROOT/'downstream/v8_binding_calibration.py',
            root/'confirmation_source/seeded_blocks.py')}
        plan=dict(configs=configs,data=baseline['data'],sources=sources,threads=threads,fork_manifest=fork,
            baseline_plan_sha256=original.sha(root/'cpu_block_pilot/plan.json'),
            initialization='Same seed1 reset train-only-normalized two-row head and original last block',
            stopping='Same maximum30 epochs and CE patience10; actual stop epochs may differ',
            teacher='Native mean MLP, original training rows fit/scaler, original valid CE stopping; KD consumes train soft targets only',
            scope='Single others-CDR3beta fold1 CPU FP32, no formal test or precision-only comparison with GPU60/10')
        path=out/'plan.json'
        if path.exists():assert original.read(path)==plan,'Frozen CPU distillation plan changed'
        else:original.write(path,plan)
        model,identity=original.load(original.REFERENCE/'checkpoint','cpu');initial=original.model_state(model)
        data=controls.case_data(model,identity,baseline['task'],fold=baseline['fold'])
        assert data['fingerprint']==plan['data']
        original.write(out/'status.json',dict(status='loading_verified_frozen_prefix',pid=os.getpid(),updated_utc=original.now()))
        payload,cache_meta=blocks.make_cache(model,identity,data,root/'cpu_block_pilot/features','cpu')
        del data['tokens'],data['query_hidden']
        original_w=model.backbone.transformer.ff_out.weight.detach()[original.token_ids(model)].cpu()
        teacher=out/'mean_teacher'
        original.write(out/'status.json',dict(status='native_mean_teacher',pid=os.getpid(),updated_utc=original.now()))
        module.fit_teacher(payload['mean'],data,original_w,'mean',teacher,cache_meta)
        teacher_receipt=original.read(teacher/'metrics.json');assert teacher_receipt['status']=='complete'
        coverage=original.read(observed/'observations.json')['fits'] if (observed/'observations.json').exists() else {}
        results={}
        for name,config in configs.items():
            assert all(original.sha(p)==sha for p,sha in sources.items()),'CPU distillation source changed'
            folder=out/name;relative=str(folder.relative_to(root))
            def checkpoint(epoch):
                record,_=observer.observe(folder/'last.pt',root,observed,coverage.get(relative))
                assert record is not None;coverage[relative]=record
                original.write(observed/'observations.json',dict(status='observing',fits=coverage,updated_utc=original.now()))
                original.write(out/'status.json',dict(status='training',pid=os.getpid(),recipe=name,
                               epoch=record['latest_epoch'],updated_utc=original.now()))
            original.write(out/'status.json',dict(status='training',pid=os.getpid(),recipe=name,updated_utc=original.now()))
            teachers={'mean':teacher} if config.get('teacher') else {}
            fit=module.train_student(model,initial,payload,cache_meta,data,config,folder,teachers,after_checkpoint=checkpoint)
            assert fit['frozen_parameters_verified'] and not fit['inference_has_mlp']
            assert fit['teacher_used_only_for_training']==bool(teachers)
            checkpoint(fit['best']['epoch']);rank.require_coverage(coverage[relative])
            strategies={}
            for strategy in ('ce_reference','valid_auroc'):
                original.write(out/'status.json',dict(status='full_forward_validation',pid=os.getpid(),recipe=name,
                               strategy=strategy,updated_utc=original.now()))
                strategies[strategy]=rank.analyze_snapshot(model,identity,data,observed/relative/strategy,
                    folder/'validation_audit'/strategy,original.sha(path),score_tests=False)
            results[name]=dict(fit=fit,strategies=strategies)
            original.write(out/'summary.json',dict(status='running',recipes=results,teacher=teacher_receipt,updated_utc=original.now()))
        original.write(observed/'observations.json',dict(status='complete',fits=coverage,completed_utc=original.now()))
        original.write(out/'summary.json',dict(status='complete',recipes=results,teacher=teacher_receipt,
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
    assert not torch.cuda.is_available(),'Set CUDA_VISIBLE_DEVICES= for CPU-only distillation'
    torch.set_num_threads(args.threads)
    try:run(args.run,args.threads)
    except Exception:
        original.write(args.run/'cpu_distillation_control/status.json',dict(status='failed',error=traceback.format_exc(),updated_utc=original.now()))
        raise


if __name__=='__main__':main()
