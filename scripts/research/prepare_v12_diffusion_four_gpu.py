"""Prepare a stateful V12 diffusion 8-to-4 continuation, without cloud submission.

Activate pllm; python -B THIS_FILE prepare --source-run ABS --run ABS.
Verify: CUDA_VISIBLE_DEVICES='' python -B THIS_FILE verify --run ABS --load-cpu.
The source run stays immutable. Real four-GPU smoke must pass before training.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
from types import SimpleNamespace


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def provenance(plan):
    return dict(plan, phase='train', world_size=plan['training']['world_size'],
                device_type='cuda', normalization=plan['normalization'])


def frozen_imports(run):
    sys.path.insert(0, str(run / 'source'))
    from scripts.research.train_v12_diffusion import read_plan
    from scripts.research.resume_bert_v10_four_gpu import migrate, validate
    return read_plan, migrate, validate


def prepare(source_run, run):
    if not source_run.is_absolute() or not run.is_absolute() or run.exists():
        raise ValueError('Use absolute paths and a new output directory')
    if (source_run / 'STOP').exists():
        raise ValueError('Source STOP is present; inspect before migration')
    read_plan, migrate, validate = frozen_imports(source_run)
    old = read_plan(source_run, full_data=True)
    latest = read(source_run / 'train/latest.json')
    checkpoint = Path(latest['checkpoint'])
    if (checkpoint.parent != source_run / 'train'
            or old['training']['world_size'] != 8
            or old['training']['global_batch'] != 1024
            or old['training']['micro_views'] != 16):
        raise ValueError('Expected the original eight-GPU global1024 diffusion run')
    state = validate(checkpoint, provenance(old), sha, 8)
    if latest != dict(checkpoint=str(checkpoint), **state):
        raise ValueError('Latest pointer differs from complete checkpoint state')
    if state['best_step'] != state['step']:
        raise ValueError('Preserve the separate best checkpoint before generalizing this transition')
    run.mkdir()
    source = run / 'source'
    for name, digest in old['sources'].items():
        target = source / Path(name).relative_to(old['source_root'])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
        if sha(target) != digest:
            raise ValueError('Frozen source copy differs: ' + name)
    # This preparer is recorded separately; the frozen model/trainer are unchanged.
    shutil.copyfile(__file__, source / 'scripts/research/prepare_v12_diffusion_four_gpu.py')
    plan = deepcopy(old)
    plan.update(run=str(run), source_root=str(source),
                sources={str(p): sha(p) for p in source.rglob('*') if p.is_file()},
                initialization='full_diffusion_model_optimizer_scheduler_and_cursor_resume; topology_8_to_4')
    plan['training']['world_size'] = 4
    (run / 'runtime').mkdir()
    library = run / 'runtime/libnccl.so.2'
    shutil.copyfile(old['nccl_runtime']['library'], library)
    if sha(library) != old['nccl_runtime']['sha256']:
        raise ValueError('NCCL binary copy differs')
    plan['nccl_runtime']['library'] = str(library)
    shutil.copyfile(source_run / 'verify_nccl_runtime.py', run / 'verify_nccl_runtime.py')
    shutil.copyfile(source_run / 'plan.json', run / 'origin_plan.json')
    plan['resume_origin'] = dict(
        source_run=str(source_run), source_checkpoint=str(checkpoint),
        source_plan_sha256=sha(source_run / 'plan.json'),
        source_receipt_sha256=sha(checkpoint / 'checkpoint_receipt.json'),
        resume_step=state['step'], source_world_size=8, world_size=4,
        rank_rng_map={str(i): i for i in range(4)}, global_batch_unchanged=True,
        weights_optimizer_scheduler_and_data_cursor_unchanged=True,
        bitwise_equivalent_to_eight_rank_trajectory=False)
    write(run / 'plan.json', plan)
    write(run / 'plan_receipt.json', dict(sha256=sha(run / 'plan.json')))
    target = run / 'train' / checkpoint.name
    target.parent.mkdir()
    migrate(checkpoint, target, provenance(old), provenance(plan), SimpleNamespace(sha=sha, write=write))
    write(target.parent / 'latest.json', dict(checkpoint=str(target), **state))
    write(target.parent / 'run_provenance.json', provenance(plan))
    (target.parent / 'metrics.jsonl').touch()
    launcher = f'''#!/usr/bin/env bash
# Zone5 low_priority, one node / four GPUs; full-state diffusion continuation.
set -euo pipefail
diffusion_run={shlex.quote(str(run))}
export V12_DIFFUSION_RUN="$diffusion_run"
export LD_LIBRARY_PATH="$diffusion_run/runtime${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
export LD_PRELOAD="$diffusion_run/runtime/libnccl.so.2${{LD_PRELOAD:+:$LD_PRELOAD}}"
export NCCL_SHM_DISABLE=0 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_NET=Socket
export NCCL_CUMEM_HOST_ENABLE=0 NCCL_VERSION=2.31.2
export CONDA_PREFIX=/project_c20250601/251105016/conda/envs/pllm
export PATH="$CONDA_PREFIX/bin:$PATH"
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
"$CONDA_PREFIX/bin/python" -I -B "$diffusion_run/verify_nccl_runtime.py"
"$CONDA_PREFIX/bin/python" -I -B "$diffusion_run/source/scripts/research/prepare_v12_diffusion_four_gpu.py" verify --run "$diffusion_run"
if [[ "${{1:-}}" == --verify-only ]]; then exit 0; fi
if (($#)); then echo 'Only --verify-only is accepted' >&2; exit 2; fi
: "${{MLP_WORKER_NUM:?}}" "${{MLP_WORKER_GPU:?}}"
[[ "$MLP_WORKER_NUM" == 1 && "$MLP_WORKER_GPU" == 4 ]] || {{ echo 'Expected one node / four GPUs' >&2; exit 2; }}
exec 9>"$diffusion_run/launch.lock"
flock -n 9 || {{ echo 'Another launcher owns this continuation' >&2; exit 3; }}
"$CONDA_PREFIX/bin/python" -I -B "$diffusion_run/source/scripts/research/v12_diffusion_gpu_preflight.py" --expected-gpus 4 --output "$diffusion_run/hardware_preflight.json"
if [[ -d "$diffusion_run/smoke" && ! -f "$diffusion_run/smoke/COMPLETE.json" ]]; then
  mkdir -p "$diffusion_run/interrupted"
  mv "$diffusion_run/smoke" "$diffusion_run/interrupted/smoke-$(date -u +%Y%m%dT%H%M%S%NZ)"
fi
echo 'Four-GPU diffusion continuation: qualify this topology, then restore latest full state.'
exec bash "$diffusion_run/source/scripts/research/run_v12_diffusion.sh" train --resume latest
'''
    (run / 'launch_zenith.sh').write_text(launcher)
    (run / 'launch_zenith.sh').chmod(0o755)
    write(run / 'preparation.json', dict(status='prepared', at_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=sha(run / 'plan.json'), launcher_sha256=sha(run / 'launch_zenith.sh'),
        runtime_verifier_sha256=sha(run / 'verify_nccl_runtime.py'),
        world_size=4, global_batch_records=1024, global_batch_views=2048,
        micro_views=16, gradient_accumulation=32, resume_step=state['step'],
        gpu_qualification='pending_actual_four_gpu_smoke', formal_training_started=False,
        cloud_submitted=False))
    print(json.dumps(dict(status='prepared', run=str(run), step=state['step'], world_size=4)))


def verify(run, load_cpu):
    read_plan, _, validate = frozen_imports(run)
    plan = read_plan(run, full_data=True)
    preparation = read(run / 'preparation.json')
    for name, key in [('plan.json', 'plan_sha256'), ('launch_zenith.sh', 'launcher_sha256'),
                      ('verify_nccl_runtime.py', 'runtime_verifier_sha256')]:
        if sha(run / name) != preparation[key]:
            raise ValueError('Prepared entrypoint changed: ' + name)
    if (run / 'STOP').exists():
        raise ValueError('STOP present; refusing training')
    origin = plan['resume_origin']
    old = read(run / 'origin_plan.json')
    if sha(run / 'origin_plan.json') != origin['source_plan_sha256']:
        raise ValueError('Original plan snapshot changed')
    snapshot = run / 'parent_snapshots' / Path(origin['source_checkpoint']).name
    if sha(snapshot / 'checkpoint_receipt.json') != origin['source_receipt_sha256']:
        raise ValueError('Original checkpoint receipt changed')
    source_state = validate(snapshot, provenance(old), sha, 8)
    latest = read(run / 'train/latest.json')
    checkpoint = Path(latest['checkpoint'])
    if checkpoint.parent != run / 'train':
        raise ValueError('Latest checkpoint outside this continuation')
    state = validate(checkpoint, provenance(plan), sha, 4)
    if latest != dict(checkpoint=str(checkpoint), **state) or state['step'] < source_state['step']:
        raise ValueError('Resume state missing or regressed')
    preserved = ['model.safetensors', 'optimizer.pt', 'scheduler.pt', 'state.json']
    if state['step'] == source_state['step']:
        if any(sha(checkpoint / name) != sha(snapshot / name) for name in preserved):
            raise ValueError('Migration reset a training state file')
        if any(sha(checkpoint / f'rng_rank{i}.pt') != sha(snapshot / f'rng_rank{i}.pt') for i in range(4)):
            raise ValueError('RNG rank mapping differs')
    report = dict(status='passed', at_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint=str(checkpoint), step=state['step'], epoch=state['epoch'],
        next_batch=state['next_batch'], seen_records=state['seen_records'], world_size=4,
        global_batch_records=1024, micro_views=16, gradient_accumulation=32,
        migrated_binary_states_unchanged=state['step'] == source_state['step'],
        original_eight_rng_states_preserved=True, gpu_restore_and_smoke='pending')
    if load_cpu:
        import torch
        from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import V12DiffusionModel
        from scripts.research.run_bert_mlm import parameter_digest, restore_rng
        from scripts.research.train_v12_diffusion import scheduler_for
        torch.set_num_threads(4)
        model = V12DiffusionModel.from_pretrained(checkpoint)
        receipt = read(checkpoint / 'checkpoint_receipt.json')
        assert parameter_digest(model) == receipt['rank_parameter_sha256'][0]
        optimizer = torch.optim.AdamW(model.parameters(), lr=plan['training']['learning_rate'],
                                     weight_decay=plan['training']['weight_decay'])
        scheduler = scheduler_for(optimizer, plan['training'])
        saved = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(saved)
        restored = optimizer.state_dict()
        assert restored['param_groups'] == saved['param_groups']
        assert len(restored['state']) == len(saved['state']) > 0
        for parameter, values in saved['state'].items():
            for key, value in values.items():
                other = restored['state'][parameter][key]
                assert torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other
        sched = torch.load(checkpoint / 'scheduler.pt', map_location='cpu', weights_only=False)
        scheduler.load_state_dict(sched)
        assert scheduler.state_dict() == sched and scheduler.last_epoch == state['step']
        assert scheduler.get_last_lr() == [g['lr'] for g in optimizer.param_groups]
        for rank in range(4):
            rng = torch.load(checkpoint / f'rng_rank{rank}.pt', map_location='cpu', weights_only=False)
            assert rng['cuda'] is not None and rng['cuda'].dtype == torch.uint8
            noise = torch.Generator()
            restore_rng(dict(rng, cuda=None), noise)
            assert torch.equal(noise.get_state(), rng['corruption'])
            assert torch.equal(torch.get_rng_state(), rng['cpu'])
        report.update(real_model_parameters=sum(p.numel() for p in model.parameters()),
            cpu_strict_model_optimizer_scheduler_restore=True,
            optimizer_parameter_states=len(saved['state']), scheduler_last_epoch=scheduler.last_epoch,
            learning_rates=scheduler.get_last_lr(), four_cpu_corruption_rng_roundtrips=True,
            cuda_state_files_verified=True, cuda_initialized=torch.cuda.is_initialized())
        if report['cuda_initialized']:
            raise ValueError('CPU preflight initialized CUDA')
    write(run / ('cpu_restore_preflight.json' if load_cpu else 'resume_preflight.json'), report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'verify'])
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--load-cpu', action='store_true')
    args = parser.parse_args()
    if not args.run.is_absolute():
        raise ValueError('Use absolute run paths')
    if args.action == 'prepare':
        if args.source_run is None:
            raise ValueError('--source-run is required to prepare a continuation')
        prepare(args.source_run, args.run)
    else:
        verify(args.run, args.load_cpu)


if __name__ == '__main__':
    main()
