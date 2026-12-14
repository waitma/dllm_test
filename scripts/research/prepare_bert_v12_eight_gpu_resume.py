"""Prepare and launch a stateful 16-to-8 V12 BERT continuation.

Activate pllm; python -I -B THIS_FILE prepare --source-run ABS --run ABS.
Then bash RUN/launch_zenith.sh --verify-only (CPU restore and online checks).
Cloud entrypoint: bash RUN/launch_zenith.sh. Submission is a separate action.
"""
import argparse
from copy import deepcopy
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
PROXY = ROOT.parent / '.cursor/skills/https-proxy/scripts/with-proxy.sh'
RUNTIME = ROOT / 'output/v12_diffusion_resume10000_4gpu_20261118/runtime/libnccl.so.2'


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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def migration_module(path):
    spec = importlib.util.spec_from_file_location('topology_migration', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def provenance(plan, previous):
    result = deepcopy(previous)
    for key in ('training', 'source_root', 'sources', 'distributed'):
        result[key] = deepcopy(plan[key])
    result.update(world_size=8,
        eval_script=str(Path(plan['source_root']) / 'scripts/research/bert_mlm_eval.py'),
        wandb={k: v for k, v in plan['wandb'].items() if k != 'credential_file'})
    return result


def prepare(source_run, run):
    if not source_run.is_absolute() or not run.is_absolute() or run.exists():
        raise ValueError('Use an existing absolute source and a new absolute output')
    sys.path.insert(0, str(source_run / 'bundle/source'))
    from scripts.research.launch_bert_unbinding_v8 import checked_plan
    from scripts.research.v12_distributed import topology, write_entrypoint
    old, original_sha = checked_plan(source_run / 'bundle')
    if (old['model_size'] != '300m' or old['distributed']['world_size'] != 16
            or old['training']['global_batch'] != 2048 or old['training']['micro_batch'] != 32):
        raise ValueError('Expected the stopped 300M/16-GPU/global2048 experiment')
    latest = read(source_run / 'train/latest.json')
    checkpoint = Path(latest['checkpoint'])
    if checkpoint.parent != source_run / 'train':
        raise ValueError('Source checkpoint outside original run')
    old_provenance = read(source_run / 'train/run_provenance.json')
    migrator = migration_module(ROOT / 'scripts/research/resume_bert_v10_four_gpu.py')
    state = migrator.validate(checkpoint, old_provenance, sha, 16)
    if latest != dict(checkpoint=str(checkpoint), **state):
        raise ValueError('Original latest pointer differs')
    run.mkdir()
    source = run / 'bundle/source'
    for name, digest in old['sources'].items():
        target = source / Path(name).relative_to(old['source_root'])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
        if sha(target) != digest:
            raise ValueError('Frozen source copy differs: ' + name)
    # Only the log adapter and continuation tooling differ; preserve the actual
    # model, collator, objective, optimizer, validation and trainer byte-for-byte.
    changes = {}
    for name in ('bert_wandb_start.py', 'resume_bert_v10_four_gpu.py',
                 'prepare_bert_v12_eight_gpu_resume.py', 'v12_diffusion_gpu_preflight.py'):
        target = source / 'scripts/research' / name
        previous = sha(target) if target.exists() else None
        shutil.copyfile(ROOT / 'scripts/research' / name, target)
        changes[name] = dict(previous_sha256=previous, sha256=sha(target))
    plan = deepcopy(old)
    plan.update(run_root=str(run), source_root=str(source), distributed=topology(1, 8),
        sources={str(p): sha(p) for p in source.rglob('*.py')})
    plan['training']['grad_accum'] = 8
    plan['wandb'].update(run_id='v12' + hashlib.sha256(str(run).encode()).hexdigest()[:16], name=run.name)
    plan['resume_origin'] = dict(source_run=str(source_run), source_checkpoint=str(checkpoint),
        source_plan_sha256=original_sha, source_world_size=16, world_size=8,
        resume_step=state['step'], wandb_run_id=old['wandb']['run_id'],
        full_model_optimizer_scheduler_cursor_preserved=True,
        rank_rng_map={str(i): i for i in range(8)}, bitwise_source_trajectory=False)
    (run / 'runtime').mkdir()
    shutil.copyfile(RUNTIME, run / 'runtime/libnccl.so.2')
    plan['nccl_runtime'] = dict(library=str(run / 'runtime/libnccl.so.2'), sha256=sha(RUNTIME), version=23102,
        environment=dict(NCCL_SHM_DISABLE='0', NCCL_P2P_DISABLE='1', NCCL_IB_DISABLE='1',
                         NCCL_NET='Socket', NCCL_CUMEM_HOST_ENABLE='0'))
    shutil.copyfile(source_run / 'bundle/plan.json', run / 'origin_plan.json')
    write(run / 'bundle/plan.json', plan)
    write(run / 'bundle/direct_launch.json', dict(plan_sha256=sha(run / 'bundle/plan.json')))
    write_entrypoint(run, source, plan['distributed'])
    target_provenance = provenance(plan, old_provenance)
    retained = sorted({state['step'], *(row['step'] for row in state['best_checkpoints'])})
    for step in retained:
        migrator.migrate(source_run / 'train' / f'checkpoint-{step}', run / 'train' / f'checkpoint-{step}',
            old_provenance, target_provenance, SimpleNamespace(sha=sha, write=write),
            source_world=16, target_world=8)
    write(run / 'train/latest.json', dict(checkpoint=str(run / 'train' / checkpoint.name), **state))
    write(run / 'train/run_provenance.json', target_provenance)
    from scripts.research.bert_checkpoint_selection import publish_loss_ranking
    publish_loss_ranking(run / 'train', state, target_provenance)
    (run / 'train/metrics.jsonl').touch()
    shell = f'''#!/usr/bin/env bash
# Zone5 low_priority; one node / eight A10080; resume full state, global2048.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
bert_run={shlex.quote(str(run))}
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$bert_run/runtime${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
export LD_PRELOAD="$bert_run/runtime/libnccl.so.2${{LD_PRELOAD:+:$LD_PRELOAD}}"
export NCCL_SHM_DISABLE=0 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_CUMEM_HOST_ENABLE=0
export NO_PROXY="localhost,127.0.0.1,::1,.svc,.cluster.local${{MLP_WORKER_0_HOST:+,$MLP_WORKER_0_HOST}}${{NO_PROXY:+,$NO_PROXY}}"
export no_proxy="$NO_PROXY"
exec 9>"$bert_run/launch.lock"
flock -n 9 || {{ echo 'Another launcher owns this continuation' >&2; exit 3; }}
exec > >(tee -a "$bert_run/entrypoint.log") 2>&1
exec bash {shlex.quote(str(PROXY))} "$CONDA_PREFIX/bin/python" -I -B -u \
  "$bert_run/bundle/source/scripts/research/prepare_bert_v12_eight_gpu_resume.py" launch --run "$bert_run" "$@"
'''
    (run / 'launch_zenith.sh').write_text(shell)
    (run / 'launch_zenith.sh').chmod(0o755)
    files = [run / n for n in ('bundle/plan.json', 'bundle/direct_launch.json', 'launch.sh', 'launch_zenith.sh')]
    files.append(PROXY)
    write(run / 'preparation.json', dict(status='prepared', created_at_utc=datetime.now(timezone.utc).isoformat(),
        files={str(p): sha(p) for p in files}, source_changes=changes,
        retained_checkpoints=retained, resume_step=state['step'], formal_training_started=False,
        submitted=False, gpu_qualification='pending_actual_eight_rank_profile_and_replay'))
    print(json.dumps(dict(status='prepared', run=str(run), resume_step=state['step'], retained=retained)), flush=True)


def verify(run, load_cpu=False):
    sys.path.insert(0, str(run / 'bundle/source'))
    from scripts.research.launch_bert_unbinding_v8 import checked_plan
    from scripts.research.resume_bert_v10_four_gpu import validate
    plan, plan_sha = checked_plan(run / 'bundle')
    preparation = read(run / 'preparation.json')
    for path, digest in preparation['files'].items():
        if sha(path) != digest:
            raise ValueError('Continuation wrapper changed: ' + path)
    if (run / 'STOP').exists() or (run / 'train/COMPLETE.json').exists():
        raise ValueError('Continuation has STOP or is complete')
    origin = plan['resume_origin']
    if sha(run / 'origin_plan.json') != origin['source_plan_sha256']:
        raise ValueError('Original plan snapshot changed')
    parent = run / 'parent_snapshots' / Path(origin['source_checkpoint']).name
    old_provenance = read(parent / 'run_provenance.json')
    target_provenance = provenance(plan, old_provenance)
    latest = read(run / 'train/latest.json')
    checkpoint = Path(latest['checkpoint'])
    if checkpoint.parent != run / 'train':
        raise ValueError('Latest checkpoint outside continuation')
    state = validate(checkpoint, target_provenance, sha, 8)
    if latest != dict(checkpoint=str(checkpoint), **state) or state['step'] < origin['resume_step']:
        raise ValueError('Missing or regressed full-state cursor')
    for step in preparation['retained_checkpoints']:
        snapshot = run / 'parent_snapshots' / f'checkpoint-{step}'
        validate(snapshot, old_provenance, sha, 16)
        migrated = run / 'train' / snapshot.name
        if migrated.exists():
            validate(migrated, target_provenance, sha, 8)
            for name in ('model.safetensors', 'optimizer.pt', 'scheduler.pt', 'state.json',
                         *(f'rng_rank{i}.pt' for i in range(8))):
                if sha(migrated / name) != sha(snapshot / name):
                    raise ValueError('Migration changed state: ' + name)
    report = dict(status='passed', at_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=plan_sha, step=state['step'], epoch=state['epoch'], next_batch=state['next_batch'],
        seen_records=state['seen_records'], world_size=8, global_batch=2048, micro_batch=32,
        grad_accum=8, original_rank_rng_states_preserved=16, bitwise_source_trajectory=False)
    if load_cpu:
        import torch
        from safetensors.torch import load_file
        from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
        from scripts.research.bert_mlm_objectives import components
        from scripts.research.run_bert_mlm import make_scheduler, parameter_digest, restore_rng
        torch.set_num_threads(4)
        _, model_class, _, _ = components(plan['objective'], plan.get('family_prediction'), plan['architecture'])
        model = model_class(FixedChainConfig(**plan['model']))
        model.load_state_dict(load_file(str(checkpoint / 'model.safetensors')), strict=True)
        assert parameter_digest(model) == read(checkpoint / 'checkpoint_receipt.json')['rank_parameter_sha256'][0]
        optimizer = torch.optim.AdamW(model.parameters(), lr=plan['training']['learning_rate'],
            betas=(.9, .999), eps=1e-8, weight_decay=.01)
        scheduler = make_scheduler(optimizer, plan['training']['max_steps'], plan['training']['warmup_steps'])
        saved = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(saved)
        restored = optimizer.state_dict()
        assert restored['param_groups'] == saved['param_groups']
        assert restored['state'].keys() == saved['state'].keys()
        for key, values in saved['state'].items():
            for name, value in values.items():
                other = restored['state'][key][name]
                assert torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other
        sched = torch.load(checkpoint / 'scheduler.pt', map_location='cpu', weights_only=False)
        scheduler.load_state_dict(sched)
        assert scheduler.state_dict() == sched and scheduler.last_epoch == state['step']
        assert scheduler.get_last_lr() == [g['lr'] for g in optimizer.param_groups]
        for rank in range(8):
            rng = torch.load(checkpoint / f'rng_rank{rank}.pt', map_location='cpu', weights_only=False)
            assert rng['cuda'] is not None and rng['cuda'].dtype == torch.uint8
            noise = torch.Generator()
            restore_rng(dict(rng, cuda=None), noise)
            assert torch.equal(noise.get_state(), rng['corruption'])
            assert torch.equal(torch.get_rng_state(), rng['cpu'])
        report.update(cpu_strict_state_restore=True, parameters=sum(p.numel() for p in model.parameters()),
            optimizer_parameter_states=len(saved['state']), scheduler_last_epoch=scheduler.last_epoch,
            learning_rates=scheduler.get_last_lr(), cpu_rng_roundtrips=8,
            cuda_initialized=torch.cuda.is_initialized())
        if report['cuda_initialized']:
            raise ValueError('CPU check initialized CUDA')
    write(run / ('cpu_restore_preflight.json' if load_cpu else 'resume_preflight.json'), report)
    print(json.dumps(report), flush=True)
    return plan


def launch(run, verify_only):
    plan = verify(run, load_cpu=verify_only)
    sys.path.insert(0, plan['wandb_vendor'])
    from scripts.research.diffusion_wandb_preflight import verify_wandb_runtime
    from scripts.research.bert_validation_preflight import verify_validation_runtime
    from scripts.research.recover_bert_v10_wandb import online_preflight
    spec = plan['nccl_runtime']
    if sha(spec['library']) != spec['sha256']:
        raise ValueError('NCCL binary changed')
    version = ctypes.c_int()
    if (ctypes.CDLL(None).ncclGetVersion(ctypes.byref(version)) != 0 or version.value != spec['version']
            or spec['library'] not in Path('/proc/self/maps').read_text()
            or any(os.environ.get(k) != v for k, v in spec['environment'].items())):
        raise ValueError('Loaded NCCL runtime/policy differs')
    write(run / 'runtime_preflight.json', dict(status='passed', nccl_version=version.value,
        wandb=verify_wandb_runtime(plan), validation=verify_validation_runtime(plan)))
    (run / 'online').mkdir(exist_ok=True)
    print(json.dumps(dict(online=online_preflight(plan, run / 'online'))), flush=True)
    os.environ.pop('WANDB_API_KEY', None)
    subprocess.run(['bash', str(run / 'launch.sh'), '--verify-only'], check=True)
    if verify_only:
        return
    if os.environ.get('MLP_WORKER_NUM') != '1' or os.environ.get('MLP_WORKER_GPU') != '8':
        raise ValueError('This continuation requires one node / eight GPUs')
    hardware = Path(plan['source_root']) / 'scripts/research/v12_diffusion_gpu_preflight.py'
    subprocess.run([sys.executable, '-I', '-B', str(hardware), '--expected-gpus', '8',
                    '--output', str(run / 'hardware_preflight.json')], check=True)
    # Reuse only complete qualifications. Partial startup evidence is archived;
    # the formal training directory is always resumed and is never cleared.
    for phase in ('profile', 'smoke'):
        if not (run / phase / 'qualification.json').exists():
            if (run / phase).exists():
                archive = run / 'interrupted' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                archive.mkdir(parents=True)
                (run / phase).rename(archive / phase)
            subprocess.run(['bash', str(run / 'launch.sh'), '--phase', phase], check=True)
    print('Eight-GPU qualification complete; restoring latest model/AdamW/scheduler/RNG/cursor.', flush=True)
    os.execv('/bin/bash', ['bash', str(run / 'launch.sh'), '--phase', 'train', '--resume', 'latest'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'verify', 'launch'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--load-cpu', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if not args.run.is_absolute():
        raise ValueError('Use an absolute run path')
    if args.action == 'prepare':
        if args.source_run is None:
            raise ValueError('--source-run is required')
        prepare(args.source_run, args.run)
    elif args.action == 'verify':
        verify(args.run, args.load_cpu)
    else:
        launch(args.run, args.verify_only)


if __name__ == '__main__':
    main()
