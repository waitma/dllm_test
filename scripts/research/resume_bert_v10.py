"""Resume frozen V10 BERT; activate pllm and run RUN/resume.sh [--verify-only].

Install with: python THIS_FILE --install /absolute/V10/RUN. The parent selects
train/latest.json once, checks all frozen inputs and online W&B, then launches
the unchanged eight-rank trainer. It never submits a cloud job or starts fresh.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


PYTHON = Path('/project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python')
PROXY = Path('/project_c20250601/251105016/project/.cursor/skills/https-proxy/scripts/with-proxy.sh')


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
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def provenance_for(plan):
    """Match the frozen trainer's provenance, including the V10 architecture."""
    from scripts.research.bert_mlm_objectives import components
    recipe = components(plan['objective'], plan['family_prediction'], plan['architecture'])[3]
    result = {key: plan[key] for key in (
        'model', 'training', 'source_root', 'sources', 'data_index', 'data_index_sha256')}
    result.update(recipe=recipe, schema='immune.bert_mlm.training.v1', world_size=8,
        objective=plan['objective'],
        eval_script=str(Path(plan['source_root']) / 'scripts/research/bert_mlm_eval.py'),
        wandb={key: value for key, value in plan['wandb'].items() if key != 'credential_file'},
        architecture=plan['architecture'], parameter_budget=plan['parameter_budget'],
        family_prediction=plan['family_prediction'])
    return result


def validate_checkpoint(run, checkpoint, plan, expected):
    """Require a committed, identical eight-rank state from this exact run."""
    run, checkpoint = Path(run).resolve(), Path(checkpoint).resolve()
    if checkpoint.parent != run / 'train' or not checkpoint.name.startswith('checkpoint-'):
        raise ValueError('Checkpoint must belong to this V10 training directory')
    receipt = read(checkpoint / 'checkpoint_receipt.json')
    required = {'model.safetensors', 'optimizer.pt', 'scheduler.pt', 'state.json',
                'run_provenance.json', 'immune_config.json', 'research_config.json', 'vocabulary.json'}
    required.update(f'rng_rank{rank}.pt' for rank in range(8))
    ranks = receipt.get('rank_parameter_sha256', [])
    if (receipt.get('status') != 'complete' or receipt.get('world_size') != 8
            or not required.issubset(receipt['files']) or len(ranks) != 8 or len(set(ranks)) != 1):
        raise ValueError('Checkpoint lacks a complete identical eight-rank state')
    for name, digest in receipt['files'].items():
        if Path(name).name != name or sha(checkpoint / name) != digest:
            raise ValueError('Incomplete or modified checkpoint file: ' + name)
    state = read(checkpoint / 'state.json')
    if (type(state['step']) is not int or not 0 < state['step'] < plan['training']['max_steps']
            or state['step'] != receipt['step'] or checkpoint.name != 'checkpoint-' + str(state['step'])):
        raise ValueError('Invalid resume step or checkpoint name')
    from scripts.research.bert_mlm_data import step_budget
    size = read(plan['data_index'])['records']['train']
    budget = step_budget(size, plan['training']['global_batch'], state['step'])
    if (state['epoch'] != budget['completed_epochs'] or state['next_batch'] != budget['next_batch']
            or state['seen_records'] != budget['seen_records']):
        raise ValueError('Saved epoch, sampling cursor or record count differs')
    if read(checkpoint / 'run_provenance.json') != expected:
        raise ValueError('Checkpoint architecture/code/data/recipe provenance differs')
    return state


def prepare(run, checkpoint):
    run = Path(run).resolve()
    if (run / 'train/COMPLETE.json').exists():
        raise ValueError('This run is already complete; refusing another training launch')
    sys.path.insert(0, str(run / 'bundle/source'))
    from scripts.research.launch_bert_unbinding_v8 import checked_plan, verify_initialization
    plan, plan_sha = checked_plan(run / 'bundle')
    sys.path.insert(0, plan['wandb_vendor'])
    verify_initialization(plan)
    if plan.get('architecture') != 'airgen_mint_v10' or Path(plan['run_root']).resolve() != run:
        raise ValueError('Expected the original bound V10 run')
    profile = read(run / 'profile/profile.json')
    qualification = read(run / 'profile/qualification.json')
    if (qualification['plan_sha256'] != plan_sha
            or qualification['profile_sha256'] != sha(run / 'profile/profile.json')
            or profile['status'] != 'passed' or profile['world_size'] != 8
            or profile['sequence_length'] != plan['model']['max_length']
            or profile['global_batch'] != plan['training']['global_batch']
            or profile['micro_batch'] * profile['grad_accum'] * 8 != profile['global_batch']):
        raise ValueError('Original eight-rank profile qualification differs')
    smoke = read(run / 'smoke/qualification.json')
    if (smoke['plan_sha256'] != plan_sha
            or smoke['profile_sha256'] != sha(run / 'profile/profile.json')
            or any(sha(path) != digest for path, digest in smoke['files'].items())):
        raise ValueError('Original eight-rank replay qualification differs')
    if read(run / 'smoke/COMPLETE.json') != dict(status='passed', world_size=8):
        raise ValueError('Original eight-rank smoke incomplete')
    for rank in range(8):
        evidence = read(run / 'smoke' / f'smoke_rank{rank}.json')
        if not (evidence['status'] == 'passed' and evidence['restored_state_exact']
                and evidence['corruption_exact'] and evidence['math_oracle']['status'] == 'passed'):
            raise ValueError('Original eight-rank replay checks failed')
    plan = deepcopy(plan)
    plan['training'].update(micro_batch=profile['micro_batch'], grad_accum=profile['grad_accum'])
    expected = provenance_for(plan)
    state = validate_checkpoint(run, checkpoint, plan, expected)
    if read(run / 'train/run_provenance.json') != expected:
        raise ValueError('Existing formal training provenance differs')
    destination = read(run / 'train/wandb_run.json')
    if any(destination[key] != plan['wandb'][spec] for key, spec in
           (('id', 'run_id'), ('entity', 'entity'), ('project', 'project'), ('username', 'username'))):
        raise ValueError('Existing W&B destination differs')
    plan.update(phase='train', output_dir=str(run / 'train'), resume_checkpoint=str(Path(checkpoint).resolve()))
    return plan, state, plan_sha


def install(run):
    """Create a separate pinned entrypoint; do not edit the original bundle."""
    run = Path(run).resolve()
    directory = run / 'resume_20261101'
    directory.mkdir(exist_ok=False)
    code = directory / 'runner.py'
    shutil.copyfile(__file__, code)
    shell = directory / 'entrypoint.sh'
    manifest = directory / 'manifest.json'
    quote = lambda value: shlex.quote(str(value))
    shell.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 IMMUNE_SDPA_BACKEND=efficient
export NCCL_CUMEM_HOST_ENABLE=0 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENSSL_CONF=/project_c20250601/251105016/miniforge3/ssl/openssl.cnf
export SSL_CERT_FILE=/project_c20250601/251105016/miniforge3/ssl/cert.pem
export SSL_CERT_DIR=/project_c20250601/251105016/miniforge3/ssl/certs
export NO_PROXY="localhost,127.0.0.1,::1,.svc,.cluster.local${{NO_PROXY:+,$NO_PROXY}}"
export no_proxy="$NO_PROXY"
exec > >(tee -a {quote(run / 'resume_entrypoint.log')}) 2>&1
cd /project_c20250601/251105016/project/dllm_test
ulimit -s 8192
exec {quote(PROXY)} {quote(PYTHON)} -I -B -u {quote(code)} --manifest {quote(manifest)} "$@"
''')
    shell.chmod(0o755)
    write(manifest, dict(schema='v10.full_state_resume.v1', run=str(run),
        original_plan_sha256=sha(run / 'bundle/plan.json'),
        files={str(path): sha(path) for path in (code, shell, PROXY)}, submitted=False))
    entrypoint = run / 'resume.sh'
    with entrypoint.open('x') as stream:
        stream.write(f'''#!/usr/bin/env bash
# Continue the existing V10 run; --verify-only never starts GPUs.
set -euo pipefail
printf '%s  %s\\n' {sha(shell)} {quote(shell)} | sha256sum --check --status
printf '%s  %s\\n' {sha(manifest)} {quote(manifest)} | sha256sum --check --status
exec bash {quote(shell)} "$@"
''')
    entrypoint.chmod(0o755)
    return entrypoint


def verify_manifest(path):
    manifest = read(path)
    for file, digest in manifest['files'].items():
        if sha(file) != digest:
            raise ValueError('Frozen resume dependency changed: ' + file)
    run = Path(manifest['run'])
    if sha(run / 'bundle/plan.json') != manifest['original_plan_sha256']:
        raise ValueError('Original V10 plan changed')
    return run


def worker(args, run):
    import torch
    rank, world, local = (int(os.environ[key]) for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    if world != 8 or torch.cuda.device_count() != 8:
        raise ValueError('Resume requires the original single-node eight-GPU topology')
    torch.cuda.set_device(local)
    torch.distributed.init_process_group('nccl', device_id=torch.device('cuda', local),
                                         timeout=timedelta(minutes=30))
    try:
        sys.path.insert(0, str(run / 'bundle/source'))
        from scripts.research import run_bert_mlm as trainer
        plan, state, _ = trainer.rank_zero(lambda: prepare(run, args.checkpoint), rank)
        sys.path.insert(0, plan['wandb_vendor'])
        if rank == 0:
            print(json.dumps(dict(resuming=plan['resume_checkpoint'], step=state['step'],
                                  target_steps=plan['training']['max_steps'])), flush=True)
        trainer.main(plan, torch.device('cuda', local), rank, world)
    finally:
        torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--checkpoint', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.install:
        print(install(args.install))
        return
    if not args.manifest:
        parser.error('--manifest is required')
    run = verify_manifest(args.manifest)
    if args.worker:
        if not args.checkpoint:
            parser.error('Worker requires the pinned checkpoint')
        worker(args, run)
        return
    if args.checkpoint:
        parser.error('The parent always selects train/latest.json')
    # Share the original launcher's lock, including for CPU preflight. An
    # active original launch or another resume must never write this run twice.
    with (run / 'recovery_launch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another V10 launch is active; refusing concurrent training') from None
        latest = read(run / 'train/latest.json')
        plan, state, plan_sha = prepare(run, latest['checkpoint'])
        if latest != dict(checkpoint=plan['resume_checkpoint'], **state):
            raise ValueError('latest.json differs from the committed checkpoint state')
        from scripts.research.run_bert_mlm import data_gate
        gate = data_gate(plan)
        from scripts.research.bert_wandb_resume import verify
        try:
            online = verify(plan['wandb'], run / 'train')
        except Exception as error:
            raise RuntimeError('W&B existing-run preflight failed before GPU startup: '
                               + type(error).__name__) from None
        receipt = dict(status='passed', checked_utc=datetime.now(timezone.utc).isoformat(),
            checkpoint=plan['resume_checkpoint'], checkpoint_receipt_sha256=sha(
                Path(plan['resume_checkpoint']) / 'checkpoint_receipt.json'),
            resume_step=state['step'], target_steps=plan['training']['max_steps'],
            remaining_steps=plan['training']['max_steps'] - state['step'],
            original_plan_sha256=plan_sha, world_size=8, micro_batch=plan['training']['micro_batch'],
            grad_accum=plan['training']['grad_accum'], global_batch=plan['training']['global_batch'],
            state=state, data_gate=gate, wandb_preflight=online,
            frozen_trainer_unchanged=True, formal_updates_started=False, submitted=False)
        write(args.manifest.parent / 'preflight.json', receipt)
        print(json.dumps(receipt), flush=True)
        if args.verify_only:
            return
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        attempt = args.manifest.parent / 'attempts' / stamp
        attempt.mkdir(parents=True)
        write(attempt / 'launch.json', receipt)
        command = [str(PYTHON), '-I', '-B', '-m', 'torch.distributed.run', '--standalone',
                   '--nnodes=1', '--nproc_per_node=8', '--max_restarts=0', '--no_python',
                   str(PYTHON), '-I', '-B', '-u', str(Path(__file__).resolve()),
                   '--manifest', str(args.manifest.resolve()), '--worker',
                   '--checkpoint', plan['resume_checkpoint']]
        code = subprocess.call(command)
        write(attempt / 'exit.json', dict(return_code=code,
            finished_utc=datetime.now(timezone.utc).isoformat(), submitted=False))
        raise SystemExit(code)


if __name__ == '__main__':
    main()
