"""Continue V10 on four GPUs; activate pllm and run RUN/resume.sh.

Install: python THIS_FILE --install /absolute/original/V10/RUN.
--verify-only checks CPU bindings and the existing online run without GPUs.
Original eight-rank checkpoints stay intact; four-rank state has its own output.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import fcntl
import gc
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


PYTHON = Path('/project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python')
PROXY = Path('/project_c20250601/251105016/project/.cursor/skills/https-proxy/scripts/with-proxy.sh')
WORLD = 4


def helper(run):
    path = Path(run) / 'resume_20261101/runner.py'
    spec = importlib.util.spec_from_file_location('v10_original_resume', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(Path(path).read_text())


def configuration(base, branch, micro):
    if micro not in (128, 64, 32, 16, 8) or 512 % (WORLD * micro):
        raise ValueError('Invalid four-GPU microbatch')
    plan = deepcopy(base)
    plan['training'].update(micro_batch=micro, grad_accum=512 // WORLD // micro)
    plan.update(phase='train', output_dir=str(Path(branch) / 'train'))
    plan.pop('resume_checkpoint', None)
    return plan


def provenance(plan, original_helper):
    result = original_helper.provenance_for(plan)
    result['world_size'] = WORLD
    return result


def validate(checkpoint, expected, sha, world):
    """Validate both source and continued checkpoint payloads and cursors."""
    checkpoint = Path(checkpoint)
    receipt = read(checkpoint / 'checkpoint_receipt.json')
    required = {'model.safetensors', 'optimizer.pt', 'scheduler.pt', 'state.json',
                'run_provenance.json', 'immune_config.json', 'research_config.json', 'vocabulary.json'}
    required.update(f'rng_rank{rank}.pt' for rank in range(world))
    ranks = receipt.get('rank_parameter_sha256', [])
    if (receipt.get('status') != 'complete' or receipt.get('world_size') != world
            or not required.issubset(receipt['files']) or len(ranks) != world or len(set(ranks)) != 1):
        raise ValueError('Incomplete checkpoint or inconsistent rank parameters')
    for name, digest in receipt['files'].items():
        if Path(name).name != name or sha(checkpoint / name) != digest:
            raise ValueError('Checkpoint payload changed: ' + name)
    if read(checkpoint / 'run_provenance.json') != expected:
        raise ValueError('Checkpoint provenance differs')
    state = read(checkpoint / 'state.json')
    if state['step'] != receipt['step'] or checkpoint.name != 'checkpoint-' + str(state['step']):
        raise ValueError('Checkpoint step differs')
    from scripts.research.bert_mlm_data import step_budget
    size = read(expected['data_index'])['records']['train']
    budget = step_budget(size, expected['training']['global_batch'], state['step'])
    if (not 0 < state['step'] < expected['training']['max_steps']
            or state['epoch'] != budget['completed_epochs'] or state['next_batch'] != budget['next_batch']
            or state['seen_records'] != budget['seen_records']):
        raise ValueError('Checkpoint training/data cursor differs')
    return state


def qualified(branch, manifest, sha):
    receipt = read(branch / 'qualification.json')
    if receipt['manifest_sha256'] != sha(manifest):
        raise ValueError('Four-GPU qualification belongs to another launcher')
    if any(sha(path) != digest for path, digest in receipt['files'].items()):
        raise ValueError('Four-GPU qualification evidence changed')
    profile = read(branch / 'profile/profile.json')
    if (profile['status'] != 'passed' or profile['world_size'] != WORLD
            or profile['global_batch'] != 512 or profile['sequence_length'] != 2048
            or profile['micro_batch'] * profile['grad_accum'] * WORLD != 512):
        raise ValueError('Invalid four-GPU memory profile')
    for rank in range(WORLD):
        smoke = read(branch / 'smoke' / f'smoke_rank{rank}.json')
        if not (smoke['status'] == 'passed' and smoke['restored_state_exact']
                and smoke['corruption_exact'] and smoke['math_oracle']['status'] == 'passed'):
            raise ValueError('Four-GPU save/resume replay failed')
    return profile['micro_batch']


def prepare(run, branch, manifest):
    original = helper(run)
    latest = read(run / 'train/latest.json')
    base, old_state, plan_sha = original.prepare(run, latest['checkpoint'])
    if latest != dict(checkpoint=base['resume_checkpoint'], **old_state):
        raise ValueError('Original latest pointer differs from checkpoint state')
    if (branch / 'train/COMPLETE.json').exists():
        raise ValueError('Four-GPU training already complete')
    if (branch / 'train/latest.json').exists():
        micro = qualified(branch, manifest, original.sha)
        plan = configuration(base, branch, micro)
        pointer = read(branch / 'train/latest.json')
        checkpoint = Path(pointer['checkpoint']).resolve()
        if checkpoint.parent != branch / 'train':
            raise ValueError('Four-GPU checkpoint lies outside this continuation')
        state = validate(checkpoint, provenance(plan, original), original.sha, WORLD)
        if pointer != dict(checkpoint=str(checkpoint), **state):
            raise ValueError('Four-GPU latest pointer differs')
        source_world = WORLD
    else:
        plan = configuration(base, branch, 128)
        checkpoint, state = Path(base['resume_checkpoint']), old_state
        source_world = 8
    return plan, state, dict(source_checkpoint=str(checkpoint), source_world_size=source_world,
                            original_plan_sha256=plan_sha), base


def migrate(source, destination, source_provenance, target_provenance, original,
            *, source_world=8, target_world=WORLD):
    """Preserve immutable payloads and explicitly record a reduced RNG rank map."""
    if not 0 < target_world < source_world:
        raise ValueError('Migration requires fewer positive target ranks')
    source, destination = Path(source), Path(destination)
    state = validate(source, source_provenance, original.sha, source_world)
    if destination.exists():
        restored = validate(destination, target_provenance, original.sha, target_world)
        if restored != state:
            raise ValueError('Existing transition checkpoint differs')
        return
    # Retain all eight original RNGs, provenance and payload hashes for auditing,
    # even if the original run subsequently prunes a checkpoint.
    snapshot = destination.parent.parent / 'parent_snapshots' / source.name
    if not snapshot.exists():
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, snapshot, copy_function=os.link)
    validate(snapshot, source_provenance, original.sha, source_world)
    temporary = destination.with_name('.' + destination.name + '.transition.tmp')
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    receipt = read(snapshot / 'checkpoint_receipt.json')
    for name in receipt['files']:
        if name == 'run_provenance.json' or (name.startswith('rng_rank') and name not in
                                           {f'rng_rank{i}.pt' for i in range(target_world)}):
            continue
        os.link(snapshot / name, temporary / name)
    original.write(temporary / 'run_provenance.json', target_provenance)
    original.write(temporary / 'topology_transition.json', dict(
        source_checkpoint=str(source), source_receipt_sha256=original.sha(snapshot / 'checkpoint_receipt.json'),
        previous_world_size=source_world, world_size=target_world,
        rank_rng_map={str(i): i for i in range(target_world)},
        weights_optimizer_scheduler_and_data_cursor_unchanged=True,
        bitwise_equivalent_to_eight_rank_trajectory=False,
        bitwise_equivalent_to_source_trajectory=False))
    original.write(temporary / 'checkpoint_receipt.json', dict(status='complete', step=state['step'],
        world_size=target_world, rank_parameter_sha256=receipt['rank_parameter_sha256'][:target_world],
        files={path.name: original.sha(path) for path in temporary.iterdir()}))
    temporary.rename(destination)
    validate(destination, target_provenance, original.sha, target_world)


def qualify(base, branch, manifest, device, rank, original):
    """Run real four-rank memory and native save/load/Adam/math replay checks."""
    import torch
    from scripts.research import profile_bert_mlm as profiler, run_bert_mlm as trainer
    from scripts.research.bert_mlm_objectives import components
    from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
    if (branch / 'qualification.json').exists():
        return trainer.rank_zero(lambda: qualified(branch, manifest, original.sha), rank)
    def archive_partial():
        for name in ('profile', 'smoke'):
            path = branch / name
            if path.exists():
                target = branch / 'startup_history' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                target.mkdir(parents=True)
                path.rename(target / name)
        return True
    trainer.rank_zero(archive_partial, rank)
    profiler.BertMLMCollator, profiler.BertMLMModel, profiler.corrupt, _ = components(
        base['objective'], base['family_prediction'], base['architecture'])
    attempts, selected = [], None
    for micro in (128, 64, 32, 16, 8):
        try:
            report = profiler.attempt(FixedChainConfig(**base['model']), micro, 2048, device)
        except torch.cuda.OutOfMemoryError:
            report = dict(status='oom', micro_batch=micro, length=2048)
        gc.collect()
        torch.cuda.empty_cache()
        reports = [None] * WORLD
        torch.distributed.all_gather_object(reports, report)
        attempts.append(report)
        if all(item['status'] == 'passed' for item in reports):
            selected = micro
            break
    if selected is None:
        raise RuntimeError('No safe four-GPU microbatch')
    profile_dir = branch / 'profile'
    profile_dir.mkdir(exist_ok=True)
    original.write(profile_dir / f'profile_rank{rank}.json', dict(rank=rank, attempts=attempts))
    trainer.rank_zero(lambda: original.write(profile_dir / 'profile.json', dict(status='passed',
        world_size=WORLD, micro_batch=selected, grad_accum=512 // WORLD // selected,
        global_batch=512, sequence_length=2048, last_attempt_by_rank=reports)), rank)
    smoke_plan = configuration(base, branch, selected)
    smoke_plan.update(phase='smoke', output_dir=str(branch / 'smoke'))
    # Qualification has no W&B run and does not alter the formal online run.
    start_logging = trainer.wandb_start
    math_oracle = trainer.math_resume_oracle
    def bounded_math(checkpoint, ddp, optimizer, scheduler, noise, prov, raw, micro, r, world):
        # FP32 math attention has quadratic scratch storage; BF16 replay above
        # still uses the selected training microbatch. Only this independent
        # oracle splits the same full global batch into smaller microbatches.
        result = math_oracle(checkpoint, ddp, optimizer, scheduler, noise, prov, raw,
                             min(micro, 8), r, world)
        return dict(result, oracle_micro_batch=min(micro, 8))
    try:
        trainer.wandb_start = lambda *args: None
        trainer.math_resume_oracle = bounded_math
        trainer.main(smoke_plan, device, rank, WORLD)
    finally:
        trainer.wandb_start = start_logging
        trainer.math_resume_oracle = math_oracle
        gc.collect()
        torch.cuda.empty_cache()
    def commit():
        if read(branch / 'smoke/COMPLETE.json') != dict(status='passed', world_size=WORLD):
            raise ValueError('Four-GPU smoke incomplete')
        files = [profile_dir / 'profile.json', branch / 'smoke/COMPLETE.json',
                 branch / 'smoke/run_provenance.json']
        files += [branch / 'smoke' / f'smoke_rank{i}.json' for i in range(WORLD)]
        original.write(branch / 'qualification.json', dict(status='passed',
            manifest_sha256=original.sha(manifest), files={str(p): original.sha(p) for p in files}))
        return qualified(branch, manifest, original.sha)
    return trainer.rank_zero(commit, rank)


def worker(args, run, branch):
    import torch
    rank, world, local = (int(os.environ[key]) for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    if world != WORLD or torch.cuda.device_count() != WORLD:
        raise ValueError('This entrypoint requires exactly one node and four visible GPUs')
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    torch.distributed.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=30))
    try:
        sys.path.insert(0, str(run / 'bundle/source'))
        from scripts.research import run_bert_mlm as trainer
        plan, state, origin, base = trainer.rank_zero(lambda: prepare(run, branch, args.manifest), rank)
        if origin['source_checkpoint'] != str(args.checkpoint):
            raise ValueError('Pinned continuation checkpoint changed after CPU preflight')
        original = helper(run)
        micro = qualify(base, branch, args.manifest, device, rank, original)
        plan = configuration(base, branch, micro)
        def initialize():
            if origin['source_world_size'] == 8:
                train = branch / 'train'
                train.mkdir(exist_ok=True)
                old_provenance = original.provenance_for(base)
                new_provenance = provenance(plan, original)
                best = run / 'train' / ('checkpoint-' + str(state['best_step']))
                sources = [Path(origin['source_checkpoint'])]
                if best.is_dir() and best not in sources:
                    sources.append(best)
                for source in sources:
                    migrate(source, train / source.name, old_provenance, new_provenance, original)
                checkpoint = train / Path(origin['source_checkpoint']).name
                original.write(train / 'latest.json', dict(checkpoint=str(checkpoint), **state))
                return str(checkpoint)
            return origin['source_checkpoint']
        checkpoint = trainer.rank_zero(initialize, rank)
        plan['resume_checkpoint'] = checkpoint
        if rank == 0:
            print(json.dumps(dict(resuming=checkpoint, step=state['step'], world_size=WORLD,
                                  micro_batch=micro, grad_accum=512 // WORLD // micro,
                                  target_steps=plan['training']['max_steps'])), flush=True)
        trainer.main(plan, device, rank, WORLD)
    finally:
        torch.distributed.destroy_process_group()


def install(run):
    run = Path(run).resolve()
    branch = run / 'resume_4gpu_20261104'
    branch.mkdir(exist_ok=False)
    code, shell, manifest = branch / 'runner.py', branch / 'entrypoint.sh', branch / 'manifest.json'
    shutil.copyfile(__file__, code)
    original = helper(run)
    # Reuse the already-qualified environment and scoped proxy wrapper.
    text = (run / 'resume_20261101/entrypoint.sh').read_text()
    text = text.replace(str(run / 'resume_20261101/runner.py'), str(code))
    text = text.replace(str(run / 'resume_20261101/manifest.json'), str(manifest))
    text = text.replace(str(run / 'resume_entrypoint.log'), str(branch / 'entrypoint.log'))
    shell.write_text(text)
    shell.chmod(0o755)
    original.write(manifest, dict(schema='v10.four_gpu_continuation.v1', run=str(run), branch=str(branch),
        original_plan_sha256=original.sha(run / 'bundle/plan.json'),
        files={str(p): original.sha(p) for p in (code, shell, PROXY, run / 'resume_20261101/runner.py')},
        world_size=WORLD, global_batch=512, submitted=False))
    entrypoint = run / 'resume.sh'
    shutil.copyfile(entrypoint, branch / 'original_resume_8gpu.sh')
    if not (run / 'resume_8gpu.sh').exists():
        shutil.copyfile(entrypoint, run / 'resume_8gpu.sh')
        (run / 'resume_8gpu.sh').chmod(0o755)
    quote = lambda path: shlex.quote(str(path))
    text = f'''#!/usr/bin/env bash
# Single-node four-GPU V10 continuation; --verify-only uses no GPUs.
set -euo pipefail
printf '%s  %s\\n' {original.sha(shell)} {quote(shell)} | sha256sum --check --status
printf '%s  %s\\n' {original.sha(manifest)} {quote(manifest)} | sha256sum --check --status
exec bash {quote(shell)} "$@"
'''
    temporary = entrypoint.with_suffix('.sh.tmp')
    temporary.write_text(text)
    temporary.chmod(0o755)
    temporary.replace(entrypoint)
    return entrypoint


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
    manifest = read(args.manifest)
    run, branch = Path(manifest['run']), Path(manifest['branch'])
    original = helper(run)
    if (original.sha(run / 'bundle/plan.json') != manifest['original_plan_sha256']
            or any(original.sha(path) != digest for path, digest in manifest['files'].items())):
        raise ValueError('Frozen four-GPU dependency changed')
    if args.worker:
        worker(args, run, branch)
        return
    with (run / 'recovery_launch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another V10 launch is still active; refusing concurrent continuation') from None
        plan, state, origin, _ = prepare(run, branch, args.manifest)
        from scripts.research.run_bert_mlm import data_gate
        from scripts.research.bert_wandb_resume import verify
        gate = data_gate(plan)
        try:
            online = verify(plan['wandb'], run / 'train')
        except Exception as error:
            raise RuntimeError('Online existing-run preflight failed: ' + type(error).__name__) from None
        receipt = dict(status='passed', checked_utc=datetime.now(timezone.utc).isoformat(), **origin,
            resume_step=state['step'], target_steps=plan['training']['max_steps'],
            world_size=WORLD, preferred_micro_batch=128, preferred_grad_accum=1, global_batch=512,
            requires_four_rank_profile_and_smoke=not (branch / 'qualification.json').exists(),
            data_gate=gate, wandb_preflight=online, submitted=False, new_formal_updates=0)
        original.write(branch / 'preflight.json', receipt)
        print(json.dumps(receipt), flush=True)
        if args.verify_only:
            return
        attempt = branch / 'attempts' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        attempt.mkdir(parents=True)
        original.write(attempt / 'launch.json', receipt)
        command = [str(PYTHON), '-I', '-B', '-m', 'torch.distributed.run', '--standalone',
                   '--nnodes=1', '--nproc_per_node=4', '--max_restarts=0', '--no_python',
                   str(PYTHON), '-I', '-B', '-u', str(Path(__file__).resolve()),
                   '--manifest', str(args.manifest), '--worker', '--checkpoint', origin['source_checkpoint']]
        code = subprocess.call(command)
        original.write(attempt / 'exit.json', dict(return_code=code,
            finished_utc=datetime.now(timezone.utc).isoformat(), submitted=False))
        raise SystemExit(code)


if __name__ == '__main__':
    main()
