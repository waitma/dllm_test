"""Queue the pure V14.2 lines' 1,000-step paper evaluations on the local GPU.

Activate pllm and run this file with --watch. The watcher retains weight-only
snapshots while a separate process runs the suite in the evaluation environment.
"""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.downstream import run_v13_v14_paper_eval as suite
from scripts.downstream import watch_v14_1_full_eval as runtime
from scripts.downstream import watch_v14_1_gdpa1 as gdpa1

OUT = ROOT / 'output/downstream_generation/v14_2_every1000'
ROLES = ('v14_2_bert_77m', 'v14_2_diff_77m')
INTERVAL = 1000


def freeze_snapshot(source, target, step):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.snapshot-', dir=target.parent) as tmp:
        staging = Path(tmp) / 'checkpoint'
        staging.mkdir()
        try:
            for name in runtime.FILES:
                os.link(source / name, staging / name)
        except FileNotFoundError:
            # A retention pass may remove a source while it is being captured.
            return
        if suite.read(staging / 'state.json')['step'] != step:
            raise ValueError(f'Checkpoint step mismatch in {source}')
        staging.rename(target)


def discover(role):
    train = ROOT / 'output' / gdpa1.RUNS[role]
    published = train / 'auto_eval_snapshots'
    snapshots = OUT / role / 'checkpoints'
    roots = (train / 'checkpoints', published, gdpa1.OUT / 'snapshots' / role)
    for root in roots:
        for source in root.glob('checkpoint-*'):
            number = source.name.removeprefix('checkpoint-')
            if not number.isdecimal():
                continue
            step = int(number)
            target = snapshots / source.name
            if step > 0 and step % INTERVAL == 0 and not target.is_dir():
                freeze_snapshot(source, target, step)

    available = {int(path.name.removeprefix('checkpoint-')): path
                 for path in snapshots.glob('checkpoint-*')}
    latest = train / 'latest_checkpoint.json'
    last_step = suite.read(latest)['step'] if latest.is_file() else 0
    missing = sorted(set(range(INTERVAL, last_step + 1, INTERVAL)) - available.keys())
    return available, missing


def matches(receipt, step, digest):
    return receipt.is_file() and (
        (record := suite.read(receipt))['step'] == step and record['model_sha256'] == digest
    )


def evaluate(role, checkpoint):
    step = int(checkpoint.name.removeprefix('checkpoint-'))
    run = OUT / role / f'step-{step}'
    digest = suite.sha(checkpoint / 'model.safetensors')
    if matches(run / 'complete.json', step, digest):
        return

    identity = dict(step=step, model_sha256=digest,
                    architecture_version='V14_2_BERT' if role == ROLES[0] else 'V14_2_DIFF')
    representation = run / 'repr'
    plan = representation / 'plan.json'
    if not plan.is_file():
        suite._prepare_repr_dir(representation, checkpoint, identity, f'{role}_{step}_clean')
    if not matches(plan, step, digest):
        raise ValueError(f'Representation plan does not match {checkpoint}')

    pending = []
    for task in suite.REPR_TASKS:
        folder = representation / task
        receipt = folder / 'completion.json'
        if matches(receipt, step, digest) and suite.read(receipt)['status'] == 'success':
            continue
        if folder.is_dir():
            folder.rename(representation / f'interrupted_{task}_{time.time_ns()}')
        pending.append(task)
    if pending:
        suite._run_repr_suite(representation, tasks=pending)
    if not gdpa1.verified(representation, step, checkpoint):
        raise ValueError(f'GDPa1 verification failed for {checkpoint}')

    nbbench = run / 'nbbench'
    if not (nbbench / 'antigens/COMPLETE.json').is_file():
        suite._prepare_nb_dir(nbbench, checkpoint, identity)
    nb_plan = suite.read(nbbench / 'plan.json')
    if nb_plan['checkpoints'][str(step)]['model_sha256'] != digest:
        raise ValueError(f'NbBench plan does not match {checkpoint}')
    suite._run_nbbench(nbbench, resume_seeds=True)
    receipt = suite.read(nbbench / 'FINAL_VERIFIED.json')
    if (receipt['status'], receipt['step'], receipt['endpoints']) != ('passed', step, len(suite.NB_TASKS)):
        raise ValueError(f'NbBench verification failed for {checkpoint}')
    if not (representation / 'abag-ridge/fixed_ab_metrics.json').is_file():
        raise ValueError(f'Fixed-antibody CoV-UniBind result missing for {checkpoint}')
    suite.write(run / 'complete.json', dict(step=step, model_sha256=digest,
                representation_tasks=len(suite.REPR_TASKS), nbbench_endpoints=len(suite.NB_TASKS),
                fixed_ab=True, completed_utc=suite.now()))


def watch(lock):
    worker = active = None
    while True:
        if worker is not None and worker.poll() is not None:
            run = OUT / active[0] / f'step-{active[1]}'
            if worker.returncode or not (run / 'complete.json').is_file():
                suite.write(run / 'retry.json', dict(after=time.time() + 300, code=worker.returncode))
            worker = active = None

        status = {}
        ready = []
        for role in ROLES:
            available, missing = discover(role)
            pending = []
            complete = []
            for step, checkpoint in available.items():
                run = OUT / role / f'step-{step}'
                if (run / 'complete.json').is_file():
                    complete.append(step)
                    continue
                pending.append(step)
                retry = run / 'retry.json'
                if not retry.is_file() or suite.read(retry)['after'] <= time.time():
                    ready.append((step, role, checkpoint))
            status[role] = dict(pending=sorted(pending), complete=sorted(complete),
                                missing_checkpoint=missing)
        if worker is None and ready:
            step, role, checkpoint = min(ready, key=lambda item: item[2].stat().st_mtime)
            run = OUT / role / f'step-{step}'
            tmp = run / 'tmp'
            tmp.mkdir(parents=True, exist_ok=True)
            with (run / 'worker.log').open('a') as log:
                worker = subprocess.Popen(
                    [str(runtime.EVAL_PY), '-Bu', __file__, '--score', role, str(checkpoint)],
                    env=os.environ | runtime.WORK_ENV | {'TMPDIR': str(tmp)},
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),))
            active = (role, step)
        suite.write(OUT / 'status.json', dict(utc=suite.now(), interval=INTERVAL,
                    active=active, roles=status))
        time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--watch', action='store_true')
    mode.add_argument('--score', nargs=2, metavar=('ROLE', 'CHECKPOINT'))
    args = parser.parse_args()
    if args.score:
        role, checkpoint = args.score
        if role not in ROLES:
            parser.error(f'Unknown role: {role}')
        checkpoint = Path(checkpoint)
        run = OUT / role / checkpoint.name.replace('checkpoint-', 'step-', 1)
        run.mkdir(parents=True, exist_ok=True)
        with (run / 'evaluation.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f'Evaluation already running for {role} {checkpoint.name}', file=sys.stderr)
                sys.exit(75)
            evaluate(role, checkpoint)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / 'watch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            watch(lock)
