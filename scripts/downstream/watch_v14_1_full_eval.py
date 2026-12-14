"""Run the existing paper benchmark locally on one GPU per checkpoint, one checkpoint at a time.

Activate pllm, set PYTHONPATH to the repository root and run this file with --daemon.
Each model/step retains its snapshot, plans, API attempts and benchmark results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

OUT = ROOT / 'output/downstream_generation/v14_1_all_checkpoints_20261202'
GDP_BACKLOG = OUT.parent / 'v14_1_gdpa1_20261204/backlog'
EVAL = ROOT / 'scripts/downstream/run_v14_1_paper_eval_20261201.py'
EVAL_PY = Path('/project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python')
RUNS = {
    'v14_1_bert_77m': ('bert_v14_1_77m_v11_gb1024_low_20261130', 62000),
    'v14_1_diff_77m': ('diff_v14_1_77m_v11_gb1024_low_20261130', 31000),
    'v14_1_bert_300m': ('bert_v14_1_300m_v11_gb1024_low_20261130', 11000),
}
FILES = ('model.safetensors', 'state.json', 'research_config.json', 'immune_config.json', 'vocabulary.json')
WORK_ENV = dict(USE_TF='0', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4',
                MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', HF_HUB_OFFLINE='1',
                TRANSFORMERS_OFFLINE='1', IMMUNE_SDPA_BACKEND='efficient', PYTHONPATH=str(ROOT))


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def discover():
    for role, (name, first) in RUNS.items():
        train = ROOT / 'output' / name
        for parent in ('checkpoints', 'auto_eval_snapshots'):
            for src in (train / parent).glob('checkpoint-*'):
                n = src.name.removeprefix('checkpoint-')
                if not n.isdecimal() or int(n) < first:
                    continue
                run = OUT / role / f'step-{n}'
                snap = run / 'checkpoints' / role
                if snap.is_dir():
                    continue
                tmp = snap.with_name(role + '.partial')
                if tmp.exists():
                    shutil.rmtree(tmp)
                tmp.mkdir(parents=True)
                try:
                    for fn in FILES:
                        shutil.copy2(src / fn, tmp / fn)
                    assert read(tmp / 'state.json')['step'] == int(n)
                    tmp.rename(snap)
                    print(now(), 'SNAPSHOT', role, n, flush=True)
                except FileNotFoundError:
                    # The other checkpoint directory can outlive training retention.
                    continue


def qualify(run, role):
    if (run / 'smoke_gate.json').is_file():
        return
    tmp = run / 'tmp'
    tmp.mkdir(exist_ok=True)
    with (run / 'qualification.log').open('a') as log:
        subprocess.run([str(EVAL_PY), '-B', '-u', str(EVAL), 'qualify-one', '--role', role,
                        '--run', str(run), '--source', str(run / 'checkpoints' / role)],
                       cwd=ROOT, env=dict(os.environ, **(WORK_ENV | {'TMPDIR': str(tmp)})),
                       stdout=log, stderr=subprocess.STDOUT, check=True)



def cloud_reserved(run):
    trial = run / 'single_gpu_trial'
    return (trial / 'request.json').exists() and not (trial / 'terminal.json').exists()


def evaluate_local(run, role):
    while GDP_BACKLOG.exists():
        time.sleep(30)
    with (run / 'evaluation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if cloud_reserved(run):
            print(now(), 'CLOUD_RESERVED', run, flush=True)
            return
        qualify(run, role)
    args = [str(EVAL_PY), '-Bu', str(EVAL), 'evaluate-one', '--role', role,
            '--run', str(run), '--local']
    with (run / 'local_worker.log').open('a') as log:
        subprocess.run(args, cwd=ROOT, env=dict(os.environ, **(WORK_ENV | {'TMPDIR': str(run / 'tmp')})),
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def supervise(daemon, lock):
    worker = None
    current = None
    while True:
        try:
            if worker is not None and worker.poll() is not None:
                code = worker.returncode
                if (code or not (current / 'complete.json').exists()) and not cloud_reserved(current):
                    write(current / 'local_failure.json', dict(utc=now(), code=code, retry_after=time.time()+1800))
                print(now(), 'LOCAL_EXIT', current, code, flush=True)
                worker = current = None
            discover()
            runs = [run for role in RUNS for run in (OUT / role).glob('step-*')
                    if (run / 'checkpoints' / role).is_dir()]
            ready = []
            rows = {}
            for run in runs:
                role = run.parent.name
                if (run / 'complete.json').exists():
                    state = 'COMPLETE'
                elif current == run:
                    state = 'LOCAL_RUNNING'
                elif cloud_reserved(run):
                    state = 'CLOUD_RESERVED'
                elif (run / 'local_failure.json').exists() and read(run/'local_failure.json')['retry_after'] > time.time():
                    state = 'LOCAL_RETRY_WAIT'
                else:
                    state = 'LOCAL_QUEUED'
                    ready.append(run)
                rows[str(run.relative_to(OUT))] = dict(state=state)
            if worker is None and ready:
                # Finish old snapshots before newer arrivals can displace them.
                def frozen_time(run):
                    return (run/'checkpoints'/run.parent.name).stat().st_mtime
                run = min(ready, key=lambda item: (frozen_time(item),str(item)))
                with (run / 'local_worker.log').open('a') as log:
                    worker = subprocess.Popen([sys.executable, '-Bu', __file__, '--local-run', str(run)],
                                              stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                              pass_fds=(lock.fileno(),))
                current = run
                rows[str(run.relative_to(OUT))] = dict(state='LOCAL_RUNNING', pid=worker.pid)
                print(now(), 'LOCAL_START', run, worker.pid, flush=True)
            write(OUT / 'status.json', dict(checked_utc=now(), backend='local', max_workers=1, checkpoints=rows))
        except Exception as exc:
            print(now(), type(exc).__name__, str(exc), flush=True)
            if not daemon:
                raise
        if not daemon and worker is None:
            break
        time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--daemon', action='store_true')
    parser.add_argument('--local-run', type=Path)
    args = parser.parse_args()
    if args.local_run:
        evaluate_local(args.local_run, args.local_run.parent.name)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / 'watcher.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(0)
            supervise(args.daemon, lock)
