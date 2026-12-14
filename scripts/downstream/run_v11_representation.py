"""Run every established representation task for the fixed V11 A5 step300000 model.

Activate pllm; use protenix_abtcr/bin/python -B THIS_FILE --run ABS --prepare,
then the same command without --prepare. One local GPU runs two isolated task
processes, retaining every original split, head budget, seed and scorer.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_bert_v8_v9_final_local as shared

SOURCE = ROOT / 'output/v11_a5_75m_300k_20261105/train/checkpoint-300000'
TEMPLATE = ROOT / 'output/downstream_generation/bert_v9_step220000_repr_4gpu_20261031'
VERSION = 'v11'
STEP = 300000
TASKS = shared.TASKS
LOCK = threading.Lock()
read, sha, write, now = shared.read, shared.sha, shared.write, shared.now
shared.SOURCES = {VERSION: SOURCE}


def suite_for(version):
    assert version == VERSION
    suite = importlib.import_module('scripts.downstream.run_v9_representation_suite')
    adapter = importlib.import_module('downstream.v11_a5_eval')
    suite.load, suite.V9Backbone = adapter.load, adapter.V11Backbone
    return suite, adapter


shared.suite_for = suite_for


def prepare(root):
    if (root / 'plan.json').exists():
        raise FileExistsError('Already prepared; use the existing immutable plan')
    template = read(TEMPLATE / 'plan.json')
    for section in ('code_sha256', 'data_sha256'):
        for path, digest in template[section].items():
            if sha(path) != digest:
                raise ValueError('Reference asset changed: ' + path)
    root.mkdir(parents=True, exist_ok=True)
    run = root / VERSION
    checkpoint = run / 'checkpoint'
    checkpoint.mkdir(parents=True, exist_ok=False)
    receipt = read(SOURCE / 'checkpoint_receipt.json')
    assert receipt['status'] == 'complete' and receipt['step'] == STEP
    for name in (*receipt['files'], 'checkpoint_receipt.json'):
        shutil.copy2(SOURCE / name, checkpoint / name)
        if name in receipt['files']:
            assert sha(checkpoint / name) == receipt['files'][name]
    (run / 'paper').mkdir()
    (run / 'paper/data').symlink_to(TEMPLATE / 'paper/data', target_is_directory=True)
    code = {**template['code_sha256'],
            str(Path(__file__).resolve()): sha(__file__),
            str(ROOT / 'downstream/v11_a5_eval.py'): sha(ROOT / 'downstream/v11_a5_eval.py'),
            str(SOURCE.parent.parent / 'load_model.py'): sha(SOURCE.parent.parent / 'load_model.py'),
            str(Path(__file__).with_name('report.py')): sha(Path(__file__).with_name('report.py')),
            str(Path(__file__).with_name('entrypoint.sh')): sha(Path(__file__).with_name('entrypoint.sh')),
            str(Path(shared.__file__)): sha(shared.__file__)}
    plan = dict(frozen_utc=now(), model='bert_v11_a5_step300000', step=STEP,
        model_sha256=receipt['files']['model.safetensors'],
        checkpoint=str(checkpoint), checkpoint_source=str(SOURCE), tasks=list(TASKS),
        gpu_workers=1, generation_enabled=False, paper_method='bert_v11_a5_step300000',
        execution='single A100; two isolated task processes; 15 percent GPU memory cap each',
        selection='User-specified V11 A5 checkpoint300000 fixed before downstream evaluation',
        protocol_notes=[*template['protocol_notes'],
            'V11 A5 dedicated schema and loader; all eight attention layers global and bidirectional.',
            'V8 R2 pretraining data; no V9 benchmark-clean or NbBench held-out certification.',
            'V8/V9 300000 references retain their own training data and protocol limitations.'], code_sha256=code,
        data_sha256=template['data_sha256'])
    write(run / 'plan.json', plan)
    write(root / 'plan.json', dict(created_utc=now(),
        models={VERSION: dict(run=str(run), model_sha256=plan['model_sha256'],
                              plan_sha256=sha(run / 'plan.json'))},
        tasks=list(TASKS), task_order=[dict(version=VERSION, task=t) for t in TASKS],
        gpu_count=1, concurrent_processes=2, generation=False,
        source_script=str(Path(__file__).resolve()), source_script_sha256=sha(__file__)))
    shared.report(root)
    print('PREPARED', root, flush=True)


def worker(root, task):
    run, plan = shared.verify(root, VERSION)
    assert task in TASKS
    suite, adapter = suite_for(VERSION)
    import torch
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(.15)
    model, identity = adapter.load(run / 'checkpoint', 'cuda')
    assert identity['model_sha256'] == plan['model_sha256'] and identity['step'] == STEP
    out = run / task
    out.mkdir(exist_ok=True)
    write(out / 'model_identity.json', identity)
    if task in suite.CORE_TASKS:
        suite.core(run, task, model, identity)
    elif task.endswith('-paper'):
        suite.paper(run, task, model, identity)
    elif task == 'abag-ridge':
        with torch.inference_mode():
            suite.abag(run, task, model, identity)
    assert not any(p.requires_grad for p in model.parameters())
    paths = [p for p in out.rglob('*') if p.is_file() and p.suffix in ('.json', '.jsonl', '.csv')
             and p.name not in ('dispatch_status.json', 'completion.json')]
    assert list(out.rglob('metrics.json'))
    write(out / 'completion.json', dict(status='success', task=task, step=STEP,
        model_sha256=plan['model_sha256'], plan_sha256=sha(run / 'plan.json'),
        artifacts_sha256={str(p.relative_to(run)): sha(p) for p in paths}, completed_utc=now()))


def launch(root, task):
    if shared.complete(root, VERSION, task):
        return True
    out = root / VERSION / task
    out.mkdir(exist_ok=True)
    if (out / 'dispatch_status.json').exists():
        raise ValueError('Inspect and archive the incomplete attempt before retry: ' + str(out))
    state = dict(status='running', version=VERSION, task=task, started_utc=now())
    write(out / 'dispatch_status.json', state)
    with LOCK:
        shared.report(root)
    with (out / 'run.log').open('x') as stream:
        result = subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
            '--run', str(root), '--worker', task], stdout=stream, stderr=subprocess.STDOUT)
    ok = result.returncode == 0 and shared.complete(root, VERSION, task)
    state.update(status='success' if ok else 'failed', returncode=result.returncode, finished_utc=now())
    write(out / 'dispatch_status.json', state)
    with LOCK:
        shared.report(root)
    print(now(), task, state['status'], flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--check', choices=('cpu', 'cuda'))
    parser.add_argument('--worker', choices=TASKS)
    args = parser.parse_args()
    root = args.run.resolve()
    if args.prepare:
        prepare(root)
    elif args.check:
        shared.check(root, VERSION, args.check)
    elif args.worker:
        worker(root, args.worker)
    else:
        with (root / 'driver.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            write(root / 'launch_receipt.json', dict(started_utc=now(), pid=os.getpid(),
                gpu_count=1, concurrent_processes=2, plan_sha256=sha(root / 'plan.json')))
            for device in ('cpu', 'cuda'):
                gate = root / VERSION / f'{device}_qualification.json'
                if gate.exists() and read(gate).get('plan_sha256') == sha(root / VERSION / 'plan.json'):
                    continue
                with (root / VERSION / f'{device}_qualification.log').open('a') as stream:
                    subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                        '--run', str(root), '--check', device],
                        stdout=stream, stderr=subprocess.STDOUT, check=True)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(launch, root, task) for task in TASKS]
                success = all([future.result() for future in as_completed(futures)])
            write(root / 'COMPLETE.json', dict(status='success' if success else 'incomplete_or_failed',
                finished_utc=now(), counts=shared.report(root), plan_sha256=sha(root / 'plan.json')))
            if not success:
                raise SystemExit(1)


if __name__ == '__main__':
    main()
