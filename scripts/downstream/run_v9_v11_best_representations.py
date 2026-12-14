"""Evaluate the fixed V9/71868 and V11 A5/63800 development-best checkpoints.

Activate pllm; run with protenix_abtcr Python and --run ABS --prepare, then
--run ABS. The prepared entrypoint runs two isolated workers on one GPU and
retains the existing eleven tasks, splits, seeds, readouts and head budgets.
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

SOURCES = {
    'v9': ROOT / 'output/bert_v9_75m_scratch_300k_20261029/train/checkpoint-71868',
    'v11': ROOT / 'output/v11_a5_75m_300k_20261105/train/checkpoint-63800',
}
STEPS = {'v9': 71868, 'v11': 63800}
TEMPLATE = shared.TEMPLATE
TASKS = shared.TASKS
LOCK = threading.Lock()
read, sha, write, now = shared.read, shared.sha, shared.write, shared.now
shared.SOURCES = SOURCES


def suite_for(version):
    suite = importlib.import_module('scripts.downstream.run_v9_representation_suite')
    name = 'v9_bert_eval' if version == 'v9' else 'v11_a5_best_eval'
    adapter = importlib.import_module('downstream.' + name)
    suite.load = adapter.load
    suite.V9Backbone = adapter.V9Backbone if version == 'v9' else adapter.V11Backbone
    return suite, adapter


shared.suite_for = suite_for


def prepare(root):
    if (root / 'plan.json').exists():
        raise FileExistsError('Already prepared; retain the immutable plan')
    template = read(TEMPLATE / 'plan.json')
    for section in ('code_sha256', 'data_sha256'):
        for path, digest in template[section].items():
            if sha(path) != digest:
                raise ValueError('Reference asset changed: ' + path)
    root.mkdir(parents=True, exist_ok=True)
    code = {**template['code_sha256']}
    for path in (Path(__file__).resolve(), Path(shared.__file__),
                 ROOT / 'scripts/downstream/run_v9_v11_best_representations.py',
                 ROOT / 'scripts/downstream/report_v9_v11_best_representations.py',
                 ROOT / 'scripts/downstream/report_v10_representation_local.py',
                 ROOT / 'scripts/downstream/report_bert_v8_v9_final_local.py',
                 ROOT / 'scripts/downstream/verify_tcr_paper_results.py',
                 ROOT / 'downstream/v9_bert_eval.py', ROOT / 'downstream/v11_a5_best_eval.py',
                 SOURCES['v11'].parent.parent / 'load_model.py',
                 root / 'report.py', root / 'entrypoint.sh'):
        code[str(path)] = sha(path)
    models = {}
    for version, source in SOURCES.items():
        receipt = read(source / 'checkpoint_receipt.json')
        state = read(source / 'state.json')
        assert receipt['status'] == 'complete' and receipt['step'] == STEPS[version]
        assert len(receipt['rank_parameter_sha256']) == receipt['world_size'] == 8
        assert len(set(receipt['rank_parameter_sha256'])) == 1
        assert state['step'] == state['best_step'] == STEPS[version]
        run = root / version
        checkpoint = run / 'checkpoint'
        checkpoint.mkdir(parents=True, exist_ok=False)
        for name in (*receipt['files'], 'checkpoint_receipt.json'):
            shutil.copy2(source / name, checkpoint / name)
            if name in receipt['files'] and sha(checkpoint / name) != receipt['files'][name]:
                raise ValueError('Checkpoint file mismatch: ' + version + '/' + name)
        (run / 'paper').mkdir()
        (run / 'paper/data').symlink_to(TEMPLATE / 'paper/data', target_is_directory=True)
        method = f'bert_{version}_development_best{STEPS[version]}'
        notes = list(template['protocol_notes'])
        if version == 'v11':
            notes += ['V11 A5 dedicated schema and loader; all eight attention layers global and bidirectional.',
                      'V8 R2 pretraining data; no V9 benchmark-clean or NbBench held-out certification.']
        plan = dict(frozen_utc=now(), model=method, step=STEPS[version],
            model_sha256=receipt['files']['model.safetensors'], checkpoint=str(checkpoint),
            checkpoint_source=str(source), tasks=list(TASKS), gpu_workers=1,
            generation_enabled=False, paper_method=method,
            execution='single A100; two isolated task processes total; 15 percent memory cap each',
            selection='Fixed training-development-probe best before downstream evaluation; not benchmark-selected',
            selection_metric='mean TCR-papers and TRAIT development-probe AUROC',
            selection_score=state['best_score'], protocol_notes=notes,
            code_sha256=code, data_sha256=template['data_sha256'])
        write(run / 'plan.json', plan)
        models[version] = dict(run=str(run), model_sha256=plan['model_sha256'],
                               plan_sha256=sha(run / 'plan.json'))
    write(root / 'plan.json', dict(created_utc=now(), models=models, tasks=list(TASKS),
        task_order=[dict(version=v, task=t) for t in TASKS for v in SOURCES], gpu_count=1,
        concurrent_processes=2, generation=False, source_script=str(Path(__file__).resolve()),
        source_script_sha256=sha(__file__)))
    shared.report(root)
    print('PREPARED', root, flush=True)


def worker(root, version, task):
    run, plan = shared.verify(root, version)
    suite, adapter = suite_for(version)
    import torch
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(.15)
    model, identity = adapter.load(run / 'checkpoint', 'cuda')
    assert identity['model_sha256'] == plan['model_sha256'] and identity['step'] == STEPS[version]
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
    write(out / 'completion.json', dict(status='success', task=task, step=STEPS[version],
        model_sha256=plan['model_sha256'], plan_sha256=sha(run / 'plan.json'),
        artifacts_sha256={str(p.relative_to(run)): sha(p) for p in paths}, completed_utc=now()))


def launch(root, version, task):
    if shared.complete(root, version, task):
        return True
    out = root / version / task
    out.mkdir(exist_ok=True)
    if (out / 'dispatch_status.json').exists():
        raise ValueError('Inspect and archive incomplete attempt before retry: ' + str(out))
    state = dict(status='running', version=version, task=task, started_utc=now())
    write(out / 'dispatch_status.json', state)
    with LOCK:
        shared.report(root)
    with (out / 'run.log').open('x') as stream:
        result = subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
            '--run', str(root), '--version', version, '--worker', task],
            stdout=stream, stderr=subprocess.STDOUT)
    ok = result.returncode == 0 and shared.complete(root, version, task)
    state.update(status='success' if ok else 'failed', returncode=result.returncode, finished_utc=now())
    write(out / 'dispatch_status.json', state)
    with LOCK:
        shared.report(root)
    print(now(), version, task, state['status'], flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--version', choices=tuple(SOURCES))
    parser.add_argument('--check', choices=('cpu', 'cuda'))
    parser.add_argument('--worker', choices=TASKS)
    args = parser.parse_args()
    root = args.run.resolve()
    if args.prepare:
        prepare(root)
    elif args.check:
        shared.check(root, args.version, args.check)
    elif args.worker:
        worker(root, args.version, args.worker)
    else:
        with (root / 'driver.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            write(root / 'launch_receipt.json', dict(started_utc=now(), pid=os.getpid(),
                gpu_count=1, concurrent_processes=2, plan_sha256=sha(root / 'plan.json')))
            for version in SOURCES:
                for device in ('cpu', 'cuda'):
                    gate = root / version / f'{device}_qualification.json'
                    if gate.exists() and read(gate).get('plan_sha256') == sha(root / version / 'plan.json'):
                        continue
                    with (root / version / f'{device}_qualification.log').open('a') as stream:
                        subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                            '--run', str(root), '--version', version, '--check', device],
                            stdout=stream, stderr=subprocess.STDOUT, check=True)
            jobs = read(root / 'plan.json')['task_order']
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(launch, root, j['version'], j['task']) for j in jobs]
                success = all([f.result() for f in as_completed(futures)])
            write(root / 'COMPLETE.json', dict(status='success' if success else 'incomplete_or_failed',
                finished_utc=now(), counts=shared.report(root), plan_sha256=sha(root / 'plan.json')))
            if not success:
                raise SystemExit(1)


if __name__ == '__main__':
    main()
