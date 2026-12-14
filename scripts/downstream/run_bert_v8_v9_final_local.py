"""Compare final V8/V9 BERT checkpoints using the existing representation tasks.

Activate pllm then protenix_abtcr. Run this file with --run ABS --prepare,
then --run ABS. Two isolated task processes share the one local GPU; pretrained
parameters stay frozen and all task splits, seeds and head budgets are retained.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
TEMPLATE = ROOT / 'output/downstream_generation/bert_v9_step220000_repr_4gpu_20261031'
SOURCES = {
    'v8': ROOT / 'output/bert_v8_vfamily_all_relations_scratch_300k_20261027/train/checkpoint-300000',
    'v9': ROOT / 'output/bert_v9_75m_scratch_300k_20261029/train/checkpoint-300000',
}
TASKS = ('gdp_a1', 'specificity', 'abag-ridge', 'sceptr-paper',
         't1-cdr3b', 't1-others_cdr3b', 't1-cdr3ab', 't1-others_longab',
         'uptcr', 'm396', 'tcrvalid-paper')
FILES = ('model.safetensors', 'research_config.json', 'immune_config.json',
         'vocabulary.json', 'run_provenance.json', 'state.json')
LOCK = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def prepare(root):
    if (root / 'plan.json').exists():
        raise FileExistsError('Already prepared; run the existing immutable plan')
    template = read(TEMPLATE / 'plan.json')
    for section in ('code_sha256', 'data_sha256'):
        for path, digest in template[section].items():
            if sha(path) != digest:
                raise ValueError('Reference asset changed: ' + path)
    root.mkdir(parents=True, exist_ok=True)
    code = {**template['code_sha256'], str(Path(__file__).resolve()): sha(__file__)}
    models = {}
    for version, source in SOURCES.items():
        run = root / version
        checkpoint = run / 'checkpoint'
        checkpoint.mkdir(parents=True, exist_ok=False)
        receipt = read(source / 'checkpoint_receipt.json')
        assert receipt['status'] == 'complete' and receipt['step'] == 300000
        assert len(receipt['rank_parameter_sha256']) == receipt['world_size'] == 8
        assert len(set(receipt['rank_parameter_sha256'])) == 1
        for name in (*FILES, 'checkpoint_receipt.json'):
            shutil.copy2(source / name, checkpoint / name)
            if name in FILES and sha(checkpoint / name) != receipt['files'][name]:
                raise ValueError('Checkpoint file mismatch: ' + name)
        (run / 'paper').mkdir()
        (run / 'paper/data').symlink_to(TEMPLATE / 'paper/data', target_is_directory=True)
        method = f'bert_{version}_final300000'
        plan = dict(frozen_utc=now(), model=method, step=300000,
                    model_sha256=receipt['files']['model.safetensors'],
                    checkpoint=str(checkpoint), checkpoint_source=str(source),
                    tasks=list(TASKS), gpu_workers=1, generation_enabled=False,
                    paper_method=method, execution='user-authorized local A100 evaluation',
                    selection='User requested final checkpoint; no downstream checkpoint selection',
                    protocol_notes=template['protocol_notes'],
                    code_sha256=code, data_sha256=template['data_sha256'])
        write(run / 'plan.json', plan)
        models[version] = dict(run=str(run), model_sha256=plan['model_sha256'],
                               plan_sha256=sha(run / 'plan.json'))
    write(root / 'plan.json', dict(created_utc=now(), models=models, tasks=list(TASKS),
          task_order=[dict(version=v, task=t) for t in TASKS for v in SOURCES],
          gpu_count=1, concurrent_processes=2, generation=False,
          source_script=str(Path(__file__).resolve()), source_script_sha256=sha(__file__)))
    report(root)
    print('PREPARED', root, flush=True)


def verify(root, version):
    parent = read(root / 'plan.json')
    if sha(parent['source_script']) != parent['source_script_sha256']:
        raise ValueError('Local driver changed after preparation')
    run = root / version
    if sha(run / 'plan.json') != parent['models'][version]['plan_sha256']:
        raise ValueError('Per-model plan changed')
    plan = read(run / 'plan.json')
    for section in ('code_sha256', 'data_sha256'):
        for path, expected in plan[section].items():
            if sha(path) != expected:
                raise ValueError('Frozen evaluation asset changed: ' + path)
    receipt = read(run / 'checkpoint/checkpoint_receipt.json')
    for name in FILES:
        if sha(run / 'checkpoint' / name) != receipt['files'][name]:
            raise ValueError('Inference snapshot changed: ' + name)
    return run, plan


def suite_for(version):
    suite = importlib.import_module('scripts.downstream.run_v9_representation_suite')
    adapter = importlib.import_module('downstream.' + ('v8_family_eval' if version == 'v8' else 'v9_bert_eval'))
    suite.load = adapter.load
    suite.V9Backbone = adapter.BertBackbone if version == 'v8' else adapter.V9Backbone
    return suite, adapter


def check(root, version, device):
    run, plan = verify(root, version)
    suite, adapter = suite_for(version)
    result = adapter.check(run / 'checkpoint', device)
    model, identity = adapter.load(run / 'checkpoint', device)
    import pandas as pd
    from scripts.downstream import extract_tcr_paper_features as extractor
    from downstream.grammar.tcr_features import TCRRepresentationProtocol
    protocols = {name: TCRRepresentationProtocol(input_mode=name) for name in ('cdr3b', 'cdr3ab')}
    for name in ('sceptr', 'tcrvalid'):
        frame = pd.read_csv(run / 'paper/data' / name / 'inputs.csv').fillna('')
        result[name] = extractor.check_ours(suite.V9Backbone(model, identity), protocols, frame)
    result.update(checked_utc=now(), plan_sha256=sha(run / 'plan.json'))
    write(run / f'{device}_qualification.json', result)
    print('CHECK_PASSED', version, device, flush=True)


def worker(root, version, task):
    run, plan = verify(root, version)
    assert task in TASKS
    suite, adapter = suite_for(version)
    import torch
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    model, identity = adapter.load(run / 'checkpoint', 'cuda')
    assert identity['model_sha256'] == plan['model_sha256'] and identity['step'] == 300000
    out = run / task
    out.mkdir(exist_ok=True)
    suite.write(out / 'model_identity.json', identity)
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
    write(out / 'completion.json', dict(status='success', task=task, step=300000,
          model_sha256=plan['model_sha256'], plan_sha256=sha(run / 'plan.json'),
          artifacts_sha256={str(p.relative_to(run)): sha(p) for p in paths}, completed_utc=now()))


def complete(root, version, task):
    run = root / version
    path = run / task / 'completion.json'
    if not path.exists():
        return False
    data, plan = read(path), read(run / 'plan.json')
    assert data['status'] == 'success' and data['model_sha256'] == plan['model_sha256']
    assert data['plan_sha256'] == sha(run / 'plan.json')
    assert all(sha(run / p) == h for p, h in data['artifacts_sha256'].items())
    return True


def report(root):
    tasks = {}
    for version in SOURCES:
        tasks[version] = {}
        for task in TASKS:
            path = root / version / task / 'dispatch_status.json'
            tasks[version][task] = read(path) if path.exists() else dict(status='pending')
    counts = {}
    for group in tasks.values():
        for state in group.values():
            counts[state['status']] = counts.get(state['status'], 0) + 1
    write(root / 'summary.json', dict(updated_utc=now(), counts=counts, tasks=tasks))
    return counts


def launch(root, version, task):
    if complete(root, version, task):
        return True
    out = root / version / task
    out.mkdir(exist_ok=True)
    if (out / 'dispatch_status.json').exists():
        raise ValueError('Incomplete attempt requires inspection before retry: ' + str(out))
    state = dict(status='running', version=version, task=task, started_utc=now())
    write(out / 'dispatch_status.json', state)
    with LOCK:
        report(root)
    with (out / 'run.log').open('x') as stream:
        result = subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
            '--run', str(root), '--version', version, '--worker', task],
            stdout=stream, stderr=subprocess.STDOUT)
    ok = result.returncode == 0 and complete(root, version, task)
    state.update(status='success' if ok else 'failed', returncode=result.returncode, finished_utc=now())
    write(out / 'dispatch_status.json', state)
    with LOCK:
        report(root)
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
        check(root, args.version, args.check)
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
                futures = [pool.submit(launch, root, job['version'], job['task']) for job in jobs]
                success = all([f.result() for f in as_completed(futures)])
            write(root / 'COMPLETE.json', dict(status='success' if success else 'incomplete_or_failed',
                  finished_utc=now(), counts=report(root), plan_sha256=sha(root / 'plan.json')))
            if not success:
                raise SystemExit(1)


if __name__ == '__main__':
    main()
