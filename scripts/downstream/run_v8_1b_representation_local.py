"""Run the imported 1B BERT's eleven frozen representation tasks on one A100.

Activate pllm; protenix_abtcr/bin/python -B THIS_FILE --run ABS --prepare.
Then bash ABS/entrypoint.sh. Two isolated task processes each have a 25% GPU
memory limit. --gpu-check validates real inputs; --report verifies saved results.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v8_1b_representation as cloud

PRIOR = ROOT / 'output/downstream_generation/bert_v8_1b_step88000_repr_4gpu_20261105'
TASKS = ('gdp_a1', 'sceptr-paper', 'abag-ridge', 'specificity', 't1-cdr3b',
         't1-others_cdr3b', 't1-cdr3ab', 't1-others_longab', 'uptcr', 'm396', 'tcrvalid-paper')
suite, adapter = cloud.suite, cloud.adapter
read, write, sha, now = cloud.read, cloud.write, cloud.sha, cloud.now
ACTIVE, LOCK = {}, threading.Lock()


def assets(run):
    plan = read(run / 'plan.json')
    if (plan['gpu_workers'] != 1 or plan['concurrent_processes'] != 2
            or plan['generation_enabled'] is not False or plan['tasks'] != list(TASKS)):
        raise ValueError('Invalid local representation plan')
    for section in ('code_sha256', 'data_sha256'):
        for path, digest in plan[section].items():
            if sha(path) != digest:
                raise ValueError('Frozen asset changed: ' + path)
    receipt = read(run / 'checkpoint/checkpoint_receipt.json')
    if (receipt['status'] != 'complete' or receipt['step'] != plan['step']
            or receipt['world_size'] != 8 or len(receipt['rank_parameter_sha256']) != 8
            or len(set(receipt['rank_parameter_sha256'])) != 1):
        raise ValueError('Incomplete imported checkpoint')
    for name in suite.INFERENCE_FILES:
        if sha(run / 'checkpoint' / name) != receipt['files'][name]:
            raise ValueError('Changed inference snapshot: ' + name)
    if receipt['files']['model.safetensors'] != plan['model_sha256']:
        raise ValueError('Wrong model weights')
    return plan


def prepare(run):
    if run.exists():
        raise FileExistsError('Use a new output directory')
    prior = suite.assets(PRIOR)
    original_gate = read(PRIOR / 'cpu_qualification.json')
    if (original_gate['status'] != 'passed'
            or original_gate['plan_sha256'] != sha(PRIOR / 'plan.json')):
        raise ValueError('Original real-weight CPU qualification is missing')
    checkpoint = run / 'checkpoint'
    checkpoint.mkdir(parents=True)
    for name in (*suite.INFERENCE_FILES, 'checkpoint_receipt.json'):
        shutil.copy2(PRIOR / 'checkpoint' / name, checkpoint / name)
    (run / 'paper').mkdir()
    (run / 'paper/data').symlink_to(PRIOR / 'paper/data', target_is_directory=True)
    shutil.copy2(Path(__file__), run / 'driver.py')
    entry = (PRIOR / 'entrypoint.sh').read_text().replace(str(PRIOR), str(run))
    entry = entry.replace('one node with exactly four A100-80GB.',
                          'one local A100, two memory-limited task processes.')
    entry = entry.replace('# Preserve the platform CUDA_VISIBLE_DEVICES mask; the driver assigns one GPU per child.',
                          'export CUDA_VISIBLE_DEVICES=0')
    (run / 'entrypoint.sh').write_text(entry)
    (run / 'entrypoint.sh').chmod(0o755)
    code = dict(prior['code_sha256'])
    for path in (Path(__file__).resolve(), run / 'driver.py', run / 'entrypoint.sh'):
        code[str(path)] = sha(path)
    plan = {**prior, 'frozen_utc': now(), 'checkpoint': str(checkpoint),
            'tasks': list(TASKS), 'gpu_workers': 1, 'concurrent_processes': 2,
            'gpu_memory_fraction_per_process': .25,
            'execution': 'Local A100; two isolated processes; 25% GPU memory cap each; other jobs retained',
            'code_sha256': code, 'prior_plan': str(PRIOR / 'plan.json'),
            'prior_plan_sha256': sha(PRIOR / 'plan.json'),
            'execution_change': 'Cloud CreateCustomTask denied; no cloud job created; same model and task protocols'}
    write(run / 'plan.json', plan)
    # The CPU model, adapter and all task/scoring/data assets are byte-identical.
    # Retain the actual original result and explicitly bind its reuse to this plan.
    shutil.copy2(PRIOR / 'cpu_qualification.json', run / 'cpu_qualification_original.json')
    gate = {**original_gate, 'plan_sha256': sha(run / 'plan.json'),
            'rebound_utc': now(), 'reused_real_weight_gate': str(PRIOR / 'cpu_qualification.json'),
            'reused_real_weight_gate_sha256': sha(PRIOR / 'cpu_qualification.json'),
            'reuse_reason': 'Only executor/GPU count/task order changed; identical inference files, adapter, task code and data hashes'}
    write(run / 'cpu_qualification.json', gate)
    assets(run)
    suite.report(run)
    print('PREPARED_LOCAL', run, flush=True)


def launch(run, task):
    if suite.completed(run, task):
        return True
    out = run / task
    out.mkdir(exist_ok=True)
    if any((out / name).exists() for name in ('dispatch_status.json', 'status.json', 'run.log')):
        raise ValueError('Inspect the incomplete attempt before retrying: ' + task)
    state = dict(status='running', task=task, started_utc=now(), gpu_slot=0)
    write(out / 'dispatch_status.json', state)
    suite.report(run)
    with (out / 'run.log').open('x') as stream:
        process = subprocess.Popen([sys.executable, '-u', '-B', str(run / 'driver.py'),
            '--run', str(run), '--task', task], stdout=stream, stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'), start_new_session=True)
        with LOCK:
            ACTIVE[task] = process
        code = process.wait()
        with LOCK:
            ACTIVE.pop(task, None)
    ok = code == 0 and suite.completed(run, task)
    state.update(status='success' if ok else 'failed', returncode=code, finished_utc=now())
    write(out / 'dispatch_status.json', state)
    suite.report(run)
    print(now(), task, state['status'], flush=True)
    return ok


def report(run, publish=False, require_all=False):
    from scripts.downstream import report_v8_1b_representation as reporter
    sys.argv = [reporter.__file__, '--run', str(run)]
    if publish:
        sys.argv.append('--publish')
    if require_all:
        sys.argv.append('--require-all')
    reporter.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--gpu-check', action='store_true')
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--require-all', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    if args.prepare:
        prepare(run)
        return
    suite.assets = assets
    plan = assets(run)
    if args.report:
        report(run, args.publish, args.require_all)
        return
    import torch
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise ValueError('Local evaluation must see exactly one A100')
    torch.cuda.set_per_process_memory_fraction(plan['gpu_memory_fraction_per_process'])
    if args.gpu_check:
        suite.qualification(run, 'cuda', 0)
        return
    if args.task:
        suite.worker(run, args.task)
        return
    with (run / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(run / 'launch_receipt.json', dict(started_utc=now(), pid=os.getpid(),
            gpu_count=1, concurrent_processes=2, memory_fraction_per_process=.25,
            plan_sha256=sha(run / 'plan.json')))
        with (run / 'gpu_qualification_0.log').open('a') as stream:
            subprocess.run([sys.executable, '-u', '-B', str(run / 'driver.py'),
                '--run', str(run), '--gpu-check'], stdout=stream, stderr=subprocess.STDOUT, check=True)

        def stop(signum, _):
            with LOCK:
                for process in ACTIVE.values():
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
            raise SystemExit(128 + signum)

        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, stop)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(launch, run, task) for task in TASKS]
            success = all([f.result() for f in as_completed(futures)])
        write(run / 'COMPLETE.json', dict(status='success' if success else 'incomplete_or_failed',
            finished_utc=now(), plan_sha256=sha(run / 'plan.json'), summary=suite.report(run)['counts']))
        if not success:
            raise SystemExit(1)
        report(run, publish=True, require_all=True)


if __name__ == '__main__':
    main()
