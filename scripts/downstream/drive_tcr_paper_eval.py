"""Run the frozen TCR paper evaluation on a GPU worker or CPU coordinator.

Activate pllm/protenix_abtcr; python -B SCRIPT --run ABS --role gpu|cpu|cpu-features.
The GPU worker only extracts features. The persistent CPU coordinator scores
completed caches and publishes verified outputs, without occupying a GPU.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from downstream.benchmark.tcr_paper.protocols import sha, write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def preflight(run):
    plan = json.loads((run / 'plan.json').read_text())
    for name, expected in plan['files_sha256'].items():
        if sha(name) != expected:
            raise ValueError('Frozen file changed: ' + name)
    status = json.loads((run / 'status.json').read_text())
    if status['models'] != plan['models']:
        raise ValueError('Model selection changed')
    return plan


def command(script, *args):
    subprocess.run([sys.executable, '-u', '-B', str(ROOT / 'scripts/downstream' / script),
                    *map(str, args)], check=True)


def extract(run, plan, device):
    import torch
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA worker required')
    state = {'status': 'running', 'started_utc': now(),
             'device': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}
    try:
        for task in ('sceptr', 'tcrvalid'):
            for model in plan['models']:
                state.update(model=model, task=task, updated_utc=now())
                write_json(run / 'feature_worker_status.json', state)
                command('extract_tcr_paper_features.py', '--run', run, '--model', model,
                        '--task', task, '--device', device, '--batch-size', '64')
        state.update(status='success', completed_utc=now())
    except BaseException as error:
        state.update(status='failed', error=repr(error), completed_utc=now())
        raise
    finally:
        write_json(run / 'feature_worker_status.json', state)


def update_platform(run):
    """Record the real platform state and remove only this job after termination."""
    receipt_file = run / 'submission.json'
    if not receipt_file.exists():
        return None
    receipt = json.loads(receipt_file.read_text())
    if not receipt.get('task_id'):
        return None
    result = subprocess.run(['/root/.volc/bin/volc', 'ml_task', 'get', '-i', receipt['task_id'],
                             '-o', 'json'], capture_output=True, text=True, timeout=45)
    if result.returncode:
        return None
    try:
        payload = json.loads(result.stdout)
    except ValueError:
        return None
    write_json(run / 'platform_status.json', {'observed_utc': now(), 'response': payload})
    # CLI versions expose either TaskStatus or Status, possibly in a Task object.
    obj = payload.get('Task', payload.get('Result', payload))
    status = obj.get('Status', obj.get('TaskStatus')) if isinstance(obj, dict) else None
    if status in ('Success', 'Succeeded', 'Failed', 'Killed'):
        import fcntl
        with (run / 'process_update.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = ROOT / 'PROJECT_PROCESS.md'
            content = path.read_text()
            section = content.find('## Active Volc Training Tasks')
            end = content.find('\n## ', section + 4)
            active = content[section:end if end >= 0 else len(content)]
            cleaned = '\n'.join(line for line in active.split('\n')
                                if not (line.startswith('|') and receipt['task_id'] in line))
            if cleaned != active:
                content = content.replace(active, cleaned, 1)
                content += f'\n\n## 2026-10-29 TCR paper GPU evaluation terminal\n\n{now()} `{receipt["task_id"]}` platform status `{status}`; removed its Active row. CPU scoring/publication remains independently tracked in the run status.\n'
                path.write_text(content)
    return status


def cpu(run, plan):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    pending = [(task, model) for task in ('sceptr', 'tcrvalid') for model in plan['models']]
    state = json.loads((run / 'status.json').read_text())
    state.update(phase='frozen_embedding_extraction_and_scoring', status='running')
    write_json(run / 'status.json', state)
    last_platform = 0
    try:
        command('verify_tcr_paper_results.py', '--run', run)
        command('publish_tcr_paper_results.py', '--run', run)
        while pending:
            available = next(((task, model) for task, model in pending
                              if (run / 'features' / model / task / 'manifest.json').exists()), None)
            if available:
                task, model = available
                result = run / 'results' / model / task / ('metrics.json' if task == 'sceptr' else 'manifest.json')
                if not result.exists():
                    state.update(current_scoring={'task': task, 'model': model}, updated_utc=now())
                    write_json(run / 'status.json', state)
                    command('run_tcr_paper_scores.py', '--run', run, '--task', task, '--method', model)
                command('verify_tcr_paper_results.py', '--run', run)
                command('publish_tcr_paper_results.py', '--run', run)
                pending.remove(available)
                state.update(completed=[{'task': t, 'model': m} for t in ('sceptr', 'tcrvalid')
                                        for m in plan['models'] if (t, m) not in pending],
                             new_model_scores=True, updated_utc=now())
                write_json(run / 'status.json', state)
                continue
            if time.monotonic() - last_platform > 180:
                platform = update_platform(run)
                last_platform = time.monotonic()
                if platform in ('Failed', 'Killed'):
                    raise RuntimeError('GPU job terminated: ' + platform)
            gpu_state_path = run / 'feature_worker_status.json'
            if gpu_state_path.exists():
                gpu_state = json.loads(gpu_state_path.read_text())
                if gpu_state['status'] == 'failed':
                    raise RuntimeError('GPU extraction failed: ' + gpu_state.get('error', ''))
            time.sleep(30)
        state.update(status='success', phase='verified_and_published', completed_utc=now())
    except BaseException as error:
        state.update(status='failed', error=repr(error), completed_utc=now())
        raise
    finally:
        write_json(run / 'status.json', state)
        update_platform(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--role', choices=('gpu', 'cpu', 'cpu-features'), required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    plan = preflight(run)
    if args.role == 'cpu':
        cpu(run, plan)
    else:
        if args.role == 'cpu-features':
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        extract(run, plan, 'cuda' if args.role == 'gpu' else 'cpu')


if __name__ == '__main__':
    main()
