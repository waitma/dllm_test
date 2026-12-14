"""Supervise two low-priority single-GPU checkpoint evaluations, including the original trial.

Activate pllm and run this file with --daemon. Run with --check for read-only inspection.
Touch cloud_supervisor/pause under the evaluation root to suspend new submissions.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import time
import uuid

from watch_v14_1_full_eval import ROOT, OUT, RUNS, EVAL, EVAL_PY, WORK_ENV, GDP_BACKLOG, now, read, write
from scripts.research.zenith_api import request

CONTROL = OUT / 'cloud_supervisor'
PROJECT = 'mx0qzaak7ec58gmqezjrdk5yb'
OFFERING = '4t1wljq0txvl12f0s4h9r5hg9'
IMAGE = 'vemlp-cn-beijing.cr.volces.com/preset-images/cuda:12.6.3-py3.10-ubuntu22.04'
API = '/pt/api2/'
END = {'SUCCEEDED', 'COMPLETED', 'CANCELED', 'CANCELLED', 'STOPPED', 'FAILED', 'EVICTED', 'PREEMPTED'}
PREFIXES = ('v141-trial-', 'v141-rolling-', 'v141-full-')
LIMIT = 2
INTERVAL = 60


def get(path):
    status, raw, _ = request('GET', path)
    if status != 200:
        raise RuntimeError(f'GET {path} returned {status}')
    return json.loads(raw)


def pages(path, field):
    page = 1
    while True:
        reply = get(f'{path}&page_size=100&page={page}')
        yield from reply[field]
        if page * reply['page_size'] >= reply['total']:
            return
        if not reply[field] or reply['page'] != page:
            raise ValueError('Invalid Zenith pagination')
        page += 1


def check_resources():
    cap = get(API + 'ai/capabilities')
    if not {'jobs:create', 'jobs:read', 'operations:read'} <= set(cap['scopes']):
        raise ValueError('Missing Zenith job permissions')
    spec = get(cap['openapi_url'])
    assert 'post' in spec['paths']['/compute-offerings/{id}/jobs']
    projects = get(API + 'projects')['projects']
    assert any(p['id'] == PROJECT and p['identifier'] == 'c20250601' and '5' in p['resource_zones'] for p in projects)
    offers = get(API + 'compute-offerings?project_id=' + PROJECT)['offerings']
    offer = next(x for x in offers if x['id'] == OFFERING)
    assert offer['gpu_count'] == 1 and offer['gpu_model'] == 'NVIDIA A100 80GB' and offer['job_available']
    images = pages(API + f'compute-offerings/{OFFERING}/images?workload=JOB&resource_zone=5', 'images')
    assert any(x['image_id'] == IMAGE and str(x['resource_zone']) == '5' for x in images)
    bindings = get(API + f'projects/{PROJECT}/my-storage-paths')['bindings']
    assert any(x['mount_path'] == '/project_c20250601' and '251105016' in x['directories'] for x in bindings)


def check_legacy():
    for file in OUT.glob('*/step-*/api/attempt-*/request.json'):
        trial = file.parent
        if (trial / 'submit_response.json').exists():
            op_id = read(trial / 'submit_response.json')['operation_id']
        else:
            code, raw, _ = request('GET', API + 'operations/by-key', key=(trial / 'key.txt').read_text().strip())
            if code == 404:
                continue
            if code != 200:
                raise RuntimeError(f'Legacy idempotency lookup returned {code}')
            op_id = json.loads(raw)['operation']['operation_id']
        cancelled = OUT / 'cloud_cancellations' / op_id / 'terminal.json'
        if cancelled.exists():
            result = read(cancelled)
            if result.get('job', {}).get('status') in END or result.get('state') in {'FAILED', 'CANCELLED', 'CANCELED'}:
                continue
        if (trial / 'job.json').exists() and read(trial / 'job.json')['status'] in END:
            continue
        op_file = trial / 'operation.json'
        if op_file.exists():
            saved = read(op_file)
            if saved.get('state') == 'FAILED' and saved.get('finalization_state') == 'SUCCEEDED' and not saved.get('job_id'):
                continue
        op = get(API + 'operations/' + op_id)['operation']
        if op.get('job_url') and get(op['job_url'])['job']['status'] in END:
            continue
        if op['state'] not in {'FAILED', 'CANCELLED', 'CANCELED'} or op.get('job_id'):
            raise RuntimeError('Legacy evaluation still unresolved: ' + op_id)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def candidates():
    if GDP_BACKLOG.is_file():
        return []
    file = OUT / 'status.json'
    if time.time() - file.stat().st_mtime > 180:
        return []
    ready = []
    priority = priority_full_suites()
    for key, row in read(file)['checkpoints'].items():
        run = OUT / key
        role = run.parent.name
        if role not in RUNS or row['state'] != 'LOCAL_QUEUED' or (run / 'complete.json').exists():
            continue
        trial = run / 'single_gpu_trial'
        if trial.exists() and not (key in priority and (trial/'terminal.json').is_file()
                                   and read(trial/'scope.json')['workload'] == 'nbbench'):
            continue
        root = run / role / 'repr'
        resume = full_resume(run)
        if key not in priority and not resume and (run / role / 'nbbench/FINAL_VERIFIED.json').exists():
            continue
        ready.append((priority.get(key,len(priority)), not resume, -len(list(root.glob('*/completion.json'))), int(run.name[5:]), str(run)))
    return [Path(row[-1]) for row in sorted(ready)]


def priority_full_suites():
    path = CONTROL/'priority_full_suites.json'
    return {key:i for i,key in enumerate(read(path))} if path.is_file() else {}


def full_resume(run):
    rep = run / run.parent.name / 'repr'
    return all((rep / task / 'completion.json').is_file() for task in ('specificity', 'gdp_a1', 'm396', 'abag-ridge'))


def prepare_trial(run):
    role = run.parent.name
    step = int(run.name[5:])
    snapshot = run / 'checkpoints' / role
    sig = digest(snapshot / 'model.safetensors')
    assert read(snapshot / 'state.json')['step'] == step
    if (run / 'master_plan.json').exists():
        model = read(run / 'master_plan.json')['models'][role]
        assert model['model_sha256'] == sig and model['step'] == step
    if (run / 'smoke_gate.json').exists():
        smoke = read(run / 'smoke_gate.json')['models'][role]
        assert smoke['status'] == 'passed' and smoke['model_sha256'] == sig and smoke['step'] == step
    rep = run / role / 'repr'
    plan_hash = digest(rep / 'plan.json') if (rep / 'plan.json').exists() else None
    for path in rep.glob('*/completion.json'):
        rec = read(path)
        assert rec['status'] == 'success' and rec['model_sha256'] == sig and rec['plan_sha256'] == plan_hash
        assert all(digest(rep / name) == expected for name, expected in rec['artifacts_sha256'].items())
    trial = run / 'single_gpu_trial'
    full = str(run.relative_to(OUT)) in priority_full_suites()
    # Publish the durable intent, key and launcher together before any network write.
    with tempfile.TemporaryDirectory(dir=run) as scratch:
        tmp = Path(scratch) / 'intent'
        tmp.mkdir()
        scope = 'full_suite' if full else ('resume_suite' if full_resume(run) else 'nbbench')
        write(tmp / 'scope.json', dict(role=role, run=str(run), sha256=sig, step=step, workload=scope))
        name = 'v141-rolling-' + role.removeprefix('v14_1_').replace('_', '-') + '-' + str(step)
        if full:
            name += '-full'
        write(tmp / 'request.json', dict(name=name, entrypoint='bash ' + str(trial / 'launch.sh'),
              project_id=PROJECT, image_id=IMAGE, replicas=1, execution_class='low_priority', resource_zone='5'))
        (tmp / 'key.txt').write_text(str(uuid.uuid4()) + '\n')
        env = WORK_ENV | {'TMPDIR': str(run / 'tmp')}
        cmd = [str(EVAL_PY), '-Bu', str(EVAL), 'evaluate-one', '--role', role, '--run', str(run), '--cloud-trial']
        shell = ['#!/usr/bin/env bash', 'set -eo pipefail',
                 'source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh',
                 'conda activate /project_c20250601/251105016/conda/envs/pllm', 'cd ' + shlex.quote(str(ROOT)),
                 'export ' + ' '.join(f'{k}={shlex.quote(v)}' for k, v in env.items()),
                 'exec ' + shlex.join(cmd) + ' >> ' + shlex.quote(str(trial / 'worker.log')) + ' 2>&1']
        (tmp / 'launch.sh').write_text('\n'.join(shell) + '\n')
        if trial.exists():
            old = read(trial/'terminal.json')
            assert full and old['terminal'] and read(trial/'scope.json')['workload'] == 'nbbench'
            op = get(API+'operations/'+old['operation_id'])['operation']
            if op.get('job_url'):
                job = get(op['job_url'])['job']
                assert job['job_id'] == old['job_id'] and job['status'] in END
            else:
                assert not op.get('job_id') and op['state'] in {'FAILED','CANCELED','CANCELLED'}
            archive = run/'previous_cloud_attempts'
            archive.mkdir(exist_ok=True)
            trial.rename(archive/old['operation_id'])
        tmp.rename(trial)
    return trial


def observe(trial, *, writable):
    payload = read(trial / 'request.json')
    row = dict(name=payload['name'], checkpoint=str(trial.parent.relative_to(OUT)))
    if (trial / 'terminal.json').exists():
        return read(trial / 'terminal.json')
    receipt = trial / 'submit_response.json'
    if not receipt.exists():
        key = (trial / 'key.txt').read_text().strip()
        code, raw, _ = request('GET', API + 'operations/by-key', key=key)
        if code == 200:
            operation_id = json.loads(raw)['operation']['operation_id']
        elif code == 404 and writable and not (CONTROL / 'pause').exists():
            last = trial / 'create_reply.json'
            if last.exists() and (read(last)['http'] in (400, 401, 403, 409, 422) or time.time() - last.stat().st_mtime < 900):
                return row | dict(state='CREATE_NEEDS_REVIEW', terminal=False)
            code, raw, _ = request('POST', API + f'compute-offerings/{OFFERING}/jobs', body=payload, key=key)
            reply = json.loads(raw)
            write(last, dict(http=code, result=reply))
            if code not in (200, 202) or not reply.get('operation_id'):
                raise RuntimeError(f'Create {payload["name"]} returned {code}')
            operation_id = reply['operation_id']
        elif code == 404:
            return row | dict(state='PREPARED', terminal=False)
        else:
            raise RuntimeError(f'Idempotency lookup returned {code}')
        if writable:
            write(receipt, dict(operation_id=operation_id))
    else:
        operation_id = read(receipt)['operation_id']
    op = get(API + 'operations/' + operation_id)['operation']
    row.update(operation_id=operation_id, state='CREATE_' + op['state'], terminal=False)
    if writable:
        write(trial / 'operation.json', op)
    if op.get('job_url'):
        job = get(op['job_url'])['job']
        assert job['name'] == payload['name'] and job['project_id'] == PROJECT
        row.update(job_id=job['job_id'], state=job['status'], terminal=job['status'] in END)
        if writable:
            write(trial / 'job.json', job)
    elif not op.get('job_id') and op['state'] in {'FAILED', 'CANCELED', 'CANCELLED'}:
        row['terminal'] = True
    if row['terminal']:
        complete = trial.parent / 'complete.json'
        result = read(complete) if complete.is_file() else {}
        scope = read(trial / 'scope.json')
        verified = (result.get('model_sha256') == scope['sha256'] and result.get('step') == scope['step']
                    and result.get('repr_tasks') == 10 and result.get('nb_tasks') == 6 and result.get('fixed_ab') is True)
        row['suite_complete'] = verified
        if scope.get('workload') == 'nbbench':
            nb = trial.parent / scope['role'] / 'nbbench'
            receipt = read(nb / 'FINAL_VERIFIED.json') if (nb / 'FINAL_VERIFIED.json').exists() else {}
            verified = (receipt.get('status') == 'passed' and receipt.get('step') == scope['step']
                        and receipt.get('endpoints') == 6 and receipt.get('plan_sha256') == digest(nb / 'plan.json')
                        and receipt.get('comparison_sha256') == digest(nb / 'comparison.csv'))
        row.update(verified=verified, observed_utc=now())
        if writable:
            write(trial / 'terminal.json', row)
    return row


def tick(*, writable):
    jobs = pages(API + 'ai/jobs?project_id=' + PROJECT, 'jobs')
    live = {j['name']: j['status'] for j in jobs if j['name'].startswith(PREFIXES) and j['status'] not in END}
    rows = [observe(d, writable=writable) for d in sorted(OUT.glob('*/step-*/single_gpu_trial'))]
    live.update({r['name']: r['state'] for r in rows if not r['terminal']})
    queue = candidates()
    failed = [p for p in OUT.glob('*/step-*/single_gpu_trial/terminal.json') if not read(p)['verified']]
    cooldown = sum(time.time() - p.stat().st_mtime < 900 for p in failed) >= 2
    recent_create = any(time.time() - p.stat().st_mtime < INTERVAL for p in OUT.glob('*/step-*/single_gpu_trial/request.json'))
    if writable and len(live) < LIMIT and queue and not (cooldown or recent_create or (CONTROL / 'pause').exists()):
        check_resources()
        check_legacy()
        priority = priority_full_suites()
        for index in range(LIMIT - len(live)):
            if not queue or (index and str(queue[0].relative_to(OUT)) not in priority):
                break
            run = queue.pop(0)
            with (run / 'evaluation.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if run not in candidates():
                    continue
                trial = prepare_trial(run)
            row = observe(trial, writable=True)
            rows.append(row)
            if not row['terminal']:
                live[row['name']] = row['state']
    return dict(checked_utc=now(), pid=os.getpid(), limit=LIMIT, poll_seconds=INTERVAL, active=live,
                next_checkpoint=str(queue[0].relative_to(OUT)) if queue else None,
                roll_forward_candidates=len(queue), failure_cooldown=cooldown, evaluations=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--daemon', action='store_true')
    mode.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        print(json.dumps(tick(writable=False), indent=2))
        sys.exit()
    CONTROL.mkdir(exist_ok=True)
    with (CONTROL / 'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit()
        while True:
            try:
                write(CONTROL / 'status.json', tick(writable=True))
            except Exception as exc:
                print(now(), type(exc).__name__, str(exc), flush=True)
                write(CONTROL / 'last_error.json', dict(utc=now(), error=f'{type(exc).__name__}: {exc}'))
            time.sleep(INTERVAL)
