"""Real-time auto-monitor and auto-resume guardian for all active V13/V14 Zenith training jobs.

Run once:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B -u \
    /project_c20250601/251105016/project/dllm_test/scripts/research/monitor_v13_jobs.py

Run for V14.1 every 15 minutes:
  ... monitor_v13_jobs.py --daemon --v14-1-only --interval 900

Safety guarantees:
  - Respects STOPPED_BY_USER.json (never revives user-retired runs).
  - Never double-submits: checks DONE marker, max_steps, pending operation_id,
    job_id status, AND live project job list by name prefix.
  - Auto-resumes ONLY on preemption/eviction (STOPPED/PREEMPTED/CANCELLED/early COMPLETED)
    or cleanly failed create operations (e.g. transient 502 STORAGE_INTENT).
  - Caps crash retries at the same training step.
  - Preserves exact replicas (e.g. 2 for 16-GPU) and execution_class per run spec.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import time
import uuid

from scripts.research.zenith_api import request

ROOT = Path('/project_c20250601/251105016/project/dllm_test/output')
STATUS_OUT = ROOT / 'v13_77m_monitor_status.json'
LOCK_FILE = ROOT / 'monitor_v13_v14_guardian.lock'
PROJECT_ID = 'mx0qzaak7ec58gmqezjrdk5yb'

ACTIVE_JOB_STATES = {
    'RUNNING', 'PENDING', 'QUEUED', 'DEPLOYING', 'INITIALIZING',
    'CREATING', 'SUBMITTED', 'SCHEDULING', 'STARTING', 'UNKNOWN',
}
PREEMPT_RESUBMIT_STATES = {'STOPPED', 'PREEMPTED', 'CANCELLED'}
CRASH_RETRY_STATES = {'FAILED', 'ERROR', 'EXITED'}
MAX_CONSECUTIVE_CRASH_RETRIES_SAME_STEP = 3

TRACKED_JOBS = [
    # FORMAL_8GPU_V13_77M retired by user on 2026-11-28 (STOPPED_BY_USER.json; do not auto-resume).
    dict(
        label='FORMAL_8GPU_V13_300M',
        dir=ROOT / 'bert_v13_300m_data_v10_8gpu_gb1024_20261126',
        offering='3t6oxy7o61mwpq10i656vnhv5',
        replicas=1,
        execution_class='low_priority',
        done_file='TRAINING_COMPLETE_MARKER',
        max_steps=103360,
        short_prefix='bert-v13-300m-8gpu',
    ),
    dict(
        label='V13_77M_V12LR_ABLATION',
        dir=ROOT / 'bert_v13_77m_v12lr_v10_8gpu_gb512_low_20261127',
        offering='3t6oxy7o61mwpq10i656vnhv5',
        replicas=1,
        execution_class='low_priority',
        done_file='TRAINING_COMPLETE_MARKER',
        max_steps=300000,
        short_prefix='v13-77m-v12lr',
    ),
    dict(
        label='V14_77M_DIFFUSION',
        dir=ROOT / 'diff_v14_77m_v10_bal_8gpu_gb512_low_20261127',
        offering='3t6oxy7o61mwpq10i656vnhv5',
        replicas=1,
        execution_class='low_priority',
        done_file='TRAINING_COMPLETE_MARKER',
        max_steps=150000,
        short_prefix='diff-v14-77m',
    ),
    dict(
        label='V14_BERT_77M_LOW',
        dir=ROOT / 'bert_v14_77m_v10_bal_16gpu_gb1024_v12lr_std_20261128',
        offering='3t6oxy7o61mwpq10i656vnhv5',
        replicas=1,
        execution_class='low_priority',
        done_file='TRAINING_COMPLETE_MARKER',
        max_steps=300000,
        short_prefix='bert-v14-77m-bal',
    ),
    dict(
        label='V14_1_BERT_77M_V11',
        dir=ROOT / 'bert_v14_1_77m_v11_gb1024_low_20261130',
        offering='3t6oxy7o61mwpq10i656vnhv5',
        replicas=1,
        execution_class='low_priority',
        done_file='TRAINING_COMPLETE_MARKER',
        max_steps=150000,
        short_prefix='bert-v14-1-77m-v11',
    ),
    dict(
        label='V14_1_DIFF_77M_V11',
        dir=ROOT / 'diff_v14_1_77m_v11_gb1024_low_20261130',
        offering='3t6oxy7o61mwpq10i656vnhv5',
        replicas=1,
        execution_class='low_priority',
        done_file='TRAINING_COMPLETE_MARKER',
        max_steps=150000,
        short_prefix='diff-v14-1-77m-v11',
    ),
    dict(
        label='V14_1_BERT_300M_V11',
        dir=ROOT / 'bert_v14_1_300m_v11_gb1024_low_20261130',
        offering='3t6oxy7o61mwpq10i656vnhv5',
        replicas=1,
        execution_class='low_priority',
        done_file='TRAINING_COMPLETE_MARKER',
        max_steps=150000,
        short_prefix='bert-v14-1-300m-v11',
    ),
    dict(label='V14_1_BERT_77M_EPOCH', dir=ROOT / 'bert_v14_1_77m_v11_epoch_low_20261205',
         offering='3t6oxy7o61mwpq10i656vnhv5', replicas=1, execution_class='low_priority',
         done_file='TRAINING_COMPLETE_MARKER', max_steps=150000, short_prefix='v141-bert77m-epoch'),
    dict(label='V14_1_DIFF_77M_UNIFORM_G2', dir=ROOT / 'diff_v14_1_77m_v11_uniform_gamma2_low_20261205',
         offering='3t6oxy7o61mwpq10i656vnhv5', replicas=1, execution_class='low_priority',
         done_file='TRAINING_COMPLETE_MARKER', max_steps=150000, short_prefix='v141-diff77m-epoch-g2'),
    dict(
        label='V14_2_BERT_77M_V11',
        dir=ROOT / 'bert_v14_2_77m_v11_gb1024_low_20261209',
        offering='3t6oxy7o61mwpq10i656vnhv5',
        replicas=1,
        execution_class='low_priority',
        done_file='TRAINING_COMPLETE_MARKER',
        max_steps=300000,
        short_prefix='bert-v14-2-77m-v11',
    ),
    dict(
        label='V14_2_DIFF_77M_V11',
        dir=ROOT / 'diff_v14_2_77m_v11_gb1024_low_20261209',
        offering='3t6oxy7o61mwpq10i656vnhv5',
        replicas=1,
        execution_class='low_priority',
        done_file='TRAINING_COMPLETE_MARKER',
        max_steps=150000,
        short_prefix='diff-v14-2-77m-v11',
    ),
]


def latest_step(d: Path) -> int:
    tlog = d / 'train_log.jsonl'
    if not tlog.exists():
        return 0
    lines = [ln for ln in tlog.read_text().splitlines() if ln.strip()]
    if not lines:
        return 0
    try:
        return int(json.loads(lines[-1]).get('step', 0))
    except Exception:
        return 0


def list_active_project_jobs() -> list[dict]:
    active = []
    page = 1
    while True:
        code, txt, _ = request('GET', f'/pt/api2/ai/jobs?project_id={PROJECT_ID}&page_size=100&page={page}')
        if code != 200:
            raise RuntimeError(f'Project job listing returned HTTP {code}')
        data = json.loads(txt)
        jobs = data['jobs']
        active.extend(job for job in jobs if str(job['status']).upper() in ACTIVE_JOB_STATES)
        if page * data['page_size'] >= data['total']:
            break
        if not jobs:
            raise RuntimeError('Incomplete project job listing')
        page += 1
    return active


def atomic_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def resume_step(d: Path) -> int:
    if not (d / 'latest_checkpoint.json').exists() and (d / 'plan.json').is_file():
        plan = json.loads((d / 'plan.json').read_text())
        if (plan.get('initialization') == 'scratch' and not latest_step(d)
                and not any((d / 'checkpoints').glob('checkpoint-*/state.json'))
                and json.loads((d / 'preflight.json').read_text()).get('passed')):
            return 0
    pointer = json.loads((d / 'latest_checkpoint.json').read_text())
    step = int(pointer['step'])
    checkpoint = Path(pointer['path'])
    if checkpoint != d / 'checkpoints' / f'checkpoint-{step}':
        raise ValueError(f'Invalid checkpoint pointer in {d}')
    state = json.loads((checkpoint / 'state.json').read_text())
    if state['step'] != step or any(state[k] < 0 for k in ('epoch', 'next_batch', 'seen_records')):
        raise ValueError(f'Invalid training state in {checkpoint}')
    for name in ('model.safetensors', 'optimizer.pt', 'scheduler.pt', 'immune_config.json',
                 'research_config.json', 'vocabulary.json'):
        if (checkpoint / name).stat().st_size == 0:
            raise ValueError(f'Empty {name} in {checkpoint}')
    return step


def check_jobs(specs: list[dict], active_jobs: list[dict] | None = None) -> list[dict]:
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report = []
    for spec in specs:
        d = spec['dir']
        label = spec['label']
        step = latest_step(d)

        if (d / 'STOPPED_BY_USER.json').exists():
            row = dict(label=label, action='SKIP_USER_STOPPED', step=step)
            report.append(row)
            print(json.dumps(row), flush=True)
            continue

        done = (d / spec['done_file']).exists() or step >= spec['max_steps']
        if done:
            row = dict(label=label, action='DONE', step=step, max_steps=spec['max_steps'])
            report.append(row)
            print(json.dumps(row), flush=True)
            continue

        sub_path = d / 'submit_response.json'
        if not sub_path.exists():
            row = dict(label=label, action='SKIP_NO_RECEIPT', step=step)
            report.append(row)
            print(json.dumps(row), flush=True)
            continue

        sub = json.loads(sub_path.read_text())
        op_id = sub.get('operation_id') or sub.get('id')
        need_resubmit = False
        crash_alert = False
        crash_retry_count = 0
        job_id = None
        vendor = 'volcengine'
        job_status = None
        op_state = None

        if not op_id:
            key = (d / 'idempotency_key.txt').read_text().strip()
            st, txt, _ = request('GET', '/pt/api2/operations/by-key', key=key)
            if st == 200:
                recovered = json.loads(txt)['operation']
                atomic_text(sub_path, json.dumps(recovered) + '\n')
            report.append(dict(label=label, action='RECONCILE_RECEIPT', http=st, step=step))
            continue
        else:
            st, txt, _ = request('GET', f'/pt/api2/operations/{op_id}')
            if st == 200:
                (d / 'operation_status.json').write_text(txt + '\n')
                op = json.loads(txt).get('operation', {})
                op_state = op.get('state')
                final_state = op.get('finalization_state')

                if op_state in ('RUNNING', 'PENDING', 'CLAIMED'):
                    row = dict(label=label, action='ALIVE_OP', op_id=op_id, op_state=op_state, stage=op.get('stage'), step=step)
                    report.append(row)
                    print(json.dumps(row), flush=True)
                    continue

                job_id = op.get('job_id')
                vendor = op.get('vendor') or 'volcengine'

                if op_state == 'FAILED':
                    if final_state == 'SUCCEEDED' and not job_id:
                        need_resubmit = True
                    else:
                        row = dict(label=label, action='WAIT_OP_FINALIZE', op_id=op_id, op_state=op_state, finalization_state=final_state, step=step)
                        report.append(row)
                        print(json.dumps(row), flush=True)
                        continue
                elif op_state == 'SUCCEEDED' and job_id:
                    jst, jtxt, _ = request('GET', f'/pt/api2/ai/jobs/{vendor}/{job_id}')
                    if jst == 200:
                        (d / 'job_status.json').write_text(jtxt + '\n')
                        j = json.loads(jtxt)
                        job_status = str((j.get('job') or j).get('status') or '').upper()
                        if job_status in PREEMPT_RESUBMIT_STATES:
                            need_resubmit = True
                        elif job_status in ('SUCCEEDED', 'COMPLETED') and not done:
                            need_resubmit = True
                        elif job_status in CRASH_RETRY_STATES:
                            retry_f = d / 'guardian_crash_retry_state.json'
                            rstate = json.loads(retry_f.read_text()) if retry_f.exists() else {}
                            last_step = int(rstate.get('step', -1))
                            last_job = rstate.get('last_failed_job_id')
                            count = int(rstate.get('same_step_retries', 0)) if last_step == step else 0
                            if count < MAX_CONSECUTIVE_CRASH_RETRIES_SAME_STEP:
                                need_resubmit = True
                                crash_retry_count = count + (0 if last_job == job_id else 1)
                            else:
                                crash_alert = True
                    else:
                        # Fallback to project jobs listing if direct endpoint unavailable
                        if active_jobs is None:
                            active_jobs = list_active_project_jobs()
                        matched = [it for it in active_jobs if it.get('job_id') == job_id]
                        job_status = matched[0].get('status') if matched else f'HTTP_{jst}'
            else:
                row = dict(label=label, action='API_RETRY_LATER', op_id=op_id, http=st, step=step)
                report.append(row)
                print(json.dumps(row), flush=True)
                continue

        if crash_alert:
            row = dict(label=label, action='ALERT_MAX_CRASH_RETRIES_REACHED', job_id=job_id, job_status=job_status, step=step)
            report.append(row)
            print(json.dumps(row), flush=True)
            continue

        if not need_resubmit:
            # Reset consecutive same-step crash retry counter once healthy/advancing
            retry_f = d / 'guardian_crash_retry_state.json'
            if retry_f.exists():
                rstate = json.loads(retry_f.read_text())
                if int(rstate.get('step', -1)) < step:
                    retry_f.unlink(missing_ok=True)
            row = dict(label=label, action='ALIVE', job_id=job_id, job_status=job_status, step=step)
            report.append(row)
            print(json.dumps(row), flush=True)
            continue

        # Extra dedup check against live active jobs list before resubmitting (fetched lazily only when needed)
        if active_jobs is None:
            active_jobs = list_active_project_jobs()
        dup = [it for it in active_jobs if spec['short_prefix'] in str(it.get('name', ''))]
        if dup:
            row = dict(label=label, action='ALIVE_BY_PREFIX', job_id=dup[0].get('job_id'), job_status=dup[0].get('status'), step=step)
            report.append(row)
            print(json.dumps(row), flush=True)
            continue

        # Keep a stable request for each terminal predecessor across network or process failures.
        saved_step = resume_step(d) if label.startswith(('V14_1_', 'V14_2_')) else step
        hist = d / f'resume_after_{op_id}'
        hist.mkdir(exist_ok=True)
        intent_path = hist / 'intent.json'
        if not intent_path.exists():
            for fn in ('request.json', 'submit_response.json', 'operation_status.json', 'job_status.json', 'idempotency_key.txt'):
                if (d / fn).exists():
                    shutil.copy2(d / fn, hist / fn)
            req = json.loads((d / 'request.json').read_text())
            req['name'] = f"{spec['short_prefix']}-r{saved_step}-{ts[-7:-1].lower()}"
            req['execution_class'] = spec['execution_class']
            req['replicas'] = spec['replicas']
            atomic_text(intent_path, json.dumps(dict(request=req, key=str(uuid.uuid4())), indent=2) + '\n')
        intent = json.loads(intent_path.read_text())
        req, key = intent['request'], intent['key']
        pst, ptxt, _ = request('GET', '/pt/api2/operations/by-key', key=key)
        if pst == 200:
            pdata = json.loads(ptxt)['operation']
        elif pst == 404:
            pst, ptxt, _ = request('POST', f"/pt/api2/compute-offerings/{spec['offering']}/jobs", body=req, key=key)
            pdata = json.loads(ptxt) if ptxt.strip().startswith('{') else {}
        else:
            raise RuntimeError(f'Idempotency lookup returned HTTP {pst}')
        atomic_text(hist / 'resume_response.json', ptxt + '\n')
        new_op_id = pdata.get('operation_id')
        if pst not in (200, 201, 202) or not new_op_id:
            report.append(dict(label=label, action='RECHECK_SAME_INTENT', http=pst, step=step))
            continue
        atomic_text(d / 'request.json', json.dumps(req, indent=2) + '\n')
        atomic_text(d / 'idempotency_key.txt', key + '\n')
        atomic_text(sub_path, json.dumps(pdata) + '\n')
        if (d / 'zenith').is_dir():
            atomic_text(d / 'zenith' / 'request.json', json.dumps(req, indent=2) + '\n')
            atomic_text(d / 'zenith' / 'idempotency_key.txt', key + '\n')
            atomic_text(d / 'zenith' / 'submit_receipt.json', json.dumps(pdata) + '\n')
            atomic_text(d / 'zenith' / 'operation_id.txt', str(new_op_id) + '\n')

        new_state, new_stage, new_job_id = None, None, None
        if pst in (200, 201, 202) and new_op_id:
            for _ in range(6):
                time.sleep(10)
                ost, otxt, _ = request('GET', f'/pt/api2/operations/{new_op_id}')
                if ost == 200:
                    (d / 'operation_status.json').write_text(otxt + '\n')
                    if (d / 'zenith').is_dir():
                        (d / 'zenith' / 'operation_result.json').write_text(otxt + '\n')
                    nop = json.loads(otxt).get('operation', {})
                    new_state, new_stage, new_job_id = nop.get('state'), nop.get('stage'), nop.get('job_id')
                    if new_state in ('SUCCEEDED', 'FAILED') or new_stage != 'STORAGE_INTENT':
                        break
            time.sleep(10)  # Gentle spacing before any subsequent resubmit to avoid concurrent STORAGE_INTENT 502

        if crash_retry_count > 0:
            (d / 'guardian_crash_retry_state.json').write_text(json.dumps(dict(
                step=step,
                same_step_retries=crash_retry_count,
                last_failed_job_id=job_id,
                updated_utc=ts,
            ), indent=2) + '\n')

        row = dict(
            label=label,
            action='RESUBMITTED_AFTER_FAILURE' if crash_retry_count > 0 else 'RESUBMITTED',
            prev_job_id=job_id,
            prev_status=job_status or op_state,
            step=step,
            same_step_crash_retry=crash_retry_count,
            new_op_id=new_op_id,
            new_op_state=new_state,
            new_stage=new_stage,
            new_job_id=new_job_id,
        )
        report.append(row)
        print(json.dumps(row), flush=True)

    return report


def check_and_resume(specs: list[dict]) -> None:
    report = []
    for spec in specs:
        try:
            report.extend(check_jobs([spec], None))
        except Exception as exc:
            row = dict(label=spec['label'], action='RECHECK', detail=str(exc))
            report.append(row)
            print(json.dumps(row), flush=True)
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    atomic_text(STATUS_OUT, json.dumps(dict(checked_utc=ts, jobs=report), indent=2) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--daemon', action='store_true', help='Run continuously in a loop')
    ap.add_argument('--interval', type=int, default=1200, help='Polling interval in seconds (default 1200s)')
    ap.add_argument('--v14-1-only', action='store_true', help='Monitor the V14.1 pretraining runs')
    ap.add_argument('--v14-2-only', action='store_true', help='Monitor only the active V14.2 pretraining runs')
    args = ap.parse_args()
    if args.v14_2_only:
        specs = [s for s in TRACKED_JOBS if s['label'].startswith('V14_2_')]
    elif args.v14_1_only:
        specs = [s for s in TRACKED_JOBS if s['label'].startswith('V14_1_')]
    else:
        specs = TRACKED_JOBS

    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_FILE.open('w') as lock_f:
        try:
            fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('GUARDIAN_ALREADY_RUNNING', flush=True)
            return
        print(f'GUARDIAN_START daemon={args.daemon} interval={args.interval}s utc={datetime.now(timezone.utc).isoformat()}', flush=True)
        while True:
            try:
                check_and_resume(specs)
            except Exception as exc:
                print(f'GUARDIAN_ERROR {type(exc).__name__}: {exc}', flush=True)
            if not args.daemon:
                break
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
