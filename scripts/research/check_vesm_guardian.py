"""Check all 5 active V12-VESM low_priority jobs on Zenith and auto-resume any cleanly STOPPED/FAILED ones."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.research import zenith_api as za

PROJECT_ID = 'mx0qzaak7ec58gmqezjrdk5yb'
OFFERING_ID = '3t6oxy7o61mwpq10i656vnhv5'       # A100-80GB-8
OFFERING_ID_4GPU = '23s9s8ldwynshb07y427vvmw3'  # A100-80GB-4
ACTIVE_STATES = {'RUNNING', 'QUEUED', 'PENDING', 'DEPLOYING', 'PROVISIONING', 'INITIALIZING', 'STARTING', 'UNKNOWN', 'SUBMITTED'}

# Plan A parallel auxiliary teacher fan-out for VESM-Ab-Strict:
# Main job runs the 1st teacher in each stage; auxiliary jobs run the remaining teachers concurrently
# once the shared stage LLR cache COMPLETE.json is present.
STRICT_AB_ROOT = ROOT / 'output/vesm_ab_strict_20261128'
STRICT_AB_R1_AUX_TEACHERS = ('currab', 'igbert', 'ablang2', 'antiberta2', 'balm_paired')
STRICT_AB_4GPU_TEACHERS = frozenset({'ablang2', 'antiberta2'})

RUNS = [
    {
        'label': 'VESM-Ab-Strict',
        'match': 'vesm-ab-strict',
        'dir': ROOT / 'output/vesm_ab_strict_20261128',
        'launcher': 'launch_vesm_ab_strict.sh',
        'is_mr': False,
        'is_strict_3stage': True,
        'n_r1_teachers': 6,
        'target_step': 24000,
    },
    {
        'label': 'VESM-Nb-Strict',
        'match': 'vesm-nb-strict',
        'dir': ROOT / 'output/vesm_nb_strict_20261128',
        'launcher': 'launch_vesm_nb_strict.sh',
        'is_mr': False,
        'is_strict_3stage': True,
        'n_r1_teachers': 8,
        'target_step': 24000,
    },
    {
        'label': 'Nb-R3-WithV12',
        'match': 'vesm-nb-r3-v12',
        'dir': ROOT / 'output/vesm_nb_strict_20261128/r3_with_v12_12k',
        'launcher': '../launch_r3_with_v12_12k.sh',
        'is_mr': False,
        'target_step': 12000,
    },
    {
        'label': 'VESM-TCR-Strict',
        'match': 'vesm-tcr-strict',
        'dir': ROOT / 'output/vesm_tcr_strict_20261128',
        'launcher': 'launch_vesm_tcr_strict.sh',
        'is_mr': False,
        'is_strict_3stage': True,
        'n_r1_teachers': 8,
        'target_step': 24000,
    },
    {
        'label': 'VESM-MR-Ab',
        'match': 'vesm-mr-ab',
        'dir': ROOT / 'output/vesm_multiround_20261126/ab',
        'launcher': 'launch_vesm_multiround.sh',
        'is_mr': True,
        'target_step': 24000,
    },
    {
        'label': 'VESM-MR-Nb',
        'match': 'vesm-mr-nb',
        'dir': ROOT / 'output/vesm_multiround_20261126/nb',
        'launcher': 'launch_vesm_multiround.sh',
        'is_mr': True,
        'target_step': 24000,
    },
    {
        'label': 'VESM-MR-TCR',
        'match': 'vesm-mr-tcr',
        'dir': ROOT / 'output/vesm_multiround_20261126/tcr',
        'launcher': 'launch_vesm_multiround.sh',
        'is_mr': True,
        'target_step': 24000,
    },
    {
        'label': 'TCR-v2',
        'match': 'tcr-fp5-v2',
        'dir': ROOT / 'output/v12_vesm_tcr_fullpool5_v2_from82688_8gpu_20261125',
        'launcher': 'launch_zenith.sh',
        'is_mr': False,
        'target_step': 24000,
    },
    {
        'label': 'Nb-v3',
        'match': 'nb-purevhh-v3',
        'dir': ROOT / 'output/v12_vesm_nb_purevhh_v3_from82688_8gpu_20261126',
        'launcher': 'launch_zenith.sh',
        'is_mr': False,
        'target_step': 24000,
    },
]


def _progress(r: dict) -> tuple[bool, str]:
    rdir: Path = r['dir']
    if r.get('is_strict_3stage'):
        r1_sh = len([p for p in (rdir / 'r1_min/llr_cache').glob('train_*') if (p / 'shard_receipt.json').is_file()]) if (rdir / 'r1_min/llr_cache').exists() else 0
        r1_t = len(list((rdir / 'r1_teachers_1layer').glob('*/COMPLETE.json'))) if (rdir / 'r1_teachers_1layer').exists() else 0
        r1_lat = rdir / 'r1_min/train/latest.json'
        s1 = int(json.loads(r1_lat.read_text()).get('step', 0)) if r1_lat.is_file() else 0
        r2_sh = len([p for p in (rdir / 'r2_top4_mean/llr_cache').glob('train_*') if (p / 'shard_receipt.json').is_file()]) if (rdir / 'r2_top4_mean/llr_cache').exists() else 0
        r2_t = len(list((rdir / 'r2_teachers_3layer').glob('*/COMPLETE.json'))) if (rdir / 'r2_teachers_3layer').exists() else 0
        r3_sh = len([p for p in (rdir / 'r3_final_student/llr_cache').glob('train_*') if (p / 'shard_receipt.json').is_file()]) if (rdir / 'r3_final_student/llr_cache').exists() else 0
        r3_lat = rdir / 'r3_final_student/train/latest.json'
        s3 = int(json.loads(r3_lat.read_text()).get('step', 0)) if r3_lat.is_file() else 0
        done = s3 >= r['target_step']
        n_r1 = int(r.get('n_r1_teachers', 6))
        return done, f'R1(sh={r1_sh},t1L={r1_t}/{n_r1},st={s1}) R2(sh={r2_sh},t3L={r2_t}/4) R3(sh={r3_sh},st={s3})'
    if r['is_mr']:
        r1_sh = len([p for p in (rdir / 'r1/llr_cache').glob('train_*') if (p / 'shard_receipt.json').is_file()]) if (rdir / 'r1/llr_cache').exists() else 0
        r1_t = len(list((rdir / 'r1_teachers').glob('*/COMPLETE.json'))) if (rdir / 'r1_teachers').exists() else 0
        r1_lat = rdir / 'r1/train/latest.json'
        r2_lat = rdir / 'r2/train/latest.json'
        s1 = int(json.loads(r1_lat.read_text()).get('step', 0)) if r1_lat.is_file() else 0
        r2_sh = len([p for p in (rdir / 'r2/llr_cache').glob('train_*') if (p / 'shard_receipt.json').is_file()]) if (rdir / 'r2/llr_cache').exists() else 0
        s2 = int(json.loads(r2_lat.read_text()).get('step', 0)) if r2_lat.is_file() else 0
        done = s2 >= r['target_step']
        return done, f'R1(sh={r1_sh},t={r1_t},st={s1}) R2(sh={r2_sh},st={s2})'
    sh = len([p for p in (rdir / 'llr_cache').glob('train_*') if (p / 'shard_receipt.json').is_file()]) if (rdir / 'llr_cache').exists() else 0
    lat = rdir / 'train/latest.json'
    s = int(json.loads(lat.read_text()).get('step', 0)) if lat.is_file() else 0
    return s >= r['target_step'], f'sh={sh} step={s}'


def _resubmit(r: dict, seq_idx: int) -> str:
    rdir: Path = r['dir']
    launcher = (rdir / r['launcher']).resolve()
    # Verify-only gate first
    subprocess.run(['bash', str(launcher), '--verify-only'], check=True, stdout=subprocess.DEVNULL)
    zdir = rdir / 'zenith'
    zdir.mkdir(parents=True, exist_ok=True)
    prev_reqs = sorted(zdir.glob('submit_payload_*.json'))
    if not prev_reqs:
        prev_reqs = [ROOT / 'output/v12_vesm_nb_purevhh_v3_from82688_8gpu_20261126/zenith/submit_payload_20261126T162430Z.json']
    payload = json.loads(prev_reqs[-1].read_text())
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    short_id = uuid.uuid4().hex[:4]
    exec_class = 'low_priority'
    ec_tag = 'low'
    payload['name'] = f'v12-{r["match"]}-auto-{short_id}-8gpu-{ec_tag}'
    payload['entrypoint'] = f'bash {launcher}'
    payload['execution_class'] = exec_class
    payload['resource_zone'] = '5'
    payload['replicas'] = 1
    key = f'{r["match"]}-auto-{ts}-{short_id}'
    (zdir / f'submit_payload_{ts}.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    (zdir / f'idempotency_key_{ts}.txt').write_text(key + '\n')
    if seq_idx > 0:
        time.sleep(5)
    st, txt, _ = za.request('POST', f'/pt/api2/compute-offerings/{OFFERING_ID}/jobs', body=payload, key=key)
    (zdir / f'create_receipt_{ts}.json').write_text(txt)
    if not (200 <= st < 300):
        return f'SUBMIT_ERR({st})'
    rec = json.loads(txt)
    op_id = (rec.get('operation') or rec).get('operation_id')
    if op_id:
        time.sleep(5)
        _, t2, _ = za.request('GET', f'/pt/api2/operations/{op_id}')
        (zdir / 'operation_latest.json').write_text(t2)
        op2 = json.loads(t2).get('operation') or json.loads(t2)
        return f'RESUBMITTED(op={op_id},state={op2.get("state")},job={op2.get("job_id")})'
    return 'RESUBMITTED(no_op)'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--auto-resume', action='store_true')
    args = ap.parse_args()

    st, txt, _ = za.request('GET', f'/pt/api2/ai/jobs?project_id={PROJECT_ID}&page=1&page_size=50')
    d = json.loads(txt)
    items = list(d.get('items') or d.get('jobs') or d.get('data') or [])
    if len(items) >= 50:
        _, txt2, _ = za.request('GET', f'/pt/api2/ai/jobs?project_id={PROJECT_ID}&page=2&page_size=50')
        d2 = json.loads(txt2)
        items.extend(d2.get('items') or d2.get('jobs') or d2.get('data') or [])
    resubmit_count = 0

    for r in RUNS:
        done, prog = _progress(r)
        if done:
            print(f'{r["label"]:14s} | DONE | {prog}', flush=True)
            continue

        # Check pending op first
        op_active = False
        op_info = ''
        op_f = r['dir'] / 'zenith/operation_latest.json'
        if op_f.is_file():
            op = json.loads(op_f.read_text())
            op = op.get('operation') or op
            oid = op.get('operation_id')
            if oid and op.get('state') not in ('SUCCEEDED', 'FAILED'):
                _, t2, _ = za.request('GET', f'/pt/api2/operations/{oid}')
                op = json.loads(t2).get('operation') or json.loads(t2)
                op_f.write_text(t2)
            ost = op.get('state')
            if ost in ('CLAIMED', 'RUNNING', 'PENDING'):
                op_active = True
            op_info = f'op={oid}:{ost}:{op.get("job_id")}'

        matched = [
            j for j in items
            if r['match'] in j.get('name', '')
            and not (r.get('is_strict_3stage') and ('-r1-' in j.get('name', '') or '-r2-' in j.get('name', '')))
        ]
        active_jobs = [j for j in matched if j.get('status') in ACTIVE_STATES]
        if active_jobs:
            j0 = active_jobs[0]
            jid = j0.get('job_id') or j0.get('id')
            print(f'{r["label"]:12s} | ACTIVE {j0.get("status"):8s} {jid} | {prog}', flush=True)
            continue
        if op_active:
            print(f'{r["label"]:12s} | OP_ACTIVE {op_info} | {prog}', flush=True)
            continue

        last_j = matched[0] if matched else None
        last_st = last_j.get('status') if last_j else None
        last_jid = (last_j.get('job_id') or last_j.get('id')) if last_j else None
        last_str = f'{last_jid}:{last_st}' if last_j else 'NONE'
        can_auto = True
        if last_st == 'FAILED' and last_jid:
            try:
                _, rtxt, _ = za.request('GET', f'/pt/api2/ai/jobs/volcengine/{last_jid}/replicas')
                reps = (json.loads(rtxt).get('replicas') or [])
                codes = [rep.get('exit_code') for rep in reps]
                msgs = [rep.get('failure_message') for rep in reps if rep.get('failure_message')]
                # Only auto-resume FAILED if it was eviction/preemption (143/137/None), not a code crash
                if codes and any(c not in (None, 143, 137) for c in codes):
                    can_auto = False
                    last_str += f'(exit={codes},msg={msgs[:1]})'
            except Exception:
                can_auto = False
        action = 'NEEDS_RESUME' if can_auto else 'FAILED_NEEDS_INVESTIGATION'
        if args.auto_resume and can_auto:
            action = _resubmit(r, resubmit_count)
            resubmit_count += 1
        print(f'{r["label"]:14s} | {last_str:32s} | {action} | {prog}', flush=True)

    # Plan A: parallel auxiliary teacher fan-out for VESM-Ab-Strict (R1 remaining 5, R2 remaining 3)
    _check_strict_ab_parallel_teachers(items, auto_resume=args.auto_resume, start_seq=resubmit_count)


def _submit_aux_teacher(stage: str, teacher: str, seq_idx: int) -> str:
    launcher = STRICT_AB_ROOT / 'launch_single_teacher.sh'
    zdir = STRICT_AB_ROOT / 'zenith_aux' / f'{stage}_{teacher}'
    zdir.mkdir(parents=True, exist_ok=True)
    offering = OFFERING_ID_4GPU if teacher in STRICT_AB_4GPU_TEACHERS else OFFERING_ID
    gpu_tag = '4gpu' if offering == OFFERING_ID_4GPU else '8gpu'
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    short_id = uuid.uuid4().hex[:4]
    t_slug = teacher.replace('_', '-')
    exec_class = 'low_priority'
    ec_tag = 'low'
    payload = {
        'name': f'v12-vesm-ab-strict-{stage}-{t_slug}-{short_id}-{gpu_tag}-{ec_tag}',
        'entrypoint': f'bash {launcher} {stage} {teacher}',
        'project_id': PROJECT_ID,
        'execution_class': exec_class,
        'replicas': 1,
        'resource_zone': '5',
        'image_id': 'vemlp-cn-beijing.cr.volces.com/preset-images/cuda:12.6.3-py3.10-ubuntu22.04',
        'image_vendor': 'volcengine',
        'description': f'VESM-Ab-Strict Plan-A parallel aux teacher: stage={stage} teacher={teacher} ({gpu_tag} {exec_class}).',
    }
    key = f'vesm-ab-strict-{stage}-{t_slug}-{ts}-{short_id}'
    (zdir / f'submit_payload_{ts}.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    (zdir / f'idempotency_key_{ts}.txt').write_text(key + '\n')
    if seq_idx > 0:
        time.sleep(5)
    st, txt, _ = za.request('POST', f'/pt/api2/compute-offerings/{offering}/jobs', body=payload, key=key)
    (zdir / f'create_receipt_{ts}.json').write_text(txt)
    if not (200 <= st < 300):
        return f'AUX_SUBMIT_ERR({st})'
    rec = json.loads(txt)
    op_id = (rec.get('operation') or rec).get('operation_id')
    if op_id:
        time.sleep(5)
        _, t2, _ = za.request('GET', f'/pt/api2/operations/{op_id}')
        (zdir / 'operation_latest.json').write_text(t2)
        op2 = json.loads(t2).get('operation') or json.loads(t2)
        return f'AUX_SUBMITTED({gpu_tag},op={op_id},state={op2.get("state")},job={op2.get("job_id")})'
    return f'AUX_SUBMITTED({gpu_tag},no_op)'


def _check_strict_ab_parallel_teachers(items: list[dict], *, auto_resume: bool, start_seq: int = 0) -> None:
    if not (STRICT_AB_ROOT / 'launch_single_teacher.sh').is_file():
        return
    seq = start_seq
    stages: list[tuple[str, Path, Path, list[str]]] = []

    r1_cache = STRICT_AB_ROOT / 'r1_min/llr_cache/COMPLETE.json'
    if r1_cache.is_file():
        stages.append(('r1', STRICT_AB_ROOT / 'r1_teachers_1layer', r1_cache, list(STRICT_AB_R1_AUX_TEACHERS)))

    r2_cache = STRICT_AB_ROOT / 'r2_top4_mean/llr_cache/COMPLETE.json'
    r2_list = STRICT_AB_ROOT / 'r2_top4_teachers.txt'
    if r2_cache.is_file() and r2_list.is_file():
        top4 = [x.strip() for x in r2_list.read_text().splitlines() if x.strip()]
        if len(top4) > 1:
            stages.append(('r2', STRICT_AB_ROOT / 'r2_teachers_3layer', r2_cache, top4[1:]))

    if not stages:
        print('Strict-Aux     | WAITING_CACHE (r1_min/llr_cache/COMPLETE.json not ready yet)', flush=True)
        return

    for stage, out_root, _, aux_teachers in stages:
        for teacher in aux_teachers:
            label = f'Aux-{stage}-{teacher}'
            if (out_root / teacher / 'COMPLETE.json').is_file():
                print(f'{label:22s} | DONE', flush=True)
                continue
            t_slug = teacher.replace('_', '-')
            match_key = f'vesm-ab-strict-{stage}-{t_slug}'
            matched = [j for j in items if match_key in j.get('name', '')]
            active_jobs = [j for j in matched if j.get('status') in ACTIVE_STATES]
            if active_jobs:
                j0 = active_jobs[0]
                print(f'{label:22s} | ACTIVE {j0.get("status"):8s} {j0.get("job_id") or j0.get("id")}', flush=True)
                continue

            zdir = STRICT_AB_ROOT / 'zenith_aux' / f'{stage}_{teacher}'
            op_f = zdir / 'operation_latest.json'
            if op_f.is_file():
                op = json.loads(op_f.read_text())
                op = op.get('operation') or op
                oid = op.get('operation_id')
                if oid and op.get('state') not in ('SUCCEEDED', 'FAILED'):
                    _, t2, _ = za.request('GET', f'/pt/api2/operations/{oid}')
                    op = json.loads(t2).get('operation') or json.loads(t2)
                    op_f.write_text(t2)
                if op.get('state') in ('CLAIMED', 'RUNNING', 'PENDING'):
                    print(f'{label:22s} | OP_ACTIVE op={oid}:{op.get("state")}', flush=True)
                    continue

            last_j = matched[0] if matched else None
            last_st = last_j.get('status') if last_j else None
            last_jid = (last_j.get('job_id') or last_j.get('id')) if last_j else None
            can_auto = True
            last_str = f'{last_jid}:{last_st}' if last_j else 'READY_TO_LAUNCH'
            if last_st == 'FAILED' and last_jid:
                try:
                    _, rtxt, _ = za.request('GET', f'/pt/api2/ai/jobs/volcengine/{last_jid}/replicas')
                    reps = (json.loads(rtxt).get('replicas') or [])
                    codes = [rep.get('exit_code') for rep in reps]
                    if codes and any(c not in (None, 143, 137) for c in codes):
                        can_auto = False
                        last_str += f'(exit={codes})'
                except Exception:
                    can_auto = False

            action = 'NEEDS_AUX_LAUNCH' if can_auto else 'AUX_FAILED_NEEDS_INVESTIGATION'
            if auto_resume and can_auto:
                action = _submit_aux_teacher(stage, teacher, seq)
                seq += 1
            print(f'{label:22s} | {last_str:28s} | {action}', flush=True)


if __name__ == '__main__':
    main()
