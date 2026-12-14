"""Live monitor for Wave-10 Multi-Checkpoint Antibody OPD runs (Local-5 + Arms 20-28)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.research.prepare_opd_wave10_multi_ckpt import ARMS, PROJECT_ID, ROOT, write_private_json
from scripts.research.zenith_api import request as zenith_request


def main() -> None:
    sc_j, txt_j, _ = zenith_request('GET', f'/pt/api2/ai/jobs?project_id={PROJECT_ID}&page_size=30')
    jobs_list = json.loads(txt_j).get('jobs', []) if 200 <= sc_j < 300 else []
    jobs_by_name = {}
    for j in jobs_list:
        nm = j.get('name')
        if nm and nm not in jobs_by_name:
            jobs_by_name[nm] = j

    summary = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'arms': {}}
    print(f"=== Wave-10 Multi-Checkpoint OPD Live Status ({summary['checked_at_utc']}) ===")
    print(f"{'Arm':8s} | {'Platform/JobID':26s} | {'State':10s} | {'Step':6s} | {'Base':6s} | {'Best (Δ)':15s} | {'Latest 4Main [H / P / A / T]'}")
    print('-' * 120)

    for spec in ARMS:
        run_dir = ROOT / 'output' / spec.run_dir_name
        train_dir = run_dir / 'train'
        job_id = 'LOCAL-A100'
        state = 'INIT'
        if spec.is_local:
            if (run_dir / 'eval_comparison.json').exists():
                state = 'DONE'
            elif (train_dir / 'metrics.jsonl').exists() or (run_dir / 'local5_train.log').exists():
                state = 'RUNNING'
        else:
            zdir = run_dir / 'zenith'
            op_id = None
            if (zdir / 'submit_response.json').exists():
                op_id = json.loads((zdir / 'submit_response.json').read_text()).get('operation_id')
            j_match = jobs_by_name.get(spec.job_name)
            if j_match:
                job_id = j_match.get('job_id') or j_match.get('id') or 'pending'
                state = j_match.get('status') or 'UNKNOWN'
                write_private_json(zdir / 'latest_job.json', json.dumps(j_match, indent=2))
            elif op_id:
                sc_o, txt_o, _ = zenith_request('GET', f'/pt/api2/operations/{op_id}')
                if 200 <= sc_o < 300:
                    write_private_json(zdir / 'latest_operation.json', txt_o)
                    raw_od = json.loads(txt_o)
                    od = raw_od.get('operation') if isinstance(raw_od.get('operation'), dict) else raw_od
                    res = od.get('result') or {}
                    job_id = res.get('job_id') or f'op:{op_id[:10]}'
                    state = od.get('state') or od.get('status') or 'OP_WAIT'

        cur_step = 0
        if (train_dir / 'metrics.jsonl').exists():
            m_lines = [ln for ln in (train_dir / 'metrics.jsonl').read_text().splitlines() if ln.strip()]
            if m_lines:
                cur_step = int(json.loads(m_lines[-1]).get('step', 0))

        eval_rows = []
        if (train_dir / 'eval_curve.jsonl').exists():
            eval_rows = [json.loads(ln) for ln in (train_dir / 'eval_curve.jsonl').read_text().splitlines() if ln.strip()]

        base_str = '-'
        best_str = '-'
        lat_str = '-'
        base_val = None
        best_val = None
        best_step = None
        if eval_rows:
            base_val = float(eval_rows[0]['gdpa1_main4'])
            base_str = f'{base_val:.4f}'
            non0 = eval_rows[1:] if len(eval_rows) > 1 else eval_rows
            best_row = max(non0, key=lambda r: float(r['gdpa1_main4']))
            best_val = float(best_row['gdpa1_main4'])
            best_step = int(best_row['step'])
            best_str = f'{best_val:.4f} ({best_val - base_val:+.4f})@{best_step}'
            last = eval_rows[-1]
            gp = last.get('gdpa1_props', {})
            lat_str = (
                f"{last['gdpa1_main4']:.4f}@{last['step']} "
                f"[{gp.get('HIC', 0):.4f}/{gp.get('PR_CHO', 0):.4f}/{gp.get('AC-SINS_pH7.4', 0):.4f}/{gp.get('Titer', 0):.4f}]"
            )

        print(f"{spec.arm_id:8s} | {str(job_id)[:26]:26s} | {state:10s} | {cur_step:6d} | {base_str:6s} | {best_str:15s} | {lat_str}")
        summary['arms'][spec.arm_id] = {
            'job_name': spec.job_name,
            'job_id': job_id,
            'state': state,
            'step': cur_step,
            'max_steps': spec.max_steps,
            'base_gdpa1_main4': base_val,
            'best_gdpa1_main4': best_val,
            'best_step': best_step,
            'eval_points': len(eval_rows),
            'eval_comparison_done': (run_dir / 'eval_comparison.json').exists(),
        }

    out_path = ROOT / 'output/diagnostics/opd_wave10_live_status.json'
    out_path.write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
