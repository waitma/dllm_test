"""Prepare & optionally submit Wave-10 Multi-Checkpoint Antibody OPD Matrix (Arms 20-28 + Local-5).

Covers all 4 target checkpoint families requested on 2026-12-02:
  1. V12 CADD Diffusion (ckpt-104000 [0.4703] & ckpt-25637 [0.4734])
  2. Larger 300M Models (V14.1 300M ckpt-5000 [0.3722] & ckpt-11000 [0.3397], V12 300M ckpt-10336 [0.3755])
  3. Latest V14.1 77M Models (V14.1 BERT 77M ckpt-57000 [0.3890] & V14.1 Diff 77M ckpt-28000 [0.4400])
  4. Previously Trained 77M Models (V13 BERT 77M ckpt-206000 [0.4315] & V12 BERT 77M ckpt-82688 [0.4250])

Usage:
  python -B scripts/research/prepare_opd_wave10_multi_ckpt.py --prepare-only
  python -B scripts/research/prepare_opd_wave10_multi_ckpt.py --submit-cloud
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import stat
import time
import uuid

from scripts.research.zenith_api import request as zenith_request

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
PROJECT_ID = 'mx0qzaak7ec58gmqezjrdk5yb'
OFFERING_ID = '4t1wljq0txvl12f0s4h9r5hg9'  # A100-80GB-1
IMAGE_ID = 'vemlp-cn-beijing.cr.volces.com/preset-images/cuda:12.6.3-py3.10-ubuntu22.04'
DATA_INDEX = ROOT / 'output/immune_v11_unified_20261130/data/index.json'
P_IGGEN_DIR = ROOT / 'model_weights/ab_ar_teachers_20261201/p-IgGen'
PY_BIN = Path('/project_c20250601/251105016/conda/envs/pllm/bin/python')


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    job_name: str
    run_dir_name: str
    parent_ckpt: Path
    parent_label: str
    lr: float
    lambda_parent_kl: float
    cadd_continuous_prob: float
    batch_size: int
    grad_accum: int
    grad_checkpoint: bool
    ema_no_warmup: bool
    max_steps: int
    save_every: int
    seed: int
    check_cadd_sample: bool
    is_local: bool = False


ARMS: tuple[ArmSpec, ...] = (
    # --- Local-5: V12 CADD 104k CADD-Hybrid OPD on local A100 (zero preemption) ---
    ArmSpec(
        arm_id='local5',
        job_name='ab-opd-v12-cadd-104k-local5-caddpkl040',
        run_dir_name='ab_opd_v12_cadd_104k_local5_8t_fwdkl_caddpkl040_20261202',
        parent_ckpt=ROOT / 'output/v12_diffusion_resume25637_8gpu_20261119/train/checkpoint-104000',
        parent_label='parent_v12_cadd_104k',
        lr=8e-6,
        lambda_parent_kl=0.40,
        cadd_continuous_prob=0.5,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_no_warmup=True,
        max_steps=1000,
        save_every=100,
        seed=20261201,
        check_cadd_sample=True,
        is_local=True,
    ),
    # --- Arm 20: V12 CADD 104k Discrete-PKL OPD (ablation vs Local-5 + soup partner) ---
    ArmSpec(
        arm_id='arm20',
        job_name='ab-opd-v12-cadd-104k-arm20-discpkl040-low',
        run_dir_name='ab_opd_v12_cadd_104k_arm20_8t_fwdkl_discpkl040_low_20261202',
        parent_ckpt=ROOT / 'output/v12_diffusion_resume25637_8gpu_20261119/train/checkpoint-104000',
        parent_label='parent_v12_cadd_104k',
        lr=8e-6,
        lambda_parent_kl=0.40,
        cadd_continuous_prob=0.0,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_no_warmup=True,
        max_steps=1200,
        save_every=100,
        seed=20261202,
        check_cadd_sample=True,
    ),
    # --- Arm 21: V12 CADD 25637 (0.4734 parent) CADD-Hybrid OPD ---
    ArmSpec(
        arm_id='arm21',
        job_name='ab-opd-v12-cadd-25637-arm21-caddpkl040-low',
        run_dir_name='ab_opd_v12_cadd_25637_arm21_8t_fwdkl_caddpkl040_low_20261202',
        parent_ckpt=ROOT / 'output/v12_diffusion_resume10000_4gpu_20261118/train/checkpoint-25637',
        parent_label='parent_v12_cadd_25637',
        lr=8e-6,
        lambda_parent_kl=0.40,
        cadd_continuous_prob=0.5,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_no_warmup=True,
        max_steps=1200,
        save_every=100,
        seed=20261201,
        check_cadd_sample=True,
    ),
    # --- Arm 22: Larger 300M - V14.1 BERT 300M ckpt-5000 (0.3722 parent) ---
    ArmSpec(
        arm_id='arm22',
        job_name='ab-opd-v14-1-300m-5k-arm22-8t-fwdkl-pkl025-low',
        run_dir_name='ab_opd_v14_1_300m_5k_arm22_8t_fwdkl_dag_pkl025_low_20261202',
        parent_ckpt=ROOT / 'output/bert_v14_1_300m_v11_gb1024_low_20261130/auto_eval_snapshots/checkpoint-5000',
        parent_label='parent_v14_1_300m_5k',
        lr=1.0e-5,
        lambda_parent_kl=0.25,
        cadd_continuous_prob=0.0,
        batch_size=8,
        grad_accum=8,
        grad_checkpoint=True,
        ema_no_warmup=True,
        max_steps=1200,
        save_every=100,
        seed=20261201,
        check_cadd_sample=False,
    ),
    # --- Arm 23: Larger 300M - V14.1 BERT 300M ckpt-11000 (latest 300M, 0.3397 parent) ---
    ArmSpec(
        arm_id='arm23',
        job_name='ab-opd-v14-1-300m-11k-arm23-8t-fwdkl-pkl020-low',
        run_dir_name='ab_opd_v14_1_300m_11k_arm23_8t_fwdkl_dag_pkl020_low_20261202',
        parent_ckpt=ROOT / 'output/bert_v14_1_300m_v11_gb1024_low_20261130/auto_eval_snapshots/checkpoint-11000',
        parent_label='parent_v14_1_300m_11k',
        lr=1.2e-5,
        lambda_parent_kl=0.20,
        cadd_continuous_prob=0.0,
        batch_size=8,
        grad_accum=8,
        grad_checkpoint=True,
        ema_no_warmup=False,
        max_steps=1200,
        save_every=100,
        seed=20261201,
        check_cadd_sample=False,
    ),
    # --- Arm 24: Larger 300M - V12 BERT 300M ckpt-10336 (0.3755 parent) ---
    ArmSpec(
        arm_id='arm24',
        job_name='ab-opd-v12-300m-10336-arm24-8t-fwdkl-pkl025-low',
        run_dir_name='ab_opd_v12_300m_10336_arm24_8t_fwdkl_dag_pkl025_low_20261202',
        parent_ckpt=ROOT / 'output/bert_v12_300m_16gpu_gb2048_runtimefix_20261115/train/checkpoint-10336',
        parent_label='parent_v12_300m_10336',
        lr=1.0e-5,
        lambda_parent_kl=0.25,
        cadd_continuous_prob=0.0,
        batch_size=8,
        grad_accum=8,
        grad_checkpoint=True,
        ema_no_warmup=True,
        max_steps=1200,
        save_every=100,
        seed=20261201,
        check_cadd_sample=False,
    ),
    # --- Arm 25: Latest V14.1 BERT 77M ckpt-57000 (0.3890 parent, HIC=0.4611, Titer=0.3070) ---
    ArmSpec(
        arm_id='arm25',
        job_name='ab-opd-v14-1-77m-57k-arm25-8t-fwdkl-pkl030-low',
        run_dir_name='ab_opd_v14_1_77m_57k_arm25_8t_fwdkl_dag_pkl030_low_20261202',
        parent_ckpt=ROOT / 'output/bert_v14_1_77m_v11_gb1024_low_20261130/auto_eval_snapshots/checkpoint-57000',
        parent_label='parent_v14_1_77m_57k',
        lr=1.2e-5,
        lambda_parent_kl=0.30,
        cadd_continuous_prob=0.0,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_no_warmup=True,
        max_steps=1200,
        save_every=100,
        seed=20261201,
        check_cadd_sample=False,
    ),
    # --- Arm 26: Latest V14.1 Diffusion 77M ckpt-28000 (0.4400 parent) ---
    ArmSpec(
        arm_id='arm26',
        job_name='ab-opd-v14-1-diff-28k-arm26-8t-fwdkl-caddpkl035-low',
        run_dir_name='ab_opd_v14_1_diff_28k_arm26_8t_fwdkl_caddpkl035_low_20261202',
        parent_ckpt=ROOT / 'output/diff_v14_1_77m_v11_gb1024_low_20261130/auto_eval_snapshots/checkpoint-28000',
        parent_label='parent_v14_1_diff_28k',
        lr=1.0e-5,
        lambda_parent_kl=0.35,
        cadd_continuous_prob=0.5,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_no_warmup=True,
        max_steps=1200,
        save_every=100,
        seed=20261201,
        check_cadd_sample=True,
    ),
    # --- Arm 27: Previously Trained V13 BERT 77M ckpt-206000 (0.4315 parent) ---
    ArmSpec(
        arm_id='arm27',
        job_name='ab-opd-v13-77m-206k-arm27-8t-fwdkl-pkl035-low',
        run_dir_name='ab_opd_v13_77m_206k_arm27_8t_fwdkl_dag_pkl035_low_20261202',
        parent_ckpt=ROOT / 'output/bert_v13_77m_v12lr_v10_8gpu_gb512_low_20261127/checkpoints/checkpoint-206000',
        parent_label='parent_v13_77m_206k',
        lr=1.0e-5,
        lambda_parent_kl=0.35,
        cadd_continuous_prob=0.0,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_no_warmup=True,
        max_steps=1200,
        save_every=100,
        seed=20261201,
        check_cadd_sample=False,
    ),
    # --- Arm 28: Previously Trained V12 BERT 77M ckpt-82688 (0.4250 parent) ---
    ArmSpec(
        arm_id='arm28',
        job_name='ab-opd-v12-77m-82688-arm28-8t-fwdkl-pkl030-low',
        run_dir_name='ab_opd_v12_77m_82688_arm28_8t_fwdkl_dag_pkl030_low_20261202',
        parent_ckpt=ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688',
        parent_label='parent_v12_77m_82688',
        lr=1.2e-5,
        lambda_parent_kl=0.30,
        cadd_continuous_prob=0.0,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_no_warmup=True,
        max_steps=1200,
        save_every=100,
        seed=20261201,
        check_cadd_sample=False,
    ),
)


def render_launch_sh(spec: ArmSpec, run_dir: Path) -> str:
    train_dir = run_dir / 'train'
    extra_flags = []
    if spec.cadd_continuous_prob > 0.0:
        extra_flags.append(f'--cadd-continuous-prob {spec.cadd_continuous_prob}')
    if spec.ema_no_warmup:
        extra_flags.append('--ema-no-warmup')
    if spec.grad_checkpoint:
        extra_flags.append('--grad-checkpoint')
    extra_flag_str = (' \\\n  ' + ' \\\n  '.join(extra_flags)) if extra_flags else ''

    ckpt_eval_lines = [f'  --ckpt "{spec.parent_label}=${{PARENT_CKPT}}" \\']
    for s in range(spec.save_every, spec.max_steps + 1, spec.save_every):
        ckpt_eval_lines.append(f'  --ckpt "opd_step{s}=${{TRAIN_DIR}}/checkpoint-{s}" \\')
    if spec.check_cadd_sample:
        ckpt_eval_lines.append('  --check-cadd-sample \\')
    ckpt_eval_block = '\n'.join(ckpt_eval_lines)

    return f"""#!/usr/bin/env bash
set -euo pipefail

ROOT="{ROOT}"
RUN_DIR="{run_dir}"
TRAIN_DIR="${{RUN_DIR}}/train"
PARENT_CKPT="{spec.parent_ckpt}"
DATA_INDEX="{DATA_INDEX}"
PY="{PY_BIN}"

export PYTHONPATH="${{ROOT}}"
export USE_TF=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

mkdir -p "${{RUN_DIR}}" "${{TRAIN_DIR}}"

echo "=== [preflight] Host & GPU ECC check ({spec.arm_id}) ==="
hostname
date -u
nvidia-smi
ECC_ERR=$(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader | tr -d ' ' | head -n 1)
echo "GPU0 volatile uncorrected ECC: ${{ECC_ERR}}"
if [[ "${{ECC_ERR}}" != "0" && "${{ECC_ERR}}" != "[N/A]" && "${{ECC_ERR}}" != "N/A" ]]; then
  echo "FATAL: Non-zero uncorrectable ECC error on GPU0: ${{ECC_ERR}}" >&2
  exit 1
fi

"${{PY}}" -B -c "import torch; assert torch.cuda.is_available(); x = torch.randn(256, 256, device='cuda'); y = (x @ x).sum().item(); print('CUDA_OK', torch.cuda.get_device_name(0), round(y, 3))"

echo "=== [train] {spec.arm_id}: {spec.job_name} ==="
"${{PY}}" -B "${{ROOT}}/scripts/research/train_ab_opd_simple_v1.py" \\
  --parent-dir "${{PARENT_CKPT}}" \\
  --data-index "${{DATA_INDEX}}" \\
  --out-dir "${{TRAIN_DIR}}" \\
  --teachers ablang2,currab,igbert,balm_paired,antiberta2,ophiuchus_ab,dplm_650m \\
  --ar-teacher "p_iggen={P_IGGEN_DIR}" \\
  --ar-max-sites 12 \\
  --teacher-sampling random \\
  --loss-type forward_kl \\
  --temperature 1.5 \\
  --lambda-opd 1.0 \\
  --lambda-mlm 0.5 \\
  --lambda-parent-kl {spec.lambda_parent_kl} \\
  --lambda-iso 0.05 \\
  --rollout-steps 3 \\
  --rollout-temp 0.55 \\
  --mask-ratio-min 0.10 \\
  --mask-ratio-max 0.30 \\
  --on-policy-prob 0.5 \\
  --cdr-weight 2.0 \\
  --cdr-oversample 2.0 \\
  --ema-decay 0.995{extra_flag_str} \\
  --max-steps {spec.max_steps} \\
  --batch-size {spec.batch_size} \\
  --grad-accum {spec.grad_accum} \\
  --lr {spec.lr} \\
  --calibrate-samples 256 \\
  --eval-every 100 \\
  --save-every {spec.save_every} \\
  --seed {spec.seed}

echo "=== [eval] Parent vs OPD checkpoints (GDPa1 4-Main) ==="
"${{PY}}" -B "${{ROOT}}/scripts/research/eval_ab_opd_multi.py" \\
{ckpt_eval_block}
  --out "${{RUN_DIR}}/eval_comparison.json"

echo "=== [ALL DONE] $(date -u) ==="
"""


def write_private_json(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, 'w') as stream:
        stream.write(text)


def prepare_all() -> list[tuple[ArmSpec, Path]]:
    prepared = []
    for spec in ARMS:
        if not spec.parent_ckpt.is_dir() or not (spec.parent_ckpt / 'model.safetensors').is_file():
            raise FileNotFoundError(f'Parent checkpoint missing for {spec.arm_id}: {spec.parent_ckpt}')
        run_dir = ROOT / 'output' / spec.run_dir_name
        run_dir.mkdir(parents=True, exist_ok=True)
        launch_path = run_dir / 'launch.sh'
        launch_path.write_text(render_launch_sh(spec, run_dir))
        launch_path.chmod(launch_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        if not spec.is_local:
            zdir = run_dir / 'zenith'
            zdir.mkdir(parents=True, exist_ok=True)
            req = {
                'name': spec.job_name,
                'entrypoint': f'bash {launch_path}',
                'project_id': PROJECT_ID,
                'image_id': IMAGE_ID,
                'execution_class': 'low_priority',
                'replicas': 1,
                'resource_zone': '5',
            }
            (zdir / 'request.json').write_text(json.dumps(req, indent=2) + '\n')
            key_file = zdir / 'idempotency_key.txt'
            if not key_file.exists():
                write_private_json(key_file, f'opd-w10-{spec.arm_id}-{uuid.uuid4().hex[:16]}\n')
        prepared.append((spec, run_dir))
        print(f'[prepared] {spec.arm_id:8s} -> {run_dir}', flush=True)
    return prepared


def submit_cloud(prepared: list[tuple[ArmSpec, Path]], spacing_sec: float = 12.0) -> None:
    receipts = {}
    cloud_specs = [(s, d) for s, d in prepared if not s.is_local]
    for idx, (spec, run_dir) in enumerate(cloud_specs):
        zdir = run_dir / 'zenith'
        resp_file = zdir / 'submit_response.json'
        if resp_file.exists():
            print(f'[skip] {spec.arm_id} already has submit_response.json', flush=True)
            continue
        body = json.loads((zdir / 'request.json').read_text())
        key = (zdir / 'idempotency_key.txt').read_text().strip()
        status_code, text, _ = zenith_request(
            'POST', f'/pt/api2/compute-offerings/{OFFERING_ID}/jobs', body=body, key=key
        )
        write_private_json(resp_file, text)
        resp_json = json.loads(text)
        op_id = resp_json.get('operation_id') or resp_json.get('id')
        print(f'[submitted] {spec.arm_id} ({spec.job_name}): HTTP {status_code} | op_id={op_id}', flush=True)
        if not (200 <= status_code < 300):
            raise RuntimeError(f'Submission failed for {spec.arm_id}: HTTP {status_code} -> {resp_file}')
        if idx + 1 < len(cloud_specs):
            time.sleep(spacing_sec)
        # Poll operation once after spacing to capture job_id if ready
        if op_id:
            sc_op, txt_op, _ = zenith_request('GET', f'/pt/api2/operations/{op_id}')
            write_private_json(zdir / 'operation_initial.json', txt_op)
            op_data = json.loads(txt_op) if 200 <= sc_op < 300 else {}
            receipts[spec.arm_id] = {
                'job_name': spec.job_name,
                'run_dir': str(run_dir),
                'operation_id': op_id,
                'op_status': op_data.get('status'),
                'result': op_data.get('result'),
            }
            print(f'  -> op check: status={op_data.get("status")} result={op_data.get("result")}', flush=True)

    manifest_path = ROOT / 'output/diagnostics/opd_wave10_submission_manifest_20261202.json'
    manifest_path.write_text(json.dumps(receipts, indent=2) + '\n')
    print(f'[done] Saved Wave-10 submission manifest -> {manifest_path}', flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--submit-cloud', action='store_true')
    p.add_argument('--spacing-sec', type=float, default=12.0)
    args = p.parse_args()

    prepared = prepare_all()
    if args.submit_cloud and not args.prepare_only:
        submit_cloud(prepared, spacing_sec=args.spacing_sec)


if __name__ == '__main__':
    main()
