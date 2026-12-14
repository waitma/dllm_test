"""Prepare unified 3-domain (Ab / Nb / TCR) VESM Multi-Round Co-Distillation runs.

Strictly follows VESM protocol:
- Round 1 (agg_mode='min'):
    1A. Export shared Jagged Memmap LLR Cache using elementwise min over standardized teachers.
    1B. Distill each external domain teacher (Last-1-Layer + Head ONLY, 3000 steps on 8xA100).
        Frozen general protein anchors (esmc_600m, dplm_650m) are NEVER updated.
    1C. Distill our V12-77M (lightweight full-param, bottom_lr_mult=0.2, 12000 steps) -> V12-R1.
- Round 2 (agg_mode='mean'):
    2A. Re-calibrate (mu, sigma) of all R1-evolved external teachers + V12-R1 on V10 valid shards.
    2B. Export Round-2 mean LLR Cache using R1-evolved teachers + V12-R1 + frozen anchors.
    2C. Distill final strongest V12-77M (bottom_lr_mult=0.2, 24000 steps) -> V12-R2.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
OUT_ROOT = ROOT / 'output/vesm_multiround_20261126'
PYTHON = '/project_c20250601/251105016/conda/envs/pllm/bin/python'

DOMAIN_CONFIGS = {
    'ab': {
        'external_teachers': ['ablang2', 'igbert', 'antiberta2'],
        'r1_spec': {
            'ab_teachers': ['ours_v12_82688', 'ablang2', 'igbert', 'antiberta2'],
            'general_teacher': 'esmc_600m',
            'fr_weights': {
                'ours_v12_82688': 0.25,
                'ablang2': 0.20,
                'igbert': 0.20,
                'antiberta2': 0.20,
                'esmc_600m': 0.15,
            },
            'cdr_weights': {
                'ours_v12_82688': 0.25,
                'ablang2': 0.25,
                'igbert': 0.25,
                'antiberta2': 0.25,
                'esmc_600m': 0.0,
            },
            'ag_weights': {'esmc_600m': 1.0},
            'teacher_stats': {
                'ours_v12_82688': {'mu': -7.4246439933776855, 'sigma': 6.2800068855285645},
                'ablang2': {'mu': -8.631376266479492, 'sigma': 3.266960620880127},
                'igbert': {'mu': -13.93704605102539, 'sigma': 4.892765998840332},
                'antiberta2': {'mu': -13.166182518005371, 'sigma': 4.338430404663086},
                'esmc_600m': {'mu': -6.454379558563232, 'sigma': 3.4962899684906006},
            },
            'target_mu': -7.4246439933776855,
            'target_sigma': 6.2800068855285645,
            'clip_min': -24.0,
            'clip_max': 6.0,
            'agg_mode': 'min',
        },
    },
    'nb': {
        'external_teachers': ['sanano', 'vhhbert', 'nanobert'],
        'r1_spec': {
            'ab_teachers': ['ours_v12_82688', 'sanano', 'vhhbert', 'nanobert', 'dplm_650m'],
            'general_teacher': 'esmc_600m',
            'fr_weights': {
                'ours_v12_82688': 0.20,
                'sanano': 0.20,
                'vhhbert': 0.10,
                'nanobert': 0.10,
                'esmc_600m': 0.20,
                'dplm_650m': 0.20,
            },
            'cdr_weights': {
                'ours_v12_82688': 0.25,
                'sanano': 0.35,
                'vhhbert': 0.20,
                'nanobert': 0.20,
                'esmc_600m': 0.0,
                'dplm_650m': 0.0,
            },
            'ag_weights': {'esmc_600m': 1.0},
            'teacher_stats': {
                'ours_v12_82688': {'mu': -3.698395252227783, 'sigma': 6.193586826324463},
                'sanano': {'mu': -10.3015, 'sigma': 2.5641},
                'vhhbert': {'mu': -5.067264556884766, 'sigma': 3.0214309692382812},
                'nanobert': {'mu': -8.990571022033691, 'sigma': 3.393325090408325},
                'dplm_650m': {'mu': -6.43784236907959, 'sigma': 3.280604600906372},
                'esmc_600m': {'mu': -5.767481327056885, 'sigma': 3.6028573513031006},
            },
            'target_mu': -3.698395252227783,
            'target_sigma': 6.193586826324463,
            'clip_min': -24.0,
            'clip_max': 6.0,
            'agg_mode': 'min',
        },
    },
    'tcr': {
        'external_teachers': ['decodertcr_600m', 'tcrlang_paired', 'tcr_bert_mlm', 'roberttcr'],
        'r1_spec': {
            'ab_teachers': [
                'ours_v12_82688',
                'decodertcr_600m',
                'tcrlang_paired',
                'tcr_bert_mlm',
                'roberttcr',
                'dplm_650m',
            ],
            'general_teacher': 'esmc_600m',
            'fr_weights': {
                'ours_v12_82688': 0.20,
                'decodertcr_600m': 0.25,
                'tcrlang_paired': 0.25,
                'tcr_bert_mlm': 0.0,
                'roberttcr': 0.0,
                'esmc_600m': 0.15,
                'dplm_650m': 0.15,
            },
            'cdr_weights': {
                'ours_v12_82688': 0.20,
                'decodertcr_600m': 0.30,
                'tcrlang_paired': 0.20,
                'tcr_bert_mlm': 0.15,
                'roberttcr': 0.15,
                'esmc_600m': 0.0,
                'dplm_650m': 0.0,
            },
            'ag_weights': {'esmc_600m': 1.0},
            'teacher_stats': {
                'ours_v12_82688': {'mu': -13.970148086547852, 'sigma': 4.4610276222229},
                'decodertcr_600m': {'mu': -12.7655, 'sigma': 6.0535},
                'tcrlang_paired': {'mu': -1.1436357498168945, 'sigma': 2.9320452213287354},
                'tcr_bert_mlm': {'mu': -5.990237712860107, 'sigma': 3.056629180908203},
                'roberttcr': {'mu': -3.7744, 'sigma': 2.5531},
                'dplm_650m': {'mu': -6.226099967956543, 'sigma': 2.892291784286499},
                'esmc_600m': {'mu': -4.303412914276123, 'sigma': 3.4040632247924805},
            },
            'target_mu': -13.970148086547852,
            'target_sigma': 4.4610276222229,
            'clip_min': -24.0,
            'clip_max': 6.0,
            'agg_mode': 'min',
        },
    },
}


LAUNCHER_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail

DOMAIN="{domain}"
DOM_ROOT="{dom_root}"
R1_DIR="$DOM_ROOT/r1"
R1_TEACHERS_DIR="$DOM_ROOT/r1_teachers"
R2_DIR="$DOM_ROOT/r2"
R1_SPEC="{r1_spec_path}"
R2_SPEC="$DOM_ROOT/r2_ensemble_spec.json"
EXT_TEACHERS=({ext_teachers})

PY="{python}"
TORCHRUN="/project_c20250601/251105016/conda/envs/pllm/bin/torchrun"
export USE_TF=0
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NCCL_SHM_DISABLE=0
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_NET=Socket
export NCCL_CUMEM_HOST_ENABLE=0
export NCCL_VERSION=2.31.2
export LD_PRELOAD="$R1_DIR/runtime/libnccl.so.2:${{LD_PRELOAD:-}}"

if [[ "${{1:-}}" == "--verify-only" ]]; then
  PYTHONPATH="$R1_DIR/source" "$PY" -B "$R1_DIR/verify_nccl_runtime.py" --run "$R1_DIR" --out "$R1_DIR/runtime_preflight.json"
  PYTHONPATH="$R1_DIR/source" "$PY" -B "$R1_DIR/source/scripts/research/train_v12_vesm_domain.py" verify --run "$R1_DIR"
  echo "VERIFY_ONLY_PASSED domain=$DOMAIN"
  exit 0
fi

# NCCL runtime preflight
PYTHONPATH="$R1_DIR/source" "$PY" -B "$R1_DIR/verify_nccl_runtime.py" --run "$R1_DIR" --out "$R1_DIR/runtime_preflight.json"

NPROC="${{MLP_WORKER_GPU:-8}}"
MASTER_PORT="${{MASTER_PORT:-29541}}"

# =====================================================================
# ROUND 1: Elementwise-MIN consensus LLR -> Mutual Distillation
# =====================================================================
echo "[$(date -u +%FT%TZ)] === [$DOMAIN] STAGE 1A: Export Round-1 MIN LLR Cache ==="
if [[ ! -f "$R1_DIR/llr_cache/COMPLETE.json" ]]; then
  PYTHONPATH="$R1_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$MASTER_PORT" -- \\
    "$R1_DIR/source/scripts/research/train_v12_vesm_domain.py" export-llr --run="$R1_DIR" --device=cuda
fi

echo "[$(date -u +%FT%TZ)] === [$DOMAIN] STAGE 1B: External Domain Teachers Last-1-Layer Distillation ==="
for TNAME in "${{EXT_TEACHERS[@]}}"; do
  TOUT="$R1_TEACHERS_DIR/$TNAME"
  if [[ -f "$TOUT/COMPLETE.json" ]]; then
    echo "[SKIP] $TNAME already complete"
    continue
  fi
  echo "[$(date -u +%FT%TZ)] Distilling external teacher (Last-Layer+Head): $TNAME"
  PYTHONPATH="$R1_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 1))" -- \\
    "$R1_DIR/source/scripts/research/train_vesm_teacher_lastlayer.py" \\
    --domain "$DOMAIN" \\
    --teacher "$TNAME" \\
    --index "$R1_DIR/${{DOMAIN}}_data/index.json" \\
    --llr-cache "$R1_DIR/llr_cache" \\
    --ensemble "$R1_SPEC" \\
    --v12-config "/project_c20250601/251105016/project/dllm_test/output/v12_checkpoint_transfer_20261111/train/checkpoint-82688/immune_config.json" \\
    --out-dir "$TOUT" \\
    --max-steps 3000 \\
    --micro-batch 16 \\
    --grad-accum 2 \\
    --lr 1e-4 \\
    --head-lr-mult 2.0
done

echo "[$(date -u +%FT%TZ)] === [$DOMAIN] STAGE 1C: V12-77M Round-1 Distillation (12k steps) ==="
if [[ ! -f "$R1_DIR/smoke/COMPLETE.json" ]]; then
  PYTHONPATH="$R1_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 2))" -- \\
    "$R1_DIR/source/scripts/research/train_v12_vesm_domain.py" smoke --run="$R1_DIR" --device=cuda
fi
R1_STEP=0
if [[ -f "$R1_DIR/train/latest.json" ]]; then
  R1_STEP=$("$PY" -c "import json; print(int(json.load(open('$R1_DIR/train/latest.json'))['step']))")
fi
if [[ "$R1_STEP" -lt 12000 ]]; then
  RESUME_ARGS=()
  if [[ "$R1_STEP" -gt 0 ]]; then
    R1_CKPT=$("$PY" -c "import json; print(json.load(open('$R1_DIR/train/latest.json'))['checkpoint'])")
    RESUME_ARGS=(--resume "$R1_CKPT")
  fi
  PYTHONPATH="$R1_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 2))" -- \\
    "$R1_DIR/source/scripts/research/train_v12_vesm_domain.py" train --run="$R1_DIR" --device=cuda "${{RESUME_ARGS[@]}}"
fi

# =====================================================================
# ROUND 2: Evolved Teachers MEAN consensus LLR -> Final Strongest V12
# =====================================================================
echo "[$(date -u +%FT%TZ)] === [$DOMAIN] STAGE 2A: Re-calibrate R1 Teachers & Build Round-2 MEAN Spec ==="
R1_FINAL_CKPT=$("$PY" -c "import json; print(json.load(open('$R1_DIR/train/latest.json'))['checkpoint'])")
if [[ ! -f "$R2_SPEC" ]]; then
  PYTHONPATH="$R1_DIR/source" "$PY" -B "$R1_DIR/source/scripts/research/build_r2_vesm_spec.py" \\
    --domain "$DOMAIN" \\
    --r1-ensemble "$R1_SPEC" \\
    --r1-teachers-dir "$R1_TEACHERS_DIR" \\
    --r1-v12-ckpt "$R1_FINAL_CKPT" \\
    --out-spec "$R2_SPEC" \\
    --device cuda
fi

if [[ ! -f "$R2_DIR/plan.json" ]]; then
  PYTHONPATH="$R1_DIR/source" "$PY" -B "$R1_DIR/source/scripts/research/train_v12_vesm_domain.py" prepare \\
    --domain "$DOMAIN" \\
    --run "$R2_DIR" \\
    --ensemble "$R2_SPEC" \\
    --gpus 8 \\
    --global-batch 512 \\
    --micro-batch 16 \\
    --max-steps 24000 \\
    --warmup-steps 400 \\
    --eval-every 1000 \\
    --bottom-lr-mult 0.2
fi

echo "[$(date -u +%FT%TZ)] === [$DOMAIN] STAGE 2B: Export Round-2 MEAN LLR Cache ==="
if [[ ! -f "$R2_DIR/llr_cache/COMPLETE.json" ]]; then
  PYTHONPATH="$R2_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 3))" -- \\
    "$R2_DIR/source/scripts/research/train_v12_vesm_domain.py" export-llr --run="$R2_DIR" --device=cuda
fi

echo "[$(date -u +%FT%TZ)] === [$DOMAIN] STAGE 2C: V12-77M Round-2 Final Distillation (24k steps) ==="
if [[ ! -f "$R2_DIR/smoke/COMPLETE.json" ]]; then
  PYTHONPATH="$R2_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 4))" -- \\
    "$R2_DIR/source/scripts/research/train_v12_vesm_domain.py" smoke --run="$R2_DIR" --device=cuda
fi
R2_STEP=0
if [[ -f "$R2_DIR/train/latest.json" ]]; then
  R2_STEP=$("$PY" -c "import json; print(int(json.load(open('$R2_DIR/train/latest.json'))['step']))")
fi
if [[ "$R2_STEP" -lt 24000 ]]; then
  RESUME_ARGS=()
  if [[ "$R2_STEP" -gt 0 ]]; then
    R2_CKPT=$("$PY" -c "import json; print(json.load(open('$R2_DIR/train/latest.json'))['checkpoint'])")
    RESUME_ARGS=(--resume "$R2_CKPT")
  fi
  PYTHONPATH="$R2_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 4))" -- \\
    "$R2_DIR/source/scripts/research/train_v12_vesm_domain.py" train --run="$R2_DIR" --device=cuda "${{RESUME_ARGS[@]}}"
fi

echo "[$(date -u +%FT%TZ)] === [$DOMAIN] VESM MULTI-ROUND (R1-MIN -> R2-MEAN) ALL COMPLETE! ==="
"""


def main():
    specs_dir = OUT_ROOT / 'specs'
    specs_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), USE_TF='0')

    for domain, cfg in DOMAIN_CONFIGS.items():
        spec_path = specs_dir / f'r1_min_{domain}.json'
        spec_path.write_text(json.dumps(cfg['r1_spec'], indent=2) + '\n')

        dom_root = OUT_ROOT / domain
        r1_dir = dom_root / 'r1'
        if not (r1_dir / 'plan.json').is_file():
            cmd = [
                PYTHON, '-B', str(ROOT / 'scripts/research/train_v12_vesm_domain.py'),
                'prepare',
                '--domain', domain,
                '--run', str(r1_dir),
                '--ensemble', str(spec_path),
                '--gpus', '8',
                '--global-batch', '512',
                '--micro-batch', '16',
                '--max-steps', '12000',
                '--warmup-steps', '300',
                '--eval-every', '1000',
                '--bottom-lr-mult', '0.2',
            ]
            subprocess.run(cmd, env=env, check=True)

        launcher = dom_root / 'launch_vesm_multiround.sh'
        launcher.write_text(LAUNCHER_TEMPLATE.format(
            domain=domain,
            dom_root=str(dom_root),
            r1_spec_path=str(spec_path),
            ext_teachers=' '.join(cfg['external_teachers']),
            python=PYTHON,
        ))
        launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        subprocess.run(['bash', str(launcher), '--verify-only'], check=True)
        print(f'[READY] {domain}: {launcher}', flush=True)


if __name__ == '__main__':
    main()
