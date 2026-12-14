"""Prepare strict official-VESM 3-stage Nanobody (Nb) & TCR Co-Distillation runs.

Mirrors `prepare_vesm_ab_strict.py` (`R1 min 1L` -> `R2 Top-4 mean 3L` -> `R3 final mean 24k`)
with expanded Codex-audited teacher pools and diagnosed Nb fixes:
  - Nb (`output/vesm_nb_strict_20261128`):
      * R1 Pool (8 external + ours_v12_82688 + frozen esmc_600m / dplm_650m):
        evonb_1, sanano, vhhbert, nanobert, antiberta2, ablang2, ophiuchus_ab, currab
      * R2 Top-4 (3-layer mutual evolution): evonb_1, sanano, antiberta2, ophiuchus_ab
      * Fixes applied: healthy external median target scale (target_mu=-6.80, target_sigma=3.40),
        student native mu_base=-3.7923, balanced bottom_lr_mult=1.0, anti-anisotropy iso_weight=0.1
        (iso_tau=0.82), gentler Phase B (lambda_v12_phase2=0.5), and fixed target scale across R1->R2->R3.
  - TCR (`output/vesm_tcr_strict_20261128`):
      * R1 Pool (8 external + ours_v12_82688 + frozen esmc_600m / dplm_650m):
        Full-chain: decodertcr_600m, decodertcr_650m, tcrlang_paired
        CDR3: cvc, sccvc, tcr_bert_posloss, tcr_bert_mlm, roberttcr
      * R2 Top-4 (3-layer mutual evolution): decodertcr_600m, decodertcr_650m, tcrlang_paired, sccvc
      * Fixes applied: balanced bottom_lr_mult=1.0 (avoiding 4x blk2-only drift), full complex pMHC/peptide coverage.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import subprocess

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
PYTHON = '/project_c20250601/251105016/conda/envs/pllm/bin/python'
V12_PARENT_CONFIG = (
    ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688/immune_config.json'
)


def build_nb_config() -> dict:
    ext = ['evonb_1', 'sanano', 'vhhbert', 'nanobert', 'antiberta2', 'ablang2', 'ophiuchus_ab', 'currab']
    ab_teachers = ['ours_v12_82688'] + ext + ['dplm_650m']
    fr_weights = {
        'ours_v12_82688': 0.15,
        'esmc_600m': 0.15,
        'dplm_650m': 0.10,
    }
    cdr_weights = {
        'ours_v12_82688': 0.20,
        'esmc_600m': 0.0,
        'dplm_650m': 0.0,
    }
    for t in ext:
        fr_weights[t] = 0.075   # 8 * 0.075 = 0.60 -> total FR = 1.00
        cdr_weights[t] = 0.10   # 8 * 0.10  = 0.80 -> total CDR = 1.00

    stats = {
        'ours_v12_82688': {'mu': -3.7923, 'sigma': 6.1260},
        'evonb_1': {'mu': -10.8213, 'sigma': 3.8015},
        'sanano': {'mu': -10.3121, 'sigma': 2.5534},
        'vhhbert': {'mu': -5.0633, 'sigma': 3.0189},
        'nanobert': {'mu': -9.0754, 'sigma': 3.3835},
        'antiberta2': {'mu': -8.3042, 'sigma': 3.8184},
        'ablang2': {'mu': -6.6869, 'sigma': 3.0137},
        'ophiuchus_ab': {'mu': -6.5242, 'sigma': 3.3959},
        'currab': {'mu': -6.7758, 'sigma': 3.8985},
        'esmc_600m': {'mu': -5.7732, 'sigma': 3.6018},
        'dplm_650m': {'mu': -6.8015, 'sigma': 3.3855},
    }
    spec = {
        'ab_teachers': ab_teachers,
        'general_teacher': 'esmc_600m',
        'fr_weights': fr_weights,
        'cdr_weights': cdr_weights,
        'ag_weights': {'esmc_600m': 1.0},
        'teacher_stats': stats,
        'target_mu': -6.80,
        'target_sigma': 3.40,
        'clip_min': -24.0,
        'clip_max': 6.0,
        'agg_mode': 'min',
    }
    return {
        'domain': 'nb',
        'out_root': ROOT / 'output/vesm_nb_strict_20261128',
        'ext_teachers': ext,
        'r2_keep': 'evonb_1,sanano,antiberta2,ophiuchus_ab',
        'r1_spec': spec,
        'bottom_lr_mult': 1.0,
        'mu_base': -3.7923,
        'iso_weight': 0.1,
        'iso_tau': 0.82,
        'lambda_v12_phase2': 0.5,
        'lambda_llr_phase2': 1.0,
        'master_port': 29571,
    }


def build_tcr_config() -> dict:
    full_ext = ['decodertcr_600m', 'decodertcr_650m', 'tcrlang_paired']
    cdr3_ext = ['sccvc', 'cvc', 'tcr_bert_posloss', 'tcr_bert_mlm', 'roberttcr']
    ext = full_ext + cdr3_ext
    ab_teachers = ['ours_v12_82688'] + ext + ['dplm_650m']
    fr_weights = {
        'ours_v12_82688': 0.16,
        'decodertcr_600m': 0.18,
        'decodertcr_650m': 0.18,
        'tcrlang_paired': 0.18,
        'sccvc': 0.0,
        'cvc': 0.0,
        'tcr_bert_posloss': 0.0,
        'tcr_bert_mlm': 0.0,
        'roberttcr': 0.0,
        'esmc_600m': 0.15,
        'dplm_650m': 0.15,
    }
    cdr_weights = {
        'ours_v12_82688': 0.16,
        'decodertcr_600m': 0.16,
        'decodertcr_650m': 0.16,
        'tcrlang_paired': 0.17,
        'sccvc': 0.07,
        'cvc': 0.07,
        'tcr_bert_posloss': 0.07,
        'tcr_bert_mlm': 0.07,
        'roberttcr': 0.07,
        'esmc_600m': 0.0,
        'dplm_650m': 0.0,
    }
    stats = {
        'ours_v12_82688': {'mu': -13.9701, 'sigma': 4.4610},
        'decodertcr_600m': {'mu': -13.0875, 'sigma': 6.0289},
        'decodertcr_650m': {'mu': -19.1520, 'sigma': 5.9458},
        'tcrlang_paired': {'mu': -1.1436, 'sigma': 2.9321},
        'sccvc': {'mu': -4.7510, 'sigma': 3.7735},
        'cvc': {'mu': -5.0825, 'sigma': 2.9988},
        'tcr_bert_posloss': {'mu': -5.0506, 'sigma': 2.4559},
        'tcr_bert_mlm': {'mu': -5.9902, 'sigma': 3.0566},
        'roberttcr': {'mu': -3.7633, 'sigma': 2.5624},
        'esmc_600m': {'mu': -4.3034, 'sigma': 3.4041},
        'dplm_650m': {'mu': -5.9616, 'sigma': 2.9292},
    }
    spec = {
        'ab_teachers': ab_teachers,
        'general_teacher': 'esmc_600m',
        'fr_weights': fr_weights,
        'cdr_weights': cdr_weights,
        'ag_weights': {'esmc_600m': 1.0},
        'teacher_stats': stats,
        'target_mu': -13.9701,
        'target_sigma': 4.4610,
        'clip_min': -24.0,
        'clip_max': 6.0,
        'agg_mode': 'min',
    }
    return {
        'domain': 'tcr',
        'out_root': ROOT / 'output/vesm_tcr_strict_20261128',
        'ext_teachers': ext,
        'r2_keep': 'decodertcr_600m,decodertcr_650m,tcrlang_paired,sccvc',
        'r1_spec': spec,
        'bottom_lr_mult': 1.0,
        'mu_base': None,
        'iso_weight': 0.0,
        'iso_tau': 0.82,
        'lambda_v12_phase2': 0.25,
        'lambda_llr_phase2': 1.0,
        'master_port': 29581,
    }


LAUNCHER_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail

DOMAIN="{domain}"
DOM_ROOT="{dom_root}"
R1_DIR="$DOM_ROOT/r1_min"
R1_TEACHERS_DIR="$DOM_ROOT/r1_teachers_1layer"
R2_DIR="$DOM_ROOT/r2_top4_mean"
R2_TEACHERS_DIR="$DOM_ROOT/r2_teachers_3layer"
R3_DIR="$DOM_ROOT/r3_final_student"

R1_SPEC="{r1_spec_path}"
R2_SPEC="$DOM_ROOT/r2_top4_mean_spec.json"
R2_TOP4_LIST="$DOM_ROOT/r2_top4_teachers.txt"
R3_SPEC="$DOM_ROOT/r3_final_mean_spec.json"
V12_CFG="{v12_cfg}"
EXT_TEACHERS=({ext_teachers})
R2_KEEP="{r2_keep}"
R1_TEACHER_STEPS="{r1_teacher_steps}"
R2_TEACHER_STEPS="{r2_teacher_steps}"
R2_NUM_LAYERS="{r2_num_layers}"
EXTRA_PREPARE_ARGS=({extra_prepare_args})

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
  echo "VERIFY_ONLY_PASSED strict_${{DOMAIN}}_vesm"
  exit 0
fi

PYTHONPATH="$R1_DIR/source" "$PY" -B "$R1_DIR/verify_nccl_runtime.py" --run "$R1_DIR" --out "$R1_DIR/runtime_preflight.json"

NPROC="${{MLP_WORKER_GPU:-8}}"
MASTER_PORT="${{MASTER_PORT:-{master_port}}}"

# =====================================================================
# ROUND 1: Full Pool Elementwise-MIN -> Last-1-Layer Mutual Evolution
# =====================================================================
echo "[$(date -u +%FT%TZ)] === [$DOMAIN-STRICT] STAGE 1A: Export Round-1 MIN LLR Cache ==="
if [[ ! -f "$R1_DIR/llr_cache/COMPLETE.json" ]]; then
  PYTHONPATH="$R1_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$MASTER_PORT" -- \\
    "$R1_DIR/source/scripts/research/train_v12_vesm_domain.py" export-llr --run="$R1_DIR" --device=cuda
fi

echo "[$(date -u +%FT%TZ)] === [$DOMAIN-STRICT] STAGE 1B: R1 External Teachers Last-1-Layer Distillation ==="
for TNAME in "${{EXT_TEACHERS[@]}}"; do
  TOUT="$R1_TEACHERS_DIR/$TNAME"
  if [[ -f "$TOUT/COMPLETE.json" ]]; then
    echo "[SKIP] R1 $TNAME already complete"
    continue
  fi
  echo "[$(date -u +%FT%TZ)] R1 Distilling (Last-1-Layer + Head): $TNAME"
  PYTHONPATH="$R1_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 1))" -- \\
    "$R1_DIR/source/scripts/research/train_vesm_teacher_lastlayer.py" \\
    --domain "$DOMAIN" \\
    --teacher "$TNAME" \\
    --index "$R1_DIR/${{DOMAIN}}_data/index.json" \\
    --llr-cache "$R1_DIR/llr_cache" \\
    --ensemble "$R1_SPEC" \\
    --v12-config "$V12_CFG" \\
    --out-dir "$TOUT" \\
    --max-steps "$R1_TEACHER_STEPS" \\
    --num-last-layers 1 \\
    --layer-lr-decay 0.9 \\
    --micro-batch 16 \\
    --grad-accum 2 \\
    --lr 1e-4 \\
    --head-lr-mult 2.0
done

echo "[$(date -u +%FT%TZ)] === [$DOMAIN-STRICT] STAGE 1C: V12-R1 Reference Checkpoint (12k steps) ==="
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
# ROUND 2: Top-4 Strongest -> MEAN Consensus -> Last-3-Layers Evolution
# =====================================================================
echo "[$(date -u +%FT%TZ)] === [$DOMAIN-STRICT] STAGE 2A: Re-calibrate R1 Top-4 & Build R2 MEAN Spec ==="
if [[ ! -f "$R2_SPEC" || ! -f "$R2_TOP4_LIST" ]]; then
  PYTHONPATH="$R1_DIR/source" "$PY" -B "$R1_DIR/source/scripts/research/build_r2_vesm_spec.py" \\
    --domain "$DOMAIN" \\
    --r1-ensemble "$R1_SPEC" \\
    --r1-teachers-dir "$R1_TEACHERS_DIR" \\
    --skip-v12 \\
    --keep-teachers "$R2_KEEP" \\
    --rank-report "$DOM_ROOT/r1_teacher_dev_ranking.json" \\
    --selected-list-out "$R2_TOP4_LIST" \\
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
    "${{EXTRA_PREPARE_ARGS[@]}}"
fi

echo "[$(date -u +%FT%TZ)] === [$DOMAIN-STRICT] STAGE 2B: Export Round-2 Top-4 MEAN LLR Cache ==="
if [[ ! -f "$R2_DIR/llr_cache/COMPLETE.json" ]]; then
  PYTHONPATH="$R2_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 3))" -- \\
    "$R2_DIR/source/scripts/research/train_v12_vesm_domain.py" export-llr --run="$R2_DIR" --device=cuda
fi

echo "[$(date -u +%FT%TZ)] === [$DOMAIN-STRICT] STAGE 2C: R2 Top-4 Mutual Evolution (Last-$R2_NUM_LAYERS-Layers + Head, MEAN target) ==="
mapfile -t TOP4_TEACHERS < "$R2_TOP4_LIST"
for TNAME in "${{TOP4_TEACHERS[@]}}"; do
  [[ -z "$TNAME" ]] && continue
  TOUT="$R2_TEACHERS_DIR/$TNAME"
  if [[ -f "$TOUT/COMPLETE.json" ]]; then
    echo "[SKIP] R2 $TNAME already complete"
    continue
  fi
  echo "[$(date -u +%FT%TZ)] R2 Evolving (Last-$R2_NUM_LAYERS-Layers + Head, warm-start R1): $TNAME"
  PYTHONPATH="$R2_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 4))" -- \\
    "$R2_DIR/source/scripts/research/train_vesm_teacher_lastlayer.py" \\
    --domain "$DOMAIN" \\
    --teacher "$TNAME" \\
    --index "$R2_DIR/${{DOMAIN}}_data/index.json" \\
    --llr-cache "$R2_DIR/llr_cache" \\
    --ensemble "$R2_SPEC" \\
    --v12-config "$V12_CFG" \\
    --init-delta "$R1_TEACHERS_DIR/$TNAME/lastlayer_delta.safetensors" \\
    --out-dir "$TOUT" \\
    --max-steps "$R2_TEACHER_STEPS" \\
    --num-last-layers "$R2_NUM_LAYERS" \\
    --layer-lr-decay 0.9 \\
    --micro-batch 16 \\
    --grad-accum 2 \\
    --lr 1e-4 \\
    --head-lr-mult 2.0
done

# =====================================================================
# STAGE 3: Re-calibrate R2 Top-4 -> Final MEAN Cache -> Distill V12-Expert
# =====================================================================
echo "[$(date -u +%FT%TZ)] === [$DOMAIN-STRICT] STAGE 3A: Re-calibrate R2 Top-4 & Build Final MEAN Spec ==="
if [[ ! -f "$R3_SPEC" ]]; then
  PYTHONPATH="$R2_DIR/source" "$PY" -B "$R2_DIR/source/scripts/research/build_r2_vesm_spec.py" \\
    --domain "$DOMAIN" \\
    --r1-ensemble "$R2_SPEC" \\
    --r1-teachers-dir "$R2_TEACHERS_DIR" \\
    --skip-v12 \\
    --rank-report "$DOM_ROOT/r2_teacher_dev_ranking.json" \\
    --out-spec "$R3_SPEC" \\
    --device cuda
fi

if [[ ! -f "$R3_DIR/plan.json" ]]; then
  PYTHONPATH="$R2_DIR/source" "$PY" -B "$R2_DIR/source/scripts/research/train_v12_vesm_domain.py" prepare \\
    --domain "$DOMAIN" \\
    --run "$R3_DIR" \\
    --ensemble "$R3_SPEC" \\
    --gpus 8 \\
    --global-batch 512 \\
    --micro-batch 16 \\
    --max-steps 24000 \\
    --warmup-steps 400 \\
    --eval-every 1000 \\
    "${{EXTRA_PREPARE_ARGS[@]}}"
fi

echo "[$(date -u +%FT%TZ)] === [$DOMAIN-STRICT] STAGE 3B: Export Final R2-Top-4 MEAN LLR Cache ==="
if [[ ! -f "$R3_DIR/llr_cache/COMPLETE.json" ]]; then
  PYTHONPATH="$R3_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 5))" -- \\
    "$R3_DIR/source/scripts/research/train_v12_vesm_domain.py" export-llr --run="$R3_DIR" --device=cuda
fi

echo "[$(date -u +%FT%TZ)] === [$DOMAIN-STRICT] STAGE 3C: Final V12-Expert-${{DOMAIN}} 77M Distillation (24k steps) ==="
if [[ ! -f "$R3_DIR/smoke/COMPLETE.json" ]]; then
  PYTHONPATH="$R3_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 6))" -- \\
    "$R3_DIR/source/scripts/research/train_v12_vesm_domain.py" smoke --run="$R3_DIR" --device=cuda
fi
R3_STEP=0
if [[ -f "$R3_DIR/train/latest.json" ]]; then
  R3_STEP=$("$PY" -c "import json; print(int(json.load(open('$R3_DIR/train/latest.json'))['step']))")
fi
if [[ "$R3_STEP" -lt 24000 ]]; then
  RESUME_ARGS=()
  if [[ "$R3_STEP" -gt 0 ]]; then
    R3_CKPT=$("$PY" -c "import json; print(json.load(open('$R3_DIR/train/latest.json'))['checkpoint'])")
    RESUME_ARGS=(--resume "$R3_CKPT")
  fi
  PYTHONPATH="$R3_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 6))" -- \\
    "$R3_DIR/source/scripts/research/train_v12_vesm_domain.py" train --run="$R3_DIR" --device=cuda "${{RESUME_ARGS[@]}}"
fi

echo "[$(date -u +%FT%TZ)] === [$DOMAIN-STRICT] VESM 3-STAGE (R1-MIN-1L -> R2-TOP4-MEAN-3L -> R3-FINAL-V12) COMPLETE! ==="
"""


def prepare_one(cfg: dict, r1_steps: int, r2_steps: int, r2_layers: int) -> Path:
    domain = cfg['domain']
    out_root: Path = cfg['out_root'].resolve()
    specs_dir = out_root / 'specs'
    specs_dir.mkdir(parents=True, exist_ok=True)
    spec_path = specs_dir / f'r1_min_{domain}_strict.json'
    spec_path.write_text(json.dumps(cfg['r1_spec'], indent=2) + '\n')

    extra_args = [
        '--bottom-lr-mult', str(cfg['bottom_lr_mult']),
        '--iso-weight', str(cfg['iso_weight']),
        '--iso-tau', str(cfg['iso_tau']),
        '--lambda-v12-phase2', str(cfg['lambda_v12_phase2']),
        '--lambda-llr-phase2', str(cfg['lambda_llr_phase2']),
    ]
    if cfg['mu_base'] is not None:
        extra_args.extend(['--mu-base', str(cfg['mu_base'])])

    r1_dir = out_root / 'r1_min'
    env = dict(os.environ, PYTHONPATH=str(ROOT), USE_TF='0')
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
            *extra_args,
        ]
        subprocess.run(cmd, env=env, check=True)

    launcher = out_root / f'launch_vesm_{domain}_strict.sh'
    launcher.write_text(LAUNCHER_TEMPLATE.format(
        domain=domain,
        dom_root=str(out_root),
        r1_spec_path=str(spec_path),
        v12_cfg=str(V12_PARENT_CONFIG),
        ext_teachers=' '.join(cfg['ext_teachers']),
        r2_keep=cfg['r2_keep'],
        r1_teacher_steps=r1_steps,
        r2_teacher_steps=r2_steps,
        r2_num_layers=r2_layers,
        extra_prepare_args=' '.join(extra_args),
        master_port=cfg['master_port'],
        python=PYTHON,
    ))
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    subprocess.run(['bash', str(launcher), '--verify-only'], check=True)
    print(f'[READY] Strict VESM {domain.upper()} 3-stage launcher: {launcher}', flush=True)
    return launcher


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--domains', default='nb,tcr')
    ap.add_argument('--r1-teacher-steps', type=int, default=3000)
    ap.add_argument('--r2-teacher-steps', type=int, default=3000)
    ap.add_argument('--r2-num-layers', type=int, default=3)
    args = ap.parse_args()
    builders = {'nb': build_nb_config, 'tcr': build_tcr_config}
    for d in [x.strip() for x in args.domains.split(',') if x.strip()]:
        prepare_one(builders[d](), args.r1_teacher_steps, args.r2_teacher_steps, args.r2_num_layers)


if __name__ == '__main__':
    main()
