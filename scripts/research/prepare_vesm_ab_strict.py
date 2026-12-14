"""Prepare strict official-VESM 3-stage Antibody Co-Distillation run (with Ophiuchus-Ab & Top-4 R2 3-layer evolution).

Activate pllm, then run:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/prepare_vesm_ab_strict.py

Faithfully mirrors official `ntranoslab/vesm` (`esmin.json` -> `r2_UPh.json` -> final compression):
  - Round 1 (agg_mode='min', Full Ab Pool = 7 Ab models + frozen ESMC-600M):
      1A. Export shared Jagged Memmap LLR cache (elementwise-min across standardized pool).
      1B. Mutually evolve ALL 6 external Ab teachers (ophiuchus_ab, currab, igbert, ablang2,
          antiberta2, balm_paired) with ONLY Last-1-Layer + Final LN + MLM Head (3,000 steps).
      1C. Distill V12-R1 (12,000 steps, bottom_lr_mult=0.2) as intermediate reference checkpoint.
  - Round 2 (agg_mode='mean', Top-4 Strongest Models -> Last-3-Layers Mutual Evolution):
      2A. Evaluate R1-evolved external Ab teachers on dev m396 + re-calibrate (mu, sigma) on valid/oas;
          select Top-4 strongest teachers -> emit r2_top4_mean_spec.json (agg_mode='mean').
      2B. Export Round-2 Top-4 MEAN LLR cache across all 40 Ab shards.
      2C. Warm-start each of the Top-4 external teachers from its R1 delta (--init-delta) and
          mutually evolve ONLY Last-3-Layers + Final LN + MLM Head (layer_lr_decay=0.9, 3,000 steps).
  - Stage 3 (Final Compression: R2-Evolved Top-4 MEAN -> V12-Expert-Ab 77M):
      3A. Re-calibrate R2 3-layer-evolved Top-4 teachers on valid/oas + record R2 dev m396 scores ->
          emit r3_final_mean_spec.json (agg_mode='mean').
      3B. Export Final MEAN LLR cache across all 40 Ab shards.
      3C. Distill final V12-Expert-Ab 77M (24,000 steps, bottom_lr_mult=0.2, native V12 anchor + Scheme A).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import subprocess

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
DEFAULT_OUT_ROOT = ROOT / 'output/vesm_ab_strict_20261128'
PYTHON = '/project_c20250601/251105016/conda/envs/pllm/bin/python'
V12_PARENT_CONFIG = (
    ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688/immune_config.json'
)

FULL_AB_EXTERNAL_TEACHERS = [
    'ophiuchus_ab',
    'currab',
    'igbert',
    'ablang2',
    'antiberta2',
    'balm_paired',
]


def build_r1_spec(include_antiberta2: bool = True) -> tuple[list[str], dict]:
    ext = list(FULL_AB_EXTERNAL_TEACHERS)
    if not include_antiberta2:
        ext = [t for t in ext if t != 'antiberta2']

    ab_teachers = ['ours_v12_82688'] + ext
    n_ext = len(ext)
    v12_fr = 0.13 if n_ext == 6 else 0.15
    v12_cdr = 0.16 if n_ext == 6 else 0.15
    esmc_fr = 0.15
    ext_fr = round((1.0 - v12_fr - esmc_fr) / n_ext, 6)
    ext_cdr = round((1.0 - v12_cdr) / n_ext, 6)

    fr_weights = {'ours_v12_82688': v12_fr, 'esmc_600m': esmc_fr}
    cdr_weights = {'ours_v12_82688': v12_cdr, 'esmc_600m': 0.0}
    for t in ext:
        fr_weights[t] = ext_fr
        cdr_weights[t] = ext_cdr

    # Stage-0 calibrated stats from teacher_screening_report.json & ophiuchus_ab_stage0_report.json
    all_stats = {
        'ours_v12_82688': {'mu': -7.4246439933776855, 'sigma': 6.2800068855285645},
        'ophiuchus_ab': {'mu': -9.569038391113281, 'sigma': 3.5644140243530273},
        'currab': {'mu': -13.462862014770508, 'sigma': 5.586304664611816},
        'igbert': {'mu': -13.93704605102539, 'sigma': 4.892765998840332},
        'ablang2': {'mu': -8.631376266479492, 'sigma': 3.266960620880127},
        'antiberta2': {'mu': -13.166182518005371, 'sigma': 4.338430404663086},
        'balm_paired': {'mu': -16.253236770629883, 'sigma': 6.123099327087402},
        'esmc_600m': {'mu': -6.454379558563232, 'sigma': 3.4962899684906006},
    }
    stats = {k: all_stats[k] for k in ab_teachers + ['esmc_600m']}

    spec = {
        'ab_teachers': ab_teachers,
        'general_teacher': 'esmc_600m',
        'fr_weights': fr_weights,
        'cdr_weights': cdr_weights,
        'ag_weights': {'esmc_600m': 1.0},
        'teacher_stats': stats,
        'target_mu': all_stats['ours_v12_82688']['mu'],
        'target_sigma': all_stats['ours_v12_82688']['sigma'],
        'clip_min': -24.0,
        'clip_max': 6.0,
        'agg_mode': 'min',
    }
    return ext, spec


LAUNCHER_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail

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
TOP_K="{top_k}"
KEEP_EXPLICIT="{keep_explicit}"
R1_TEACHER_STEPS="{r1_teacher_steps}"
R2_TEACHER_STEPS="{r2_teacher_steps}"
R2_NUM_LAYERS="{r2_num_layers}"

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
  echo "VERIFY_ONLY_PASSED strict_ab_vesm"
  exit 0
fi

PYTHONPATH="$R1_DIR/source" "$PY" -B "$R1_DIR/verify_nccl_runtime.py" --run "$R1_DIR" --out "$R1_DIR/runtime_preflight.json"

NPROC="${{MLP_WORKER_GPU:-8}}"
MASTER_PORT="${{MASTER_PORT:-29561}}"

# =====================================================================
# ROUND 1: Full Ab Pool Elementwise-MIN -> Last-1-Layer Mutual Evolution
# =====================================================================
echo "[$(date -u +%FT%TZ)] === [AB-STRICT] STAGE 1A: Export Round-1 MIN LLR Cache ==="
if [[ ! -f "$R1_DIR/llr_cache/COMPLETE.json" ]]; then
  PYTHONPATH="$R1_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$MASTER_PORT" -- \\
    "$R1_DIR/source/scripts/research/train_v12_vesm_domain.py" export-llr --run="$R1_DIR" --device=cuda
fi

echo "[$(date -u +%FT%TZ)] === [AB-STRICT] STAGE 1B: R1 External Ab Teachers Last-1-Layer Distillation ==="
for TNAME in "${{EXT_TEACHERS[@]}}"; do
  TOUT="$R1_TEACHERS_DIR/$TNAME"
  if [[ -f "$TOUT/COMPLETE.json" ]]; then
    echo "[SKIP] R1 $TNAME already complete"
    continue
  fi
  echo "[$(date -u +%FT%TZ)] R1 Distilling (Last-1-Layer + Head): $TNAME"
  PYTHONPATH="$R1_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 1))" -- \\
    "$R1_DIR/source/scripts/research/train_vesm_teacher_lastlayer.py" \\
    --domain ab \\
    --teacher "$TNAME" \\
    --index "$R1_DIR/ab_data/index.json" \\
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

echo "[$(date -u +%FT%TZ)] === [AB-STRICT] STAGE 1C: V12-R1 Reference Checkpoint (12k steps) ==="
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
# ROUND 2: Select Top-4 Strongest -> MEAN Consensus -> Last-3-Layers Evolution
# =====================================================================
echo "[$(date -u +%FT%TZ)] === [AB-STRICT] STAGE 2A: Select Top-$TOP_K R1 Teachers & Build R2 MEAN Spec ==="
if [[ ! -f "$R2_SPEC" || ! -f "$R2_TOP4_LIST" ]]; then
  SEL_ARGS=(--select-top-k "$TOP_K")
  if [[ -n "$KEEP_EXPLICIT" ]]; then
    SEL_ARGS=(--keep-teachers "$KEEP_EXPLICIT")
  fi
  PYTHONPATH="$R1_DIR/source" "$PY" -B "$R1_DIR/source/scripts/research/build_r2_vesm_spec.py" \\
    --domain ab \\
    --r1-ensemble "$R1_SPEC" \\
    --r1-teachers-dir "$R1_TEACHERS_DIR" \\
    --skip-v12 \\
    "${{SEL_ARGS[@]}}" \\
    --rank-report "$DOM_ROOT/r1_teacher_dev_ranking.json" \\
    --selected-list-out "$R2_TOP4_LIST" \\
    --out-spec "$R2_SPEC" \\
    --device cuda
fi

if [[ ! -f "$R2_DIR/plan.json" ]]; then
  PYTHONPATH="$R1_DIR/source" "$PY" -B "$R1_DIR/source/scripts/research/train_v12_vesm_domain.py" prepare \\
    --domain ab \\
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

echo "[$(date -u +%FT%TZ)] === [AB-STRICT] STAGE 2B: Export Round-2 Top-$TOP_K MEAN LLR Cache ==="
if [[ ! -f "$R2_DIR/llr_cache/COMPLETE.json" ]]; then
  PYTHONPATH="$R2_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 3))" -- \\
    "$R2_DIR/source/scripts/research/train_v12_vesm_domain.py" export-llr --run="$R2_DIR" --device=cuda
fi

echo "[$(date -u +%FT%TZ)] === [AB-STRICT] STAGE 2C: R2 Top-$TOP_K Mutual Evolution (Last-$R2_NUM_LAYERS-Layers + Head, MEAN target) ==="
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
    --domain ab \\
    --teacher "$TNAME" \\
    --index "$R2_DIR/ab_data/index.json" \\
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
# STAGE 3: Re-calibrate R2 Top-4 -> Final MEAN Cache -> Distill V12-Expert-Ab
# =====================================================================
echo "[$(date -u +%FT%TZ)] === [AB-STRICT] STAGE 3A: Re-calibrate R2 Top-$TOP_K & Build Final MEAN Spec ==="
if [[ ! -f "$R3_SPEC" ]]; then
  PYTHONPATH="$R2_DIR/source" "$PY" -B "$R2_DIR/source/scripts/research/build_r2_vesm_spec.py" \\
    --domain ab \\
    --r1-ensemble "$R2_SPEC" \\
    --r1-teachers-dir "$R2_TEACHERS_DIR" \\
    --skip-v12 \\
    --rank-report "$DOM_ROOT/r2_teacher_dev_ranking.json" \\
    --out-spec "$R3_SPEC" \\
    --device cuda
fi

if [[ ! -f "$R3_DIR/plan.json" ]]; then
  PYTHONPATH="$R2_DIR/source" "$PY" -B "$R2_DIR/source/scripts/research/train_v12_vesm_domain.py" prepare \\
    --domain ab \\
    --run "$R3_DIR" \\
    --ensemble "$R3_SPEC" \\
    --gpus 8 \\
    --global-batch 512 \\
    --micro-batch 16 \\
    --max-steps 24000 \\
    --warmup-steps 400 \\
    --eval-every 1000 \\
    --bottom-lr-mult 0.2
fi

echo "[$(date -u +%FT%TZ)] === [AB-STRICT] STAGE 3B: Export Final R2-Top-$TOP_K MEAN LLR Cache ==="
if [[ ! -f "$R3_DIR/llr_cache/COMPLETE.json" ]]; then
  PYTHONPATH="$R3_DIR/source" "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" --master_addr=127.0.0.1 --master_port="$((MASTER_PORT + 5))" -- \\
    "$R3_DIR/source/scripts/research/train_v12_vesm_domain.py" export-llr --run="$R3_DIR" --device=cuda
fi

echo "[$(date -u +%FT%TZ)] === [AB-STRICT] STAGE 3C: Final V12-Expert-Ab 77M Distillation (24k steps) ==="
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

echo "[$(date -u +%FT%TZ)] === [AB-STRICT] VESM 3-STAGE (R1-MIN-1L -> R2-TOP4-MEAN-3L -> R3-FINAL-V12) COMPLETE! ==="
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-root', type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument('--no-antiberta2', action='store_true',
                    help='Exclude non-commercial AntiBERTa2 from the R1 pool')
    ap.add_argument('--top-k', type=int, default=4,
                    help='Number of strongest R1 external teachers to mutually evolve in R2 (default: 4)')
    ap.add_argument('--keep-explicit', type=str, default='',
                    help='Optional explicit comma-separated Top-4 teacher names instead of automatic dev ranking')
    ap.add_argument('--r1-teacher-steps', type=int, default=3000)
    ap.add_argument('--r2-teacher-steps', type=int, default=3000)
    ap.add_argument('--r2-num-layers', type=int, default=3,
                    help='Number of top transformer layers unfrozen in R2 (official VESM r2_UPh = 3)')
    args = ap.parse_args()

    out_root = args.out_root.resolve()
    specs_dir = out_root / 'specs'
    specs_dir.mkdir(parents=True, exist_ok=True)
    ext_teachers, r1_spec = build_r1_spec(include_antiberta2=(not args.no_antiberta2))
    spec_path = specs_dir / 'r1_min_ab_full7.json'
    spec_path.write_text(json.dumps(r1_spec, indent=2) + '\n')

    r1_dir = out_root / 'r1_min'
    env = dict(os.environ, PYTHONPATH=str(ROOT), USE_TF='0')
    if not (r1_dir / 'plan.json').is_file():
        cmd = [
            PYTHON, '-B', str(ROOT / 'scripts/research/train_v12_vesm_domain.py'),
            'prepare',
            '--domain', 'ab',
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

    launcher = out_root / 'launch_vesm_ab_strict.sh'
    launcher.write_text(LAUNCHER_TEMPLATE.format(
        dom_root=str(out_root),
        r1_spec_path=str(spec_path),
        v12_cfg=str(V12_PARENT_CONFIG),
        ext_teachers=' '.join(ext_teachers),
        top_k=args.top_k,
        keep_explicit=args.keep_explicit,
        r1_teacher_steps=args.r1_teacher_steps,
        r2_teacher_steps=args.r2_teacher_steps,
        r2_num_layers=args.r2_num_layers,
        python=PYTHON,
    ))
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    subprocess.run(['bash', str(launcher), '--verify-only'], check=True)
    print(f'[READY] Strict VESM Ab 3-stage launcher: {launcher}', flush=True)


if __name__ == '__main__':
    main()
