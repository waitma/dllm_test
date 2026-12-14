#!/usr/bin/env bash
# Usage: bash /absolute/path/run_cdr57500_pairing_debug.sh /absolute/NEW_OUTPUT
set -eo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate pllm
conda activate /project_c20250601/251105016/conda/envs/protenix_abtcr
ROOT=/project_c20250601/251105016/project/dllm_test
RUN_DIR=${1:?Pass a new absolute output directory}
if [[ "$RUN_DIR" != /* || -e "$RUN_DIR/plan.json" ]]; then
  echo 'Pass a new absolute output directory without an existing plan.' >&2
  exit 2
fi
mkdir -p "$RUN_DIR"
exec > "$RUN_DIR/driver.log" 2>&1
export PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 USE_TF=0
export LD_LIBRARY_PATH="/project_c20250601/251105016/conda/envs/protenix_abtcr/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export COMP_CHAIN_ANARCI_N_JOBS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export LOKY_MAX_CPU_COUNT=4
export HF_HOME=/project_c20250601/251105016/conda/cache/huggingface
export IMMUNOMATCH_KAPPA_PATH="$ROOT/data/downstream/immunomatch/immunomatch-kappa"
export IMMUNOMATCH_LAMBDA_PATH="$ROOT/data/downstream/immunomatch/immunomatch-lambda"
cd "$ROOT"
ENTRY="$ROOT/scripts/downstream/debug_cdr57500_pairing_edit.py"
python -B "$ENTRY" --run "$RUN_DIR" --action prepare
python -B "$ENTRY" --run "$RUN_DIR" --action check --device cpu
python -B "$ENTRY" --run "$RUN_DIR" --action check --device cuda
python -B "$ENTRY" --run "$RUN_DIR" --action run --device cuda
python -B "$ENTRY" --run "$RUN_DIR" --action score
python -B "$ENTRY" --run "$RUN_DIR" --action verify
