#!/usr/bin/env bash
# Usage: bash /absolute/path/run_cdr57500_pairing_reference_cfg32.sh --action prepare/check/driver
set -eo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate pllm
conda activate /project_c20250601/251105016/conda/envs/protenix_abtcr
PAIRING_ROOT=/project_c20250601/251105016/project/dllm_test
export PYTHONPATH="$PAIRING_ROOT" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 USE_TF=0
export LD_LIBRARY_PATH="/project_c20250601/251105016/conda/envs/protenix_abtcr/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export COMP_CHAIN_ANARCI_N_JOBS=4 LOKY_MAX_CPU_COUNT=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export HF_HOME=/project_c20250601/251105016/conda/cache/huggingface
export IMMUNOMATCH_KAPPA_PATH="$PAIRING_ROOT/data/downstream/immunomatch/immunomatch-kappa"
export IMMUNOMATCH_LAMBDA_PATH="$PAIRING_ROOT/data/downstream/immunomatch/immunomatch-lambda"
cd "$PAIRING_ROOT"
exec python -B "$PAIRING_ROOT/scripts/downstream/explore_cdr57500_pairing_reference_cfg32.py" "$@"
