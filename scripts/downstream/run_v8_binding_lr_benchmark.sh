#!/usr/bin/env bash
# Run the original seven binding task groups with the fixed validation-selected LR.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export PYTHONDONTWRITEBYTECODE=1 USE_TF=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
exec /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -u -B \
  /project_c20250601/251105016/project/dllm_test/scripts/downstream/run_v8_binding_lr_benchmark.py \
  --action driver "$@"
