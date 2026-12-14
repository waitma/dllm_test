#!/usr/bin/env bash
# Run a fresh comparison cohort with deterministic final-block attention math.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export PYTHONDONTWRITEBYTECODE=1 USE_TF=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -u -B \
  /project_c20250601/251105016/project/dllm_test/scripts/downstream/run_v8_binding_stability_deterministic.py "$@"
