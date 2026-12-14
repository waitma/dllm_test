#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0 IMMUNE_SDPA_BACKEND=efficient TOKENIZERS_PARALLELISM=false
cd /project_c20250601/251105016/project/dllm_test
exec /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B -u \
  /project_c20250601/251105016/project/dllm_test/scripts/downstream/run_v12_diffusion77000_nbbench.py "$@"
