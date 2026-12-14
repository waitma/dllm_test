#!/usr/bin/env bash
# Run with prepare, check-cpu, or run; the prepared driver is immutable.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
conda activate /project_c20250601/251105016/conda/envs/protenix_abtcr
chimera_root=/project_c20250601/251105016/project/dllm_test
chimera_run="$chimera_root/output/downstream_generation/chimera_cdr59500_relation_comparison_20261101"
export PYTHONPATH="$chimera_root" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 USE_TF=0
export LD_LIBRARY_PATH="/project_c20250601/251105016/conda/envs/protenix_abtcr/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$chimera_root"
if [[ "${1:-run}" == prepare ]]; then
  exec python -u -B "$chimera_root/scripts/downstream/run_chimera_relation_comparison.py" prepare
fi
exec python -u -B "$chimera_run/driver.py" "${1:-run}"
