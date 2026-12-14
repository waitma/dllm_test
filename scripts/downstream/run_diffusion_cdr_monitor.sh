#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
CDR_MONITOR_SCRIPT=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_diffusion_cdr_monitor.py
CDR_MONITOR_OUTPUT=/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr_checkpoint_monitor_20261101
if [[ ! -f "$CDR_MONITOR_OUTPUT/plan.json" ]]; then
    python -u -B "$CDR_MONITOR_SCRIPT" --action prepare
fi
if [[ ! -f "$CDR_MONITOR_OUTPUT/history_complete.json" ]]; then
    python -u -B "$CDR_MONITOR_SCRIPT" --action history
fi
if [[ ! -f "$CDR_MONITOR_OUTPUT/publication.json" ]]; then
    python -u -B "$CDR_MONITOR_SCRIPT" --action publish
fi
