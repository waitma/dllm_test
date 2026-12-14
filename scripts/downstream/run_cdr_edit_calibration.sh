#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
CDR_CALIBRATION_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr62500_retrieval_20261029}"
CDR_CALIBRATION_SCRIPT=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_cdr_edit_calibration.py
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
if [[ ! -f "$CDR_CALIBRATION_RUN/edit_loss_calibration/plan.json" ]]; then
    python -u -B "$CDR_CALIBRATION_SCRIPT" --run "$CDR_CALIBRATION_RUN" --action prepare
fi
for phase in development select confirmation audit; do
    CDR_CALIBRATION_RESULT="$CDR_CALIBRATION_RUN/edit_loss_calibration/$phase/summary.json"
    if [[ "$phase" == select ]]; then CDR_CALIBRATION_RESULT="$CDR_CALIBRATION_RUN/edit_loss_calibration/selection.json"; fi
    if [[ "$phase" == audit ]]; then CDR_CALIBRATION_RESULT="$CDR_CALIBRATION_RUN/edit_loss_calibration/audit.json"; fi
    if [[ ! -f "$CDR_CALIBRATION_RESULT" ]]; then
        python -u -B "$CDR_CALIBRATION_SCRIPT" --run "$CDR_CALIBRATION_RUN" --action "$phase"
    fi
done
