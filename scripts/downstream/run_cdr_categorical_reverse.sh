#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
CDR_REVERSE_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr62500_retrieval_20261029}"
CDR_REVERSE_SCRIPT=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_cdr_categorical_reverse.py
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
if [[ ! -f "$CDR_REVERSE_RUN/categorical_reverse/plan.json" ]]; then
    python -u -B "$CDR_REVERSE_SCRIPT" --run "$CDR_REVERSE_RUN" --action prepare
fi
for phase in development select confirmation audit; do
    CDR_REVERSE_RESULT="$CDR_REVERSE_RUN/categorical_reverse/$phase/summary.json"
    if [[ "$phase" == select ]]; then CDR_REVERSE_RESULT="$CDR_REVERSE_RUN/categorical_reverse/selection.json"; fi
    if [[ "$phase" == audit ]]; then CDR_REVERSE_RESULT="$CDR_REVERSE_RUN/categorical_reverse/audit.json"; fi
    if [[ ! -f "$CDR_REVERSE_RESULT" ]]; then
        python -u -B "$CDR_REVERSE_SCRIPT" --run "$CDR_REVERSE_RUN" --action "$phase"
    fi
done
