#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
CDR_CONTEXT_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr58000_edit_rounds_20261029}"
CDR_CONTEXT_MAIN=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_cdr_context_contrast.py
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
if [[ ! -f "$CDR_CONTEXT_RUN/context_contrast/plan.json" ]]; then
    python -u -B "$CDR_CONTEXT_MAIN" --run "$CDR_CONTEXT_RUN" --action prepare
fi
for phase in development select confirmation audit; do
    CDR_CONTEXT_RESULT="$CDR_CONTEXT_RUN/context_contrast/$phase/summary.json"
    if [[ "$phase" == select ]]; then CDR_CONTEXT_RESULT="$CDR_CONTEXT_RUN/context_contrast/selection.json"; fi
    if [[ "$phase" == audit ]]; then CDR_CONTEXT_RESULT="$CDR_CONTEXT_RUN/context_contrast/audit.json"; fi
    if [[ ! -f "$CDR_CONTEXT_RESULT" ]]; then
        python -u -B "$CDR_CONTEXT_MAIN" --run "$CDR_CONTEXT_RUN" --action "$phase" > "$CDR_CONTEXT_RUN/context_contrast/$phase.log" 2>&1
    fi
done
