#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
CDR_BANK_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr58000_edit_rounds_20261029}"
CDR_BANK_ROOT=/project_c20250601/251105016/project/dllm_test/scripts/downstream
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
if [[ ! -f "$CDR_BANK_RUN/retrieval_search/data_audit.json" ]]; then
    python -u -B "$CDR_BANK_ROOT/prepare_cdr_retrieval.py" --run "$CDR_BANK_RUN"
fi
if [[ ! -f "$CDR_BANK_RUN/retrieval_search/plan.json" ]]; then
    python -u -B "$CDR_BANK_ROOT/run_cdr_retrieval_search.py" --run "$CDR_BANK_RUN" --action prepare
fi
for phase in development select confirmation audit; do
    CDR_BANK_RESULT="$CDR_BANK_RUN/retrieval_search/$phase/summary.json"
    if [[ "$phase" == select ]]; then CDR_BANK_RESULT="$CDR_BANK_RUN/retrieval_search/selection.json"; fi
    if [[ "$phase" == audit ]]; then CDR_BANK_RESULT="$CDR_BANK_RUN/retrieval_search/audit.json"; fi
    if [[ ! -f "$CDR_BANK_RESULT" ]]; then
        python -u -B "$CDR_BANK_ROOT/run_cdr_retrieval_search.py" --run "$CDR_BANK_RUN" --action "$phase" > "$CDR_BANK_RUN/retrieval_search/$phase.log" 2>&1
    fi
done
