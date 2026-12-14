#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
CDR_SOFT_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr62500_retrieval_20261029}"
CDR_SOFT_SCRIPT=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_cdr_soft_feedback.py
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
if [[ ! -f "$CDR_SOFT_RUN/soft_feedback/plan.json" ]]; then
    python -u -B "$CDR_SOFT_SCRIPT" --run "$CDR_SOFT_RUN" --action prepare
fi
for phase in gate evaluate audit; do
    CDR_SOFT_RESULT="$CDR_SOFT_RUN/soft_feedback/$phase.json"
    if [[ "$phase" == evaluate ]]; then CDR_SOFT_RESULT="$CDR_SOFT_RUN/soft_feedback/evaluation/summary.json"; fi
    if [[ ! -f "$CDR_SOFT_RESULT" ]]; then
        python -u -B "$CDR_SOFT_SCRIPT" --run "$CDR_SOFT_RUN" --action "$phase"
    fi
done
if [[ ! -f "$CDR_SOFT_RUN/soft_feedback/independent_trace_audit.json" ]]; then
    python -u -B /project_c20250601/251105016/project/dllm_test/scripts/downstream/audit_cdr_soft_feedback.py --run "$CDR_SOFT_RUN"
fi
