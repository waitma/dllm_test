#!/usr/bin/env bash
# Internal-validation exploration. Optional first argument: NEW absolute output.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
EDIT_ALIGN_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/diagnostics/edit_alignment_valid_20261028}"
EDIT_ALIGN_ENTRY=/project_c20250601/251105016/project/dllm_test/scripts/downstream/explore_edit_alignment.py
if [[ -f "$EDIT_ALIGN_RUN/outcomes.jsonl" ]]; then
    echo "Predictions already exist; use a NEW absolute output directory." >&2
    exit 1
fi
mkdir -p "$EDIT_ALIGN_RUN"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
python -u -B "$EDIT_ALIGN_ENTRY" --run "$EDIT_ALIGN_RUN" --action check > "$EDIT_ALIGN_RUN/check.log" 2>&1
python -u -B "$EDIT_ALIGN_ENTRY" --run "$EDIT_ALIGN_RUN" --action run > "$EDIT_ALIGN_RUN/run.log" 2>&1
python -u -B /project_c20250601/251105016/project/dllm_test/scripts/downstream/verify_edit_error_distribution.py \
    --run "$EDIT_ALIGN_RUN" --action match > "$EDIT_ALIGN_RUN/matched_noise.log" 2>&1
EDIT_PAIR_ENTRY=/project_c20250601/251105016/project/dllm_test/scripts/downstream/explore_edit_pairing_validation.py
python -u -B "$EDIT_PAIR_ENTRY" --run "$EDIT_ALIGN_RUN" --action generate > "$EDIT_ALIGN_RUN/stochastic_generate.log" 2>&1
conda activate /project_c20250601/251105016/conda/envs/protenix_abtcr
python -u -B "$EDIT_PAIR_ENTRY" --run "$EDIT_ALIGN_RUN" --action score > "$EDIT_ALIGN_RUN/stochastic_score.log" 2>&1
conda activate /project_c20250601/251105016/conda/envs/pllm
python -u -B "$EDIT_PAIR_ENTRY" --run "$EDIT_ALIGN_RUN" --action verify > "$EDIT_ALIGN_RUN/stochastic_verify.log" 2>&1
