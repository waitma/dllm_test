#!/usr/bin/env bash
# Local CDR/pairing pilot. Optional first argument: a NEW absolute output directory.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
EDIT_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr32500_llada21_edit_20261028}"
EDIT_ENTRY=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_editable_generation.py
if [[ -d "$EDIT_RUN/cdr" || -d "$EDIT_RUN/pairing" ]]; then
    echo "Evaluation outputs already exist. Pass a NEW absolute directory as the first argument." >&2
    exit 1
fi
mkdir -p "$EDIT_RUN"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
for action in check cdr pairing; do
    python -u -B "$EDIT_ENTRY" --run "$EDIT_RUN" --action "$action" > "$EDIT_RUN/$action.log" 2>&1
done
conda activate /project_c20250601/251105016/conda/envs/protenix_abtcr
python -u -B "$EDIT_ENTRY" --run "$EDIT_RUN" --action score > "$EDIT_RUN/score.log" 2>&1
conda activate /project_c20250601/251105016/conda/envs/pllm
python -u -B "$EDIT_ENTRY" --run "$EDIT_RUN" --action summarize > "$EDIT_RUN/summary.log" 2>&1
python -u -B /project_c20250601/251105016/project/dllm_test/scripts/downstream/verify_editable_generation.py \
    --run "$EDIT_RUN" > "$EDIT_RUN/verification.log" 2>&1
