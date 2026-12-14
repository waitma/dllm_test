#!/usr/bin/env bash
# Resume the prepared, source/weight-bound CDR-only multi-round experiment.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
CDR_EDIT_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr58000_edit_rounds_20261029}"
CDR_EDIT_MAIN=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_cdr_edit_rounds.py
CDR_EDIT_CONTROLS=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_cdr_edit_controls.py
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
[[ -f "$CDR_EDIT_RUN/snapshot_receipt.json" ]] || { echo "A verified checkpoint snapshot must be prepared first." >&2; exit 1; }
if [[ ! -f "$CDR_EDIT_RUN/plan.json" ]]; then
    python -u -B "$CDR_EDIT_MAIN" --run "$CDR_EDIT_RUN" --action prepare
fi
if [[ ! -f "$CDR_EDIT_RUN/gate.json" ]]; then
    python -u -B "$CDR_EDIT_MAIN" --run "$CDR_EDIT_RUN" --action gate > "$CDR_EDIT_RUN/gate.log" 2>&1
fi
for phase in round1 round2 confirm; do
    if [[ ! -f "$CDR_EDIT_RUN/$phase/summary.json" ]]; then
        python -u -B "$CDR_EDIT_MAIN" --run "$CDR_EDIT_RUN" --action "$phase" > "$CDR_EDIT_RUN/$phase.log" 2>&1
    fi
done
for phase in budget external; do
    CDR_EDIT_FOLDER="$phase"
    if [[ "$phase" == external ]]; then CDR_EDIT_FOLDER=sab23; fi
    if [[ ! -f "$CDR_EDIT_RUN/$CDR_EDIT_FOLDER/summary.json" ]]; then
        python -u -B "$CDR_EDIT_CONTROLS" --run "$CDR_EDIT_RUN" --action "$phase" > "$CDR_EDIT_RUN/$phase.log" 2>&1
    fi
done
if [[ ! -f "$CDR_EDIT_RUN/training_diagnostics.json" ]]; then
    python -u -B "$CDR_EDIT_MAIN" --run "$CDR_EDIT_RUN" --action diagnose > "$CDR_EDIT_RUN/diagnose.log" 2>&1
fi
if [[ ! -f "$CDR_EDIT_RUN/edit_gradient_probe.json" ]]; then
    python -u -B /project_c20250601/251105016/project/dllm_test/scripts/downstream/probe_cdr_edit_gradients.py \
        --run "$CDR_EDIT_RUN" > "$CDR_EDIT_RUN/gradient_probe.log" 2>&1
fi
python -u -B "$CDR_EDIT_CONTROLS" --run "$CDR_EDIT_RUN" --action audit > "$CDR_EDIT_RUN/budget_audit.log" 2>&1
python -u -B "$CDR_EDIT_MAIN" --run "$CDR_EDIT_RUN" --action audit > "$CDR_EDIT_RUN/audit.log" 2>&1
python -u -B "$CDR_EDIT_MAIN" --run "$CDR_EDIT_RUN" --action summarize > "$CDR_EDIT_RUN/summarize.log" 2>&1
