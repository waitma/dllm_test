#!/usr/bin/env bash
# Complete corrected selection and confirmation without repeating valid queries.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
CDR_REPAIR_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr58000_edit_rounds_20261029}"
CDR_REPAIR_ROOT=/project_c20250601/251105016/project/dllm_test/scripts/downstream
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
[[ -f "$CDR_REPAIR_RUN/round3_transition/development/summary.json" ]]
if [[ ! -f "$CDR_REPAIR_RUN/round3_transition/selection.json" ]]; then
    python -u -B "$CDR_REPAIR_ROOT/run_cdr_edit_transition.py" --run "$CDR_REPAIR_RUN" --action select > "$CDR_REPAIR_RUN/round3_transition/select.log" 2>&1
fi
if [[ ! -f "$CDR_REPAIR_RUN/round3_transition/calibration_selection.json" ]]; then
    python -u -B "$CDR_REPAIR_ROOT/calibrate_cdr_edit_transition.py" --run "$CDR_REPAIR_RUN" --action fit > "$CDR_REPAIR_RUN/round3_transition/calibration_fit.log" 2>&1
fi
if [[ ! -f "$CDR_REPAIR_RUN/round3_transition/cross_ratio_selection.json" ]]; then
    python -u -B "$CDR_REPAIR_ROOT/recover_cdr_edit_preferences.py" --run "$CDR_REPAIR_RUN" --action select > "$CDR_REPAIR_RUN/round3_transition/cross_ratio_select.log" 2>&1
fi
python - "$CDR_REPAIR_RUN" <<'PY'
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys
r=Path(sys.argv[1])/'round3_transition';p=r/'confirmation_open.json'
if not p.exists():
    names=['selection.json','calibration_selection.json','cross_ratio_selection.json','plan.json','calibration_plan.json','cross_ratio_plan.json']
    p.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),files={n:hashlib.sha256((r/n).read_bytes()).hexdigest() for n in names},repair='original heldout outcomes quarantined without inspection; source-independent tie repair before re-scoring'),indent=2)+'\n')
PY
if [[ ! -f "$CDR_REPAIR_RUN/round3_transition/confirmation/summary.json" ]]; then
    python -u -B "$CDR_REPAIR_ROOT/repair_cdr_transition_ties.py" --run "$CDR_REPAIR_RUN" --stage confirmation > "$CDR_REPAIR_RUN/round3_transition/confirmation_repair.log" 2>&1
fi
python -u -B "$CDR_REPAIR_ROOT/run_cdr_edit_transition.py" --run "$CDR_REPAIR_RUN" --action audit > "$CDR_REPAIR_RUN/round3_transition/audit.log" 2>&1
python -u -B "$CDR_REPAIR_ROOT/calibrate_cdr_edit_transition.py" --run "$CDR_REPAIR_RUN" --action confirm > "$CDR_REPAIR_RUN/round3_transition/calibration_confirm.log" 2>&1
python -u -B "$CDR_REPAIR_ROOT/recover_cdr_edit_preferences.py" --run "$CDR_REPAIR_RUN" --action confirm > "$CDR_REPAIR_RUN/round3_transition/cross_ratio_confirm.log" 2>&1
python -u -B "$CDR_REPAIR_ROOT/verify_cdr_transition_outputs.py" --run "$CDR_REPAIR_RUN" > "$CDR_REPAIR_RUN/round3_transition/independent_replay.log" 2>&1
python -u -B "$CDR_REPAIR_ROOT/summarize_cdr_edit_evidence.py" --run "$CDR_REPAIR_RUN" > "$CDR_REPAIR_RUN/evidence_summary.log" 2>&1
