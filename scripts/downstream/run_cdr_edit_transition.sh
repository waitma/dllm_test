#!/usr/bin/env bash
# Run from an already prepared run. Never overwrite partial or frozen outputs.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
CDR_TRANSITION_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr58000_edit_rounds_20261029}"
CDR_TRANSITION_MAIN=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_cdr_edit_transition.py
CDR_TRANSITION_CALIBRATE=/project_c20250601/251105016/project/dllm_test/scripts/downstream/calibrate_cdr_edit_transition.py
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
if [[ ! -f "$CDR_TRANSITION_RUN/round3_transition/development/summary.json" ]]; then
    if [[ -d "$CDR_TRANSITION_RUN/round3_transition/development" ]]; then
        echo 'Development is partial or running; inspect its status before launching a second writer.' >&2
        exit 1
    fi
    python -u -B "$CDR_TRANSITION_MAIN" --run "$CDR_TRANSITION_RUN" --action development > "$CDR_TRANSITION_RUN/round3_transition/development.log" 2>&1
fi
if [[ ! -f "$CDR_TRANSITION_RUN/round3_transition/selection.json" ]]; then
    python -u -B "$CDR_TRANSITION_MAIN" --run "$CDR_TRANSITION_RUN" --action select > "$CDR_TRANSITION_RUN/round3_transition/select.log" 2>&1
fi
if [[ ! -f "$CDR_TRANSITION_RUN/round3_transition/calibration_selection.json" ]]; then
    python -u -B "$CDR_TRANSITION_CALIBRATE" --run "$CDR_TRANSITION_RUN" --action fit > "$CDR_TRANSITION_RUN/round3_transition/calibration_fit.log" 2>&1
fi
if [[ ! -f "$CDR_TRANSITION_RUN/round3_transition/cross_ratio_selection.json" ]]; then
    python -u -B /project_c20250601/251105016/project/dllm_test/scripts/downstream/recover_cdr_edit_preferences.py --run "$CDR_TRANSITION_RUN" --action select > "$CDR_TRANSITION_RUN/round3_transition/cross_ratio_select.log" 2>&1
fi
if [[ ! -f "$CDR_TRANSITION_RUN/round3_transition/confirmation/summary.json" ]]; then
    python - "$CDR_TRANSITION_RUN" <<'PY'
import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
r=Path(sys.argv[1])/'round3_transition';path=r/'confirmation_open.json'
if not path.exists():
    files=['selection.json','calibration_selection.json','cross_ratio_selection.json','plan.json','calibration_plan.json','cross_ratio_plan.json']
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),files={p:hashlib.sha256((r/p).read_bytes()).hexdigest() for p in files})
    path.write_text(json.dumps(receipt,indent=2)+'\n')
PY
    python -u -B "$CDR_TRANSITION_MAIN" --run "$CDR_TRANSITION_RUN" --action confirmation > "$CDR_TRANSITION_RUN/round3_transition/confirmation.log" 2>&1
fi
python -u -B "$CDR_TRANSITION_MAIN" --run "$CDR_TRANSITION_RUN" --action audit > "$CDR_TRANSITION_RUN/round3_transition/audit.log" 2>&1
python -u -B "$CDR_TRANSITION_CALIBRATE" --run "$CDR_TRANSITION_RUN" --action confirm > "$CDR_TRANSITION_RUN/round3_transition/calibration_confirm.log" 2>&1
python -u -B /project_c20250601/251105016/project/dllm_test/scripts/downstream/recover_cdr_edit_preferences.py --run "$CDR_TRANSITION_RUN" --action confirm > "$CDR_TRANSITION_RUN/round3_transition/cross_ratio_confirm.log" 2>&1
