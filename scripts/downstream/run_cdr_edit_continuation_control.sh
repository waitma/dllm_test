#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
CDR_CONTROL_RUN="${1:-/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr58000_edit_rounds_20261029}"
CDR_CONTROL_MAIN=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_cdr_edit_continuation_control.py
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
if [[ ! -f "$CDR_CONTROL_RUN/continuation_control/gate.json" ]]; then
    python -u -B "$CDR_CONTROL_MAIN" --run "$CDR_CONTROL_RUN" --action gate > "$CDR_CONTROL_RUN/continuation_control/gate.log" 2>&1
fi
python - "$CDR_CONTROL_RUN" <<'PY'
import json,sys
from pathlib import Path
assert json.loads((Path(sys.argv[1])/'continuation_control/gate.json').read_text())['status']=='passed'
PY
python -u -B "$CDR_CONTROL_MAIN" --run "$CDR_CONTROL_RUN" --action run > "$CDR_CONTROL_RUN/continuation_control/run.log" 2>&1
