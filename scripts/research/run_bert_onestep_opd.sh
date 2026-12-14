#!/usr/bin/env bash
# From pllm run with [--projection] --out-dir /absolute/new_run. Projection always writes one update.
set -euo pipefail
cd /project_c20250601/251105016/project/dllm_test
export USE_TF=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
trainer=scripts.research.train_bert_onestep_opd
if [[ ${1:-} == --projection ]]; then
    trainer=scripts.research.fit_bert_onestep_opd_projection
    shift
fi
exec /project_c20250601/251105016/conda/envs/pllm/bin/python -Bu -m "$trainer" "$@"
