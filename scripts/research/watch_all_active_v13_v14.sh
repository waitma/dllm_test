#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/project_c20250601/251105016/project/dllm_test
export USE_TF=0
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export IMMUNE_SDPA_BACKEND=efficient
export OMP_NUM_THREADS=4

ROOT=/project_c20250601/251105016/project/dllm_test
PY=/project_c20250601/251105016/conda/envs/pllm/bin/python
WATCH=${ROOT}/scripts/research/watch_v13_eval_local.py
LOCK=${ROOT}/output/watch_all_active_v13_v14.lock

cd "${ROOT}"
exec 9>"${LOCK}"
if ! flock -n 9; then
  echo "WATCHER_ALREADY_RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 0
fi

echo "MULTI_WATCH_START $(date -u +%Y-%m-%dT%H:%M:%SZ) pid=$$"
while true; do
  "${PY}" -B -u "${WATCH}" \
    --run-dir "${ROOT}/output/bert_v14_1_77m_v11_gb1024_low_20261130" \
    --title "V14.1 BERT 77M (V11 gb1024)" \
    --every 1000 --once || echo "WARN_V141_BERT_77M $(date -u +%Y-%m-%dT%H:%M:%SZ)"

  "${PY}" -B -u "${WATCH}" \
    --run-dir "${ROOT}/output/diff_v14_1_77m_v11_gb1024_low_20261130" \
    --title "V14.1 Diffusion 77M (V11 gb1024)" \
    --every 1000 --once || echo "WARN_V141_DIFF_77M $(date -u +%Y-%m-%dT%H:%M:%SZ)"

  "${PY}" -B -u "${WATCH}" \
    --run-dir "${ROOT}/output/bert_v14_1_300m_v11_gb1024_low_20261130" \
    --title "V14.1 BERT 300M (V11 gb1024)" \
    --every 1000 --once || echo "WARN_V141_BERT_300M $(date -u +%Y-%m-%dT%H:%M:%SZ)"

  sleep 60
done
