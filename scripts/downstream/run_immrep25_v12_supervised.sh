#!/usr/bin/env bash
# Activate the verified environment, train on train/valid, then evaluate test.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 IMMUNE_SDPA_BACKEND=efficient
run=/project_c20250601/251105016/project/dllm_test/output/downstream_generation/immrep25_v12_82688_supervised_20261115
runner=/project_c20250601/251105016/project/dllm_test/scripts/downstream/train_immrep25_v12_probe.py
interpreter=/project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python
cd /project_c20250601/251105016/project/dllm_test
exec 9>"${run}/execution.lock"
flock -n 9 || { echo 'This experiment already has an active process.' >&2; exit 1; }
"${interpreter}" -B -u "${runner}" --phase encode-train
if [[ ! -f "${run}/fit_complete.json" ]]; then
  "${interpreter}" -B -u "${runner}" --phase fit
fi
"${interpreter}" -B -u "${runner}" --phase encode-test
"${interpreter}" -B -u "${runner}" --phase evaluate
