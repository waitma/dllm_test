#!/usr/bin/env bash
# Zone5 standard 2x8 GPUs; online W&B through the scoped project proxy.
# --check-network-only validates SDK/identity/project without training.
set -euo pipefail
export CONDA_PREFIX=/project_c20250601/251105016/conda/envs/pllm
export PATH="$CONDA_PREFIX/bin:$PATH"
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1
export NO_PROXY="localhost,127.0.0.1,::1,.svc,.cluster.local${MLP_WORKER_0_HOST:+,$MLP_WORKER_0_HOST}${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
exec bash /project_c20250601/251105016/project/.cursor/skills/https-proxy/scripts/with-proxy.sh \
  /project_c20250601/251105016/conda/envs/pllm/bin/python -I -B -u \
  /project_c20250601/251105016/project/dllm_test/scripts/research/launch_bert_v12_online.py \
  --manifest /project_c20250601/251105016/project/dllm_test/output/bert_v12_300m_16gpu_gb2048_standard_wandbfix_20261115/online_recovery/manifest.json "$@"
