#!/usr/bin/env bash
# Zone5 standard 2x8 A10080; global2048 = micro32 x accumulation4 x 16.
# --verify-only: full CPU gates; --check-network-only: SDK and online checks.
set -euo pipefail
export CONDA_PREFIX=/project_c20250601/251105016/conda/envs/pllm
export PATH="$CONDA_PREFIX/bin:$PATH"
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ "${1:-}" != --verify-only && "${1:-}" != --check-network-only ]]; then
  : "${MLP_WORKER_NUM:?Missing platform worker count}" "${MLP_WORKER_GPU:?Missing platform GPU count}"
  [[ "$MLP_WORKER_NUM" == 2 && "$MLP_WORKER_GPU" == 8 ]] || {
    echo 'This frozen run requires two workers with eight GPUs each.' >&2; exit 2;
  }
  export NODE_RANK="${MLP_ROLE_INDEX:?Missing platform node index}"
  export MASTER_ADDR="${MLP_WORKER_0_HOST:?Missing platform worker-zero address}"
  export MASTER_PORT="${MLP_WORKER_0_PORT:?Missing platform rendezvous port}"
  echo "V12 300M: node=$NODE_RANK/2 GPUs=8 global_batch=2048 rendezvous=$MASTER_ADDR:$MASTER_PORT"
fi
export NO_PROXY="localhost,127.0.0.1,::1,.svc,.cluster.local${MLP_WORKER_0_HOST:+,$MLP_WORKER_0_HOST}${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
exec bash /project_c20250601/251105016/project/.cursor/skills/https-proxy/scripts/with-proxy.sh \
  /project_c20250601/251105016/conda/envs/pllm/bin/python -I -B -u \
  /project_c20250601/251105016/project/dllm_test/output/bert_v12_300m_16gpu_gb2048_runtimefix_20261115/online/controller.py \
  --manifest /project_c20250601/251105016/project/dllm_test/output/bert_v12_300m_16gpu_gb2048_runtimefix_20261115/online/manifest.json "$@"
