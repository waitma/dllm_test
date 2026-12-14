#!/usr/bin/env bash
# Zenith zone 5 standard: execute once per 8-GPU worker, two workers total.
# CPU validation: bash THIS_FILE --verify-only. Default: profile, replay, train.
# Global batch 2048 = micro32 x accumulation4 x 16 GPUs.
set -euo pipefail
export CONDA_PREFIX=/project_c20250601/251105016/conda/envs/pllm
export PATH="$CONDA_PREFIX/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" != --verify-only ]]; then
  : "${MLP_WORKER_NUM:?Missing platform worker count}" "${MLP_WORKER_GPU:?Missing platform GPU count}"
  [[ "$MLP_WORKER_NUM" == 2 && "$MLP_WORKER_GPU" == 8 ]] || {
    echo 'This frozen run requires two workers with eight GPUs each.' >&2; exit 2;
  }
  export NODE_RANK="${MLP_ROLE_INDEX:?Missing platform node index}"
  export MASTER_ADDR="${MLP_WORKER_0_HOST:?Missing platform worker-zero address}"
  export MASTER_PORT="${MLP_WORKER_0_PORT:?Missing platform rendezvous port}"
  echo "V12 300M: node=$NODE_RANK/2 GPUs=8 global_batch=2048 rendezvous=$MASTER_ADDR:$MASTER_PORT"
fi
exec bash /project_c20250601/251105016/project/dllm_test/output/bert_v12_300m_16gpu_gb2048_standard_wandbfix_20261115/launch.sh "$@"
