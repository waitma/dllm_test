#!/usr/bin/env bash
# Zenith Zone 5, standard, one worker with eight A100-80GB GPUs.
# Run once per job; --verify-only validates the frozen plan without GPUs.
set -euo pipefail
vesm_run="${V12_VESM_AB_RUN:-/project_c20250601/251105016/project/dllm_test/output/v12_vesm_ab_from82688_8gpu_20261124}"
frozen_launcher="$vesm_run/source/scripts/research/run_v12_vesm_ab.sh"
export V12_VESM_AB_RUN="$vesm_run"
export LD_LIBRARY_PATH="$vesm_run/runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$vesm_run/runtime/libnccl.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
export NCCL_SHM_DISABLE=0
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_NET=Socket
export NCCL_CUMEM_HOST_ENABLE=0
export NCCL_VERSION=2.31.2
/project_c20250601/251105016/conda/envs/pllm/bin/python -I -B "$vesm_run/verify_nccl_runtime.py"

if [[ "${1:-}" == --verify-only ]]; then
    exec bash "$frozen_launcher" verify
fi
if (($#)); then
    echo 'Only --verify-only is accepted; training settings come from the frozen plan.' >&2
    exit 2
fi
: "${MLP_WORKER_NUM:?Missing platform worker count}" "${MLP_WORKER_GPU:?Missing platform GPU count}"
if [[ "$MLP_WORKER_NUM" != 1 || "$MLP_WORKER_GPU" != 8 ]]; then
    echo 'This V12 VESM Antibody run requires one worker with eight GPUs.' >&2
    exit 2
fi

# Verify frozen source, parent-82688, teacher SHA256s, and V10 antibody shards before touching GPUs.
bash "$frozen_launcher" verify
exec 9>"$vesm_run/launch.lock"
flock -n 9 || { echo 'Another launcher holds this run lock.' >&2; exit 3; }
/project_c20250601/251105016/conda/envs/pllm/bin/python -I -B \
    "$vesm_run/source/scripts/research/v12_diffusion_gpu_preflight.py" \
    --expected-gpus 8 --output "$vesm_run/hardware_preflight.json"

attempt_stamp=$(date -u +%Y%m%dT%H%M%S%NZ)
if [[ -d "$vesm_run/smoke" && ! -f "$vesm_run/smoke/COMPLETE.json" ]]; then
    mkdir -p "$vesm_run/interrupted"
    mv "$vesm_run/smoke" "$vesm_run/interrupted/smoke-$attempt_stamp"
fi
if [[ -f "$vesm_run/train/latest.json" ]]; then
    echo 'Resuming the latest complete checkpoint of V12-Expert-Ab.'
    exec bash "$frozen_launcher" train --resume latest
fi
if [[ -d "$vesm_run/train" ]]; then
    if compgen -G "$vesm_run/train/checkpoint-*" > /dev/null; then
        echo 'Checkpoint files exist without latest.json; inspect before resuming.' >&2
        exit 4
    fi
    mkdir -p "$vesm_run/interrupted"
    mv "$vesm_run/train" "$vesm_run/interrupted/train-before-first-checkpoint-$attempt_stamp"
fi
echo 'Starting V12-Expert-Ab from BERT checkpoint-82688 (LLR cache export -> smoke -> train).'
exec bash "$frozen_launcher" train
