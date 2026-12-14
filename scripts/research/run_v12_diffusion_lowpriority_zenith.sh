#!/usr/bin/env bash
# Zenith zone 5, low_priority, one worker with eight GPUs.
# Run once per job; --verify-only validates the frozen plan without GPUs.
set -euo pipefail
diffusion_run=/project_c20250601/251105016/project/dllm_test/output/v12_diffusion_cadd_from82688_20261115
frozen_launcher="$diffusion_run/source/scripts/research/run_v12_diffusion.sh"
export V12_DIFFUSION_RUN="$diffusion_run"

if [[ "${1:-}" == --verify-only ]]; then
    exec bash "$frozen_launcher" verify
fi
if (($#)); then
    echo 'Only --verify-only is accepted; training settings come from the frozen plan.' >&2
    exit 2
fi
: "${MLP_WORKER_NUM:?Missing platform worker count}" "${MLP_WORKER_GPU:?Missing platform GPU count}"
if [[ "$MLP_WORKER_NUM" != 1 || "$MLP_WORKER_GPU" != 8 ]]; then
    echo 'This V12 diffusion run requires one worker with eight GPUs.' >&2
    exit 2
fi
# Keep the parent/data/source gate ahead of GPU initialization.
bash "$frozen_launcher" verify
exec 9>"$diffusion_run/launch.lock"
flock -n 9 || { echo 'Another launcher holds this run lock.' >&2; exit 3; }

# A preempted qualification can be repeated from the same BERT parent.
# Preserve every interrupted artifact, and never overwrite a completed checkpoint.
attempt_stamp=$(date -u +%Y%m%dT%H%M%S%NZ)
if [[ -d "$diffusion_run/smoke" && ! -f "$diffusion_run/smoke/COMPLETE.json" ]]; then
    mkdir -p "$diffusion_run/interrupted"
    mv "$diffusion_run/smoke" "$diffusion_run/interrupted/smoke-$attempt_stamp"
fi
if [[ -f "$diffusion_run/train/latest.json" ]]; then
    echo 'Resuming the latest complete checkpoint of this diffusion stage.'
    exec bash "$frozen_launcher" train --resume latest
fi
if [[ -d "$diffusion_run/train" ]]; then
    if compgen -G "$diffusion_run/train/checkpoint-*" > /dev/null; then
        echo 'Checkpoint files exist without latest.json; inspect before resuming.' >&2
        exit 4
    fi
    mkdir -p "$diffusion_run/interrupted"
    mv "$diffusion_run/train" "$diffusion_run/interrupted/train-before-first-checkpoint-$attempt_stamp"
fi
echo 'Starting V12 diffusion from BERT checkpoint-82688; qualification runs first.'
exec bash "$frozen_launcher" train
