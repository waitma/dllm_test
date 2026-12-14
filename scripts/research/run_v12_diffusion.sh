#!/usr/bin/env bash
# Prepare once; launch smoke then train on an allocated single node.
# bash /project_c20250601/251105016/project/dllm_test/scripts/research/run_v12_diffusion.sh prepare
# bash /project_c20250601/251105016/project/dllm_test/scripts/research/run_v12_diffusion.sh train
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
project_root=/project_c20250601/251105016/project/dllm_test
diffusion_run=${V12_DIFFUSION_RUN:-$project_root/output/v12_diffusion_cadd_from82688_20261115}
action=${1:-verify}
if (($#)); then shift; fi
cd "$project_root"
if [[ "$action" == prepare ]]; then
    exec python -B -m scripts.research.train_v12_diffusion prepare --run "$diffusion_run" "$@"
fi
source_root="$diffusion_run/source"
export PYTHONPATH="$source_root${PYTHONPATH:+:$PYTHONPATH}"
cd "$source_root"
if [[ "$action" == verify ]]; then
    exec python -B -m scripts.research.train_v12_diffusion verify --run "$diffusion_run"
fi
gpu_count=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["training"]["world_size"])' "$diffusion_run/plan.json")
if [[ "$action" == train && ! -f "$diffusion_run/smoke/COMPLETE.json" ]]; then
    # Stop torchrun option parsing before the trainer's own --run argument.
    torchrun --standalone --nproc_per_node="$gpu_count" -m -- scripts.research.train_v12_diffusion smoke --run "$diffusion_run"
fi
if [[ "$action" != train && "$action" != smoke ]]; then
    echo 'Expected prepare, verify, smoke or train' >&2
    exit 2
fi
exec torchrun --standalone --nproc_per_node="$gpu_count" -m -- scripts.research.train_v12_diffusion "$action" --run "$diffusion_run" "$@"
