#!/usr/bin/env bash
# Prepare once; export sharded LLR cache, run max-length/replay smoke, then train V12-Expert-Ab.
# bash /project_c20250601/251105016/project/dllm_test/scripts/research/run_v12_vesm_ab.sh prepare --ensemble /abs/ensemble_spec.json
# bash /project_c20250601/251105016/project/dllm_test/scripts/research/run_v12_vesm_ab.sh train
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
project_root=/project_c20250601/251105016/project/dllm_test
vesm_run=${V12_VESM_AB_RUN:-$project_root/output/v12_vesm_ab_from82688_8gpu_20261124}
action=${1:-verify}
if (($#)); then shift; fi
cd "$project_root"
if [[ "$action" == prepare ]]; then
    exec python -B -m scripts.research.train_v12_vesm_ab prepare --run "$vesm_run" "$@"
fi
source_root="$vesm_run/source"
export PYTHONPATH="$source_root${PYTHONPATH:+:$PYTHONPATH}"
cd "$source_root"
if [[ "$action" == verify ]]; then
    exec python -B -m scripts.research.train_v12_vesm_ab verify --run "$vesm_run"
fi
gpu_count=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["training"]["world_size"])' "$vesm_run/plan.json")
if [[ "$action" == export-llr ]]; then
    exec torchrun --standalone --nproc_per_node="$gpu_count" -m -- scripts.research.train_v12_vesm_ab export-llr --run "$vesm_run" "$@"
fi
if [[ "$action" == train && ! -f "$vesm_run/llr_cache/COMPLETE.json" ]]; then
    torchrun --standalone --nproc_per_node="$gpu_count" -m -- scripts.research.train_v12_vesm_ab export-llr --run "$vesm_run"
fi
if [[ "$action" == train && ! -f "$vesm_run/smoke/COMPLETE.json" ]]; then
    torchrun --standalone --nproc_per_node="$gpu_count" -m -- scripts.research.train_v12_vesm_ab smoke --run "$vesm_run"
fi
if [[ "$action" != train && "$action" != smoke ]]; then
    echo 'Expected prepare, verify, export-llr, smoke or train' >&2
    exit 2
fi
exec torchrun --standalone --nproc_per_node="$gpu_count" -m -- scripts.research.train_v12_vesm_ab "$action" --run "$vesm_run" "$@"
