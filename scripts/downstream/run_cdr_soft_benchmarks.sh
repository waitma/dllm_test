#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
CDR_SOFT_BENCH_SCRIPT=/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_cdr_soft_benchmarks.py
CDR_SOFT_BENCH_OUT=/project_c20250601/251105016/project/dllm_test/output/downstream_generation/diffusion_cdr62500_soft_benchmarks_20261101
for phase in prepare gate evaluate audit publish; do
    case "$phase" in
        prepare) artifact=plan.json ;;
        gate) artifact=gate.json ;;
        evaluate) artifact=summary.json ;;
        audit) artifact=audit.json ;;
        publish) artifact=completion_receipt.json ;;
    esac
    if [[ ! -f "$CDR_SOFT_BENCH_OUT/$artifact" ]]; then
        python -u -B "$CDR_SOFT_BENCH_SCRIPT" --action "$phase"
    fi
done
