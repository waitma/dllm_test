#!/usr/bin/env bash
# V12 304.7M / data V10. Four nodes x eight GPUs = 32 GPUs.
# Per-GPU micro batch 32 x accumulation 2 x 32 GPUs = global batch 2048.
# Run this same script once on each node in the submitted training job.
# Required cluster environment: NODE_RANK=0/1/2/3, common MASTER_ADDR/MASTER_PORT.
# All nodes require the same shared absolute project/data/output paths.
# Default: full-length profile -> save/resume replay -> fresh 300000-step training.
# CPU checks: bash THIS_FILE --verify-only
# Resume: bash THIS_FILE --phase train --resume latest
set -euo pipefail
exec bash /project_c20250601/251105016/project/dllm_test/output/bert_v12_300m_32gpu_gb2048_20261115/launch.sh "$@"
