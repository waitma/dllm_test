#!/usr/bin/env bash
# One node / eight visible GPUs, model V12 + data V10 / nbheldout_20261106.
# Run this file with bash. Default: profile -> DDP replay checks -> fresh training.
# --verify-only performs CPU/source/data verification without starting training.
# --phase profile, --phase smoke, --phase train can run the gates separately.
set -euo pipefail
exec bash /project_c20250601/251105016/project/dllm_test/output/bert_v12_data_v10_8gpu_vnar_readerfix_20261110/launch.sh "$@"
