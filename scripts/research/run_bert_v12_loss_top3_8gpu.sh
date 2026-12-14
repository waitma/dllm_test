#!/usr/bin/env bash
# V12/V10, validation-loss top3 plus latest2; a separately frozen fresh run.
# Prepare first with prepare_bert_v12 --output ABS_RUN; --verify-only uses no GPU.
set -euo pipefail
exec bash /project_c20250601/251105016/project/dllm_test/output/bert_v12_data_v10_loss_top3_20261112/launch.sh "$@"
