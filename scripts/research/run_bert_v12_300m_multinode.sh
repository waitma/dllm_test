#!/usr/bin/env bash
# Two nodes x eight GPUs, 304.7M V12, proposed per-GPU micro batch 32, global 512.
# On each node set NODE_RANK, MASTER_ADDR, MASTER_PORT; requires shared absolute paths.
# --verify-only: CPU data/code gate. --phase train --resume latest: exact resume.
set -euo pipefail
exec bash /project_c20250601/251105016/project/dllm_test/output/bert_v12_300m_2node_mb32_20261115_r2/launch.sh "$@"
