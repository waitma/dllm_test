#!/usr/bin/env bash
# V12/V10: whole-suite representation top3 + loss top3 + latest2.
# Fresh frozen training run; its launch.sh performs eight-rank profile/replay.
set -euo pipefail
exec bash /project_c20250601/251105016/project/dllm_test/output/bert_v12_data_v10_repr_top3_20261112/launch.sh "$@"
