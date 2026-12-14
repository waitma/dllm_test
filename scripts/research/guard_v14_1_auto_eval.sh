#!/usr/bin/env bash
# Guardian for V14.1: keeps the checkpoint snapshotter, the every-1000-step eval watcher and the Zenith job monitor alive.
# Run in background (idempotent, flock-protected):
#   setsid nohup bash /project_c20250601/251105016/project/dllm_test/scripts/research/guard_v14_1_auto_eval.sh \
#     >> /project_c20250601/251105016/project/dllm_test/output/guard_v14_1_auto_eval.log 2>&1 < /dev/null &
# Stop: kill the guardian pid, the watch_all_active_v13_v14.sh pid and the snapshot_ckpts_every_n.py pid.
set -uo pipefail
ROOT=/project_c20250601/251105016/project/dllm_test
PY=/project_c20250601/251105016/conda/envs/pllm/bin/python
O=${ROOT}/output
FULL_EVAL=${O}/downstream_generation/v14_1_all_checkpoints_20261202
exec 8>"${O}/guard_v14_1_auto_eval.lock"
if ! flock -n 8; then echo "GUARD_ALREADY_RUNNING $(date -u +%FT%TZ)"; exit 0; fi
echo "GUARD_START $(date -u +%FT%TZ) pid=$$"
while true; do
  # Each child holds its own flock; a second launch exits immediately if the first is alive.
  # Pure local filesystem snapshotter (0 API calls), 50-step granularity, 30s local disk poll:
  if flock -n "${O}/snapshot_v14_1_ckpts.lock" true; then
    echo "GUARD_START_CHILD snapshotter $(date -u +%FT%TZ)"
    setsid nohup flock -n "${O}/snapshot_v14_1_ckpts.lock" "${PY}" -B -u "${ROOT}/scripts/research/snapshot_ckpts_every_n.py" \
      --every 50 --poll-seconds 30 \
      --run-dir "${O}/bert_v14_2_77m_v11_gb1024_low_20261209" \
      --run-dir "${O}/diff_v14_2_77m_v11_gb1024_low_20261209" \
      >> "${O}/snapshot_v14_1_ckpts.log" 2>&1 < /dev/null 8>&- &
  fi
  # Local GDPa1 fast evaluator + Top-3 checkpoint retention (0 API calls):
  GDPA1_OUT="${O}/downstream_generation/v14_1_gdpa1_20261204"
  mkdir -p "${GDPA1_OUT}"
  if flock -n "${GDPA1_OUT}/guardian.lock" true && flock -n "${GDPA1_OUT}/watch.lock" true; then
    echo "GUARD_START_CHILD gdpa1_watcher $(date -u +%FT%TZ)"
    PYTHONPATH="${ROOT}" USE_TF=0 setsid nohup "${PY}" -B -u \
      "${ROOT}/scripts/downstream/watch_v14_1_gdpa1.py" --watch \
      >> "${GDPA1_OUT}/watch.log" 2>&1 < /dev/null 8>&- &
  fi
  # Zenith training guardian: auto-resubmits preempted/stopped low-priority V14.2 runs from latest checkpoint.
  # Gentle 1200s (20-minute) interval = only 4 single-item GET calls per 20 minutes (12/hour).
  if [ ! -f "${O}/pause_v14_2_low_priority_resubmit" ] && flock -n "${O}/monitor_v13_v14_guardian.lock" true; then
    echo "GUARD_START_CHILD job_monitor $(date -u +%FT%TZ)"
    PYTHONPATH="${ROOT}" USE_TF=0 setsid nohup "${PY}" -B -u \
      "${ROOT}/scripts/research/monitor_v13_jobs.py" --daemon --v14-2-only --interval 1200 \
      >> "${O}/monitor_v13_jobs_daemon.log" 2>&1 < /dev/null 8>&- &
  fi
  mkdir -p "${FULL_EVAL}"
  if [ ! -f "${FULL_EVAL}/pause" ] && flock -n "${FULL_EVAL}/watcher.lock" true; then
    echo "GUARD_START_CHILD full_eval $(date -u +%FT%TZ)"
    setsid nohup "${PY}" -B -u "${ROOT}/scripts/downstream/watch_v14_1_full_eval.py" --daemon \
      >> "${FULL_EVAL}/watcher.log" 2>&1 < /dev/null 8>&- &
  fi
  sleep 300 8>&-
done
