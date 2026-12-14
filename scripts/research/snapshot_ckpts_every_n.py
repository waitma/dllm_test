"""Persist weight-only snapshots of every N-step checkpoint before Top-3 pruning deletes them.

Activate pllm (or any python3), then run in background (normally via guard_v14_1_auto_eval.sh):
  /project_c20250601/251105016/conda/envs/pllm/bin/python -B -u \
    /project_c20250601/251105016/project/dllm_test/scripts/research/snapshot_ckpts_every_n.py \
    --run-dir /project_c20250601/251105016/project/dllm_test/output/bert_v14_1_77m_v11_gb1024_low_20261130 \
    --every 1000 [--once]

For every <run>/checkpoints/checkpoint-{step} with step % every == 0 that is not yet in
<run>/auto_eval_snapshots/, copies the weight/config files (no optimizer) to
checkpoint-{step}.tmp, verifies byte sizes against the source, then atomically renames it.
watch_v13_eval_local.py also discovers checkpoints in auto_eval_snapshots/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

FILES = ('model.safetensors', 'immune_config.json', 'research_config.json', 'vocabulary.json', 'state.json')
REQUIRED = ('model.safetensors', 'immune_config.json', 'research_config.json', 'vocabulary.json')


def now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def snapshot_run(run_dir: Path, every: int) -> None:
    src_root = run_dir / 'checkpoints'
    dst_root = run_dir / 'auto_eval_snapshots'
    if not src_root.exists():
        return
    for d in sorted(src_root.glob('checkpoint-*')):
        if not d.is_dir() or d.name.endswith('.tmp'):
            continue
        try:
            step = int(d.name.split('-')[1])
        except (IndexError, ValueError):
            continue
        if step <= 0 or step % every != 0:
            continue
        dst = dst_root / d.name
        done_marker = dst_root / '.done' / d.name
        if dst.exists() or done_marker.exists():
            continue
        if not all((d / f).is_file() and (d / f).stat().st_size > 0 for f in REQUIRED):
            continue
        tmp = dst_root / (d.name + '.tmp')
        try:
            dst_root.mkdir(parents=True, exist_ok=True)
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            for f in FILES:
                if (d / f).exists():
                    shutil.copy2(d / f, tmp / f)
                    if (tmp / f).stat().st_size != (d / f).stat().st_size:
                        raise RuntimeError(f'size mismatch for {f}')
            tmp.replace(dst)
            print(f'{now()} SNAPSHOT_OK run={run_dir.name} step={step}', flush=True)
        except Exception as exc:  # source may be pruned mid-copy
            shutil.rmtree(tmp, ignore_errors=True)
            print(f'{now()} SNAPSHOT_ERROR run={run_dir.name} step={step}: {type(exc).__name__}: {exc}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, action='append', required=True)
    parser.add_argument('--every', type=int, default=1000)
    parser.add_argument('--poll-seconds', type=int, default=30)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    print(f'{now()} SNAPSHOT_START every={args.every} runs={[p.name for p in args.run_dir]}', flush=True)
    while True:
        for run_dir in args.run_dir:
            snapshot_run(run_dir, args.every)
        if args.once:
            break
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
