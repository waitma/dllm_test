"""Backfill or incrementally sync local V13/V14 jsonl logs (train/eval/repr) to W&B.

Activate pllm, then run:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/sync_v13_v14_wandb.py --all-active

Tracks synced steps per stream in <run_dir>/wandb_sync_state.json so repeated runs only
upload newly arrived train/eval/repr steps without duplicating history.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.research.v13_wandb import (
    DEFAULT_ENTITY,
    DEFAULT_PROJECT,
    format_eval_metrics,
    format_repr_metrics,
    format_train_metrics,
    init_wandb_run,
    safe_finish,
)

OUTPUT_ROOT = Path('/project_c20250601/251105016/project/dllm_test/output')

ACTIVE_RUNS = [
    dict(
        dir=OUTPUT_ROOT / 'bert_v13_77m_data_v10_8gpu_gb1024_20261126',
        prefix='v13',
        tags=['v13', 'bert', '77m', 'v10'],
    ),
    dict(
        dir=OUTPUT_ROOT / 'bert_v13_300m_data_v10_8gpu_gb1024_20261126',
        prefix='v13',
        tags=['v13', 'bert', '300m', 'v10'],
    ),
    dict(
        dir=OUTPUT_ROOT / 'bert_v13_77m_v12lr_v10_8gpu_gb512_low_20261127',
        prefix='v13',
        tags=['v13', 'bert', '77m', 'v12lr-ablation', 'v10'],
    ),
    dict(
        dir=OUTPUT_ROOT / 'diff_v14_77m_v10_bal_8gpu_gb512_low_20261127',
        prefix='v14',
        tags=['v14', 'diffusion', '77m', 'balanced', 'v10'],
    ),
    dict(
        dir=OUTPUT_ROOT / 'bert_v14_77m_v10_bal_16gpu_gb1024_v12lr_std_20261128',
        prefix='v14_bert',
        tags=['v14', 'bert', '77m', 'balanced', 'v12lr', '16gpu'],
    ),
]


def _load_jsonl_by_step(path: Path) -> dict[int, dict]:
    by_step: dict[int, dict] = {}
    if not path.is_file():
        return by_step
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if 'step' in row:
            by_step[int(row['step'])] = row
    return by_step


def sync_run_dir(
    run_dir: Path,
    *,
    prefix: str = 'v13',
    tags: list[str] | None = None,
    entity: str = DEFAULT_ENTITY,
    project: str = DEFAULT_PROJECT,
    force: bool = False,
) -> dict:
    run_dir = Path(run_dir)
    cfg_path = run_dir / 'train_config.json'
    config = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    name = config.get('name') or run_dir.name

    state_path = run_dir / 'wandb_sync_state.json'
    if state_path.is_file() and not force:
        sync_state = json.loads(state_path.read_text())
    else:
        sync_state = {'train_steps': [], 'eval_steps': [], 'repr_steps': []}

    done_train = set(int(s) for s in sync_state.get('train_steps', []))
    done_eval = set(int(s) for s in sync_state.get('eval_steps', []))
    done_repr = set(int(s) for s in sync_state.get('repr_steps', []))

    train_rows = _load_jsonl_by_step(run_dir / 'train_log.jsonl')
    eval_rows = _load_jsonl_by_step(run_dir / 'eval_log.jsonl')
    repr_rows = _load_jsonl_by_step(run_dir / 'auto_eval_history.jsonl')

    pending: dict[int, dict] = defaultdict(dict)
    new_train, new_eval, new_repr = [], [], []

    for step, rec in sorted(train_rows.items()):
        if step not in done_train:
            pending[step].update(format_train_metrics(rec))
            new_train.append(step)

    for step, rec in sorted(eval_rows.items()):
        if step not in done_eval:
            pending[step].update(format_eval_metrics(rec))
            new_eval.append(step)

    for step, rec in sorted(repr_rows.items()):
        if step not in done_repr:
            pending[step].update(format_repr_metrics(rec))
            new_repr.append(step)

    if not pending:
        meta_path = run_dir / 'wandb_run.json'
        url = json.loads(meta_path.read_text()).get('url') if meta_path.is_file() else None
        return dict(
            run_dir=str(run_dir),
            name=name,
            url=url,
            uploaded_steps=0,
            new_train=0,
            new_eval=0,
            new_repr=0,
        )

    run = init_wandb_run(
        run_dir,
        name=name,
        config=config,
        entity=entity,
        project=project,
        prefix=prefix,
        tags=tags,
        strict=True,
    )
    try:
        for step in sorted(pending):
            payload = pending[step]
            payload['global_step'] = int(step)
            run.log(payload)
        url = run.url
        rid = run.id
    finally:
        safe_finish(run)

    done_train.update(new_train)
    done_eval.update(new_eval)
    done_repr.update(new_repr)
    new_state = dict(
        run_id=rid,
        url=url,
        updated_utc=datetime.now(timezone.utc).isoformat(),
        train_steps=sorted(done_train),
        eval_steps=sorted(done_eval),
        repr_steps=sorted(done_repr),
    )
    tmp = state_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(new_state, indent=2) + '\n')
    tmp.replace(state_path)

    return dict(
        run_dir=str(run_dir),
        name=name,
        run_id=rid,
        url=url,
        uploaded_steps=len(pending),
        new_train=len(new_train),
        new_eval=len(new_eval),
        new_repr=len(new_repr),
        max_train_step=max(done_train) if done_train else None,
        max_eval_step=max(done_eval) if done_eval else None,
        max_repr_step=max(done_repr) if done_repr else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, action='append', default=[])
    parser.add_argument('--all-active', action='store_true')
    parser.add_argument('--entity', default=DEFAULT_ENTITY)
    parser.add_argument('--project', default=DEFAULT_PROJECT)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    targets = []
    if args.all_active:
        targets.extend(ACTIVE_RUNS)
    for d in args.run_dir:
        prefix = 'v14' if 'v14' in d.name.lower() else 'v13'
        targets.append(dict(dir=d, prefix=prefix, tags=[prefix]))
    if not targets:
        raise ValueError('Specify --all-active or at least one --run-dir')

    results = []
    for spec in targets:
        res = sync_run_dir(
            spec['dir'],
            prefix=spec['prefix'],
            tags=spec.get('tags'),
            entity=args.entity,
            project=args.project,
            force=args.force,
        )
        print(json.dumps(res, ensure_ascii=False), flush=True)
        results.append(res)


if __name__ == '__main__':
    main()
