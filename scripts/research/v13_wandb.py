"""Shared W&B logging helper for V13 BERT and V14 Diffusion training & eval sync.

Activate pllm, then import from scripts.research.v13_wandb or run a quick auth check:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/v13_wandb.py --check

Reuses the existing vendored W&B SDK under output/v12_runtime_py310_20261115/vendor when
wandb is not installed in pllm, reads credentials from WANDB_API_KEY or the user's
private credential file without ever printing secrets, and binds a deterministic run_id
per output directory so resumed training and local backfill share one continuous run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

DEFAULT_ENTITY = 'pressure_jian'
DEFAULT_PROJECT = 'dllm-immune'
DEFAULT_CREDENTIAL_FILE = Path('/project_c20250601/251105016/.secrets/wandb_api_key')
DEFAULT_VENDOR_DIR = Path('/project_c20250601/251105016/project/dllm_test/output/v12_runtime_py310_20261115/vendor')


def ensure_wandb_imported(vendor_dir: Path = DEFAULT_VENDOR_DIR):
    """Import wandb, falling back to the project's vendored SDK if needed."""
    try:
        import wandb
        return wandb
    except ModuleNotFoundError:
        vendor_str = str(vendor_dir)
        if vendor_dir.is_dir() and vendor_str not in sys.path:
            sys.path.insert(0, vendor_str)
        import wandb
        return wandb


def load_api_key(credential_file: Path = DEFAULT_CREDENTIAL_FILE) -> str:
    key = os.environ.get('WANDB_API_KEY', '').strip()
    if not key and credential_file.is_file():
        key = credential_file.read_text().strip()
    if not key:
        raise RuntimeError(f'W&B API key not found in WANDB_API_KEY or {credential_file}')
    return key


def resolve_run_id(out_dir: Path, prefix: str = 'v13') -> str:
    """Return existing run_id from wandb_run.json or derive a stable deterministic ID."""
    meta_path = out_dir / 'wandb_run.json'
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get('id'):
                return str(meta['id'])
        except Exception:
            pass
    digest = hashlib.sha256(str(out_dir.resolve()).encode('utf-8')).hexdigest()[:12]
    return f'{prefix}_{digest}'


def _is_finite_number(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def format_train_metrics(rec: dict) -> dict:
    """Convert a train_log.jsonl record into canonical W&B train/* metrics."""
    out = {'global_step': int(rec['step'])}
    mapping = {
        'train_loss': 'train/loss',
        'last_step_loss': 'train/last_step_loss',
        'train_ce': 'train/ce',
        'train_acc': 'train/acc',
        'lr': 'train/lr',
        'grad_norm': 'train/grad_norm',
        'steps_per_sec': 'train/steps_per_sec',
        'epoch_equiv': 'train/epoch_equiv',
        'epoch': 'train/epoch',
    }
    for src, dst in mapping.items():
        if src in rec and _is_finite_number(rec[src]):
            out[dst] = float(rec[src])
    return out


def format_eval_metrics(rec: dict) -> dict:
    """Convert an eval_log.jsonl record into canonical W&B val/*, zeroshot/*, gen/* metrics."""
    out = {'global_step': int(rec['step'])}
    mapping = {
        'val_loss': 'val/loss',
        'val_ce': 'val/ce',
        'val_acc': 'val/acc',
        'mask_acc': 'val/mask_acc',
        'receptor_aa_loss': 'val/receptor_aa_loss',
        'receptor_aa_acc': 'val/receptor_aa_acc',
        'cdr_span_loss': 'val/cdr_span_loss',
        'cdr_span_acc': 'val/cdr_span_acc',
        'relation_loss': 'val/relation_loss',
        'relation_acc': 'val/relation_acc',
        'lr': 'val/lr',
        'epoch_equiv': 'val/epoch_equiv',
    }
    for src, dst in mapping.items():
        if src in rec and _is_finite_number(rec[src]):
            out[dst] = float(rec[src])
    for k, v in rec.items():
        if (k.startswith('zeroshot/') or k.startswith('gen/')) and _is_finite_number(v):
            out[k] = float(v)
    return out


def format_repr_metrics(rec: dict) -> dict:
    """Convert an auto_eval_history.jsonl record into canonical W&B repr/* metrics."""
    out = {'global_step': int(rec['step'])}
    metrics = rec.get('metrics') or {}
    for k, v in metrics.items():
        if (k.startswith('repr/') or k.startswith('zeroshot/')) and _is_finite_number(v):
            out[k] = float(v)
    gdpa1 = rec.get('gdpa1') or {}
    gdpa1_map = {
        'main4_mean_spearman': 'repr/ab_gdpa1_main4_spearman',
        'HIC': 'repr/ab_gdpa1_HIC',
        'PR_CHO': 'repr/ab_gdpa1_PR_CHO',
        'AC-SINS_pH7.4': 'repr/ab_gdpa1_AC_SINS',
        'Tm2': 'repr/ab_gdpa1_Tm2',
        'Titer': 'repr/ab_gdpa1_Titer',
    }
    for src, dst in gdpa1_map.items():
        if src in gdpa1 and _is_finite_number(gdpa1[src]):
            out[dst] = float(gdpa1[src])
    if _is_finite_number(rec.get('val_loss')):
        out['val/loss'] = float(rec['val_loss'])
    if _is_finite_number(rec.get('aa_acc')):
        out['val/receptor_aa_acc'] = float(rec['aa_acc'])
    if _is_finite_number(rec.get('cdr_acc')):
        out['val/cdr_span_acc'] = float(rec['cdr_acc'])
    return out


def init_wandb_run(
    out_dir: Path,
    name: str,
    config: dict | None = None,
    *,
    entity: str = DEFAULT_ENTITY,
    project: str = DEFAULT_PROJECT,
    run_id: str | None = None,
    prefix: str = 'v13',
    tags: list[str] | None = None,
    credential_file: Path = DEFAULT_CREDENTIAL_FILE,
    vendor_dir: Path = DEFAULT_VENDOR_DIR,
    strict: bool = False,
):
    """Initialize (or resume) a W&B run bound to out_dir with canonical global_step x-axis."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        key = load_api_key(credential_file)
        os.environ.update(
            WANDB_API_KEY=key,
            WANDB_ENTITY=entity,
            WANDB_PROJECT=project,
            WANDB_MODE='online',
            WANDB_DIR=str(out_dir),
            WANDB_BASE_URL='https://api.wandb.ai',
            WANDB_HTTP_TIMEOUT='120',
            WANDB_INIT_TIMEOUT='180',
        )
        os.environ.pop('WANDB_SERVICE', None)
        os.environ.pop('WANDB_RUN_ID', None)

        wandb = ensure_wandb_imported(vendor_dir)
        rid = run_id or resolve_run_id(out_dir, prefix=prefix)
        run = wandb.init(
            entity=entity,
            project=project,
            id=rid,
            name=name,
            resume='allow',
            dir=str(out_dir),
            config=config or {},
            tags=tags,
            settings=wandb.Settings(
                init_timeout=180,
                login_timeout=120,
                save_code=False,
                disable_git=True,
            ),
        )
        run.define_metric('global_step')
        run.define_metric('*', step_metric='global_step')

        meta = dict(
            url=run.url,
            id=run.id,
            entity=run.entity,
            project=run.project,
            name=run.name,
            sdk_version=wandb.__version__,
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        tmp = out_dir / 'wandb_run.json.tmp'
        tmp.write_text(json.dumps(meta, indent=2) + '\n')
        tmp.replace(out_dir / 'wandb_run.json')
        print('WANDB_INIT ' + json.dumps(meta), flush=True)
        return run
    except Exception as exc:
        if strict:
            raise
        # Never print raw exception string in case it includes credential text.
        print(json.dumps(dict(wandb_warning='init_failed', error_type=type(exc).__name__)), flush=True)
        return None


def safe_log(run, payload: dict) -> None:
    if run is None or not payload:
        return
    try:
        run.log(payload)
    except Exception as exc:
        print(json.dumps(dict(wandb_warning='log_failed', error_type=type(exc).__name__)), flush=True)


def safe_finish(run) -> None:
    if run is None:
        return
    try:
        run.finish()
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        key = load_api_key()
        wandb = ensure_wandb_imported()
        api = wandb.Api(api_key=key, timeout=30)
        viewer = api.viewer
        username = viewer.get('username') if isinstance(viewer, dict) else viewer.username
        print(json.dumps(dict(
            status='ok',
            username=username,
            entity=DEFAULT_ENTITY,
            project=DEFAULT_PROJECT,
            sdk_version=wandb.__version__,
        ), indent=2))


if __name__ == '__main__':
    main()
