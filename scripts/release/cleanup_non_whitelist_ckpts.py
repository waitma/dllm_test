"""Safely prune non-whitelisted heavy checkpoint weights under output/ after HF upload verification.

Usage (dry-run preview — makes zero modifications):
    PYTHONPATH=/project_c20250601/251105016/project/dllm_test \\
      /project_c20250601/251105016/conda/envs/pllm/bin/python -Bu \\
      /project_c20250601/251105016/project/dllm_test/scripts/release/cleanup_non_whitelist_ckpts.py --dry-run

Usage (execute deletion ONLY after both HF model & dataset uploads are verified):
    PYTHONPATH=/project_c20250601/251105016/project/dllm_test \\
      /project_c20250601/251105016/conda/envs/pllm/bin/python -Bu \\
      /project_c20250601/251105016/project/dllm_test/scripts/release/cleanup_non_whitelist_ckpts.py --execute

Safety guarantees:
  1. NEVER touches `data/`, `dllm/`, `scripts/`, `docs/`, `paper/`, `model_weights/`, `baseline_models/`.
  2. ONLY deletes heavy weight/optimizer files (>= 50 MiB, extensions .safetensors/.pt/.bin/.pth/.ckpt)
     under `/project_c20250601/251105016/project/dllm_test/output`.
     All JSON/CSV/MD/log evaluation results, configs, manifests, and small probe heads (< 50 MiB,
     including `selected_head.pt`) are 100% preserved.
  3. Protects:
     - `output/hf_release_staging/` (all staged models & datasets + receipts)
     - Every original source checkpoint directory listed in `hf_release_staging/models/MANIFEST.json`
       (inference files only; optimizer.pt/scheduler.pt inside old completed runs may still be pruned
       only if not in an active training directory)
     - Active training/eval directories (`m4_4_synced_ortho_iso_8gpu_std`,
       `diff_v14_2_77m_from_bert58550_v14_2_balanced_gb1024_low_20261212/train`,
       `diff_v14_2_77m_from_bert58550_v14_2_balanced_gb1024_low_20261212/parent`,
       and the latest 3 eval_snapshots >= 52000 currently being evaluated)
     - Active V10/V11 dataset index directories (`immune_v10_nbheldout_20261106`, `immune_v11_unified_20261130`)
  4. Refuses `--execute` unless `hf_release_staging/models/UPLOAD_VERIFIED.json` AND
     `hf_release_staging/datasets/UPLOAD_VERIFIED.json` both have `"status": "verified"`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path

REPO_ROOT = Path('/project_c20250601/251105016/project/dllm_test')
OUTPUT_ROOT = REPO_ROOT / 'output'
STAGING_ROOT = OUTPUT_ROOT / 'hf_release_staging'
MODELS_MANIFEST = STAGING_ROOT / 'models' / 'MANIFEST.json'
MODELS_VERIFIED = STAGING_ROOT / 'models' / 'UPLOAD_VERIFIED.json'
DATASETS_VERIFIED = STAGING_ROOT / 'datasets' / 'UPLOAD_VERIFIED.json'

WEIGHT_EXTS = ('.safetensors', '.pt', '.bin', '.pth', '.ckpt')
MIN_DELETE_BYTES = 50 * 1024 * 1024  # 50 MiB: preserves all small probe heads & RNG files

# Protected directory prefixes (never delete anything inside these subtrees)
PROTECTED_SUBTREES = [
    STAGING_ROOT,
    OUTPUT_ROOT / 'immune_v10_nbheldout_20261106',
    OUTPUT_ROOT / 'immune_v11_unified_20261130',
    # Active running cloud jobs (Zenith M4.4 & V14.2 Balanced Transfer)
    OUTPUT_ROOT / 'v14_2_distill_20261215' / 'm4_4_synced_ortho_iso_8gpu_std',
    OUTPUT_ROOT / 'v14_2_distill_20261215' / 'm0_audit',
    OUTPUT_ROOT / 'v14_2_distill_20261215' / 'parent_ckpt',
    OUTPUT_ROOT / 'diff_v14_2_77m_from_bert58550_v14_2_balanced_gb1024_low_20261212' / 'train',
    OUTPUT_ROOT / 'diff_v14_2_77m_from_bert58550_v14_2_balanced_gb1024_low_20261212' / 'parent',
    # Keep active/latest resume checkpoints of V14.2 BERT & Pure Diff if needed
    OUTPUT_ROOT / 'bert_v14_2_77m_v11_gb1024_low_20261209' / 'auto_eval_snapshots',
    OUTPUT_ROOT / 'diff_v14_2_77m_v11_gb1024_low_20261209' / 'auto_eval_snapshots',
]


def load_whitelisted_weight_files() -> set[Path]:
    """Protect all original source model.safetensors referenced in the curated models MANIFEST."""
    protected_files: set[Path] = set()
    if MODELS_MANIFEST.exists():
        m = json.loads(MODELS_MANIFEST.read_text())
        for entry in m.get('checkpoints', []):
            src = Path(entry['source_path'])
            if src.exists():
                protected_files.add((src / 'model.safetensors').resolve())
    # Also protect the latest eval_snapshots (>= 51900) in Balanced Transfer (active watcher!)
    bal_snaps = OUTPUT_ROOT / 'diff_v14_2_77m_from_bert58550_v14_2_balanced_gb1024_low_20261212' / 'eval_snapshots'
    if bal_snaps.exists():
        for d in bal_snaps.iterdir():
            if d.is_dir() and d.name.startswith('checkpoint-'):
                try:
                    step = int(d.name.split('-')[1])
                except ValueError:
                    continue
                if step >= 51900:
                    wt = d / 'model.safetensors'
                    if wt.exists():
                        protected_files.add(wt.resolve())
    return protected_files


def is_under(path: Path, prefixes: list[Path]) -> bool:
    for pref in prefixes:
        try:
            path.relative_to(pref)
            return True
        except ValueError:
            continue
    return False


def check_hf_verified() -> None:
    for rec_path in (MODELS_VERIFIED, DATASETS_VERIFIED):
        if not rec_path.exists():
            raise RuntimeError(
                f'SAFETY GATE BLOCKED: Missing HF verification receipt {rec_path}. '
                'Run upload_to_hf.py and verify remote integrity before executing cleanup!'
            )
        rec = json.loads(rec_path.read_text())
        if rec.get('status') != 'verified' or not rec.get('private'):
            raise RuntimeError(f'SAFETY GATE BLOCKED: Invalid receipt {rec_path}: {rec}')


from concurrent.futures import ThreadPoolExecutor

SKIP_EVAL_LEAF_DIRS = frozenset({
    'protocol_outputs', 'folds', 'predictions', 'samples', 'figures', 'plots', 'wandb',
    'downstream', 'repr', 'nbbench', 'gen', 'paper', '.done', 'source', 'code_snapshot',
})
MAX_SCAN_DEPTH = 5


def _scan_one_top(args_tuple):
    top_name, top_path, protected_subtrees, protected_files = args_tuple
    local_del: list[tuple[Path, int, str]] = []
    local_kept: list[tuple[Path, int]] = []
    if is_under(top_path.resolve(), protected_subtrees):
        return local_del, local_kept
    base_depth = len(top_path.parts)
    for root, dirs, files in os.walk(top_path, followlinks=False):
        root_path = Path(root)
        cur_depth = len(root_path.parts) - base_depth
        if cur_depth >= MAX_SCAN_DEPTH:
            dirs[:] = []
        else:
            dirs[:] = [
                d for d in dirs
                if d not in SKIP_EVAL_LEAF_DIRS
                and not is_under((root_path / d).resolve(), protected_subtrees)
            ]
        for fn in files:
            if not fn.endswith(WEIGHT_EXTS):
                continue
            if fn == 'selected_head.pt':
                continue
            fp = root_path / fn
            if fp.is_symlink():
                continue
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            if sz < MIN_DELETE_BYTES:
                continue
            resolved = fp.resolve()
            if resolved in protected_files:
                local_kept.append((fp, sz))
                continue
            local_del.append((fp, sz, top_name))
    return local_del, local_kept


def scan_candidates() -> tuple[list[tuple[Path, int, str]], list[tuple[Path, int]]]:
    protected_files = load_whitelisted_weight_files()
    protected_subtrees = [p.resolve() for p in PROTECTED_SUBTREES]

    tasks = [
        (e.name, Path(e.path), protected_subtrees, protected_files)
        for e in sorted(os.scandir(OUTPUT_ROOT), key=lambda x: x.name)
        if e.is_dir(follow_symlinks=False)
    ]
    to_delete: list[tuple[Path, int, str]] = []
    kept: list[tuple[Path, int]] = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for ld, lk in ex.map(_scan_one_top, tasks):
            to_delete.extend(ld)
            kept.extend(lk)

    return to_delete, kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='Audit and print exact deletion plan without deleting')
    mode.add_argument('--execute', action='store_true', help='Delete non-whitelisted heavy weights after HF gate check')
    parser.add_argument('--report-out', type=Path, default=STAGING_ROOT / 'cleanup_plan.json')
    args = parser.parse_args()

    if args.execute:
        check_hf_verified()

    to_delete, kept = scan_candidates()

    by_top = defaultdict(lambda: [0, 0])
    total_del_bytes = 0
    for fp, sz, top_name in to_delete:
        by_top[top_name][0] += 1
        by_top[top_name][1] += sz
        total_del_bytes += sz

    total_kept_bytes = sum(sz for _, sz in kept)
    print(f'=== CLEANUP {"DRY-RUN" if args.dry_run else "EXECUTE"} SUMMARY ===')
    print(f'Files eligible to delete (>=50 MiB weights): {len(to_delete)} files | {total_del_bytes/(1024**3):.2f} GiB')
    print(f'Explicitly whitelisted source weights kept:  {len(kept)} files | {total_kept_bytes/(1024**3):.2f} GiB')
    print('\nTop directories by reclaimable weight size:')
    for top_name, (cnt, sz) in sorted(by_top.items(), key=lambda x: -x[1][1])[:30]:
        print(f'  {sz/(1024**3):8.2f} GiB  ({cnt:5d} files)  output/{top_name}')

    deleted_count = 0
    deleted_bytes = 0
    errors = []
    if args.execute:
        for fp, sz, _ in to_delete:
            try:
                fp.unlink()
                deleted_count += 1
                deleted_bytes += sz
            except OSError as e:
                errors.append({'path': str(fp), 'error': str(e)})
        print(
            f'\n[EXECUTED] Deleted {deleted_count}/{len(to_delete)} weight files '
            f'({deleted_bytes/(1024**3):.2f} GiB freed, errors={len(errors)}).'
        )

    report = {
        'mode': 'dry_run' if args.dry_run else 'execute',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'min_delete_bytes': MIN_DELETE_BYTES,
        'protected_subtrees': [str(p) for p in PROTECTED_SUBTREES],
        'whitelisted_source_weights_kept': [str(p) for p, _ in kept],
        'candidate_delete_count': len(to_delete),
        'candidate_delete_bytes': total_del_bytes,
        'deleted_count': deleted_count,
        'deleted_bytes': deleted_bytes,
        'errors': errors,
        'by_top_directory': [
            {'dir': f'output/{k}', 'file_count': v[0], 'bytes': v[1]}
            for k, v in sorted(by_top.items(), key=lambda x: -x[1][1])
        ],
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(f'Report saved to {args.report_out}')


if __name__ == '__main__':
    main()
