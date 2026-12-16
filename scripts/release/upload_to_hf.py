"""Upload staged dllm_test checkpoints and datasets to private Hugging Face repositories and verify integrity.

Prerequisites:
    1. Log in to Hugging Face with a write-enabled token:
       /project_c20250601/251105016/conda/envs/pllm/bin/hf auth login
       (or set HF_TOKEN in the current shell; never write tokens into repo files or logs).
    2. Run stage_models.py and stage_datasets.py first.

Usage (with conda env `pllm`):
    PYTHONPATH=/project_c20250601/251105016/project/dllm_test \\
      /project_c20250601/251105016/conda/envs/pllm/bin/python -Bu \\
      /project_c20250601/251105016/project/dllm_test/scripts/release/upload_to_hf.py \\
      --model-repo <hf_user_or_org>/<model_repo_name> \\
      --dataset-repo <hf_user_or_org>/<dataset_repo_name>

Creates private repositories (`private=True`) automatically if they do not exist,
uploads all staged files resumable via HfApi, verifies every remote file's existence
and exact byte size (plus LFS SHA-256 when exposed by HF metadata), and writes
`UPLOAD_VERIFIED.json` receipts required before running local checkpoint cleanup.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

REPO_ROOT = Path('/project_c20250601/251105016/project/dllm_test')
STAGING_ROOT = REPO_ROOT / 'output' / 'hf_release_staging'
DEFAULT_MODELS_DIR = STAGING_ROOT / 'models'
DEFAULT_DATASETS_DIR = STAGING_ROOT / 'datasets'


def parse_sha256sums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        out[rel.strip()] = digest.strip()
    return out


def verify_remote_repo(api, repo_id: str, repo_type: str, local_dir: Path) -> dict:
    """Verify every staged local file exists remotely with matching byte size and LFS SHA-256."""
    expected_shas = parse_sha256sums(local_dir / 'SHA256SUMS.txt')
    local_files: dict[str, int] = {}
    for p in sorted(local_dir.rglob('*')):
        if p.is_file() and p.name != 'UPLOAD_VERIFIED.json':
            rel = p.relative_to(local_dir).as_posix()
            if rel.startswith('.cache/') or '/.cache/' in rel:
                continue
            local_files[rel] = p.stat().st_size

    info = api.repo_info(repo_id=repo_id, repo_type=repo_type, files_metadata=True)
    if not getattr(info, 'private', False):
        raise RuntimeError(f'SAFETY ABORT: Target repo {repo_id} ({repo_type}) is NOT private!')

    remote_map = {}
    for sib in getattr(info, 'siblings', []) or []:
        rname = getattr(sib, 'rfilename', None)
        if not rname:
            continue
        lfs = getattr(sib, 'lfs', None)
        lfs_sha = None
        lfs_size = None
        if isinstance(lfs, dict):
            lfs_sha = lfs.get('sha256')
            lfs_size = lfs.get('size')
        elif lfs is not None:
            lfs_sha = getattr(lfs, 'sha256', None)
            lfs_size = getattr(lfs, 'size', None)
        remote_map[rname] = {
            'size': lfs_size if lfs_size is not None else getattr(sib, 'size', None),
            'lfs_sha256': lfs_sha,
        }

    missing = []
    size_mismatch = []
    sha_mismatch = []
    sha_checked = 0
    for rel, loc_sz in local_files.items():
        rm = remote_map.get(rel)
        if rm is None:
            missing.append(rel)
            continue
        if rm['size'] is not None and int(rm['size']) != loc_sz:
            size_mismatch.append({'file': rel, 'local': loc_sz, 'remote': rm['size']})
        if rm['lfs_sha256'] and rel in expected_shas:
            sha_checked += 1
            if rm['lfs_sha256'].lower() != expected_shas[rel].lower():
                sha_mismatch.append({'file': rel, 'local': expected_shas[rel], 'remote': rm['lfs_sha256']})

    if missing or size_mismatch or sha_mismatch:
        raise RuntimeError(
            f'Remote verification failed for {repo_id}: '
            f'missing={len(missing)}, size_mismatch={len(size_mismatch)}, sha_mismatch={len(sha_mismatch)}'
        )

    receipt = {
        'status': 'verified',
        'verified_utc': datetime.now(timezone.utc).isoformat(),
        'repo_id': repo_id,
        'repo_type': repo_type,
        'private': bool(info.private),
        'remote_sha': getattr(info, 'sha', None),
        'local_file_count': len(local_files),
        'total_bytes': sum(local_files.values()),
        'lfs_sha256_verified_count': sha_checked,
        'local_dir': str(local_dir),
    }
    return receipt


def upload_one(api, repo_id: str, repo_type: str, local_dir: Path, num_workers: int, verify_only: bool) -> dict:
    if not (local_dir / 'MANIFEST.json').exists() or not (local_dir / 'SHA256SUMS.txt').exists():
        raise FileNotFoundError(f'Staging directory incomplete: {local_dir}')

    if not verify_only:
        print(f'[REPO] Ensuring private {repo_type} repo exists: {repo_id}')
        api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
        # Double-check privacy before transferring any bytes
        pre = api.repo_info(repo_id=repo_id, repo_type=repo_type)
        if not getattr(pre, 'private', False):
            raise RuntimeError(f'REFUSING TO UPLOAD: Existing repo {repo_id} ({repo_type}) is PUBLIC, not private!')

        print(f'[UPLOAD] Uploading {local_dir} -> {repo_id} ({repo_type}) with {num_workers} workers...')
        api.upload_large_folder(
            repo_id=repo_id,
            repo_type=repo_type,
            folder_path=str(local_dir),
            private=True,
            num_workers=num_workers,
            ignore_patterns=['UPLOAD_VERIFIED.json', '.cache/**'],
        )

    print(f'[VERIFY] Checking remote metadata for {repo_id} ({repo_type})...')
    receipt = verify_remote_repo(api, repo_id, repo_type, local_dir)
    out_path = local_dir / 'UPLOAD_VERIFIED.json'
    out_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n')
    print(
        f'[VERIFIED] {repo_type}:{repo_id} | files={receipt["local_file_count"]} | '
        f'bytes={receipt["total_bytes"]/(1024**3):.2f} GiB | '
        f'lfs_sha_verified={receipt["lfs_sha256_verified_count"]} | receipt={out_path}'
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-repo', type=str, default=None, help='Private HF model repo id (org/name)')
    parser.add_argument('--dataset-repo', type=str, default=None, help='Private HF dataset repo id (org/name)')
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--datasets-dir', type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()

    if not args.model_repo and not args.dataset_repo:
        raise SystemExit('Specify at least one of --model-repo or --dataset-repo')

    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()
    print(f'[AUTH] Authenticated as Hugging Face user: {who.get("name")} (type={who.get("type")})')

    summary = {'updated_utc': datetime.now(timezone.utc).isoformat(), 'user': who.get('name'), 'uploads': {}}
    if args.model_repo:
        summary['uploads']['models'] = upload_one(
            api, args.model_repo, 'model', args.models_dir, args.num_workers, args.verify_only
        )
    if args.dataset_repo:
        summary['uploads']['datasets'] = upload_one(
            api, args.dataset_repo, 'dataset', args.datasets_dir, args.num_workers, args.verify_only
        )

    (STAGING_ROOT / 'UPLOAD_SUMMARY.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(f'[ALL DONE] Summary written to {STAGING_ROOT / "UPLOAD_SUMMARY.json"}')


if __name__ == '__main__':
    main()
