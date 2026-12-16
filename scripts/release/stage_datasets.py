"""Package V11 unified immune training data and downstream benchmarks for Hugging Face private release.

Run (with conda env `pllm`, requires `zstd` in PATH or miniforge env):
    PYTHONPATH=/project_c20250601/251105016/project/dllm_test \\
      /project_c20250601/251105016/conda/envs/pllm/bin/python -Bu \\
      /project_c20250601/251105016/project/dllm_test/scripts/release/stage_datasets.py

Packages:
  1. Full V11 unified training + validation corpus (10,726,191 train / 87,315 valid,
     270 JSONL shards + all .npy byte-offset indices + probe splits + teacher calibration)
  2. Full `data/downstream/` benchmark corpus (Ab-Ag, ImmunoMatch, Specificity, GDPa1,
     NbBench, TCR, CDR infilling, etc.)
  3. Bundled `restore_datasets.py`, `MANIFEST.json`, `SHA256SUMS.txt`, and `README.md`.

Output staging directory:
    /project_c20250601/251105016/project/dllm_test/output/hf_release_staging/datasets
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

REPO_ROOT = Path('/project_c20250601/251105016/project/dllm_test')
DEFAULT_STAGE_DIR = REPO_ROOT / 'output' / 'hf_release_staging' / 'datasets'
ZSTD_CANDIDATES = (
    shutil.which('zstd'),
    '/project_c20250601/251105016/miniforge3/envs/ownkaifa01-py311/bin/zstd',
)


def find_zstd() -> str:
    for c in ZSTD_CANDIDATES:
        if c and Path(c).exists():
            return str(c)
    raise FileNotFoundError('zstd binary not found')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def create_tar_zst(
    zstd_bin: str,
    out_archive: Path,
    rel_paths: list[str],
    level: int = 3,
    dereference: bool = True,
    exclude_patterns: tuple[str, ...] = (),
) -> tuple[int, int, str]:
    """Create a deterministic tar.zst archive of paths relative to REPO_ROOT."""
    if not rel_paths:
        raise ValueError(f'Empty file list for archive {out_archive}')
    out_archive.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = 0
    expanded_files: list[str] = []
    skipped_broken = 0

    for rp in rel_paths:
        p = REPO_ROOT / rp
        if p.is_symlink() and not p.exists():
            skipped_broken += 1
            continue
        if not p.exists():
            raise FileNotFoundError(f'Missing source path for archive {out_archive.name}: {p}')
        if p.is_file():
            raw_bytes += p.stat().st_size
            expanded_files.append(rp)
        elif p.is_dir():
            for root, dirs, files in os.walk(p, followlinks=False):
                dirs[:] = sorted(
                    d for d in dirs
                    if not (Path(root) / d).is_symlink()
                    and not any(ex in (Path(root) / d).relative_to(REPO_ROOT).as_posix() for ex in exclude_patterns)
                )
                for fn in sorted(files):
                    fp = Path(root) / fn
                    rel_fp = fp.relative_to(REPO_ROOT).as_posix()
                    if any(ex in rel_fp for ex in exclude_patterns):
                        continue
                    if fp.is_symlink() and not fp.exists():
                        skipped_broken += 1
                        continue
                    if fp.is_file():
                        raw_bytes += fp.stat().st_size
                        expanded_files.append(rel_fp)

    if skipped_broken:
        print(f'  (skipped {skipped_broken} dangling symlinks)')
    if not expanded_files:
        raise ValueError(f'No live files found for archive {out_archive}')

    with tempfile.NamedTemporaryFile('w', delete=False, suffix='.filelist') as tf:
        for rp in sorted(set(expanded_files)):
            tf.write(rp + '\n')
        filelist_path = tf.name

    try:
        tar_cmd = ['tar', '-C', str(REPO_ROOT)]
        if dereference:
            tar_cmd.append('-h')
        tar_cmd.extend(['-cf', '-', '-T', filelist_path])
        zstd_cmd = [zstd_bin, f'-{level}', '-T0', '-q', '-f', '-o', str(out_archive)]
        p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
        p_zstd = subprocess.Popen(zstd_cmd, stdin=p_tar.stdout)
        assert p_tar.stdout is not None
        p_tar.stdout.close()
        rc_zstd = p_zstd.wait()
        rc_tar = p_tar.wait()
        if rc_tar != 0 or rc_zstd != 0:
            raise RuntimeError(f'Archive build failed for {out_archive} (tar={rc_tar}, zstd={rc_zstd})')
    finally:
        Path(filelist_path).unlink(missing_ok=True)

    comp_bytes = out_archive.stat().st_size
    if raw_bytes > 10 * 1024 * 1024 and comp_bytes < 1024 * 1024:
        raise RuntimeError(
            f'Suspicious compression output for {out_archive.name}: raw={raw_bytes}, comp={comp_bytes}. '
            'Check symlink dereferencing!'
        )
    digest = sha256_file(out_archive)
    return raw_bytes, comp_bytes, digest


RESTORE_SCRIPT = '''"""Restore V11 training data and downstream benchmarks from Hugging Face download.

Usage:
    python restore_datasets.py \\
      --hf-dir /path/to/downloaded_hf_dataset_repo \\
      --target-repo /path/to/dllm_test

Options:
    --only-v11          Restore only V11 training/validation data & indices
    --only-downstream   Restore only data/downstream benchmarks
    --skip-shard-sha    Skip per-shard SHA-256 verification after extraction
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ORIGINAL_ROOT = "/project_c20250601/251105016/project/dllm_test"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_tar_zst(zstd_bin: str, archive: Path, target_repo: Path) -> None:
    p_zstd = subprocess.Popen([zstd_bin, "-dc", str(archive)], stdout=subprocess.PIPE)
    p_tar = subprocess.Popen(["tar", "-C", str(target_repo), "-xf", "-"], stdin=p_zstd.stdout)
    assert p_zstd.stdout is not None
    p_zstd.stdout.close()
    rc_tar = p_tar.wait()
    rc_zstd = p_zstd.wait()
    if rc_zstd != 0 or rc_tar != 0:
        raise RuntimeError(f"Failed extracting {archive} (zstd={rc_zstd}, tar={rc_tar})")


def rewrite_prefix(json_path: Path, target_root: str) -> None:
    if not json_path.exists():
        return
    txt = json_path.read_text()
    if ORIGINAL_ROOT in txt and target_root != ORIGINAL_ROOT:
        json_path.write_text(txt.replace(ORIGINAL_ROOT, target_root))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", type=Path, required=True)
    parser.add_argument("--target-repo", type=Path, required=True)
    parser.add_argument("--only-v11", action="store_true")
    parser.add_argument("--only-downstream", action="store_true")
    parser.add_argument("--skip-shard-sha", action="store_true")
    args = parser.parse_args()

    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise FileNotFoundError("Please install zstd (e.g., `conda install -c conda-forge zstd` or `apt install zstd`).")

    hf_dir = args.hf_dir.resolve()
    target_repo = args.target_repo.resolve()
    target_repo.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((hf_dir / "MANIFEST.json").read_text())
    archives = manifest["archives"]
    for item in archives:
        group = item["group"]
        if args.only_v11 and group != "v11_training":
            continue
        if args.only_downstream and group != "downstream_eval":
            continue
        arc_path = hf_dir / item["rel_path"]
        if not arc_path.exists():
            raise FileNotFoundError(f"Missing archive: {arc_path}")
        print(f"[VERIFY] {item['rel_path']} ...")
        got = sha256_file(arc_path)
        if got != item["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on {arc_path}: expected {item['sha256']}, got {got}")
        print(f"[EXTRACT] {item['rel_path']} -> {target_repo}")
        extract_tar_zst(zstd_bin, arc_path, target_repo)

    if not args.only_downstream:
        target_str = str(target_repo)
        for rel in (
            "output/immune_v11_unified_20261130/data/index.json",
            "output/immune_v11_unified_20261130/data/build_summary.json",
            "output/immune_v10_nbheldout_20261106/data/index.json",
            "output/immune_v10_nbheldout_20261106/data/binding.json",
            "data/prepared/LATEST_V10.json",
        ):
            rewrite_prefix(target_repo / rel, target_str)

        v11_index = target_repo / "output/immune_v11_unified_20261130/data/index.json"
        if v11_index.exists():
            idx = json.loads(v11_index.read_text())
            shards = idx.get("shards", [])
            missing = 0
            checked = 0
            for s in shards:
                sp = Path(s["path"])
                ip = Path(s["index"]) if s.get("index") else None
                if not sp.exists() or (ip and not ip.exists()):
                    missing += 1
                    continue
                if not args.skip_shard_sha:
                    if s.get("sha256") and sha256_file(sp) != s["sha256"]:
                        raise RuntimeError(f"Shard SHA mismatch: {sp}")
                    if ip and s.get("index_sha256") and sha256_file(ip) != s["index_sha256"]:
                        raise RuntimeError(f"Index SHA mismatch: {ip}")
                checked += 1
            if missing:
                raise RuntimeError(f"Missing {missing} shards/indices referenced by {v11_index}")
            print(f"[OK] Verified {checked}/{len(shards)} V11 shards & indices at {v11_index}")

    print("[DONE] Dataset restoration complete.")


if __name__ == "__main__":
    main()
'''


def build_dataset_card(archives: list[dict], v11_meta: dict, total_raw: int, total_comp: int) -> str:
    lines = [
        '---',
        'license: other',
        'tags:',
        '- biology',
        '- protein',
        '- antibody',
        '- tcr',
        '- nanobody',
        '- immune-receptor',
        '---',
        '',
        '# Immune Receptor Unified V11 Training & Downstream Evaluation Corpus (`dllm_test`)',
        '',
        '> **Private Internal Handover Repository:** Contains curated immune receptor sequences drawn from public repertoires (OAS, OTS, VHH/VNAR, IEDB, VDJdb) as well as literature/patent extractions (`poisk_patents`, `curated_lit_patents`, SAbDab). **Keep this repository Private** unless a separate license-filtered public subset is prepared.',
        '',
        f'- **Created (UTC):** `{datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}`',
        f'- **V11 Training Records:** `{v11_meta["records"]["train"]:,}` (`216` train shards)',
        f'- **V11 Validation Records:** `{v11_meta["records"]["valid"]:,}` (`50` valid shards + probe/token_valid splits)',
        f'- **Downstream Evaluation Corpus:** Full `data/downstream/` (Specificity 5-fold TTE locked SHA-256, GDPa1, m396, Ab-Ag, ImmunoMatch, NbBench, TCR, CDR infilling, etc.)',
        f'- **Total Uncompressed Size:** `{total_raw / (1024**3):.2f} GiB` -> **Compressed (`zstd`):** `{total_comp / (1024**3):.2f} GiB`',
        '',
        '## Archive Inventory',
        '',
        '| Archive | Group | Uncompressed | Compressed | SHA-256 (prefix) | Description |',
        '|---|---|---:|---:|---|---|',
    ]
    for a in archives:
        lines.append(
            f"| `{a['rel_path']}` | `{a['group']}` | {a['raw_bytes']/(1024**3):.2f} GiB "
            f"| {a['compressed_bytes']/(1024**3):.2f} GiB | `{a['sha256'][:16]}` | {a['description']} |"
        )
    lines.extend([
        '',
        '## One-Command Restoration on a New Machine',
        '',
        '```bash',
        'huggingface-cli download <YOUR_HF_NAMESPACE>/<DATASET_REPO> --repo-type dataset --local-dir ./hf_immune_data',
        'python ./hf_immune_data/restore_datasets.py --hf-dir ./hf_immune_data --target-repo /abs/path/to/dllm_test',
        '```',
        '',
        'The restore script automatically verifies archive SHA-256 checksums, extracts all shards and `.npy` indices, rewrites absolute path prefixes inside `index.json` / `binding.json` to match `--target-repo`, and verifies every V11 shard SHA-256.',
        '',
    ])
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-dir', type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument('--zstd-level', type=int, default=3)
    args = parser.parse_args()

    zstd_bin = find_zstd()
    stage_dir: Path = args.stage_dir
    stage_dir.mkdir(parents=True, exist_ok=True)

    v11_index_path = REPO_ROOT / 'output/immune_v11_unified_20261130/data/index.json'
    v11_meta = json.loads(v11_index_path.read_text())

    # Partition all V10 train shards cleanly by source prefix so 100% of files are included with zero duplicates
    v10_train_dir = REPO_ROOT / 'data/prepared/immune_v10_nbheldout_20261106/train'
    all_v10_train = sorted(p.relative_to(REPO_ROOT).as_posix() for p in v10_train_dir.iterdir() if p.is_file())

    buckets = {
        'v10_train_oas': [],
        'v10_train_ots': [],
        'v10_train_tcrdesign_beta': [],
        'v10_train_tcr_repertoire': [],
        'v10_train_vhh_vnar': [],
        'v10_train_tcrdiff_paired': [],
        'v10_train_other_sources': [],
    }
    for rp in all_v10_train:
        fn = Path(rp).name
        if fn.startswith('oas-') or fn.startswith('oas_'):
            buckets['v10_train_oas'].append(rp)
        elif fn.startswith('ots-') or fn.startswith('ots_'):
            buckets['v10_train_ots'].append(rp)
        elif 'tcrdesign_beta' in fn:
            buckets['v10_train_tcrdesign_beta'].append(rp)
        elif fn.startswith('tcr_repertoire'):
            buckets['v10_train_tcr_repertoire'].append(rp)
        elif fn.startswith('nano-vhh') or fn.startswith('nano-vnar'):
            buckets['v10_train_vhh_vnar'].append(rp)
        elif fn.startswith('tcrdiffrep'):
            buckets['v10_train_tcrdiff_paired'].append(rp)
        else:
            buckets['v10_train_other_sources'].append(rp)

    assert sum(len(v) for v in buckets.values()) == len(all_v10_train)

    # Partition data/downstream/
    ds_root = REPO_ROOT / 'data/downstream'
    ds_other = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in ds_root.iterdir()
        if p.name not in ('ab_antigen_sequence_v1', 'immunomatch')
    )

    archive_specs = [
        ('v11_training', 'v11_training/v10_train_oas.tar.zst', buckets['v10_train_oas'], 'V10 OAS paired antibody train shards'),
        ('v11_training', 'v11_training/v10_train_ots.tar.zst', buckets['v10_train_ots'], 'V10 OTS paired TCR train shards'),
        ('v11_training', 'v11_training/v10_train_tcrdesign_beta.tar.zst', buckets['v10_train_tcrdesign_beta'], 'V10 TCRDesign beta repertoire clustered train shards'),
        ('v11_training', 'v11_training/v10_train_tcr_repertoire.tar.zst', buckets['v10_train_tcr_repertoire'], 'V10 TCR repertoire train shards'),
        ('v11_training', 'v11_training/v10_train_vhh_vnar.tar.zst', buckets['v10_train_vhh_vnar'], 'V10 VHH & VNAR nanobody train shards'),
        ('v11_training', 'v11_training/v10_train_tcrdiff_paired.tar.zst', buckets['v10_train_tcrdiff_paired'], 'V10 TCRDiff paired repertoire train shards'),
        ('v11_training', 'v11_training/v10_train_other_sources.tar.zst', buckets['v10_train_other_sources'], 'V10 remaining train shards (tcr_papers, inferred complexes, asd, tenx, trait, etc.)'),
        (
            'v11_training',
            'v11_training/v10_valid_and_meta.tar.zst',
            [
                'data/prepared/immune_v10_nbheldout_20261106/valid',
                'data/prepared/immune_v10_nbheldout_20261106/dataset_manifest.json',
                'data/prepared/immune_v10_nbheldout_20261106/immune_config.json',
                'data/prepared/immune_v10_nbheldout_20261106/verification.json',
                'data/prepared/LATEST_V10.json',
            ],
            'V10 validation shards (87,315 records) + V10 dataset manifests',
        ),
        (
            'v11_training',
            'v11_training/v11_overlay_train.tar.zst',
            ['data/prepared/immune_v11_unified_20261130'],
            'V11 unified overlay train shards (+142,549 records: Ab-Ag, Nb-Ag, TCR-pMHC, curated patents/VHH)',
        ),
        (
            'v11_training',
            'v11_training/v10_v11_indices_and_probes.tar.zst',
            [
                'output/immune_v10_nbheldout_20261106/data',
                'output/immune_v10_nbheldout_20261106/family_labels',
                'output/immune_v11_unified_20261130/data',
                'output/v14_2_distill_20261215/m0_audit/teacher_calibration.json',
            ],
            'All V10/V11 .npy byte-offset indices, index.json, probe splits, family_labels, and M0 teacher calibration',
        ),
        (
            'downstream_eval',
            'downstream_eval/ab_antigen_sequence_v1.tar.zst',
            ['data/downstream/ab_antigen_sequence_v1'],
            'Downstream Ab-Ag sequence benchmark v1',
        ),
        (
            'downstream_eval',
            'downstream_eval/immunomatch.tar.zst',
            ['data/downstream/immunomatch'],
            'Downstream ImmunoMatch pairing evaluation assets',
        ),
        (
            'downstream_eval',
            'downstream_eval/core_benchmarks.tar.zst',
            ds_other,
            'Core downstream benchmarks (Specificity 5-fold TTE locked, GDPa1/dev, CDR infilling, FLAb, ImmRep25, MINT, humanization, TCR binding, etc.)',
        ),
    ]

    manifest_archives: list[dict] = []
    sha_lines: list[str] = []
    total_raw = 0
    total_comp = 0

    for group, rel_path, rel_inputs, desc in archive_specs:
        out_arc = stage_dir / rel_path
        print(f'[PACK] {rel_path} ({len(rel_inputs)} entries)...')
        excludes = (
            ('data/downstream/ab_antigen_sequence_v1/audit',)
            if 'ab_antigen_sequence_v1' in rel_path
            else ('data/downstream/ab_antigen_sequence_v2_raw_rows/audit',)
            if 'core_benchmarks' in rel_path
            else ()
        )
        raw_b, comp_b, digest = create_tar_zst(
            zstd_bin, out_arc, rel_inputs, level=args.zstd_level, dereference=True, exclude_patterns=excludes
        )
        total_raw += raw_b
        total_comp += comp_b
        ratio = (comp_b / raw_b * 100.0) if raw_b else 0.0
        print(
            f'  -> {raw_b/(1024**3):.2f} GiB raw -> {comp_b/(1024**3):.2f} GiB zstd '
            f'({ratio:.1f}%) | sha256={digest[:12]}'
        )
        manifest_archives.append({
            'group': group,
            'rel_path': rel_path,
            'description': desc,
            'entry_count': len(rel_inputs),
            'raw_bytes': raw_b,
            'compressed_bytes': comp_b,
            'sha256': digest,
        })
        sha_lines.append(f'{digest}  {rel_path}')

    restore_path = stage_dir / 'restore_datasets.py'
    restore_path.write_text(RESTORE_SCRIPT)
    sha_lines.append(f'{sha256_file(restore_path)}  restore_datasets.py')

    manifest = {
        'schema': 'dllm_test.hf_dataset_release.v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'v11_index_sha256': sha256_file(v11_index_path),
        'v11_records': v11_meta['records'],
        'total_raw_bytes': total_raw,
        'total_compressed_bytes': total_comp,
        'archives': manifest_archives,
    }
    (stage_dir / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    (stage_dir / 'SHA256SUMS.txt').write_text('\n'.join(sorted(sha_lines)) + '\n')
    (stage_dir / 'README.md').write_text(build_dataset_card(manifest_archives, v11_meta, total_raw, total_comp))

    print(
        f'\n[DONE] Staged {len(manifest_archives)} archives: '
        f'{total_raw/(1024**3):.2f} GiB raw -> {total_comp/(1024**3):.2f} GiB compressed in {stage_dir}'
    )


if __name__ == '__main__':
    main()
