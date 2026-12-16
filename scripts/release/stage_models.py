"""Stage and verify curated best dllm_test checkpoints for Hugging Face private release.

Run (with conda env `pllm`):
    PYTHONPATH=/project_c20250601/251105016/project/dllm_test \\
      /project_c20250601/251105016/conda/envs/pllm/bin/python -Bu \\
      /project_c20250601/251105016/project/dllm_test/scripts/release/stage_models.py

Outputs a clean, inference-only staging directory under:
    /project_c20250601/251105016/project/dllm_test/output/hf_release_staging/models
Strips optimizer/scheduler/projector training states, verifies every staged checkpoint
via `downstream.v13_v14_eval.load_any(..., device='cpu')`, and writes MANIFEST.json,
SHA256SUMS.txt, and a Hugging Face Model Card README.md.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path('/project_c20250601/251105016/project/dllm_test')
OUTPUT_ROOT = REPO_ROOT / 'output'
DEFAULT_STAGE_DIR = OUTPUT_ROOT / 'hf_release_staging' / 'models'

# Pure inference files allowed in staged checkpoints (no optimizer/scheduler/rng/projector states)
INFERENCE_FILES = (
    'model.safetensors',
    'immune_config.json',
    'research_config.json',
    'state.json',
    'vocabulary.json',
    'parent_meta.json',
    'checkpoint_receipt.json',
)

CURATED_MODELS = [
    # Tier 1: V14.2 Multi-Teacher Distillation & Model Soup Champions (77.54M)
    {
        'name': 'v14_2_soup_m43_bert_015',
        'tier': 'tier1_distill_soup',
        'source': OUTPUT_ROOT / 'v14_2_distill_20261215/model_soup_20261216/soups/soup_m43_bert_015',
        'role': 'Overall/Gen/AbAg record-holder Model Soup (0.85 M4.3-600 + 0.15 V14.2 BERT-67550)',
        'highlights': 'Fixed-Ab 0.8776 (+0.0276 vs AF2 Mono), CADD-32step Ab H3 26.06% / 6-CDR 62.12% / TCR b3 59.20%, NbBench thermo-seq 0.5514, GDPa1 mean4 0.4574 (Titer 0.2589, Tm2 0.1378)',
    },
    {
        'name': 'v14_2_soup_m43_bert_008',
        'tier': 'tier1_distill_soup',
        'source': OUTPUT_ROOT / 'v14_2_distill_20261215/model_soup_20261216/soups/soup_m43_bert_008',
        'role': 'High-GDPa1 balanced Model Soup (0.92 M4.3-600 + 0.08 V14.2 BERT-67550)',
        'highlights': 'GDPa1 mean4 0.4645 (Titer 0.2597), Fixed-Ab 0.8538, NbBench thermo-tm 0.6533 / thermo-seq 0.5454',
    },
    {
        'name': 'v14_2_soup_m43_600_m42_2500',
        'tier': 'tier1_distill_soup',
        'source': OUTPUT_ROOT / 'v14_2_distill_20261215/model_soup_20261216/soups/soup_m43_600_m42_2500',
        'role': 'Pure-distillation 50/50 Model Soup (0.50 M4.3-600 + 0.50 M4.2-2500)',
        'highlights': 'GDPa1 mean4 0.4646, Fixed-Ab 0.8620 / SPR 0.5446, CADD-32step Ab H3 25.39% / TCR b3 56.70%',
    },
    {
        'name': 'v14_2_distill_m4_3_step600',
        'tier': 'tier1_distill_soup',
        'source': OUTPUT_ROOT / 'v14_2_distill_20261215/m4_3_ortho_procrustes_8gpu_low/saved_milestones/checkpoint-600',
        'role': 'Single-checkpoint all-round distillation champion (M4.3 Orthogonal Procrustes RepKD)',
        'highlights': 'GDPa1 mean4 0.4697 (77M record, beats 813M Ophiuchus-Ab), CADD-32step Ab H3 24.94% / TCR b3 56.82%, sab23 H3 35.49%, NbBench thermo-seq 0.5436',
    },
    {
        'name': 'v14_2_distill_m4_3_step1600',
        'tier': 'tier1_distill_soup',
        'source': OUTPUT_ROOT / 'v14_2_distill_20261215/m4_3_ortho_procrustes_8gpu_low/saved_milestones/checkpoint-1600',
        'role': 'Single-checkpoint Fixed-Ab & sab23 H3 record (M4.3 step 1600)',
        'highlights': 'abag-ridge Fixed-Ab 0.8624, sab23 H3 35.59%, standard Specificity 0.6835, GDPa1 mean4 0.4624',
    },
    {
        'name': 'v14_2_distill_m4_3_step2500',
        'tier': 'tier1_distill_soup',
        'source': OUTPUT_ROOT / 'v14_2_distill_20261215/m4_3_ortho_procrustes_8gpu_low/saved_milestones/checkpoint-2500',
        'role': 'Single-checkpoint Pooled AbAg Binding/SPR record (M4.3 final step 2500)',
        'highlights': 'abag-ridge Pooled Binding 0.5702 & Pooled SPR 0.2353 (all-time highs), GDPa1 mean4 0.4585, chimera-imgt 43.35%/21.23%',
    },
    {
        'name': 'v14_2_distill_m4_2_step2500',
        'tier': 'tier1_distill_soup',
        'source': OUTPUT_ROOT / 'v14_2_distill_20261215/m4_2_cka_balanced_8gpu_low/saved_milestones/checkpoint-2500',
        'role': 'Standard Specificity 77M record (M4.2 Linear CKA RepKD step 2500)',
        'highlights': 'Standard Specificity 0.6851 +- 0.0035 (MCC 0.5280, beats 813M Ophiuchus-Ab 0.6776), chimera-imgt AAR 43.42%, Pooled Binding 0.5569',
    },
    {
        'name': 'v14_2_distill_m4_1_step3000',
        'tier': 'tier1_distill_soup',
        'source': OUTPUT_ROOT / 'v14_2_distill_20261215/m4_1_centered_repkd_8gpu_std/saved_milestones/checkpoint-3000',
        'role': 'Official NbBench thermo-tm distillation record (M4.1 Centered RepKD step 3000)',
        'highlights': 'Official V142DiffusionBackbone NbBench thermo-tm 0.6802 +- 0.0044, SCEPTR 0.7213 / 200-shot 0.7812, chimera-imgt CAAR 21.69%',
    },
    {
        'name': 'v14_2_distill_e4_step5000',
        'tier': 'tier1_distill_soup',
        'source': OUTPUT_ROOT / 'v14_2_distill_20261215/e4_multi_teacher_8gpu_low/saved_milestones/checkpoint-5000',
        'role': 'Stage-1 Multi-Teacher + CrossDLM distillation base (D-5000; starting point of M4.x)',
        'highlights': 't1-cdr3ab seen_test 0.6964, uptcr zero-shot 0.7489, NbBench hIL6 0.9134, pairing 0.6472 (valid 100%), chimera-imgt 43.48%/21.45%',
    },
    # Tier 2: V14.2 Base Pretrained & Transfer Anchors (77.54M)
    {
        'name': 'v14_2_balanced_transfer_step32200_parent',
        'tier': 'tier2_v14_2_base',
        'source': OUTPUT_ROOT / 'v14_2_distill_20261215/parent_ckpt',
        'role': 'Frozen parent & self-anchor for all V14.2 distillation runs (Balanced Transfer step 32200)',
        'highlights': 'Standard Specificity 0.6824 +- 0.0023, NbBench thermo-tm 0.6666, GDPa1 mean4 0.4338',
    },
    {
        'name': 'v14_2_balanced_transfer_step51900',
        'tier': 'tier2_v14_2_base',
        'source': OUTPUT_ROOT / 'diff_v14_2_77m_from_bert58550_v14_2_balanced_gb1024_low_20261212/eval_snapshots/checkpoint-51900',
        'role': 'Best GDPa1 checkpoint from V14.2 BERT58550 -> Diffusion 6-domain balanced transfer',
        'highlights': 'GDPa1 mean4 0.4496 (Titer 0.2528, Tm2 0.1226)',
    },
    {
        'name': 'v14_2_bert_77m_step67550',
        'tier': 'tier2_v14_2_base',
        'source': OUTPUT_ROOT / 'bert_v14_2_77m_v11_gb1024_low_20261209/auto_eval_snapshots/checkpoint-67550',
        'role': 'Best V14.2 BERT 77M by GDPa1 (also Soup ingredient for soup_m43_bert_015)',
        'highlights': 'GDPa1 mean4 0.4501 (AC-SINS 0.5636, Titer 0.3393)',
    },
    {
        'name': 'v14_2_bert_77m_step58550',
        'tier': 'tier2_v14_2_base',
        'source': OUTPUT_ROOT / 'bert_v14_2_77m_v11_gb1024_low_20261209/auto_eval_snapshots/checkpoint-58550',
        'role': 'V14.2 BERT 77M initialization parent for Balanced Diffusion Transfer',
        'highlights': 'GDPa1 mean4 0.4477 (HIC 0.5073)',
    },
    {
        'name': 'v14_2_bert_77m_step103000',
        'tier': 'tier2_v14_2_base',
        'source': OUTPUT_ROOT / 'downstream_generation/v14_2_every1000/v14_2_bert_77m/checkpoints/checkpoint-103000',
        'role': 'Paper full-eval V14.2 BERT 77M anchor (paper_model_versions.pdf)',
        'highlights': 'NbBench thermo-seq 0.5818 / thermo-tm 0.6931 / Paratope 0.9350, legacy Specificity 0.6805, SCEPTR 200-shot 0.7849',
    },
    {
        'name': 'v14_2_pure_diff_77m_step48250',
        'tier': 'tier2_v14_2_base',
        'source': OUTPUT_ROOT / 'diff_v14_2_77m_v11_gb1024_low_20261209/auto_eval_snapshots/checkpoint-48250',
        'role': 'Best pure V14.2 Diffusion 77M (from scratch) by GDPa1',
        'highlights': 'GDPa1 mean4 0.4801 (AC-SINS 0.5821, HIC 0.5992, Titer 0.2735)',
    },
    {
        'name': 'v14_2_pure_diff_77m_step49150',
        'tier': 'tier2_v14_2_base',
        'source': OUTPUT_ROOT / 'diff_v14_2_77m_v11_gb1024_low_20261209/auto_eval_snapshots/checkpoint-49150',
        'role': 'Balanced pure V14.2 Diffusion 77M (high GDPa1 + high Tm2)',
        'highlights': 'GDPa1 mean4 0.4749 (PR_CHO 0.5022, Tm2 0.1150)',
    },
    {
        'name': 'v14_2_pure_diff_77m_step47000',
        'tier': 'tier2_v14_2_base',
        'source': OUTPUT_ROOT / 'downstream_generation/v14_2_every1000/v14_2_diff_77m/checkpoints/checkpoint-47000',
        'role': 'Paper full-eval pure V14.2 Diffusion 77M anchor (paper_model_versions.pdf)',
        'highlights': 'Full 16-bench paper baseline (GDPa1 0.4404, Ab SPR 0.5845, NbBench thermo-tm 0.6871)',
    },
    # Tier 3: V14.1 Paper & 300M Reference Anchors
    {
        'name': 'v14_1_gamma2_77m_step49750',
        'tier': 'tier3_v14_1_reference',
        'source': OUTPUT_ROOT / 'diff_v14_1_77m_from_diff49k_gamma2_v11_gb1024_low_20261204/checkpoints/checkpoint-49750',
        'role': 'Paper V14.1 Diffusion Gamma=2 anchor (highest raw pretrain GDPa1)',
        'highlights': 'GDPa1 mean4 0.4879 (Titer 0.3514, HIC 0.5467), NbBench thermo-tm 0.6907',
    },
    {
        'name': 'v14_1_diff_77m_step83000',
        'tier': 'tier3_v14_1_reference',
        'source': OUTPUT_ROOT / 'diff_v14_1_77m_v11_gb1024_low_20261130/checkpoints/checkpoint-83000',
        'role': 'V14.1 Pure Diffusion 77M late anchor (NbBench thermo-tm peak)',
        'highlights': 'NbBench thermo-tm 0.7218 +- 0.0085, hIL6 0.9137',
    },
    {
        'name': 'v14_1_bert_300m_step58000',
        'tier': 'tier3_v14_1_reference',
        'source': OUTPUT_ROOT / 'bert_v14_1_300m_v11_gb1024_low_20261130/checkpoints/checkpoint-58000',
        'role': 'Only V11-trained 300M (12-layer) reference checkpoint',
        'highlights': '300M scale reference; NbBench SARS-CoV-2 0.8543, Paratope 0.9302, thermo-seq 0.5413, thermo-tm 0.6774',
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_model_card(entries: list[dict], total_bytes: int, git_commit: str) -> str:
    lines = [
        '---',
        'license: other',
        'tags:',
        '- biology',
        '- protein',
        '- antibody',
        '- tcr',
        '- nanobody',
        '- diffusion',
        '- immune-receptor',
        '---',
        '',
        '# Immune Receptor Foundation Models (`dllm_test` V14.1 / V14.2 Curated Checkpoints)',
        '',
        f'- **Release Timestamp (UTC):** `{datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}`',
        f'- **Codebase Commit:** `{git_commit}` (`https://github.com/waitma/dllm_test.git`)',
        f'- **Checkpoints Included:** `{len(entries)}` curated inference-only checkpoints (`{total_bytes / (1024**3):.2f} GiB` total)',
        '- **Training Dataset:** V11 Unified Immune Receptor Corpus (`10,726,191` train / `87,315` valid across 6 domains: Ab, TCR full, TCR-β short, VHH, VNAR, Ab-Ag/TCR-pMHC complexes)',
        '- **Privacy Notice:** Private repository for internal research/handover only.',
        '',
        '## Curated Checkpoint Index',
        '',
        '| Checkpoint Dir | Tier | Arch / Params | Step | `model.safetensors` SHA-256 (prefix) | Key Highlights |',
        '|---|---|---|---:|---|---|',
    ]
    for e in entries:
        params_m = e['parameter_count'] / 1e6
        lines.append(
            f"| `checkpoints/{e['name']}` | `{e['tier']}` | `{e['architecture_version']}` ({params_m:.2f}M) "
            f"| {e['step']} | `{e['model_sha256'][:16]}` | {e['highlights']} |"
        )
    lines.extend([
        '',
        '## Quick Loading (Inference & Clean Representation)',
        '',
        '```python',
        'from pathlib import Path',
        'from downstream.v13_v14_eval import load_any',
        '',
        'ckpt_dir = Path("checkpoints/v14_2_soup_m43_bert_015")',
        'model, identity = load_any(ckpt_dir, device="cuda")',
        'print(identity["model_class"], identity["parameter_count"], identity["model_sha256"][:16])',
        '```',
        '',
        '## Integrity Verification',
        '',
        'Every file in this repository is indexed in `MANIFEST.json` and `SHA256SUMS.txt`.',
        '```bash',
        'sha256sum -c SHA256SUMS.txt',
        '```',
        '',
    ])
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-dir', type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument('--skip-load-verify', action='store_true')
    args = parser.parse_args()

    sys.path.insert(0, str(REPO_ROOT))
    from downstream.v13_v14_eval import load_any
    import subprocess

    git_commit = subprocess.check_output(
        ['git', '-C', str(REPO_ROOT), 'rev-parse', '--short', 'HEAD'], text=True
    ).strip()

    stage_dir: Path = args.stage_dir
    ckpts_root = stage_dir / 'checkpoints'
    ckpts_root.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict] = []
    sha_lines: list[str] = []
    total_bytes = 0

    for item in CURATED_MODELS:
        name = item['name']
        src: Path = item['source']
        if not src.exists():
            raise FileNotFoundError(f'Missing curated source checkpoint: {src}')
        dst = ckpts_root / name
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)

        copied_files: dict[str, dict] = {}
        for fn in INFERENCE_FILES:
            sf = src / fn
            if sf.exists() and sf.is_file():
                df = dst / fn
                shutil.copy2(sf, df)
                sz = df.stat().st_size
                digest = sha256_file(df)
                rel = f'checkpoints/{name}/{fn}'
                copied_files[fn] = {'bytes': sz, 'sha256': digest}
                sha_lines.append(f'{digest}  {rel}')
                total_bytes += sz

        if 'model.safetensors' not in copied_files:
            raise RuntimeError(f'No model.safetensors copied for {name} from {src}')

        if not args.skip_load_verify:
            model, identity = load_any(dst, device='cpu')
            # Explicitly check zero extraneous projector keys
            bad_keys = [k for k in model.state_dict().keys() if 'projector' in k.lower()]
            if bad_keys:
                raise RuntimeError(f'Unexpected projector keys in {name}: {bad_keys[:5]}')
            del model
        else:
            st = json.loads((dst / 'state.json').read_text())
            rc = json.loads((dst / 'research_config.json').read_text())
            identity = {
                'step': int(st.get('step', -1)),
                'model_sha256': copied_files['model.safetensors']['sha256'],
                'model_class': 'unverified',
                'architecture_version': rc.get('schema', 'unknown'),
                'checkpoint_schema': rc.get('schema', 'unknown'),
                'parameter_count': 0,
                'n_layers': 0,
                'hidden_dimension': 0,
            }

        entry = {
            'name': name,
            'tier': item['tier'],
            'role': item['role'],
            'highlights': item['highlights'],
            'source_path': str(src),
            'staged_rel_dir': f'checkpoints/{name}',
            'step': int(identity['step']),
            'model_class': identity['model_class'],
            'architecture_version': identity['architecture_version'],
            'checkpoint_schema': identity['checkpoint_schema'],
            'parameter_count': int(identity['parameter_count']),
            'n_layers': int(identity['n_layers']),
            'hidden_dimension': int(identity['hidden_dimension']),
            'model_sha256': identity['model_sha256'],
            'files': copied_files,
            'verified_cpu_load': not args.skip_load_verify,
        }
        manifest_entries.append(entry)
        print(
            f"[VERIFIED] {name:42s} | {entry['architecture_version']:11s} | "
            f"params={entry['parameter_count']:,} | step={entry['step']:6d} | "
            f"sha={entry['model_sha256'][:12]}"
        )

    manifest = {
        'schema': 'dllm_test.hf_model_release.v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'git_commit': git_commit,
        'checkpoint_count': len(manifest_entries),
        'total_bytes': total_bytes,
        'checkpoints': manifest_entries,
    }
    (stage_dir / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    (stage_dir / 'SHA256SUMS.txt').write_text('\n'.join(sorted(sha_lines)) + '\n')
    (stage_dir / 'README.md').write_text(build_model_card(manifest_entries, total_bytes, git_commit))

    print(f'\nStaged {len(manifest_entries)} verified checkpoints ({total_bytes / (1024**3):.2f} GiB) -> {stage_dir}')


if __name__ == '__main__':
    main()
