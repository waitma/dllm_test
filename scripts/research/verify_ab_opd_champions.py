"""Verify top V14.1 BERT 77M Antibody OPD checkpoints and same-init Uniform Model Soups.

Strictly evaluates the 4 main GDPa1 developability metrics (HIC, PR_CHO, AC-SINS_pH7.4, Titer)
using the AirGen isotype-stratified five-fold mean Spearman
and verifies official downstream/v13_v14_eval.py::load_any compatibility.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

from downstream.v13_v14_eval import load_any
from scripts.research.eval_ab_opd_multi import eval_gdpa1_main4


def build_uniform_soup(ckpt_dirs: list[Path], out_dir: Path) -> Path:
    """Create a standard uniform Model Soup (Wortsman et al., ICML 2022) from same-init checkpoints."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy metadata/config/tokenizer files from first checkpoint (identical schema/vocab)
    src0 = ckpt_dirs[0]
    for item in src0.iterdir():
        if item.is_file() and not item.name.endswith('.safetensors') and item.name != 'pytorch_model.bin':
            shutil.copy2(item, out_dir / item.name)
    acc: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    n = float(len(ckpt_dirs))
    for i, cdir in enumerate(ckpt_dirs):
        sd = load_file(str(cdir / 'model.safetensors'), device='cpu')
        if i == 0:
            for k, v in sd.items():
                dtypes[k] = v.dtype
                acc[k] = v.float() if v.is_floating_point() else v.clone()
        else:
            for k, v in sd.items():
                if acc[k].is_floating_point():
                    acc[k] += v.float()
    merged = {
        k: (v / n).to(dtypes[k]) if v.is_floating_point() else v
        for k, v in acc.items()
    }
    save_file(merged, str(out_dir / 'model.safetensors'))
    (out_dir / 'soup_sources.json').write_text(json.dumps({
        'method': 'uniform_model_soup',
        'sources': [str(p) for p in ckpt_dirs],
    }, indent=2) + '\n')
    return out_dir


def main() -> None:
    out_root = ROOT / 'output'
    verify_dir = out_root / 'ab_opd_v14_1_77m_final_verification_20261201' / 'airgen_reference'
    verify_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    parent_ckpt = out_root / 'bert_v14_1_77m_v11_gb1024_low_20261130/auto_eval_snapshots/checkpoint-34000'
    if not parent_ckpt.is_dir():
        raise FileNotFoundError(parent_ckpt)
    singles: list[tuple[str, Path]] = [
        ('parent_v14_1_34k', parent_ckpt),
        ('arm7_ckpt500', out_root / 'ab_opd_v14_1_77m_arm7_8t_dplm_fwdkl_low_20261201/train/checkpoint-500'),
        ('arm17_ckpt200', out_root / 'ab_opd_v14_1_77m_arm17_7t_nodplm_fwdkl_dag_pkl020_low_20261201/train/checkpoint-200'),
        ('arm14r2_ckpt400', out_root / 'ab_opd_v14_1_77m_arm14_8t_dplm_fwdkl_dagger_pkl020_low_20261201/train/checkpoint-400'),
        ('arm14r2_ckpt600', out_root / 'ab_opd_v14_1_77m_arm14_8t_dplm_fwdkl_dagger_pkl020_low_20261201/train/checkpoint-600'),
        ('arm14r2_ckpt2000', out_root / 'ab_opd_v14_1_77m_arm14_8t_dplm_fwdkl_dagger_pkl020_low_20261201/train/checkpoint-2000'),
        ('arm13r2_ckpt600', out_root / 'ab_opd_v14_1_77m_arm13_8t_dplm_fwdkl_pkl025_low_20261201/train/checkpoint-600'),
        ('arm13r2_ckpt800', out_root / 'ab_opd_v14_1_77m_arm13_8t_dplm_fwdkl_pkl025_low_20261201/train/checkpoint-800'),
        ('arm13r2_ckpt2000', out_root / 'ab_opd_v14_1_77m_arm13_8t_dplm_fwdkl_pkl025_low_20261201/train/checkpoint-2000'),
        ('arm19_ckpt200', out_root / 'ab_opd_v14_1_77m_arm19_8t_dplm_fwdkl_dag_pkl035_s100_low_20261201/train/checkpoint-200'),
        ('arm19_ckpt500', out_root / 'ab_opd_v14_1_77m_arm19_8t_dplm_fwdkl_dag_pkl035_s100_low_20261201/train/checkpoint-500'),
        ('arm16_ckpt1600', out_root / 'ab_opd_v14_1_77m_arm16_8t_fwdkl_t25_mlm015_dag_pkl025_low_20261201/train/checkpoint-1600'),
        ('local2_ckpt500', out_root / 'ab_opd_v14_1_77m_local2_elite3_dplm_fwdkl_20261201/train/checkpoint-500'),
        ('local2_ckpt1000', out_root / 'ab_opd_v14_1_77m_local2_elite3_dplm_fwdkl_20261201/train/checkpoint-1000'),
        ('local4_ckpt300', out_root / 'ab_opd_v14_1_77m_local4_7t_wtd_fwdkl_dag_pkl040_20261201/train/checkpoint-300'),
    ]
    ckpt_map = {name: p for name, p in singles if p.exists()}

    soup_specs: list[tuple[str, list[str]]] = [
        ('soup_arm14_swa400_600', ['arm14r2_ckpt400', 'arm14r2_ckpt600']),
        ('soup_v14_v17_uniform4', ['arm14r2_ckpt400', 'arm13r2_ckpt600', 'arm19_ckpt200', 'local2_ckpt1000']),
        ('soup_top5_fwdkl_uniform5', ['arm7_ckpt500', 'arm14r2_ckpt400', 'arm13r2_ckpt600', 'arm19_ckpt200', 'local2_ckpt1000']),
        ('soup_trustregion5', ['arm14r2_ckpt400', 'arm14r2_ckpt600', 'arm13r2_ckpt600', 'arm19_ckpt200', 'arm17_ckpt200']),
    ]

    all_entries: list[tuple[str, Path]] = [(n, ckpt_map[n]) for n, _ in singles if n in ckpt_map]
    for sname, members in soup_specs:
        if all(m in ckpt_map for m in members):
            sdir = build_uniform_soup([ckpt_map[m] for m in members], verify_dir / sname)
            all_entries.append((sname, sdir))

    results = {}
    for name, cdir in all_entries:
        model, meta = load_any(str(cdir), device=device)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        scores = eval_gdpa1_main4(model, device=device, batch_size=32)
        results[name] = {
            'path': str(cdir),
            'schema': getattr(model.config, 'schema_version', meta.get('schema_version') if isinstance(meta, dict) else None),
            'n_params': n_params,
            'gdpa1_main4': scores['paper_main4'],
            'gdpa1_protocol': scores['protocol'],
            'HIC': scores['HIC'],
            'PR_CHO': scores['PR_CHO'],
            'AC-SINS_pH7.4': scores['AC-SINS_pH7.4'],
            'Titer': scores['Titer'],
        }
        baseline = results['parent_v14_1_34k']['gdpa1_main4']
        results[name]['delta_vs_parent'] = round(scores['paper_main4'] - baseline, 4)
        print(
            f"[{name:26s}] 4main={scores['paper_main4']:.4f} ({scores['paper_main4']-baseline:+.4f}) "
            f"| HIC={scores['HIC']:.4f} PR={scores['PR_CHO']:.4f} AC={scores['AC-SINS_pH7.4']:.4f} Titer={scores['Titer']:.4f} "
            f"| params={n_params}",
            flush=True,
        )
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    ranked = sorted(results.items(), key=lambda kv: kv[1]['gdpa1_main4'], reverse=True)
    summary = {
        'baseline_gdpa1_main4': results['parent_v14_1_34k']['gdpa1_main4'],
        'protocol': results['parent_v14_1_34k']['gdpa1_protocol'],
        'ranked_names': [k for k, _ in ranked],
        'results': results,
    }
    out_json = verify_dir / 'champions_gdpa1_verified.json'
    out_json.write_text(json.dumps(summary, indent=2) + '\n')
    print(f"\nSaved verified summary -> {out_json}", flush=True)


if __name__ == '__main__':
    main()
