"""Multi-family Antibody OPD evaluator & Uniform Model Soup verifier.

Supports native checkpoints across:
  - V141BERTModel      (immune.fixed_chain.v14_1_bert.v1, 77M & 300M)
  - V141DiffusionModel (immune.fixed_chain.v14_1_cadd_cdr3.v1, 77M)
  - V13Model           (immune.fixed_chain.v13_airgen.v1, 77M & 300M)
  - V12Model           (immune.fixed_chain.v12_airgen.v1, 77M & 300M)
  - V12DiffusionModel  (immune.fixed_chain.v12_cadd_focal.v1, 77M CADD)
  - V12OPDModel        (immune.fixed_chain.v12_opd_distill.v1)

Evaluates the 4 main GDPa1 developability metrics (HIC, PR_CHO, AC-SINS_pH7.4, Titer)
via AirGen isotype-stratified five-fold mean Spearman, and
optionally verifies native multi-step CADD sampling on SAb23H2 (--check-cadd-sample).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import SCHEMA as V12_BERT_SCHEMA, V12Collator, V12Model
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import (
    SCHEMA as V12_CADD_SCHEMA,
    V12DiffusionModel,
    sample as v12_cadd_sample,
)
from dllm.pipelines.immune_llada.fixed_chain.v12_opd import SCHEMA as V12_OPD_SCHEMA, V12OPDModel
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import (
    V141DiffusionCollator,
    V141DiffusionModel,
    sample_v141,
)
from downstream.v13_v14_eval import load_any
from scripts.research.gdpa1_reference import DATA, score_reference_cache
from scripts.research.v13_zeroshot_eval import (
    SAB23H2_DIR,
    _extract_clean_embeddings,
    _make_collator_for_model,
)


def load_any_opd_checkpoint(checkpoint_dir: Path | str, device: torch.device):
    """Load any supported V12/V13/V14/V14.1 BERT or CADD Diffusion checkpoint natively."""
    ckpt = Path(checkpoint_dir).resolve(strict=True)
    for req in ('model.safetensors', 'research_config.json', 'immune_config.json', 'vocabulary.json'):
        if not (ckpt / req).is_file():
            raise FileNotFoundError(f'Missing checkpoint file: {ckpt / req}')
    rc = json.loads((ckpt / 'research_config.json').read_text())
    schema = rc.get('schema', '')
    if schema == V12_BERT_SCHEMA:
        model = V12Model.from_pretrained(ckpt).to(device).eval().requires_grad_(False)
        return model, {'schema': schema, 'model_class': 'V12Model'}
    if schema == V12_CADD_SCHEMA:
        model = V12DiffusionModel.from_pretrained(ckpt).to(device).eval().requires_grad_(False)
        return model, {'schema': schema, 'model_class': 'V12DiffusionModel'}
    if schema == V12_OPD_SCHEMA:
        model = V12OPDModel.from_pretrained(ckpt).to(device).eval().requires_grad_(False)
        return model, {'schema': schema, 'model_class': 'V12OPDModel'}
    model, meta = load_any(ckpt, device=str(device))
    model.eval().requires_grad_(False)
    return model, {'schema': schema, 'model_class': type(model).__name__, **(meta if isinstance(meta, dict) else {})}


@torch.no_grad()
def eval_gdpa1_main4(model, device: torch.device, batch_size: int = 32) -> dict:
    """Score native clean embeddings with the regular AirGen GDPa1 probe."""
    collator = _make_collator_for_model(model, representation=True)
    recs, ids = [], []
    with DATA.open() as handle:
        for row in csv.DictReader(handle):
            vh, vl = row['vh_protein_sequence'].strip(), row['vl_protein_sequence'].strip()
            if (not vh or not vl or len(vh) + 1 > model.config.first_chain_capacity
                    or len(vl) + 1 > model.config.second_chain_capacity):
                continue
            recs.append(BioSeqRecord(
                [BioSeqChain(vh, 'antibody_heavy'), BioSeqChain(vl, 'antibody_light')],
                task_type='antibody', source='gdpa1',
            ))
            ids.append(row['antibody_id'])

    features = _extract_clean_embeddings(model, collator, recs, device, batch_size)
    with TemporaryDirectory() as tmp:
        cache = Path(tmp) / 'features.npz'
        np.savez(cache, ids=ids, features=features, data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest())
        metrics = score_reference_cache(cache, Path(tmp) / 'reference')
    scores = metrics['scores']
    fold_means = {p: scores[p] for p in metrics['properties']}
    return {**fold_means, 'paper_main4': scores['main4'], 'all5': float(np.mean(list(fold_means.values()))),
            'fold_mean_main4': scores['main4'], 'fold_means': fold_means, 'protocol': metrics['protocol']}


@torch.no_grad()
def eval_cadd_native_sab23h2_cdrh3(
    model,
    device: torch.device,
    *,
    steps: int = 32,
    temperature: float = 0.2,
    seed: int = 42,
    batch_size: int = 32,
) -> dict[str, float] | None:
    """Verify native CADD multi-step continuous sampler on SAb23H2 CDR-H3 recovery."""
    if not isinstance(model, (V12DiffusionModel, V141DiffusionModel)):
        return None
    h3_file = SAB23H2_DIR / 'cdrh3' / 'test.json'
    if not h3_file.exists():
        return None
    rows = [json.loads(ln) for ln in h3_file.read_text().splitlines() if ln.strip()]
    collator = V141DiffusionCollator(model.config) if isinstance(model, V141DiffusionModel) else V12Collator(model.config)
    sampler = sample_v141 if isinstance(model, V141DiffusionModel) else v12_cadd_sample
    h_role = CHAIN_ROLE_TO_ID['antibody_heavy']

    correct_res = 0
    total_res = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start: start + batch_size]
        recs = []
        spans = []
        for r in chunk:
            vh, vl = r['heavy_chain_seq'], r['light_chain_seq']
            s0, e0 = r['cdrh3_pos']
            if len(vh) + 1 > model.config.first_chain_capacity or len(vl) + 1 > model.config.second_chain_capacity:
                continue
            recs.append(BioSeqRecord(
                [BioSeqChain(vh, 'antibody_heavy'), BioSeqChain(vl, 'antibody_light')],
                task_type='antibody', source='sab23h2',
            ))
            spans.append((int(s0), int(e0)))
        if not recs:
            continue
        raw = collator(recs)
        batch_dev = {k: v.to(device) for k, v in raw.items()}
        scope = torch.zeros_like(batch_dev['input_ids'], dtype=torch.bool)
        for bi, (s0, e0) in enumerate(spans):
            m = (
                raw['role_ids'][bi].eq(h_role)
                & raw['residue_mask'][bi].bool()
                & raw['attention_mask'][bi].bool()
                & raw['position_ids'][bi].ge(s0 + 1)
                & raw['position_ids'][bi].le(e0 + 1)
            )
            scope[bi] = m.to(device)
        sampled = sampler(
            model, batch_dev, scope, steps=steps, seed=seed, temperature=temperature, allow_eos=False
        )
        pred_ids = sampled['input_ids']
        gt_ids = batch_dev['input_ids']
        correct_res += int(pred_ids[scope].eq(gt_ids[scope]).sum().item())
        total_res += int(scope.sum().item())

    return {
        'cadd_sample_sab23h2_cdrh3_aar': round(correct_res / max(1, total_res), 4),
        'cadd_sample_steps': steps,
        'cadd_sample_temp': temperature,
        'cadd_sample_residues': total_res,
    }


def build_uniform_soup(ckpt_dirs: list[Path], out_dir: Path) -> Path:
    """Create a standard uniform Model Soup from same-init checkpoints preserving exact schema."""
    out_dir.mkdir(parents=True, exist_ok=True)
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
    merged = {k: (v / n).to(dtypes[k]) if v.is_floating_point() else v for k, v in acc.items()}
    save_file(merged, str(out_dir / 'model.safetensors'))
    (out_dir / 'soup_sources.json').write_text(json.dumps({
        'method': 'uniform_model_soup',
        'sources': [str(p) for p in ckpt_dirs],
    }, indent=2) + '\n')
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', action='append', required=True, help='label=/abs/checkpoint_dir')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--check-cadd-sample', action='store_true', help='Also run native CADD multi-step SAb23H2 H3 recovery')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    summary: dict[str, dict] = {}
    base_main4: float | None = None
    for spec in args.ckpt:
        label, path_str = spec.split('=', 1)
        ckpt_dir = Path(path_str)
        if not ckpt_dir.is_dir():
            print(f'[eval] Skip missing checkpoint {label}: {ckpt_dir}', flush=True)
            continue
        model, meta = load_any_opd_checkpoint(ckpt_dir, device)
        n_params = sum(x.numel() for x in model.parameters())
        gdp = eval_gdpa1_main4(model, device=device, batch_size=args.batch_size)
        if base_main4 is None:
            base_main4 = gdp['paper_main4']
        cadd_gen = eval_cadd_native_sab23h2_cdrh3(model, device, batch_size=args.batch_size) if args.check_cadd_sample else None
        entry = {
            'checkpoint': str(ckpt_dir),
            'model_class': meta['model_class'],
            'schema': meta['schema'],
            'n_params': n_params,
            'gdpa1_protocol': gdp['protocol'],
            'gdpa1_paper_main4': gdp['paper_main4'],
            'gdpa1_fold_mean_main4': gdp['fold_mean_main4'],
            'delta_vs_first': round(gdp['paper_main4'] - base_main4, 4),
            'HIC': gdp['HIC'],
            'PR_CHO': gdp['PR_CHO'],
            'AC-SINS_pH7.4': gdp['AC-SINS_pH7.4'],
            'Titer': gdp['Titer'],
            'gdpa1_props': gdp,
        }
        if cadd_gen is not None:
            entry['cadd_native_sample'] = cadd_gen
        summary[label] = entry
        extra = f" | CADD_H3={cadd_gen['cadd_sample_sab23h2_cdrh3_aar']:.4f}" if cadd_gen else ''
        print(
            f"[{label:24s}] {meta['model_class']:18s} | 4main={gdp['paper_main4']:.4f} ({entry['delta_vs_first']:+.4f}) "
            f"[H={gdp['HIC']:.4f}, P={gdp['PR_CHO']:.4f}, A={gdp['AC-SINS_pH7.4']:.4f}, T={gdp['Titer']:.4f}]{extra}",
            flush=True,
        )
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[eval] Wrote -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
