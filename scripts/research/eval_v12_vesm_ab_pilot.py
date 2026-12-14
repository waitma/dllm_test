"""Evaluate a V12-Expert-Ab checkpoint head-to-head against parent checkpoint-82688.

Run in flow/protenix_abtcr (for sklearn GDPa1/Specificity probes) or pllm:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/flow/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/eval_v12_vesm_ab_pilot.py \
    --checkpoint /abs/checkpoint-N \
    --out-dir /abs/eval_out
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator
from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import load_v12_diffusion_from_any_parent
from downstream.v12_vesm_eval import backbone_for
from scripts.research.ab_vesm_teachers import (
    PARENT_82688_DIR,
    ROOT,
    V12ParentTeacher,
)
from scripts.research.bert_mlm_data import write_json
from scripts.research.verify_ab_vesm_teachers import (
    evaluate_m396_zero_shot,
    load_m396_fv_wt,
    sample_valid_oas_pairs,
)


@torch.no_grad()
def evaluate_cdr_h3_and_eos(checkpoint_dir: Path, pairs: list[dict], device: str = 'cuda') -> dict:
    bb, identity = backbone_for(checkpoint_dir, device=device, batch_size=32, allow_any_world_size=True)
    model = bb.model
    col = V12Collator(model.config)
    tok = model.tokenizer
    mask_id = tok.mask_token_id
    eos_id = tok.eos_token_id
    h_role = CHAIN_ROLE_TO_ID['antibody_heavy']

    records = []
    for p in pairs:
        reg_h = p.get('regions_h') or {}
        records.append(BioSeqRecord(
            [
                BioSeqChain(p['vh'], 'antibody_heavy', regions=reg_h),
                BioSeqChain(p['vl'], 'antibody_light'),
            ],
            task_type='antibody',
            source='oas',
        ))

    h3_correct, h3_total = 0, 0
    eos_correct, eos_total = 0, 0
    for s in range(0, len(records), 32):
        sub = records[s:s + 32]
        raw = col(sub)
        true_ids = raw['input_ids'].clone()
        # 1. Clean EOS check
        clean_inp = raw['input_ids'].masked_fill(raw['explicit_relation_mask'].bool(), mask_id)
        dev_clean = {k: (clean_inp if k == 'input_ids' else v).to(device) for k, v in raw.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.startswith('cuda')):
            logits_clean, _ = model.denoise(**model.feature_args(dev_clean))
        term_m = raw['terminal_mask'].bool() & raw['attention_mask'].bool()
        if term_m.any():
            preds_eos = logits_clean.cpu()[term_m].argmax(-1)
            eos_correct += int(preds_eos.eq(eos_id).sum())
            eos_total += int(term_m.sum())

        # 2. Whole CDR-H3 single-step masked argmax recovery
        h3_mask = (
            raw['cdr_region_ids'].eq(3)
            & raw['role_ids'].eq(h_role)
            & raw['residue_mask'].bool()
            & raw['attention_mask'].bool()
        )
        if h3_mask.any():
            masked_inp = clean_inp.masked_fill(h3_mask, mask_id)
            dev_m = {k: (masked_inp if k == 'input_ids' else v).to(device) for k, v in raw.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.startswith('cuda')):
                logits_m, _ = model.denoise(**model.feature_args(dev_m))
            pred_h3 = logits_m.cpu()[h3_mask].argmax(-1)
            h3_correct += int(pred_h3.eq(true_ids[h3_mask]).sum())
            h3_total += int(h3_mask.sum())

    wte_rms = float(model.backbone.transformer.wte.weight.detach().float().pow(2).mean().sqrt().cpu())
    return {
        'identity': identity,
        'wte_rms': round(wte_rms, 7),
        'eos_accuracy': round(eos_correct / max(1, eos_total), 6),
        'oas_cdrh3_aar': round(h3_correct / max(1, h3_total), 6),
        'oas_cdrh3_residues': h3_total,
    }


def extract_clean_ab_features(checkpoint_dir: Path, pairs: list[tuple[str, str]], device: str = 'cuda') -> torch.Tensor:
    bb, _ = backbone_for(checkpoint_dir, device=device, batch_size=32, allow_any_world_size=True)
    recs = [
        BioSeqRecord(
            [BioSeqChain(h, 'antibody_heavy'), BioSeqChain(l, 'antibody_light')],
            task_type='antibody',
            source='ab_probe',
        )
        for h, l in pairs
    ]
    vecs = bb.vectors(recs)
    return torch.from_numpy(vecs).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--parent', type=Path, default=PARENT_82688_DIR)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--run-gdp', action='store_true', help='Also run 5-fold GDPa1 reference CV probe')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    oas_pairs, _ = sample_valid_oas_pairs(n_pairs=256, n_antigens=16)
    wt_h, wt_l = load_m396_fv_wt()

    comparison = {}
    for tag, ckpt in (('parent_82688', args.parent), ('vesm_candidate', args.checkpoint)):
        t_adapt = V12ParentTeacher(ckpt, device=args.device, bf16=True, name=tag)
        wt_llr = t_adapt.score_paired_antibodies([(wt_h, wt_l)], stepwise_masking=False)[0]
        m396 = evaluate_m396_zero_shot(wt_llr[0], wt_llr[1])
        del t_adapt
        health = evaluate_cdr_h3_and_eos(ckpt, oas_pairs, device=args.device)
        diff_model = load_v12_diffusion_from_any_parent(ckpt)
        assert sum(p.numel() for p in diff_model.parameters()) == 77476073
        del diff_model
        entry = {
            'm396_zero_shot': m396,
            'health_and_cdr': health,
            'diffusion_from_parent_ok': True,
        }
        if args.run_gdp:
            from downstream.grammar.ab_probes import prepare_task, run_gdp
            df_gdp, gdp_pairs, _, _ = prepare_task('gdp_a1')
            feats = extract_clean_ab_features(ckpt, gdp_pairs, device=args.device)
            gdp_dir = args.out_dir / f'gdp_{tag}'
            gdp_dir.mkdir(parents=True, exist_ok=True)
            gdp_res = run_gdp(df_gdp, feats, SimpleNamespace(out_dir=gdp_dir))
            all_props = list(gdp_res['properties'].keys())
            mean_all = float(np.mean([
                gdp_res['properties'][c]['legacy_reference']['cv_mean_spearman']
                for c in all_props
            ]))
            entry['gdp_a1_mean_spearman'] = round(mean_all, 6)
            entry['gdp_a1_properties'] = {
                k: round(v['legacy_reference']['cv_mean_spearman'], 6)
                for k, v in gdp_res['properties'].items()
            }
        comparison[tag] = entry

    summary = {
        'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
        'parent_checkpoint': str(args.parent),
        'candidate_checkpoint': str(args.checkpoint),
        'delta_m396_spearman': round(
            comparison['vesm_candidate']['m396_zero_shot']['mean_spearman_favorable']
            - comparison['parent_82688']['m396_zero_shot']['mean_spearman_favorable'],
            6,
        ),
        'delta_oas_cdrh3_aar': round(
            comparison['vesm_candidate']['health_and_cdr']['oas_cdrh3_aar']
            - comparison['parent_82688']['health_and_cdr']['oas_cdrh3_aar'],
            6,
        ),
        'comparison': comparison,
    }
    if args.run_gdp:
        summary['delta_gdp_a1_mean'] = round(
            comparison['vesm_candidate']['gdp_a1_mean_spearman']
            - comparison['parent_82688']['gdp_a1_mean_spearman'],
            6,
        )
    write_json(args.out_dir / 'pilot_comparison.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
