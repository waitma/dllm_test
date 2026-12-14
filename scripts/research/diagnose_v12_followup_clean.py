"""Fast clean follow-up diagnostic for V12-82688 & finished 24k VESM Experts:
  1. Experiment 1B: Real 24k-step Task-Vector Alignment (cos(dtheta_u, dtheta_v)),
     Cross-Domain Held-Out MLM Catastrophic Interference Matrix, and
     Linear Mode Connectivity / Task Arithmetic Merge Barrier between
     Expert-Ab (24k), Expert-TCR (24k), and Expert-Nb (24k) from V12-82688.
  2. Experiment 2 (Fixed 100%-coverage): Source-Controlled & Pair-Shuffled Recognition
     Audit scoring `pos[-1]` (the peptide/Ag -> receptor recognition token) on ALL
     3/4/5-chain records including `trait` and 4/5-chain MHC `tcr_papers`.

Activate pllm, then run:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/diagnose_v12_followup_clean.py
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from safetensors.torch import load_file as load_safetensors
import torch

from dllm.pipelines.immune_llada.fixed_chain.mlm import selected_loss
from dllm.pipelines.immune_llada.fixed_chain.region_mlm import corrupt as region_corrupt
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator, V12Model
from scripts.research.diagnose_v12_gradient_and_recognition import (
    binary_auroc,
    bootstrap_auroc_ci,
    build_parameter_groups,
    extract_meta_features,
    group_kfold_logreg_auroc,
    load_valid_source_records,
    match_role_and_length,
    materialize_mlm_batches,
    sequence_component_groups,
    shuffle_ligands_within_strata,
)

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
CKPT_BASE = ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'
EXPERT_CKPTS = {
    'Expert-Ab (24k)': ROOT / 'output/v12_vesm_ab_from82688_8gpu_20261125/train/checkpoint-24000',
    'Expert-TCR (24k)': ROOT / 'output/v12_vesm_tcr_fullpool5_v2_from82688_8gpu_20261125/train/checkpoint-24000',
    'Expert-Nb (24k)': ROOT / 'output/v12_vesm_nb_purevhh_v3_from82688_8gpu_20261126/train/checkpoint-24000',
}
V10_INDEX = ROOT / 'output/immune_v10_nbheldout_20261106/data/index.json'
OUT_DIR = ROOT / 'output/diagnostics/v12_gradient_recognition_audit_20261128'


@torch.no_grad()
def eval_batches_ce_bf16(model: V12Model, batches: list[dict], device: torch.device) -> float:
    loss_sum, tok_sum = 0.0, 0
    for batch in batches:
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model.denoise(**model.feature_args(batch))
            ls = selected_loss(logits, batch['labels'])
        loss_sum += float(ls.item())
        tok_sum += int(batch['labels'].ne(-100).sum().item())
    return loss_sum / max(1, tok_sum)


@torch.no_grad()
def score_recognition_fixed(model: V12Model, collator: V12Collator, records: list[dict],
                            device: torch.device, batch_size: int = 64) -> tuple[np.ndarray, int]:
    """Mask ALL explicit_relation_mask positions and score `pos[-1]` (the recognition token:
    Ag->Ab or pMHC->TCR), matching the exact IMMREP25 / V12 contract."""
    bind_id = model.tokenizer.special_id('<binding>')
    nonbind_id = model.tokenizer.special_id('<nonbinding>')
    mask_id = model.tokenizer.mask_token_id
    scores = np.full(len(records), np.nan, dtype=np.float64)
    n_two_rel = 0
    for st in range(0, len(records), batch_size):
        chunk = records[st:st + batch_size]
        raw = collator(chunk)
        rel_m = raw['explicit_relation_mask'].bool()
        raw['input_ids'] = raw['input_ids'].masked_fill(rel_m, mask_id)
        dev = {k: v.to(device) for k, v in raw.items()}
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model.denoise(**model.feature_args(dev))
        logits = logits.float().cpu()
        for i in range(len(chunk)):
            pos = rel_m[i].nonzero(as_tuple=False).flatten()
            if len(pos) >= 1:
                if len(pos) >= 2:
                    n_two_rel += 1
                p_i = int(pos[-1])
                scores[st + i] = float(logits[i, p_i, bind_id] - logits[i, p_i, nonbind_id])
    return scores, n_two_rel


def run_exp1b_task_vectors(model: V12Model, v10_idx: dict, device: torch.device) -> dict:
    print('\n=== Running Experiment 1B: 24k VESM Experts Task-Vector Conflict & Merge Barrier ===', flush=True)
    t0 = time.time()
    model.eval()
    collator = V12Collator(model.config)
    groups = build_parameter_groups(model)

    # Load base and expert state dicts on CPU (FP32)
    sd_base = {k: v.float() for k, v in load_safetensors(str(CKPT_BASE / 'model.safetensors')).items()}
    sd_experts = {
        name: {k: v.float() for k, v in load_safetensors(str(p / 'model.safetensors')).items()}
        for name, p in EXPERT_CKPTS.items()
    }
    deltas = {
        name: {k: sd[k] - sd_base[k] for k in sd_base}
        for name, sd in sd_experts.items()
    }

    # 1. Task-vector cosine & relative norm by group and fine module
    fine_modules = {
        'wte': ['backbone.transformer.wte.weight'],
        'role_emb': ['role_embeddings.weight'],
        'blk0_intra': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.0.intra_')],
        'blk0_inter': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.0.inter_')],
        'blk0_bias': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.0.') and ('score_bias' in n or 'type_feature_gate' in n)],
        'blk0_ffn': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.0.fc')],
        'blk1_intra': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.1.intra_')],
        'blk1_inter': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.1.inter_')],
        'blk1_bias': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.1.') and ('score_bias' in n or 'type_feature_gate' in n)],
        'blk1_ffn': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.1.fc')],
        'blk2_intra': [n for n in groups['Top & Head (Blk2+Head)'] if n.startswith('backbone.transformer.blocks.2.intra_')],
        'blk2_inter': [n for n in groups['Top & Head (Blk2+Head)'] if n.startswith('backbone.transformer.blocks.2.inter_')],
        'blk2_bias': [n for n in groups['Top & Head (Blk2+Head)'] if n.startswith('backbone.transformer.blocks.2.') and ('score_bias' in n or 'type_feature_gate' in n)],
        'blk2_ffn': [n for n in groups['Top & Head (Blk2+Head)'] if n.startswith('backbone.transformer.blocks.2.fc')],
        'lm_head': [n for n in groups['Top & Head (Blk2+Head)'] if n.startswith('backbone.lm_')],
    }

    def vec_cos(d1, d2, keys):
        dot = sum(float((d1[k] * d2[k]).sum().item()) for k in keys)
        n1 = math.sqrt(sum(float((d1[k] ** 2).sum().item()) for k in keys))
        n2 = math.sqrt(sum(float((d2[k] ** 2).sum().item()) for k in keys))
        return dot / max(1e-12, n1 * n2)

    def rel_norm(d, keys):
        nd = math.sqrt(sum(float((d[k] ** 2).sum().item()) for k in keys))
        nb = math.sqrt(sum(float((sd_base[k] ** 2).sum().item()) for k in keys))
        return nd / max(1e-12, nb)

    ex_names = list(EXPERT_CKPTS.keys())
    pair_list = [
        ('Ab vs TCR', 'Expert-Ab (24k)', 'Expert-TCR (24k)'),
        ('Ab vs Nb', 'Expert-Ab (24k)', 'Expert-Nb (24k)'),
        ('TCR vs Nb', 'Expert-TCR (24k)', 'Expert-Nb (24k)'),
    ]

    group_cos = {}
    group_rel_norm = {}
    for gname, keys in groups.items():
        group_cos[gname] = {pl: round(vec_cos(deltas[u], deltas[v], keys), 4) for pl, u, v in pair_list}
        group_rel_norm[gname] = {en: round(rel_norm(deltas[en], keys), 4) for en in ex_names}
        print(f"  Group {gname:22s}: cos={group_cos[gname]} | rel_norm={group_rel_norm[gname]}", flush=True)

    fine_cos = {}
    fine_rel = {}
    for mname, keys in fine_modules.items():
        fine_cos[mname] = {pl: round(vec_cos(deltas[u], deltas[v], keys), 4) for pl, u, v in pair_list}
        fine_rel[mname] = {en: round(rel_norm(deltas[en], keys), 4) for en in ex_names}

    # 2. Cross-Domain Held-Out MLM CE + Linear Mode Connectivity & Task Arithmetic
    domain_specs = [
        ('AB (oas)', 'oas', 256),
        ('TCR-Full (ots)', 'ots', 256),
        ('Nb (vhh)', 'vhh_repertoire', 256),
        ('TCR-Short (rep)', 'tcr_repertoire', 512),
    ]
    eval_batches = {}
    for d_idx, (label, src, n_eval) in enumerate(domain_specs):
        recs = load_valid_source_records(v10_idx, src, limit=n_eval, seed=20261128 + d_idx * 101)
        bs = 64
        batches = materialize_mlm_batches(recs, collator, model.tokenizer, batch_size=bs, n_batches=n_eval // bs,
                                          seed=9000 + d_idx * 100, mode='mlm')
        eval_batches[label] = [{k: v.to(device) for k, v in b.items()} for b in batches]

    domain_names = [x[0] for x in domain_specs]

    def eval_state(sd_cpu: dict[str, torch.Tensor]) -> dict[str, float]:
        model.load_state_dict(sd_cpu, strict=True)
        return {d: round(eval_batches_ce_bf16(model, eval_batches[d], device), 5) for d in domain_names}

    base_ce = eval_state(sd_base)
    print(f"  Base (82688) CE: {base_ce}", flush=True)

    expert_ce = {}
    expert_delta_ce = {}
    for en in ex_names:
        ce = eval_state(sd_experts[en])
        expert_ce[en] = ce
        expert_delta_ce[en] = {d: round(ce[d] - base_ce[d], 5) for d in domain_names}
        print(f"  {en:18s} CE: {ce} | delta vs 82688: {expert_delta_ce[en]}", flush=True)

    # Linear interpolation between Expert-Ab and Expert-TCR:
    # theta(alpha) = (1 - alpha) * Expert-Ab + alpha * Expert-TCR
    alphas = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    interp_ab_tcr = []
    for a in alphas:
        sd_mix = {k: (1.0 - a) * sd_experts['Expert-Ab (24k)'][k] + a * sd_experts['Expert-TCR (24k)'][k] for k in sd_base}
        ce = eval_state(sd_mix)
        interp_ab_tcr.append(dict(alpha_tcr=a, ce=ce))
        print(f"  Interp Ab->TCR (alpha_TCR={a:.1f}): AB={ce['AB (oas)']:.4f}, TCR-Full={ce['TCR-Full (ots)']:.4f}, Nb={ce['Nb (vhh)']:.4f}, TCR-Short={ce['TCR-Short (rep)']:.4f}", flush=True)

    # Task Arithmetic merges
    merges = {}
    merge_specs = [
        ('Avg2 (0.5 Ab + 0.5 TCR)', lambda k: sd_base[k] + 0.5 * deltas['Expert-Ab (24k)'][k] + 0.5 * deltas['Expert-TCR (24k)'][k]),
        ('Sum2 (1.0 Ab + 1.0 TCR)', lambda k: sd_base[k] + deltas['Expert-Ab (24k)'][k] + deltas['Expert-TCR (24k)'][k]),
        ('Avg3 (1/3 Ab+TCR+Nb)', lambda k: sd_base[k] + (deltas['Expert-Ab (24k)'][k] + deltas['Expert-TCR (24k)'][k] + deltas['Expert-Nb (24k)'][k]) / 3.0),
        ('Sum3 (1.0 Ab+TCR+Nb)', lambda k: sd_base[k] + deltas['Expert-Ab (24k)'][k] + deltas['Expert-TCR (24k)'][k] + deltas['Expert-Nb (24k)'][k]),
    ]
    for mlabel, fn in merge_specs:
        sd_m = {k: fn(k) for k in sd_base}
        ce = eval_state(sd_m)
        merges[mlabel] = dict(ce=ce, delta_vs_base={d: round(ce[d] - base_ce[d], 5) for d in domain_names})
        print(f"  Merge {mlabel:24s}: {ce}", flush=True)

    # Restore exact base weights
    model.load_state_dict(sd_base, strict=True)
    del eval_batches
    torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 1)
    print(f"=== Experiment 1B finished in {elapsed}s ===", flush=True)
    return dict(
        base_ce=base_ce,
        expert_ce=expert_ce,
        expert_delta_ce=expert_delta_ce,
        group_task_vector_cosine=group_cos,
        group_relative_update_norm=group_rel_norm,
        fine_module_task_vector_cosine=fine_cos,
        fine_module_relative_update_norm=fine_rel,
        interp_ab_to_tcr=interp_ab_tcr,
        task_arithmetic_merges=merges,
        elapsed_s=elapsed,
    )


def run_exp2_fixed(model: V12Model, v10_idx: dict, device: torch.device) -> dict:
    print('\n=== Running Experiment 2 (Fixed pos[-1], 100% 3/4/5-chain coverage) ===', flush=True)
    t0 = time.time()
    model.eval()
    collator = V12Collator(model.config)

    recog_by_source = defaultdict(list)
    for s in v10_idx['shards']:
        if s['split'] != 'valid':
            continue
        src = s['source']
        with Path(s['path']).open('r') as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rel = (r.get('labels') or {}).get('relation')
                if rel in ('binding', 'nonbinding'):
                    r['_source'] = src
                    recog_by_source[src].append(r)

    rng = np.random.default_rng(20261128)
    asd_all = recog_by_source['asd_antibody']
    asd_pos = [r for r in asd_all if r['labels']['relation'] == 'binding']
    asd_neg = [r for r in asd_all if r['labels']['relation'] == 'nonbinding']
    chosen_pos = rng.choice(len(asd_pos), size=min(2000, len(asd_pos)), replace=False)
    asd_raw_sample = [asd_pos[int(i)] for i in sorted(chosen_pos)] + asd_neg

    asd_matched = match_role_and_length(asd_all, max_len_diff=30, seed=42)
    tcr_papers_all = recog_by_source['tcr_papers']
    tcr_papers_matched = match_role_and_length(tcr_papers_all, max_len_diff=30, seed=42)
    trait_all = recog_by_source['trait']
    trait_matched = match_role_and_length(trait_all, max_len_diff=30, seed=42)

    pooled = list(asd_raw_sample)
    for src, recs in sorted(recog_by_source.items()):
        if src != 'asd_antibody':
            pooled.extend(recs)

    cohorts = [
        ('Pooled (all valid)', pooled, True),
        ('asd_antibody (raw)', asd_raw_sample, False),
        ('asd_antibody (matched)', asd_matched, False),
        ('tcr_papers (raw)', tcr_papers_all, False),
        ('tcr_papers (matched)', tcr_papers_matched, False),
        ('trait (raw)', trait_all, False),
        ('trait (matched)', trait_matched, False),
    ]

    results = {}
    n_shuffles = 5
    for cname, recs, inc_src in cohorts:
        y = np.asarray([1 if r['labels']['relation'] == 'binding' else 0 for r in recs], dtype=np.int64)
        pos_lens = [sum(len(c) for c in r['chains']) for r, yi in zip(recs, y) if yi == 1]
        neg_lens = [sum(len(c) for c in r['chains']) for r, yi in zip(recs, y) if yi == 0]

        real_scores, n_two_rel = score_recognition_fixed(model, collator, recs, device, batch_size=64)
        vm = np.isfinite(real_scores)
        n_scored = int(vm.sum())
        real_pt, real_lo, real_hi = bootstrap_auroc_ci(y[vm], real_scores[vm], n_boot=500, seed=42)

        shuf_aurocs, shuf_changed = [], []
        for s_i in range(n_shuffles):
            shuf_recs, ch_rate = shuffle_ligands_within_strata(recs, seed=1000 + s_i)
            shuf_scores, _ = score_recognition_fixed(model, collator, shuf_recs, device, batch_size=64)
            svm = np.isfinite(shuf_scores)
            shuf_aurocs.append(binary_auroc(y[svm], shuf_scores[svm]))
            shuf_changed.append(ch_rate)
        shuf_mean = float(np.mean(shuf_aurocs))
        shuf_std = float(np.std(shuf_aurocs))

        X_meta, _ = extract_meta_features(recs, include_source=inc_src)
        grp = sequence_component_groups(recs)
        meta_pt, meta_lo, meta_hi, n_groups = group_kfold_logreg_auroc(X_meta, y, grp, n_splits=5, l2=1.0, seed=42)

        results[cname] = dict(
            n_total=len(recs),
            n_scored=n_scored,
            n_two_rel_rows=n_two_rel,
            n_pos=int(np.sum(y == 1)),
            n_neg=int(np.sum(y == 0)),
            n_seq_groups=int(n_groups),
            pos_len_med=float(np.median(pos_lens)),
            neg_len_med=float(np.median(neg_lens)),
            real_auroc=round(real_pt, 4),
            real_ci=[round(real_lo, 4), round(real_hi, 4)],
            shuffled_auroc_mean=round(shuf_mean, 4),
            shuffled_auroc_std=round(shuf_std, 4),
            shuffled_auroc_runs=[round(x, 4) for x in shuf_aurocs],
            shuffled_ligand_changed_frac=round(float(np.mean(shuf_changed)), 4),
            pair_shuffle_drop=round(real_pt - shuf_mean, 4),
            meta_auroc=round(meta_pt, 4) if math.isfinite(meta_pt) else None,
            meta_ci=[round(meta_lo, 4), round(meta_hi, 4)] if math.isfinite(meta_pt) else None,
        )
        print(
            f"  {cname:24s} (scored={n_scored}/{len(recs)}, 2rel={n_two_rel}, +{int(np.sum(y==1))}/-{int(np.sum(y==0))}): "
            f"Real={real_pt:.4f} | Shuf={shuf_mean:.4f}±{shuf_std:.4f} (drop={real_pt-shuf_mean:+.4f}) | Meta={meta_pt:.4f}",
            flush=True,
        )

    elapsed = round(time.time() - t0, 1)
    print(f"=== Experiment 2 (Fixed) finished in {elapsed}s ===", flush=True)
    return dict(cohorts=results, n_shuffles=n_shuffles, elapsed_s=elapsed)


def plot_exp1b(exp1b: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=200)

    # Panel A: Cross-domain MLM Delta CE of 24k VESM Experts vs Base 82688
    ax = axes[0]
    experts = list(exp1b['expert_delta_ce'].keys())
    domains = list(exp1b['base_ce'].keys())
    mat = np.array([[exp1b['expert_delta_ce'][e][d] for d in domains] for e in experts])
    im = ax.imshow(mat, cmap='RdBu_r', vmin=-0.15, vmax=0.35, aspect='auto')
    ax.set_xticks(range(len(domains)))
    ax.set_yticks(range(len(experts)))
    ax.set_xticklabels([d.split(' ')[0] for d in domains], fontsize=9.5, fontweight='bold')
    ax.set_yticklabels([e.replace(' (24k)', '') for e in experts], fontsize=9.5, fontweight='bold')
    ax.set_xlabel('Evaluated Held-Out Domain (MLM CE)', fontsize=9.5)
    ax.set_title('A. 24k Single-Domain Training\nCross-Domain ΔCE vs Base 82688', fontsize=10.8, fontweight='bold')
    for i in range(len(experts)):
        for j in range(len(domains)):
            val = mat[i, j]
            color = 'white' if (val > 0.20 or val < -0.10) else '#111111'
            ax.text(j, i, f"{val:+.4f}\n({exp1b['expert_ce'][experts[i]][domains[j]]:.3f})",
                    ha='center', va='center', fontsize=8.3, color=color, fontweight='bold')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label('ΔCE (Red = Forgetting / Harm)', fontsize=8.8)

    # Panel B: Module-level Task-Vector Cosine cos(dtheta_u, dtheta_v)
    ax = axes[1]
    mods = list(exp1b['fine_module_task_vector_cosine'].keys())
    pairs = ['Ab vs TCR', 'Ab vs Nb', 'TCR vs Nb']
    cmat = np.array([[exp1b['fine_module_task_vector_cosine'][m][p] for p in pairs] for m in mods])
    im2 = ax.imshow(cmat, cmap='RdBu', vmin=-0.5, vmax=0.5, aspect='auto')
    ax.set_xticks(range(len(pairs)))
    ax.set_yticks(range(len(mods)))
    ax.set_xticklabels(pairs, fontsize=9.5, fontweight='bold')
    ax.set_yticklabels(mods, fontsize=8.5, fontweight='bold')
    ax.set_title('B. 24k Task-Vector Cosine\ncos(Δθ_u, Δθ_v) from 82688', fontsize=10.8, fontweight='bold')
    for i in range(len(mods)):
        for j in range(len(pairs)):
            val = cmat[i, j]
            color = 'white' if abs(val) > 0.28 else '#111111'
            ax.text(j, i, f"{val:+.3f}", ha='center', va='center', fontsize=7.8, color=color, fontweight='bold')
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
    cb2.set_label('cos(Δθ_u, Δθ_v)', fontsize=8.8)

    # Panel C: Linear Mode Connectivity (Expert-Ab -> Expert-TCR)
    ax = axes[2]
    alphas = [x['alpha_tcr'] for x in exp1b['interp_ab_to_tcr']]
    ab_curve = [x['ce']['AB (oas)'] for x in exp1b['interp_ab_to_tcr']]
    tcr_curve = [x['ce']['TCR-Full (ots)'] for x in exp1b['interp_ab_to_tcr']]
    tcrs_curve = [x['ce']['TCR-Short (rep)'] for x in exp1b['interp_ab_to_tcr']]

    ax.plot(alphas, ab_curve, '-o', color='#1f77b4', lw=2.2, label='AB (oas) CE')
    ax.axhline(exp1b['base_ce']['AB (oas)'], color='#1f77b4', ls=':', alpha=0.6, label='Base 82688 AB')
    ax.plot(alphas, tcr_curve, '-s', color='#d62728', lw=2.2, label='TCR-Full (ots) CE')
    ax.axhline(exp1b['base_ce']['TCR-Full (ots)'], color='#d62728', ls=':', alpha=0.6, label='Base 82688 TCR-Full')
    ax.set_xlabel('Interpolation Weight α  [(1-α)·Expert-Ab + α·Expert-TCR]', fontsize=9.2)
    ax.set_ylabel('Held-Out MLM Cross-Entropy Loss', fontsize=9.5, fontweight='bold')
    ax.set_title('C. Linear Interpolation Path\nExpert-Ab ↔ Expert-TCR (No Barrier?)', fontsize=10.8, fontweight='bold')
    ax.grid(True, ls=':', alpha=0.5)
    ax.legend(fontsize=8.0, loc='best')

    fig.suptitle(
        'Experiment 1B: Real 24,000-Step Single-Domain Optimization (V12-Expert-Ab / TCR / Nb from V12-82688)',
        fontsize=12.5, fontweight='bold', y=1.00,
    )
    plt.tight_layout()
    fig.savefig(out_dir / 'exp1c_vesm_expert_conflict_and_lmc.png', dpi=200, bbox_inches='tight')
    fig.savefig(out_dir / 'exp1c_vesm_expert_conflict_and_lmc.pdf', bbox_inches='tight')
    plt.close(fig)


def plot_exp2_fixed(exp2: dict, out_dir: Path):
    cohorts = list(exp2['cohorts'].keys())
    x = np.arange(len(cohorts))

    real_y, real_lo, real_hi = [], [], []
    shuf_y, shuf_sd = [], []
    meta_y, meta_lo, meta_hi = [], [], []
    labels = []

    for c in cohorts:
        d = exp2['cohorts'][c]
        real_y.append(d['real_auroc'])
        real_lo.append(d['real_auroc'] - d['real_ci'][0])
        real_hi.append(d['real_ci'][1] - d['real_auroc'])
        shuf_y.append(d['shuffled_auroc_mean'])
        shuf_sd.append(d['shuffled_auroc_std'])
        meta_y.append(d['meta_auroc'])
        meta_lo.append(d['meta_auroc'] - d['meta_ci'][0])
        meta_hi.append(d['meta_ci'][1] - d['meta_auroc'])
        labels.append(f"{c}\n(n={d['n_scored']}, +{d['n_pos']}/-{d['n_neg']})")

    fig, ax = plt.subplots(figsize=(12.6, 5.9), dpi=200)
    ax.axhline(0.5, color='#888888', linestyle='--', linewidth=1.1, label='Random (0.50)')

    dx = 0.22
    ax.errorbar(x - dx, real_y, yerr=[real_lo, real_hi], fmt='o', markersize=8, capsize=4,
                color='#1f77b4', elinewidth=1.8, label='V12-82688 Real Pair (95% CI)')
    ax.errorbar(x, shuf_y, yerr=shuf_sd, fmt='s', markersize=7.5, capsize=4,
                color='#d62728', elinewidth=1.8, label='V12-82688 Within-Stratum Pair-Shuffled (mean±SD, 5x)')
    ax.errorbar(x + dx, meta_y, yerr=[meta_lo, meta_hi], fmt='^', markersize=8, capsize=4,
                color='#2ca02c', elinewidth=1.8, label='Metadata-Only Baseline (5-fold Group CV, 95% CI)')

    for i in range(len(cohorts)):
        ax.text(x[i] - dx, real_y[i] + 0.025, f"{real_y[i]:.3f}", ha='center', va='bottom', fontsize=8.0, color='#1f77b4', fontweight='bold')
        ax.text(x[i], shuf_y[i] - 0.032, f"{shuf_y[i]:.3f}", ha='center', va='top', fontsize=8.0, color='#d62728', fontweight='bold')
        ax.text(x[i] + dx, meta_y[i] + 0.025, f"{meta_y[i]:.3f}", ha='center', va='bottom', fontsize=8.0, color='#2ca02c', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha='right', fontsize=8.8)
    ax.set_ylim(0.32, 1.08)
    ax.set_ylabel('Binding vs Nonbinding AUROC', fontsize=10.5, fontweight='bold')
    ax.set_title(
        'Experiment 2 (100% 3/4/5-Chain Coverage): Source-Controlled & Pair-Shuffled Recognition Audit\n'
        'V12-82688 on V10 Valid — Scoring Recognition Token pos[-1] with All Relation Tokens Masked',
        fontsize=11.5, fontweight='bold', pad=10,
    )
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.legend(loc='lower left', fontsize=8.8, frameon=True)
    plt.tight_layout()
    fig.savefig(out_dir / 'exp2_recognition_source_controlled_auroc_v2.png', dpi=200)
    fig.savefig(out_dir / 'exp2_recognition_source_controlled_auroc_v2.pdf')
    plt.close(fig)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    v10_idx = json.loads(V10_INDEX.read_text())
    model = V12Model.from_pretrained(CKPT_BASE).to(device=device, dtype=torch.float32)

    exp1b = run_exp1b_task_vectors(model, v10_idx, device)
    exp2 = run_exp2_fixed(model, v10_idx, device)

    plot_exp1b(exp1b, OUT_DIR)
    plot_exp2_fixed(exp2, OUT_DIR)

    out_json = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint_base=str(CKPT_BASE),
        expert_checkpoints={k: str(v) for k, v in EXPERT_CKPTS.items()},
        experiment_1b_vesm_experts=exp1b,
        experiment_2_fixed=exp2,
    )
    (OUT_DIR / 'followup_clean_results.json').write_text(json.dumps(out_json, indent=2) + '\n')
    print(f'\nFollow-up clean results & figures saved to {OUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
