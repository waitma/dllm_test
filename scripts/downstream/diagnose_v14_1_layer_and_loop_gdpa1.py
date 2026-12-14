"""Read-only GDPa1 diagnostic on frozen V14.1 77M/300M checkpoints: per-layer, multi-layer, and training-free looped Transformer.

Activate pllm, then run with protenix_abtcr Python on 1 GPU:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B -u \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/diagnose_v14_1_layer_and_loop_gdpa1.py \
    --out /project_c20250601/251105016/project/dllm_test/output/diagnostics/v141_layer_and_loop_gdpa1_20261209

Strictly read-only on all models, checkpoints, and existing evaluation outputs:
  1. Verifies exact baseline (`baseline_final_lnf`) match against `v14_1_gdpa1_20261204/results.csv`.
  2. Measures per-layer GDPa1 5-fold Spearman (`AC-SINS_pH7.4`, `HIC`, `PR_CHO`, `Titer`, `mean4`, `Tm2`),
     multi-layer fusion (layer-mean & depth-zone concatenation), and early-exit `lm_head` alignment.
  3. Measures training-free Looped Transformer variants (RYS middle-block repetition, damped residual
     recurrence, trajectory averaging, input-anchored looping, and naive full-stack loop control)
     across multiple training steps on V14.1 300M BERT (12L), V14.1 77M BERT (3L), and V14.1 77M Diffusion (3L).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from downstream import v13_v14_eval as adapter
from downstream.grammar.ab_probes import prepare_task
from downstream.ophiuchus_eval.developability import ALL_COLS, FOLD_COL, LAMBDA_GRID
from scripts.downstream.watch_v14_1_gdpa1 import PROPERTIES, inventory
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.preprocessing import PowerTransformer

RESULTS_CSV = ROOT / 'output/downstream_generation/v14_1_gdpa1_20261204/results.csv'


def rho(y_true, y_pred) -> float:
    val = float(spearmanr(y_true, y_pred).statistic)
    return val if np.isfinite(val) else 0.0


SCORER = make_scorer(rho)


def prepare_gdp_targets(df):
    """Precompute identical PowerTransformer targets & PredefinedSplit folds once for fast exact scoring."""
    prepared = {}
    for col in ALL_COLS:
        valid = df[col].notna().to_numpy()
        y = df.loc[valid, col].to_numpy(dtype=float)
        fold = df.loc[valid, FOLD_COL].to_numpy(dtype=int)
        yt = PowerTransformer().fit_transform(y[:, None]).ravel()
        prepared[col] = (valid, yt, PredefinedSplit(fold))
    return prepared


def score_gdp_fast(prepared_targets: dict, features: np.ndarray) -> dict:
    scores = {}
    alphas = {}
    for col, (valid, yt, cv) in prepared_targets.items():
        xx = features[valid]
        grid = GridSearchCV(Ridge(), {'alpha': LAMBDA_GRID}, scoring=SCORER, cv=cv)
        grid.fit(xx, yt)
        scores[col] = float(grid.best_score_)
        alphas[col] = float(grid.best_params_['alpha'])
    mean4 = float(statistics.mean(scores[k] for k in PROPERTIES))
    return dict(
        **{k: round(scores[k], 6) for k in PROPERTIES},
        mean4=round(mean4, 6),
        Tm2=round(scores['Tm2'], 6),
        alphas=alphas,
    )


def pool_masked(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    h = hidden.float().masked_fill(~mask[..., None], 0.0)
    return (h.sum(1) / mask.sum(1, keepdim=True)).cpu()


def affine_free_ln(hidden: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(hidden.float(), (hidden.shape[-1],)).to(hidden.dtype)


def run_sequence_of_blocks(
    blocks,
    hidden: torch.Tensor,
    valid: torch.Tensor,
    copies: torch.Tensor,
    position_ids: torch.Tensor,
    type_token_indices: torch.Tensor,
    role_ids: torch.Tensor,
    schedule: list[tuple[int, float]],
) -> torch.Tensor:
    """Execute `(block_idx, alpha)` schedule; `alpha=1.0` is standard pass, `0<alpha<1` is damped residual."""
    h = hidden
    v_mask = valid.unsqueeze(-1)
    for b_idx, alpha in schedule:
        out = blocks[b_idx](h, copies, position_ids, type_token_indices, role_ids)
        if alpha == 1.0:
            h = out
        else:
            h = h + alpha * (out - h)
        h = h * v_mask
    return h


@torch.inference_mode()
def extract_all_strategies(model, bb, records: list[BioSeqRecord], device: torch.device) -> tuple[dict[str, np.ndarray], dict]:
    n_layers = int(model.config.n_layers)
    blocks = model.backbone.transformer.blocks
    ln_f = model.backbone.transformer.ln_f
    wte = model.backbone.transformer.wte
    role_emb = model.role_embeddings

    # Define looped schedules depending on 12-layer (300M) vs 3-layer (77M)
    if n_layers == 12:
        std = [(i, 1.0) for i in range(12)]
        loop_schedules = {
            'loop_rys_3_8_x2': [(i, 1.0) for i in (*range(0, 9), *range(3, 12))],
            'loop_rys_3_8_x3': [(i, 1.0) for i in (*range(0, 9), *range(3, 9), *range(3, 12))],
            'loop_rys_4_7_x2': [(i, 1.0) for i in (*range(0, 8), *range(4, 12))],
            'loop_damped_3_8_a05': (
                [(i, 1.0) for i in range(0, 9)]
                + [(i, 0.5) for i in range(3, 9)]
                + [(i, 1.0) for i in range(9, 12)]
            ),
            'loop_damped_3_8_a025': (
                [(i, 1.0) for i in range(0, 9)]
                + [(i, 0.25) for i in range(3, 9)]
                + [(i, 1.0) for i in range(9, 12)]
            ),
            'loop_naive_fullstack_x2': std + std,
        }
    else:
        assert n_layers == 3
        std = [(0, 1.0), (1, 1.0), (2, 1.0)]
        loop_schedules = {
            'loop_rys_b1_x2': [(0, 1.0), (1, 1.0), (1, 1.0), (2, 1.0)],
            'loop_rys_b1_x3': [(0, 1.0), (1, 1.0), (1, 1.0), (1, 1.0), (2, 1.0)],
            'loop_damped_b1_a05': [(0, 1.0), (1, 1.0), (1, 0.5), (2, 1.0)],
            'loop_damped_b1_a025': [(0, 1.0), (1, 1.0), (1, 0.25), (2, 1.0)],
            'loop_damped_b1_b2_a05': [(0, 1.0), (1, 1.0), (2, 1.0), (1, 0.5), (2, 0.5)],
            'loop_naive_fullstack_x2': std + std,
        }

    buckets: dict[str, list[torch.Tensor]] = {}

    def add_vec(key: str, tensor: torch.Tensor):
        buckets.setdefault(key, []).append(tensor)

    # Also measure early-exit lm_head token self-consistency (top-1 argmax agreement with final layer & cosine sim)
    layer_top1_agree_sums = [0.0] * n_layers
    layer_cos_final_sums = [0.0] * n_layers
    total_residues = 0

    for start in range(0, len(records), bb.batch_size):
        batch = bb.collator(records[start:start + bb.batch_size])
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        feats = model.feature_args(batch)
        mask = (batch['residue_mask'] & batch['attention_mask']).bool()
        valid = feats['attention_mask'].bool()
        chain_ids = feats['chain_ids']
        pos_ids = feats['position_ids']
        tti = feats['type_token_indices']
        role_ids = feats['role_ids']

        with torch.autocast('cuda', dtype=torch.bfloat16):
            e0 = (wte(feats['input_ids']) + role_emb(role_ids)) * valid.unsqueeze(-1)
            same = chain_ids[:, :, None].eq(chain_ids[:, None, :])
            copies = torch.cat((same & valid[:, None, :], ~same & valid[:, None, :]), -1)[:, None]

            add_vec('embed_init_ln', pool_masked(affine_free_ln(e0), mask))

            # Standard single pass capturing every layer
            h = e0
            layer_hiddens = []
            for idx, blk in enumerate(blocks):
                h = blk(h, copies, pos_ids, tti, role_ids)
                layer_hiddens.append(h)

            final_lnf_h = ln_f(layer_hiddens[-1])
            add_vec('baseline_final_lnf', pool_masked(final_lnf_h, mask))

            # Early-exit lm_head agreement & cosine similarity vs final layer
            final_logits = model.backbone.logits(final_lnf_h)
            final_pred = final_logits.argmax(-1)
            n_res = int(mask.sum().item())
            total_residues += n_res

            per_layer_ln_vecs = []
            for idx, lh in enumerate(layer_hiddens):
                lh_ln = affine_free_ln(lh)
                lh_lnf = ln_f(lh)
                v_ln = pool_masked(lh_ln, mask)
                v_lnf = pool_masked(lh_lnf, mask)
                per_layer_ln_vecs.append(v_ln)
                add_vec(f'layer_{idx:02d}_ln', v_ln)
                add_vec(f'layer_{idx:02d}_lnf', v_lnf)

                ee_pred = model.backbone.logits(lh_lnf).argmax(-1)
                layer_top1_agree_sums[idx] += float((ee_pred[mask] == final_pred[mask]).float().sum().item())
                cos = F.cosine_similarity(lh_lnf[mask].float(), final_lnf_h[mask].float(), dim=-1)
                layer_cos_final_sums[idx] += float(cos.sum().item())

            # Multi-layer pooling (zero extra forward passes)
            add_vec('multilayer_mean_all_ln', torch.stack(per_layer_ln_vecs, dim=0).mean(0))
            add_vec('multilayer_mean_no_last_ln', torch.stack(per_layer_ln_vecs[:-1], dim=0).mean(0))
            if n_layers == 12:
                add_vec('multilayer_mean_mid_late_3_10_ln', torch.stack(per_layer_ln_vecs[3:11], dim=0).mean(0))
                add_vec('multilayer_mean_late_6_11_ln', torch.stack(per_layer_ln_vecs[6:12], dim=0).mean(0))
                z1 = torch.stack(per_layer_ln_vecs[0:4], dim=0).mean(0)
                z2 = torch.stack(per_layer_ln_vecs[4:8], dim=0).mean(0)
                z3 = torch.stack(per_layer_ln_vecs[8:12], dim=0).mean(0)
                add_vec('multilayer_concat_3zones_ln', torch.cat([z1, z2, z3], dim=-1))
            else:
                add_vec('multilayer_mean_b1_final', 0.5 * (per_layer_ln_vecs[1] + pool_masked(final_lnf_h, mask)))
                add_vec('multilayer_concat_3layers_ln', torch.cat(per_layer_ln_vecs, dim=-1))

            # Training-free looped Transformer passes
            loop_vecs = {}
            for lname, sched in loop_schedules.items():
                h_loop = run_sequence_of_blocks(blocks, e0, valid, copies, pos_ids, tti, role_ids, sched)
                v_loop = pool_masked(ln_f(h_loop), mask)
                loop_vecs[lname] = v_loop
                add_vec(lname, v_loop)

            # Input-anchored full-stack loop (scale normalized final state back to e0 RMS + 50% e0 anchor)
            e0_rms = e0.float().pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            h_normed = affine_free_ln(layer_hiddens[-1]).float() * e0_rms
            e_reinject = (0.5 * e0.float() + 0.5 * h_normed).to(e0.dtype) * valid.unsqueeze(-1)
            h_anch = run_sequence_of_blocks(blocks, e_reinject, valid, copies, pos_ids, tti, role_ids, std)
            add_vec('loop_anchored_fullstack_x2', pool_masked(ln_f(h_anch), mask))

            # Trajectory average (pass 1 + RYS 2-pass)
            base_v = pool_masked(final_lnf_h, mask)
            rys_key = 'loop_rys_3_8_x2' if n_layers == 12 else 'loop_rys_b1_x2'
            add_vec('loop_traj_avg_rys', 0.5 * (base_v + loop_vecs[rys_key]))

    arrays = {k: torch.cat(v, dim=0).numpy() for k, v in buckets.items()}
    diagnostics = dict(
        n_layers=n_layers,
        total_residues=total_residues,
        early_exit_top1_agreement_with_final=[round(x / max(1, total_residues), 4) for x in layer_top1_agree_sums],
        layer_lnf_cosine_with_final=[round(x / max(1, total_residues), 4) for x in layer_cos_final_sums],
    )
    return arrays, diagnostics


def load_csv_reference() -> dict[tuple[str, int], dict]:
    ref = {}
    if not RESULTS_CSV.is_file():
        return ref
    for r in csv.DictReader(RESULTS_CSV.open()):
        ref[(r['role'], int(r['step']))] = {
            k: float(r[k]) for k in (*PROPERTIES, 'mean4', 'Tm2')
        }
    return ref


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda:0')
    df, pairs, _, _ = prepare_task('gdp_a1')
    records = [
        BioSeqRecord(
            [BioSeqChain(h, 'antibody_heavy'), BioSeqChain(l, 'antibody_light')],
            task_type='antibody',
            source='gdpa1_layer_loop_probe',
        )
        for h, l in pairs
    ]
    prepared_targets = prepare_gdp_targets(df)
    snaps, _ = inventory()
    csv_ref = load_csv_reference()

    targets = [
        ('v14_1_bert_300m', [45000, 56000, 58000, 59500]),
        ('v14_1_bert_77m', [45000, 56000, 83000, 150000]),
        ('v14_1_diff_77m', [49000, 83000]),
    ]

    all_results = {}
    for role, step_list in targets:
        role_res = {}
        for step in step_list:
            ckpt = snaps.get((role, step))
            if ckpt is None:
                print(f"SKIP missing snapshot {(role, step)}", flush=True)
                continue
            model, ident = adapter.load_any(ckpt, device='cuda')
            bb = adapter.backbone_for(model, ident, batch_size=8)
            arrays, diag = extract_all_strategies(model, bb, records, device)
            del model
            torch.cuda.empty_cache()

            scored = {name: score_gdp_fast(prepared_targets, arr) for name, arr in arrays.items()}
            ref = csv_ref.get((role, step))
            baseline_diff = None
            if ref is not None:
                baseline_diff = abs(scored['baseline_final_lnf']['mean4'] - ref['mean4'])
                assert baseline_diff < 1e-3, (
                    f"Baseline mismatch on {role}@{step}: got {scored['baseline_final_lnf']['mean4']} vs ref {ref['mean4']}"
                )
            role_res[str(step)] = dict(
                checkpoint=str(ckpt),
                baseline_ref_mean4=ref['mean4'] if ref else None,
                baseline_abs_diff=baseline_diff,
                early_exit_diagnostics=diag,
                strategies=scored,
            )
            b_m4 = scored['baseline_final_lnf']['mean4']
            mm_m4 = scored['multilayer_mean_all_ln']['mean4']
            rys_k = 'loop_rys_3_8_x2' if diag['n_layers'] == 12 else 'loop_rys_b1_x2'
            damp_k = 'loop_damped_3_8_a05' if diag['n_layers'] == 12 else 'loop_damped_b1_a05'
            print(
                f"DONE {role}@{step}: baseline={b_m4:.4f} | multilayer_mean_all={mm_m4:.4f} "
                f"| {rys_k}={scored[rys_k]['mean4']:.4f} | {damp_k}={scored[damp_k]['mean4']:.4f} "
                f"| naive_loop={scored['loop_naive_fullstack_x2']['mean4']:.4f}",
                flush=True,
            )
        all_results[role] = role_res

    # Compute cross-step stability summary (mean, std, min, max of mean4 across steps for each role & strategy)
    stability = {}
    for role, role_res in all_results.items():
        if not role_res:
            continue
        strat_names = list(next(iter(role_res.values()))['strategies'].keys())
        role_stab = {}
        for sname in strat_names:
            vals = [role_res[st]['strategies'][sname]['mean4'] for st in role_res]
            tm2_vals = [role_res[st]['strategies'][sname]['Tm2'] for st in role_res]
            hic_vals = [role_res[st]['strategies'][sname]['HIC'] for st in role_res]
            role_stab[sname] = dict(
                steps=list(role_res.keys()),
                mean4_per_step=[round(v, 4) for v in vals],
                mean4_avg=round(float(np.mean(vals)), 4),
                mean4_std=round(float(np.std(vals, ddof=0)), 4),
                mean4_range=round(float(max(vals) - min(vals)), 4),
                HIC_avg=round(float(np.mean(hic_vals)), 4),
                Tm2_avg=round(float(np.mean(tm2_vals)), 4),
            )
        stability[role] = role_stab

    payload = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        protocol='native_ab_gdp_reference_only_v2 (exact 5-fold CV, 242 antibodies, batch_size=8, bfloat16)',
        stability_summary=stability,
        detailed_results=all_results,
    )
    out_json = out_dir / 'results.json'
    out_json.write_text(json.dumps(payload, indent=2) + '\n')
    print(f"SAVED {out_json}", flush=True)


if __name__ == '__main__':
    main()
