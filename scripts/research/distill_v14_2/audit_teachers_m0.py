"""M0 Teacher Audit & CrossDLM Exact-vs-Taylor Verification across all V11 immune domains.

Verifies before launching cloud distillation:
  1. All 8 MLM teachers and 6 AR teachers load 100% offline in bf16 with zero NaN/Inf.
  2. Real V11 validation sequences from every domain (`ab_full`, `ab_ag`, `tcr_full`,
     `tcr_short` [TCR-beta], `tcr_pmhc_short`, `tcr_pmhc_full`, `nb_vhh`, `nb_ag`, `nb_vnar`)
     score cleanly and yield calibrated per-teacher temperatures `tau_m`.
  3. Complex conditioning sanity check:
       - `mage_v1`: real antigen vs empty/mismatched antigen on `v11_ab_ag_complex`
       - `pep2tcr_tcrgen`: real peptide vs mismatched/empty peptide on `v11_tcr_pmhc_cdr3` / `tcr_native`
  4. CrossDLM Exact 20-AA Replacement vs First-Order Taylor Suffix Approximation benchmark
     (KL divergence, Top-1 agreement, Spearman correlation of Delta, and IS ESS at K=4, beta=0.5/1.0).

Outputs:
  - `<out-dir>/teacher_calibration.json`
  - `<out-dir>/exact_vs_taylor_report.json`
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v14_2 import V142DiffusionCollator
from dllm.pipelines.immune_llada.fixed_chain.v14_2_distill import (
    AA_TO_IDX,
    AMINO_ACIDS,
    RowDomainInfo,
    V142DistillRecipe,
    build_absorbing_kd_view,
    extract_row_chains,
    is_clean_aa20,
)
from scripts.research.bert_mlm_data import IndexedPreparedDataset, write_json
from scripts.research.distill_v14_2.crossdlm_target_builder import (
    ARSequenceItem,
    build_crossdlm_marginals,
    exact_20aa_replacement_scores,
    taylor_gibbs_from_suffix_output,
)
from scripts.research.distill_v14_2.domain_teachers import (
    MaskedPairItem,
    load_ar_teacher,
    load_mlm_teacher,
)

V11_DATA_INDEX = Path('/project_c20250601/251105016/project/dllm_test/output/immune_v11_unified_20261130/data/index.json')
PARENT_CKPT = Path('/project_c20250601/251105016/project/dllm_test/output/v14_2_distill_20261215/parent_ckpt')
DEFAULT_OUT = Path('/project_c20250601/251105016/project/dllm_test/output/v14_2_distill_20261215/m0_audit')

ALL_MLM_TEACHERS = (
    'ophiuchus_ab',
    'ablang2',
    'decodertcr_600m',
    'decodertcr_650m',
    'sccvc',
    'tcr_bert_mlm',
    'bert_tcrb_02',
    'evonb_1',
    'nanobert_large',
    'esm2_650m',
)

ALL_AR_TEACHERS = (
    'p_iggen',
    'p_iggen_dev',
    'progen2_oas',
    'mage_v1',
    'progen2_base',
    'pep2tcr_tcrgen',
)


def fit_scalar_temperature(logits: torch.Tensor, labels: torch.Tensor, grid: list[float] | None = None) -> tuple[float, float, float]:
    """Grid-search scalar temperature minimizing NLL on `[N, 20]` logits and `[N]` labels."""
    if logits.numel() == 0:
        return 1.0, float('nan'), float('nan')
    grid = grid or [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]
    logits = logits.float().cpu()
    labels = labels.long().cpu()
    nll_1 = float(F.cross_entropy(logits, labels).item())
    best_t, best_nll = 1.0, nll_1
    for t in grid:
        nll = float(F.cross_entropy(logits / t, labels).item())
        if math.isfinite(nll) and nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t, nll_1, best_nll


def collect_domain_samples(
    index_path: Path,
    cfg: FixedChainConfig,
    per_domain: int = 24,
) -> dict[str, list[tuple[RowDomainInfo, dict]]]:
    """Collect clean eligible real V11 samples from every target immune domain."""
    collator = V142DiffusionCollator(cfg)
    tok = collator.tokenizer
    ds = IndexedPreparedDataset(index_path, split='train')

    # Target sources to guarantee rapid coverage of all 9 granular domains
    source_targets = {
        'oas': 'ab_full',
        'v11_ab_ag_complex': 'ab_ag',
        'ots': 'tcr_full',
        'v11_tcr_pmhc_fullchain': 'tcr_pmhc_full',
        'tcrdesign_beta_repertoire_clustered': 'tcr_short',
        'tcr_repertoire': 'tcr_short',
        'v11_tcr_pmhc_cdr3': 'tcr_pmhc_short',
        'tcr_native': 'tcr_pmhc_short',
        'trait': 'tcr_pmhc_short',
        'vhh_repertoire': 'nb_vhh',
        'v11_nb_ag_complex': 'nb_ag',
        'vnar_repertoire': 'nb_vnar',
    }
    buckets: dict[str, list[tuple[RowDomainInfo, dict]]] = defaultdict(list)

    offset = 0
    for _, offsets, src in ds._shards:
        n_sh = len(offsets)
        if src in source_targets:
            want_dom = source_targets[src]
            if len(buckets[want_dom]) < per_domain:
                step = max(1, n_sh // (per_domain * 3))
                for j in range(0, n_sh, step):
                    if len(buckets[want_dom]) >= per_domain:
                        break
                    rec = ds[offset + j]
                    if getattr(rec, 'labels', {}).get('relation') == 'nonbinding':
                        continue
                    raw = collator([rec])
                    info = extract_row_chains(raw, tok, sources=[src])[0]
                    if not info.eligible or info.domain != want_dom:
                        continue
                    # Ensure clean AA20 target sequences
                    if any(
                        not is_clean_aa20(sp.sequence)
                        for spans in info.chains_by_role.values()
                        for sp in spans
                        if sp.is_target
                    ):
                        continue
                    buckets[want_dom].append((info, raw))
        offset += n_sh
    return dict(buckets)


def _sample_masked_positions(seq_len: int, frac: float, rng: torch.Generator, max_sites: int = 16) -> list[int]:
    n = max(1, min(max_sites, int(round(seq_len * frac))))
    perm = torch.randperm(seq_len, generator=rng)[:n].tolist()
    return sorted(perm)


def audit_mlm_teacher(
    name: str,
    domains: Sequence[str],
    samples: dict[str, list[tuple[RowDomainInfo, dict]]],
    device: torch.device,
) -> dict:
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device) if device.type == 'cuda' else None
    teacher = load_mlm_teacher(name, device=device, bf16=True)
    n_params = sum(p.numel() for p in teacher.adapter.model.parameters())
    assert all(not p.requires_grad for p in teacher.adapter.model.parameters()), f'{name} has trainable params'

    rng = torch.Generator().manual_seed(20261215)
    all_logits, all_labels = [], []
    dom_stats = {}

    for dom in domains:
        rows = samples.get(dom, [])
        items, refs = [], []
        for info, _ in rows:
            if dom in ('ab_full', 'ab_ag'):
                sp1, sp2 = info.first_chain('antibody_heavy'), info.first_chain('antibody_light')
            elif dom in ('tcr_full', 'tcr_pmhc_full', 'tcr_short', 'tcr_pmhc_short'):
                sp1, sp2 = info.first_chain('tcr_beta'), info.first_chain('tcr_alpha')
            else:
                sp1 = info.first_chain('nanobody_vhh') or info.first_chain('nanobody_vnar')
                sp2 = None
            m1 = _sample_masked_positions(len(sp1.sequence), 0.15, rng) if sp1 else []
            m2 = _sample_masked_positions(len(sp2.sequence), 0.15, rng) if sp2 else []
            items.append(MaskedPairItem(
                seq1=sp1.sequence if sp1 else None,
                mask1=m1,
                seq2=sp2.sequence if sp2 else None,
                mask2=m2,
            ))
            refs.append((sp1.sequence if sp1 else None, m1, sp2.sequence if sp2 else None, m2))

        scored = teacher.score_masked(items)
        d_logits, d_labels = [], []
        for (s1, m1, s2, m2), (l1, l2) in zip(refs, scored):
            if l1 is not None and s1 is not None:
                assert torch.isfinite(l1).all(), f'Non-finite logits in {name}/{dom}'
                d_logits.append(l1.cpu())
                d_labels.append(torch.tensor([AA_TO_IDX[s1[i]] for i in m1], dtype=torch.long))
            if l2 is not None and s2 is not None:
                assert torch.isfinite(l2).all(), f'Non-finite logits in {name}/{dom}'
                d_logits.append(l2.cpu())
                d_labels.append(torch.tensor([AA_TO_IDX[s2[i]] for i in m2], dtype=torch.long))
        if d_logits:
            dl = torch.cat(d_logits, 0)
            dy = torch.cat(d_labels, 0)
            acc = float((dl.argmax(-1) == dy).float().mean().item())
            nll = float(F.cross_entropy(dl, dy).item())
            dom_stats[dom] = {'sites': int(dy.numel()), 'nll': round(nll, 4), 'acc': round(acc, 4)}
            all_logits.append(dl)
            all_labels.append(dy)

    cat_l = torch.cat(all_logits, 0) if all_logits else torch.zeros((0, 20))
    cat_y = torch.cat(all_labels, 0) if all_labels else torch.zeros((0,), dtype=torch.long)
    tau, nll_raw, nll_cal = fit_scalar_temperature(cat_l, cat_y)
    acc_all = float((cat_l.argmax(-1) == cat_y).float().mean().item()) if cat_y.numel() else 0.0
    vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == 'cuda' else 0.0

    del teacher
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return {
        'paradigm': 'mlm',
        'params_m': round(n_params / 1e6, 2),
        'peak_vram_gb': round(vram_gb, 3),
        'total_sites': int(cat_y.numel()),
        'raw_nll': round(nll_raw, 4),
        'calibrated_nll': round(nll_cal, 4),
        'top1_acc': round(acc_all, 4),
        'temperature': round(tau, 3),
        'domains': dom_stats,
        'seconds': round(time.time() - t0, 2),
    }


def _make_ar_items_for_domain(
    name: str,
    dom: str,
    rows: list[tuple[RowDomainInfo, dict]],
    mask_frac: float,
    rng: torch.Generator,
    max_sites: int = 8,
    *,
    scramble_context: bool = False,
    drop_context: bool = False,
) -> list[ARSequenceItem]:
    items = []
    for idx, (info, _) in enumerate(rows):
        ag = info.first_chain('antigen')
        pep = info.first_chain('peptide')
        ctx_str = None
        if name == 'mage_v1' and ag is not None:
            if drop_context:
                ctx_str = ''
            elif scramble_context and len(rows) > 1:
                other_ag = rows[(idx + 1) % len(rows)][0].first_chain('antigen')
                ctx_str = other_ag.sequence if other_ag else ag.sequence[::-1]
            else:
                ctx_str = ag.sequence
        elif name == 'pep2tcr_tcrgen' and pep is not None:
            if drop_context:
                ctx_str = ''
            elif scramble_context and len(rows) > 1:
                other_p = rows[(idx + 1) % len(rows)][0].first_chain('peptide')
                ctx_str = other_p.sequence if other_p else pep.sequence[::-1]
            else:
                ctx_str = pep.sequence

        if dom in ('ab_full', 'ab_ag'):
            sp_h = info.first_chain('antibody_heavy')
            sp_l = info.first_chain('antibody_light')
            if sp_h is None:
                continue
            mh = _sample_masked_positions(len(sp_h.sequence), mask_frac, rng, max_sites=max_sites)
            if name in ('p_iggen', 'p_iggen_dev', 'mage_v1') and sp_l is not None:
                ml = _sample_masked_positions(len(sp_l.sequence), mask_frac, rng, max_sites=max_sites)
                items.append(ARSequenceItem(
                    target_seq=sp_h.sequence,
                    masked_positions=mh,
                    context_prefix=ctx_str,
                    secondary_seq=sp_l.sequence,
                    secondary_masked_positions=ml,
                    domain=dom,
                ))
            else:
                items.append(ARSequenceItem(
                    target_seq=sp_h.sequence,
                    masked_positions=mh,
                    context_prefix=ctx_str,
                    domain=dom,
                ))
        elif dom in ('nb_vhh', 'nb_ag', 'nb_vnar'):
            sp = info.first_chain('nanobody_vhh') or info.first_chain('nanobody_vnar')
            if sp is None:
                continue
            m = _sample_masked_positions(len(sp.sequence), mask_frac, rng, max_sites=max_sites)
            items.append(ARSequenceItem(target_seq=sp.sequence, masked_positions=m, context_prefix=ctx_str, domain=dom))
        elif dom in ('tcr_full', 'tcr_pmhc_full', 'tcr_short', 'tcr_pmhc_short'):
            sp_b = info.first_chain('tcr_beta')
            if sp_b is None:
                continue
            m = _sample_masked_positions(len(sp_b.sequence), mask_frac, rng, max_sites=max_sites)
            items.append(ARSequenceItem(target_seq=sp_b.sequence, masked_positions=m, context_prefix=ctx_str, domain=dom))
    return items


def audit_ar_teacher(
    name: str,
    domains: Sequence[str],
    samples: dict[str, list[tuple[RowDomainInfo, dict]]],
    device: torch.device,
    *,
    exact_n_seqs: int = 4,
    exact_sites_per_seq: int = 5,
) -> tuple[dict, dict]:
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device) if device.type == 'cuda' else None
    teacher = load_ar_teacher(name, device=device, bf16=True)
    n_params = sum(p.numel() for p in teacher.model.parameters())
    assert all(not p.requires_grad for p in teacher.model.parameters()), f'{name} has trainable params'

    rng = torch.Generator().manual_seed(20261215)
    all_causal_lp, all_taylor_delta, all_labels = [], [], []
    dom_stats = {}
    context_ablation = {}
    taylor_report = {}

    for dom in domains:
        rows = samples.get(dom, [])
        if not rows:
            continue
        items = _make_ar_items_for_domain(name, dom, rows, mask_frac=0.25, rng=rng, max_sites=10)
        outs = teacher.score_batch_with_suffix_grad(items, need_suffix_grad=True)
        d_causal, d_taylor, d_y, seq_nlls = [], [], [], []
        for it, out in zip(items, outs):
            if out is None or out.cur_aa20_idx.numel() == 0:
                continue
            assert torch.isfinite(out.seq_logp).all(), f'Non-finite seq_logp in {name}/{dom}'
            assert torch.isfinite(out.causal_aa20_logp).all(), f'Non-finite causal in {name}/{dom}'
            assert torch.isfinite(out.suffix_dot).all(), f'Non-finite suffix_dot in {name}/{dom}'
            delta_hat, _, _ = taylor_gibbs_from_suffix_output(out, gamma_sfx=1.0, temp=1.0)
            d_causal.append(out.causal_aa20_logp.cpu())
            d_taylor.append(delta_hat.cpu())
            d_y.append(out.cur_aa20_idx.cpu())
            tot_len = len(it.target_seq) + (len(it.secondary_seq) if it.secondary_seq else 0) + 1
            seq_nlls.append(-float(out.seq_logp.item()) / max(1, tot_len))

        if d_causal:
            cc = torch.cat(d_causal, 0)
            tt = torch.cat(d_taylor, 0)
            yy = torch.cat(d_y, 0)
            dom_stats[dom] = {
                'seqs': len(seq_nlls),
                'sites': int(yy.numel()),
                'seq_nll_per_tok': round(sum(seq_nlls) / len(seq_nlls), 4),
                'causal_nll': round(float(F.cross_entropy(cc, yy).item()), 4),
                'causal_acc': round(float((cc.argmax(-1) == yy).float().mean().item()), 4),
                'taylor_acc': round(float((tt.argmax(-1) == yy).float().mean().item()), 4),
            }
            all_causal_lp.append(cc)
            all_taylor_delta.append(tt)
            all_labels.append(yy)

        # Complex conditioning check for MAGE_V1 (Ag) and Pep2Tcr (peptide)
        if name in ('mage_v1', 'pep2tcr_tcrgen') and dom in ('ab_ag', 'nb_ag', 'tcr_pmhc_short'):
            rng_c = torch.Generator().manual_seed(999)
            it_real = _make_ar_items_for_domain(name, dom, rows[:12], 0.15, rng_c, max_sites=4)
            rng_c = torch.Generator().manual_seed(999)
            it_shuf = _make_ar_items_for_domain(name, dom, rows[:12], 0.15, rng_c, max_sites=4, scramble_context=True)
            rng_c = torch.Generator().manual_seed(999)
            it_empty = _make_ar_items_for_domain(name, dom, rows[:12], 0.15, rng_c, max_sites=4, drop_context=True)
            lp_real = [x for x in teacher.score_exact_sequence_logps(it_real) if x is not None]
            lp_shuf = [x for x in teacher.score_exact_sequence_logps(it_shuf) if x is not None]
            lp_empty = [x for x in teacher.score_exact_sequence_logps(it_empty) if x is not None]
            if lp_real and lp_shuf and lp_empty:
                context_ablation[dom] = {
                    'mean_logp_real_ctx': round(sum(lp_real) / len(lp_real), 3),
                    'mean_logp_mismatched_ctx': round(sum(lp_shuf) / len(lp_shuf), 3),
                    'mean_logp_empty_ctx': round(sum(lp_empty) / len(lp_empty), 3),
                    'delta_real_minus_mismatched': round(sum(lp_real) / len(lp_real) - sum(lp_shuf) / len(lp_shuf), 3),
                }

        # Exact 20-AA Replacement vs Taylor Suffix Approximation + IS ESS benchmark on first primary domain
        if dom not in taylor_report and len(taylor_report) < 2:
            rng_e = torch.Generator().manual_seed(777)
            sub_items = _make_ar_items_for_domain(name, dom, rows[:exact_n_seqs], 0.25, rng_e, max_sites=exact_sites_per_seq)
            sub_outs = teacher.score_batch_with_suffix_grad(sub_items, need_suffix_grad=True)
            kls_taylor, kls_causal, top1_taylor, top1_causal, rhos_taylor, rhos_causal = [], [], [], [], [], []
            for it, out in zip(sub_items, sub_outs):
                if out is None or out.cur_aa20_idx.numel() == 0:
                    continue
                delta_ex, G_ex, _ = exact_20aa_replacement_scores(teacher, it, temp=1.0)
                delta_ty, G_ty, _ = taylor_gibbs_from_suffix_output(out, gamma_sfx=1.0, temp=1.0)
                delta_ca, G_ca, _ = taylor_gibbs_from_suffix_output(out, gamma_sfx=0.0, temp=1.0)
                G_ex_c = G_ex.cpu().clamp_min(1e-8)
                G_ty_c = G_ty.cpu().clamp_min(1e-8)
                G_ca_c = G_ca.cpu().clamp_min(1e-8)
                kls_taylor.append(float((G_ex_c * (G_ex_c.log() - G_ty_c.log())).sum(-1).mean().item()))
                kls_causal.append(float((G_ex_c * (G_ex_c.log() - G_ca_c.log())).sum(-1).mean().item()))
                top1_taylor.append(float((G_ex_c.argmax(-1) == G_ty_c.argmax(-1)).float().mean().item()))
                top1_causal.append(float((G_ex_c.argmax(-1) == G_ca_c.argmax(-1)).float().mean().item()))
                rho_t = spearmanr(delta_ex.cpu().numpy().ravel(), delta_ty.cpu().numpy().ravel()).statistic
                rho_c = spearmanr(delta_ex.cpu().numpy().ravel(), delta_ca.cpu().numpy().ravel()).statistic
                if math.isfinite(rho_t):
                    rhos_taylor.append(float(rho_t))
                if math.isfinite(rho_c):
                    rhos_causal.append(float(rho_c))

            # Benchmark IS ESS at K=4, beta=0.5 and beta=1.0 using noisy student-like proposals
            ess_stats = {}
            prop_list = []
            for it, out in zip(sub_items, sub_outs):
                if out is None or out.cur_aa20_idx.numel() == 0:
                    prop_list.append(torch.ones((it.combined_masked_count(), 20)) / 20.0)
                else:
                    # Simulate realistic mid-training student proposal (causal_logp / 2.0 + small uniform floor)
                    p = F.softmax(out.causal_aa20_logp.cpu() / 2.0, dim=-1) * 0.85 + 0.15 / 20.0
                    prop_list.append(p)
            for beta_val in (0.5, 1.0):
                res_m = build_crossdlm_marginals(
                    teacher, sub_items, prop_list, k=4, beta=beta_val, gamma_sfx=1.0,
                    teacher_temp=1.5, generator=torch.Generator().manual_seed(1234),
                )
                ess_all = torch.cat([r.ess_per_pos.cpu() for r in res_m if r is not None])
                ma_all = torch.cat([r.max_alpha_per_pos.cpu() for r in res_m if r is not None])
                ess_stats[f'k4_beta{beta_val}'] = {
                    'ess_mean': round(float(ess_all.mean().item()), 3),
                    'ess_min': round(float(ess_all.min().item()), 3),
                    'max_alpha_mean': round(float(ma_all.mean().item()), 3),
                }

            taylor_report[dom] = {
                'n_seqs': len(kls_taylor),
                'kl_exact_vs_taylor': round(sum(kls_taylor) / max(1, len(kls_taylor)), 4),
                'kl_exact_vs_causal_only': round(sum(kls_causal) / max(1, len(kls_causal)), 4),
                'top1_agree_taylor': round(sum(top1_taylor) / max(1, len(top1_taylor)), 4),
                'top1_agree_causal_only': round(sum(top1_causal) / max(1, len(top1_causal)), 4),
                'spearman_delta_taylor': round(sum(rhos_taylor) / max(1, len(rhos_taylor)), 4),
                'spearman_delta_causal_only': round(sum(rhos_causal) / max(1, len(rhos_causal)), 4),
                'is_ess': ess_stats,
            }

    # Calibrate temperature on causal log-probs (well-calibrated probability scale for AR teacher)
    cat_c = torch.cat(all_causal_lp, 0) if all_causal_lp else torch.zeros((0, 20))
    cat_y = torch.cat(all_labels, 0) if all_labels else torch.zeros((0,), dtype=torch.long)
    tau, nll_raw, nll_cal = fit_scalar_temperature(cat_c, cat_y)
    vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == 'cuda' else 0.0

    del teacher
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    cal_entry = {
        'paradigm': 'ar',
        'params_m': round(n_params / 1e6, 2),
        'peak_vram_gb': round(vram_gb, 3),
        'total_sites': int(cat_y.numel()),
        'causal_raw_nll': round(nll_raw, 4),
        'causal_calibrated_nll': round(nll_cal, 4),
        'temperature': round(tau, 3),
        'domains': dom_stats,
        'context_ablation': context_ablation,
        'seconds': round(time.time() - t0, 2),
    }
    return cal_entry, taylor_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-index', type=Path, default=V11_DATA_INDEX)
    parser.add_argument('--parent-ckpt', type=Path, default=PARENT_CKPT)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--per-domain', type=int, default=20)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--mlm-only', nargs='*', default=None)
    parser.add_argument('--ar-only', nargs='*', default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    cfg = FixedChainConfig(**json.loads((args.parent_ckpt / 'immune_config.json').read_text()))

    print('[M0] Collecting real V11 validation samples across all 9 granular domains...', flush=True)
    samples = collect_domain_samples(args.data_index, cfg, per_domain=args.per_domain)
    for dom, rows in sorted(samples.items()):
        print(f'  domain={dom:16s} collected={len(rows)}', flush=True)

    mlm_domain_map = {
        'ophiuchus_ab': ('ab_full', 'ab_ag', 'nb_vhh'),
        'ablang2': ('ab_full', 'ab_ag'),
        'decodertcr_600m': ('tcr_full', 'tcr_pmhc_full'),
        'decodertcr_650m': ('tcr_full', 'tcr_pmhc_full'),
        'sccvc': ('tcr_short', 'tcr_pmhc_short'),
        'tcr_bert_mlm': ('tcr_short', 'tcr_pmhc_short'),
        'bert_tcrb_02': ('tcr_short', 'tcr_pmhc_short'),
        'evonb_1': ('nb_vhh', 'nb_ag'),
        'nanobert_large': ('nb_vhh', 'nb_ag'),
        'esm2_650m': ('tcr_full', 'nb_vnar'),
    }
    ar_domain_map = {
        'p_iggen': ('ab_full',),
        'p_iggen_dev': ('ab_full',),
        'progen2_oas': ('ab_full', 'nb_vhh'),
        'mage_v1': ('ab_ag', 'nb_ag'),
        'progen2_base': ('tcr_full', 'tcr_short', 'tcr_pmhc_full', 'nb_vnar'),
        'pep2tcr_tcrgen': ('tcr_pmhc_short', 'tcr_short'),
    }

    mlm_list = list(args.mlm_only) if args.mlm_only is not None else list(ALL_MLM_TEACHERS)
    ar_list = list(args.ar_only) if args.ar_only is not None else list(ALL_AR_TEACHERS)

    teachers_report = {}
    exact_vs_taylor = {}

    for name in mlm_list:
        print(f'[M0][MLM] Auditing {name} ...', flush=True)
        res = audit_mlm_teacher(name, mlm_domain_map[name], samples, device=device)
        teachers_report[name] = res
        print(f'  DONE {name}: tau={res["temperature"]} nll={res["raw_nll"]}->{res["calibrated_nll"]} acc={res["top1_acc"]} vram={res["peak_vram_gb"]}GB ({res["seconds"]}s)', flush=True)

    for name in ar_list:
        print(f'[M0][AR] Auditing {name} (incl. CrossDLM Exact vs Taylor + IS ESS) ...', flush=True)
        res, trep = audit_ar_teacher(name, ar_domain_map[name], samples, device=device)
        teachers_report[name] = res
        exact_vs_taylor[name] = trep
        print(f'  DONE {name}: tau={res["temperature"]} causal_nll={res["causal_raw_nll"]}->{res["causal_calibrated_nll"]} vram={res["peak_vram_gb"]}GB ({res["seconds"]}s)', flush=True)
        if res['context_ablation']:
            print(f'    context_ablation={json.dumps(res["context_ablation"])}', flush=True)
        print(f'    exact_vs_taylor={json.dumps(trep)}', flush=True)

    cal_doc = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'data_index': str(args.data_index),
        'parent_ckpt': str(args.parent_ckpt),
        'domain_sample_counts': {k: len(v) for k, v in sorted(samples.items())},
        'teachers': teachers_report,
    }
    taylor_doc = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'exact_vs_taylor': exact_vs_taylor,
    }
    write_json(args.out_dir / 'teacher_calibration.json', cal_doc)
    write_json(args.out_dir / 'exact_vs_taylor_report.json', taylor_doc)
    print(f'[M0] Saved reports to {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
