"""Minimal v1 Multi-Teacher Diffusion OPD unified teacher scorer & end-to-end smoke demo.

Activate pllm, then run the self-contained smoke demo (CPU or GPU):
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/ab_opd_v1_demo.py --smoke-test

Shows how three heterogeneous teacher families plug into the exact same bidirectional
AA20 probability interface for `V12OPDModel`:
  1. BERT / MLM teachers (CurrAb, BALM-paired, IgBert, AntiBERTa2, AbLang2)
  2. Discrete Diffusion teachers (Ophiuchus-Ab, DPLM-650M)
  3. Autoregressive teachers (p-IgGen, ProGen2-OAS, FAbCon) via exact KV-cache
     prefix-reuse Bayesian bidirectional marginal q_AR(a | x_{-i}), plus an optional
     group-normalized sequence-level advantage helper for zero-suffix global OPD.
"""
from __future__ import annotations

import argparse
import json
from typing import Sequence

import torch
from torch.nn import functional as F

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.region_mlm import AMINO_ACIDS
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator
from dllm.pipelines.immune_llada.fixed_chain.v12_opd import (
    OPDRecipe,
    V12OPDModel,
    calibrate_teacher_probs,
    compute_teacher_weights,
    fit_teacher_temperature,
    fuse_teacher_distributions,
    paradigm_mask_prior,
    prepare_opd_real_anchor_batch,
    student_diffusion_rollout,
)


# ---------------------------------------------------------------------------
# Autoregressive Teacher -> Exact Bidirectional AA20 Marginal (KV-Cache Reuse)
# ---------------------------------------------------------------------------


def _slice_and_repeat_past_key_values(past_key_values, prefix_len: int, repeats: int):
    """Slice HF Cache (DynamicCache in transformers 4.4x/4.5x) to [:prefix_len] and repeat."""
    if past_key_values is None:
        return None
    if hasattr(past_key_values, 'to_legacy_cache'):
        from transformers.cache_utils import DynamicCache
        legacy = past_key_values.to_legacy_cache()
        rep_legacy = tuple(
            tuple(tensor[:, :, :prefix_len, :].repeat(repeats, 1, 1, 1) for tensor in layer)
            for layer in legacy
        )
        return DynamicCache.from_legacy_cache(rep_legacy)
    if hasattr(past_key_values, 'layers'):
        from transformers.cache_utils import DynamicCache
        out = DynamicCache()
        for layer_idx, layer in enumerate(past_key_values.layers):
            out.update(
                layer.keys[:, :, :prefix_len, :].repeat(repeats, 1, 1, 1),
                layer.values[:, :, :prefix_len, :].repeat(repeats, 1, 1, 1),
                layer_idx,
            )
        return out
    return tuple(
        tuple(tensor[:, :, :prefix_len, :].repeat(repeats, 1, 1, 1) for tensor in layer)
        for layer in past_key_values
    )


def _repeat_past_key_values(past_key_values, repeats: int):
    """Expand HF Cache (DynamicCache in transformers 4.4x/4.5x) or legacy tuple cache."""
    if past_key_values is None:
        return None
    if hasattr(past_key_values, 'to_legacy_cache'):
        from transformers.cache_utils import DynamicCache
        legacy = past_key_values.to_legacy_cache()
        rep_legacy = tuple(
            tuple(tensor.repeat(repeats, 1, 1, 1) for tensor in layer)
            for layer in legacy
        )
        return DynamicCache.from_legacy_cache(rep_legacy)
    if hasattr(past_key_values, 'layers'):
        from transformers.cache_utils import DynamicCache
        out = DynamicCache()
        for layer_idx, layer in enumerate(past_key_values.layers):
            out.update(
                layer.keys.repeat(repeats, 1, 1, 1),
                layer.values.repeat(repeats, 1, 1, 1),
                layer_idx,
            )
        return out
    return tuple(
        tuple(tensor.repeat(repeats, 1, 1, 1) for tensor in layer)
        for layer in past_key_values
    )


@torch.no_grad()
def score_ar_exact_bidirectional_marginal(
    causal_lm: torch.nn.Module,
    full_ids: torch.Tensor,
    target_positions: Sequence[int],
    aa20_token_ids: torch.Tensor,
    *,
    use_kv_cache: bool = True,
) -> torch.Tensor:
    """Compute exact Bayesian bidirectional log-posterior scores [len(target_positions), 20].

    For each position i in a completed rollout sequence x_hat = (x_0, ..., x_{L-1}):
      log q_AR(x_hat^(i <- a)) = const(a) + log q_AR(a | x_{<i})
                                 + sum_{t=i+1}^{L-1} log q_AR(x_t | x_{<i}, a, x_{i+1:t})
    Taking softmax over the 20 amino acids yields the exact bidirectional conditional
    q_AR(a | x_hat_{-i}) without causal left-only bias!

    When `use_kv_cache=True`, the full sequence is encoded ONCE to build the shared causal
    KV cache; for each target position i, the prefix KV slice [:i] is reused across all 20
    amino-acid suffix branches in a single batch=20 forward pass.
    """
    if full_ids.ndim != 1:
        raise ValueError(f'Expected 1D token sequence [L], got {tuple(full_ids.shape)}')
    device = full_ids.device
    seqlen = int(full_ids.shape[0])
    aa20 = aa20_token_ids.to(device=device, dtype=torch.long)
    out_scores = torch.empty((len(target_positions), 20), device=device, dtype=torch.float32)
    if not target_positions:
        return out_scores

    full_logp = None
    full_past = None
    if use_kv_cache:
        full_out = causal_lm(input_ids=full_ids.unsqueeze(0), use_cache=True)
        full_logp = F.log_softmax(full_out.logits[0].float(), dim=-1)
        full_past = full_out.past_key_values

    for out_idx, pos in enumerate(target_positions):
        pos = int(pos)
        if not (1 <= pos < seqlen):
            raise ValueError(f'Position {pos} must satisfy 1 <= pos < {seqlen} (needs >=1 prefix token)')

        if not use_kv_cache:
            # Brute-force reference path: 20 full-sequence forward passes
            batch_ids = full_ids.unsqueeze(0).repeat(20, 1)
            batch_ids[:, pos] = aa20
            logits = causal_lm(input_ids=batch_ids).logits.float()  # [20, L, V]
            logp = F.log_softmax(logits[:, :-1, :], dim=-1)
            tok_ll = logp.gather(-1, batch_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            out_scores[out_idx] = tok_ll.sum(dim=-1)
            continue

        # Fast exact KV-cache prefix reuse (1 shared full-sequence prefix pass per sequence):
        pos_logp = full_logp[pos - 1].index_select(0, aa20)  # [20]

        if pos == seqlen - 1:
            out_scores[out_idx] = pos_logp
            continue

        # Run 20 suffix branches [a, x_{pos+1}, ..., x_{L-1}] reusing prefix KV slice [:pos]
        suffix_tail = full_ids[pos + 1:].unsqueeze(0).repeat(20, 1)  # [20, L-pos-1]
        suffix_in = torch.cat([aa20.unsqueeze(1), suffix_tail], dim=1)  # [20, L-pos]
        past_rep = _slice_and_repeat_past_key_values(full_past, pos, 20)
        suf_out = causal_lm(input_ids=suffix_in, past_key_values=past_rep, use_cache=False)
        suf_logp = F.log_softmax(suf_out.logits[:, :-1, :].float(), dim=-1)  # [20, L-pos-1, V]
        suf_ll = suf_logp.gather(-1, suffix_tail.unsqueeze(-1)).squeeze(-1).sum(dim=-1)  # [20]
        out_scores[out_idx] = pos_logp + suf_ll

    return out_scores


# ---------------------------------------------------------------------------
# Optional Sequence-Level Group-Normalized Advantage (Zero-Suffix AR / Black-Box OPD)
# ---------------------------------------------------------------------------


def compute_group_normalized_advantages(
    scores_by_teacher: dict[str, torch.Tensor],
    teacher_weights: dict[str, float] | None = None,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Standardize [B, G] sequence scores within each G-rollout group per teacher.

    Completely removes cross-teacher scale/offset/length differences so AR, Diffusion,
    MLM pseudo-LL, or biophysical scorers can combine linearly into one trajectory advantage.
    """
    if not scores_by_teacher:
        raise ValueError('scores_by_teacher must be non-empty')
    total = None
    w_sum = 0.0
    for name, s in scores_by_teacher.items():
        w = 1.0 if teacher_weights is None else float(teacher_weights.get(name, 1.0))
        if w <= 0.0:
            continue
        sf = s.float()
        mean = sf.mean(dim=-1, keepdim=True)
        std = sf.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)
        z = (sf - mean) / std
        total = w * z if total is None else total + w * z
        w_sum += w
    if total is None or w_sum <= 0.0:
        raise ValueError('No active teachers with positive weight')
    return total / w_sum


# ---------------------------------------------------------------------------
# Self-Contained End-to-End Minimal v1 Smoke Demo
# ---------------------------------------------------------------------------


def run_smoke_demo(device_str: str = 'cpu') -> dict:
    device = torch.device(device_str)
    torch.manual_seed(42)

    cfg = FixedChainConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        mlp_hidden_size=256,
        max_length=256,
        first_chain_capacity=64,
        second_chain_capacity=64,
        full_capacity=130,
    )
    recipe = OPDRecipe(
        fusion_mode='adaptive_poe_moe',
        loss_type='skew_reverse_kl',
        temperature=1.5,
        skew_alpha=0.15,
        rollout_steps=3,
    )
    student = V12OPDModel(cfg, opd_recipe=recipe).to(device)
    collator = V12Collator(cfg)

    def _ab_chain(role: str, seed_shift: int = 0) -> BioSeqChain:
        parts = dict(
            FR1='EVQLVESGG',
            CDR1='GFTFSSYA' if seed_shift == 0 else 'GFTFSDYW',
            FR2='MSWVRQAP',
            CDR2='ISGSGGST' if seed_shift == 0 else 'INPNSGGT',
            FR3='YYADSVKGRF',
            CDR3='AKSYGAFDY' if seed_shift == 0 else 'ARDRGGYMDV',
            FR4='WGQGTLV',
        )
        return BioSeqChain(''.join(parts.values()), role, regions=parts)

    records = [
        BioSeqRecord([_ab_chain('antibody_heavy', 0), _ab_chain('antibody_light', 0)], 'antibody', 'oas'),
        BioSeqRecord([_ab_chain('antibody_heavy', 1), _ab_chain('antibody_light', 1)], 'antibody', 'oas'),
    ]
    raw_batch = collator(records)
    gen = torch.Generator(device=device).manual_seed(2026)

    # 1. On-Policy Diffusion Rollout (State A + State B)
    rollout = student_diffusion_rollout(student, raw_batch, recipe=recipe, generator=gen)

    # 2. Simulate 3 heterogeneous teachers (MLM, Diffusion, AR-bidir) with mismatched scales
    mask_b = rollout['state_b_opd_mask']
    n_sites = int(mask_b.sum().item())
    g_t = torch.Generator(device=device).manual_seed(7)
    base_signal = torch.randn((n_sites, 20), generator=g_t, device=device)
    raw_teacher_logits = {
        'mlm_ablang2': (base_signal * 3.5 + 0.4 * torch.randn((n_sites, 20), generator=g_t, device=device), 'mlm'),
        'diff_ophiuchus': (base_signal * 0.8 + 0.3 * torch.randn((n_sites, 20), generator=g_t, device=device), 'diffusion'),
        'ar_piggen_bidir': (base_signal * 1.9 + 0.5 * torch.randn((n_sites, 20), generator=g_t, device=device), 'ar'),
    }

    # 3. Calibrate temperature tau_m per teacher on pseudo-targets (demo validation fit)
    val_targets = base_signal.argmax(dim=-1)
    cal_probs = []
    priors = []
    taus = {}
    site_ratios = rollout['state_b_mask_ratio'].unsqueeze(1).expand_as(mask_b)[mask_b]
    for name, (logits_t, paradigm) in raw_teacher_logits.items():
        tau = fit_teacher_temperature(logits_t, val_targets)
        taus[name] = round(tau, 4)
        cal_probs.append(calibrate_teacher_probs(logits_t, tau))
        priors.append(paradigm_mask_prior(paradigm, site_ratios, state_kind='state_b'))

    probs_stack = torch.stack(cal_probs, dim=0)  # [3, N, 20]
    priors_stack = torch.stack(priors, dim=0)    # [3, N]

    # 4. Dynamic gating + Disagreement-aware PoE <-> MoE fusion
    weights = compute_teacher_weights(
        probs_stack, priors_stack, beta_entropy=recipe.beta_entropy, gamma_outlier=recipe.gamma_outlier
    )
    fused = fuse_teacher_distributions(
        probs_stack, weights, mode=recipe.fusion_mode, js_threshold=recipe.js_threshold
    )

    # Scatter fused probabilities back into [B, L, 20]
    bsz, seqlen = mask_b.shape
    teacher_probs_grid = torch.full((bsz, seqlen, 20), 1.0 / 20.0, device=device, dtype=torch.float32)
    teacher_probs_grid[mask_b] = fused['q_fuse']

    # 5. Real-data MLM anchor + Joint Student OPD update
    mlm_batch = prepare_opd_real_anchor_batch(raw_batch, student.tokenizer, torch.Generator().manual_seed(99))
    mlm_batch_dev = {k: v.to(device) for k, v in mlm_batch.items()}

    opt = torch.optim.AdamW(student.parameters(), lr=2e-5)
    opt.zero_grad(set_to_none=True)
    out = student(
        mlm_batch=mlm_batch_dev,
        opd_input_ids=rollout['state_b_input_ids'],
        opd_mask=mask_b,
        teacher_probs=teacher_probs_grid,
        cdr_region_ids=mlm_batch_dev.get('cdr_region_ids'),
    )
    out['loss'].backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item())
    opt.step()

    return dict(
        status='passed',
        device=str(device),
        state_a_masked=int(rollout['state_a_opd_mask'].sum().item()),
        state_b_masked=n_sites,
        mutated_by_rollout=int(rollout['mutated_mask'].sum().item()),
        calibrated_taus=taus,
        mean_js_norm=round(float(fused['js_norm'].mean().item()), 4),
        mean_lambda_moe=round(float(fused['lambda_moe'].mean().item()), 4),
        total_loss=round(float(out['loss'].item()), 4),
        opd_loss=round(float(out['opd_loss'].item()), 4),
        mlm_loss=round(float(out['mlm_loss'].item()), 4),
        iso_loss=round(float(out['iso_loss'].item()), 6),
        grad_norm=round(grad_norm, 4),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.smoke_test:
        print(json.dumps(run_smoke_demo(args.device), indent=2))
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
