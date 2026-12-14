"""Minimal v1 Multi-Teacher Diffusion On-Policy Distillation (OPD) for V12 Antibody BERT.

Activate pllm, then run unit tests:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B -m pytest \
    /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v12_opd.py -q

Preserves 100% of V12Model ('airgen_mint_v12') architecture, vocabulary, and
parameter names while adding:
  1. Per-teacher scalar temperature calibration (1D convex Newton NLL minimizer)
  2. Paradigm/mask-rate + entropy + KL-outlier dynamic teacher gating
  3. Disagreement-aware PoE <-> MoE adaptive distribution fusion
  4. Closed-form zero-variance AA20 Skew-Reverse KL / Reverse-KL / Forward-KL / JSD / Z-Score KL
  5. K-step stochastic Student BERT diffusion rollout producing State A + State B
  6. Joint OPD + real-data V12 MLM anchor + ln_f anti-anisotropy guardrail
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..data.records import CHAIN_ROLE_TO_ID
from .mlm import selected_loss
from .model import FixedChainConfig
from .region_mlm import AMINO_ACIDS, corrupt as v12_corrupt
from .v12_airgen import INPUT_FEATURES, OPTIONS, SCHEMA as V12_PARENT_SCHEMA, V12Model
from .v12_vesm import SCHEMA as V12_VESM_SCHEMA, compute_complex_scheme_a_mask

SCHEMA = 'immune.fixed_chain.v12_opd_distill.v1'
OBJECTIVE = 'v12_multi_teacher_diffusion_opd_v1'
ACCEPTABLE_PARENT_SCHEMAS = (V12_PARENT_SCHEMA, V12_VESM_SCHEMA, SCHEMA)

AB_RECEPTOR_ROLE_IDS = (
    CHAIN_ROLE_TO_ID['antibody_heavy'],
    CHAIN_ROLE_TO_ID['antibody_light'],
)
VALID_FUSION_MODES = ('poe', 'moe', 'adaptive_poe_moe')
VALID_LOSS_TYPES = ('skew_reverse_kl', 'reverse_kl', 'forward_kl', 'jsd', 'zscore_kl')
VALID_PARADIGMS = ('mlm', 'diffusion', 'ar', 'bfn', 'seq2seq')


@dataclass(frozen=True)
class OPDRecipe:
    """Hyperparameters for Multi-Teacher Diffusion OPD v1."""

    # Calibration & Fusion
    fusion_mode: str = 'adaptive_poe_moe'
    js_threshold: float = 0.25
    beta_entropy: float = 0.5
    gamma_outlier: float = 1.0
    mlm_high_mask_cutoff: float = 0.30

    # OPD Loss
    loss_type: str = 'skew_reverse_kl'
    temperature: float = 1.5
    skew_alpha: float = 0.15
    cdr_weight: float = 2.0

    # Multi-branch Objective Weights
    lambda_opd: float = 1.0
    lambda_mlm: float = 0.4
    lambda_iso: float = 0.05
    iso_tau: float = 0.82
    lambda_llr: float = 0.0
    llr_huber_delta: float = 1.0
    llr_clip: float = 12.0
    lambda_parent_kl: float = 0.0

    # On-Policy Diffusion Rollout
    rollout_steps: int = 3
    rollout_temp: float = 0.9
    mask_ratio_min: float = 0.15
    mask_ratio_max: float = 0.55
    cdr_oversample: float = 2.5
    remask_ratio: float = 0.15
    mutated_remask_weight: float = 3.0
    cdr_remask_weight: float = 2.0

    # LLR-Guided Smart Masking & Rollout Mutation Gating (opt-in; False/None preserves v1)
    smart_mask: bool = False
    conserved_wt_cutoff: float = 0.98
    entropy_mask_alpha: float = 1.0
    span_mask_prob: float = 0.25
    llr_gate_threshold: float | None = None
    cadd_continuous_prob: float = 0.0

    def __post_init__(self):
        if self.fusion_mode not in VALID_FUSION_MODES:
            raise ValueError(f'Unsupported fusion_mode: {self.fusion_mode}')
        if self.loss_type not in VALID_LOSS_TYPES:
            raise ValueError(f'Unsupported loss_type: {self.loss_type}')
        if not 0.0 < self.js_threshold <= 1.0:
            raise ValueError('js_threshold must be in (0, 1]')
        if self.temperature <= 0.0 or not math.isfinite(self.temperature):
            raise ValueError('temperature must be positive finite')
        if not 0.0 < self.skew_alpha < 1.0:
            raise ValueError('skew_alpha must be in (0, 1)')
        if self.rollout_steps < 1:
            raise ValueError('rollout_steps must be >= 1')
        if not (0.0 < self.mask_ratio_min <= self.mask_ratio_max < 1.0):
            raise ValueError('mask_ratio_min/max must satisfy 0 < min <= max < 1')
        if not (0.0 < self.remask_ratio < 1.0):
            raise ValueError('remask_ratio must be in (0, 1)')
        if not (0.0 <= self.cadd_continuous_prob <= 1.0):
            raise ValueError('cadd_continuous_prob must be in [0, 1]')

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))


# ---------------------------------------------------------------------------
# 1. Teacher Calibration (Scale / Shift Alignment)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_teacher_temperature(
    logits_aa20: torch.Tensor,
    targets_aa20: torch.Tensor,
    *,
    min_temp: float = 0.1,
    max_temp: float = 10.0,
    max_iter: int = 30,
) -> float:
    """Fit scalar temperature tau > 0 minimizing masked NLL via 1D convex Newton.

    Let beta = 1 / tau > 0. The NLL f(beta) = mean(logsumexp(beta * z) - beta * z_y)
    is globally convex in beta, so damped Newton converges rapidly without autograd.
    """
    if logits_aa20.ndim != 2 or logits_aa20.shape[-1] != 20:
        raise ValueError(f'Expected [N, 20] logits, got {tuple(logits_aa20.shape)}')
    if targets_aa20.shape != (logits_aa20.shape[0],):
        raise ValueError(f'Expected [{logits_aa20.shape[0]}] targets, got {tuple(targets_aa20.shape)}')
    if logits_aa20.shape[0] == 0:
        return 1.0

    z = logits_aa20.detach().double()
    z = z - z.mean(dim=-1, keepdim=True)
    y = targets_aa20.detach().long()
    z_y = z.gather(-1, y.unsqueeze(-1)).squeeze(-1)

    beta_min = 1.0 / float(max_temp)
    beta_max = 1.0 / float(min_temp)
    beta = 1.0

    def nll(b: float) -> float:
        return float((torch.logsumexp(b * z, dim=-1) - b * z_y).mean().item())

    cur_loss = nll(beta)
    for _ in range(max_iter):
        probs = F.softmax(beta * z, dim=-1)
        ez = (probs * z).sum(dim=-1)
        ez2 = (probs * z.square()).sum(dim=-1)
        grad = float((ez - z_y).mean().item())
        hess = float((ez2 - ez.square()).clamp_min(1e-12).mean().item())
        if abs(grad) < 1e-8:
            break
        step = grad / hess
        cand = max(beta_min, min(beta_max, beta - step))
        # Backtracking line search for guaranteed monotone NLL decrease
        alpha = 1.0
        while alpha >= 1e-4:
            trial = max(beta_min, min(beta_max, beta - alpha * step))
            trial_loss = nll(trial)
            if trial_loss <= cur_loss + 1e-12:
                cand = trial
                cur_loss = trial_loss
                break
            alpha *= 0.5
        if abs(cand - beta) < 1e-8:
            beta = cand
            break
        beta = cand

    return float(1.0 / max(beta, beta_min))


def calibrate_teacher_probs(
    logits_aa20: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Convert raw AA20 teacher logits [..., 20] into calibrated FP32 probabilities."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f'Invalid temperature: {temperature}')
    return F.softmax(logits_aa20.float() / float(temperature), dim=-1)


# ---------------------------------------------------------------------------
# 2. Paradigm/Mask-Rate Prior, Entropy & Outlier Gating, Adaptive PoE <-> MoE
# ---------------------------------------------------------------------------


def paradigm_mask_prior(
    paradigm: str,
    mask_ratio: torch.Tensor | float,
    *,
    state_kind: str = 'state_b',
    mlm_cutoff: float = 0.30,
) -> torch.Tensor:
    """Return prior eligibility weight pi_m(r, state) in [0, 1] per position.

    - 'mlm': strong at low mask rate (State B or r <= mlm_cutoff); decays smoothly above cutoff.
    - 'diffusion' / 'bfn': active across the entire mask-rate range (State A & State B).
    - 'ar' / 'seq2seq': active on State B (complete student rollout + sparse re-mask);
      disabled (0.0) on heavily masked intermediate State A.
    """
    if paradigm not in VALID_PARADIGMS:
        raise ValueError(f'Unknown paradigm: {paradigm}')
    r = torch.as_tensor(mask_ratio, dtype=torch.float32)
    if paradigm in ('diffusion', 'bfn'):
        return torch.ones_like(r)
    if paradigm in ('ar', 'seq2seq'):
        return torch.ones_like(r) if state_kind == 'state_b' else torch.zeros_like(r)
    # paradigm == 'mlm'
    excess = (r - float(mlm_cutoff)).clamp_min(0.0)
    decay = torch.exp(-excess / 0.12)
    return torch.where(r <= float(mlm_cutoff) + 0.20, decay, torch.zeros_like(r))


def compute_teacher_weights(
    probs_stack: torch.Tensor,
    priors: torch.Tensor,
    *,
    beta_entropy: float = 0.5,
    gamma_outlier: float = 1.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute normalized dynamic teacher weights w_m [M, N].

    Args:
        probs_stack: [M, N, 20] calibrated probabilities from M teachers across N sites.
        priors: [M, N] non-negative prior weights (0 disables teacher m at site n).
    """
    if probs_stack.ndim != 3 or probs_stack.shape[-1] != 20:
        raise ValueError(f'Expected probs_stack [M, N, 20], got {tuple(probs_stack.shape)}')
    if priors.shape != probs_stack.shape[:2]:
        raise ValueError(f'Expected priors {tuple(probs_stack.shape[:2])}, got {tuple(priors.shape)}')

    p = probs_stack.float().clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    pri = priors.float().clamp_min(0.0)
    active = pri > 0.0

    # Prior-weighted consensus reference for outlier detection.
    # When >= 3 teachers are active at a site, use leave-one-out consensus q_bar_{-m}
    # so a single extreme outlier cannot dilute its own KL penalty.
    pri_sum = pri.sum(dim=0, keepdim=True).clamp_min(eps)
    weighted_p = pri.unsqueeze(-1) * p  # [M, N, 20]
    total_wp = weighted_p.sum(dim=0, keepdim=True)  # [1, N, 20]
    q_bar_all = (total_wp / pri_sum.unsqueeze(-1)).clamp_min(eps)  # [1, N, 20]

    active_count = active.sum(dim=0, keepdim=True)  # [1, N]
    loo_denom = (pri_sum - pri).clamp_min(eps).unsqueeze(-1)  # [M, N, 1]
    q_bar_loo = ((total_wp - weighted_p) / loo_denom).clamp_min(eps)  # [M, N, 20]
    use_loo = (active_count >= 3).unsqueeze(-1) & active.unsqueeze(-1)
    q_ref = torch.where(use_loo, q_bar_loo, q_bar_all.expand_as(p))
    q_ref = q_ref / q_ref.sum(dim=-1, keepdim=True)

    # Per-teacher entropy H(q_m) and outlier divergence KL(q_m || q_ref)
    entropy = -(p * p.log()).sum(dim=-1)  # [M, N]
    kl_out = (p * (p.log() - q_ref.clamp_min(eps).log())).sum(dim=-1).clamp_min(0.0)  # [M, N]

    log_w = pri.clamp_min(eps).log() - float(beta_entropy) * entropy - float(gamma_outlier) * kl_out
    log_w = log_w.masked_fill(~active, -1e9)
    w = F.softmax(log_w, dim=0)
    any_active = active.any(dim=0, keepdim=True)
    w = torch.where(any_active, w * active.float(), torch.zeros_like(w))
    w_sum = w.sum(dim=0, keepdim=True)
    return torch.where(w_sum > eps, w / w_sum.clamp_min(eps), torch.zeros_like(w))


def fuse_teacher_distributions(
    probs_stack: torch.Tensor,
    weights: torch.Tensor,
    *,
    mode: str = 'adaptive_poe_moe',
    js_threshold: float = 0.25,
    eps: float = 1e-7,
) -> dict[str, torch.Tensor]:
    """Fuse calibrated multi-teacher distributions [M, N, 20] into q_fuse [N, 20].

    - 'poe': geometric consensus q_PoE(a) proportional to prod_m q_m(a)^{w_m}
      (mathematically equivalent to minimizing weighted per-teacher Reverse-KL).
    - 'moe': arithmetic mixture q_MoE(a) = sum_m w_m q_m(a)
      (mathematically equivalent to minimizing weighted per-teacher Forward-KL).
    - 'adaptive_poe_moe': smoothly interpolates PoE -> MoE as normalized teacher
      JS disagreement d_i = JS({q_m}) / log(20) increases (conserved FR -> PoE;
      hypervariable multi-modal CDR-H3 -> MoE).
    """
    if mode not in VALID_FUSION_MODES:
        raise ValueError(f'Unsupported fusion mode: {mode}')
    p = probs_stack.float().clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    w = weights.float()
    w_u = w.unsqueeze(-1)  # [M, N, 1]

    # MoE: linear mixture
    q_moe = (w_u * p).sum(dim=0).clamp_min(eps)
    q_moe = q_moe / q_moe.sum(dim=-1, keepdim=True)

    # PoE: geometric consensus
    log_poe = (w_u * p.log()).sum(dim=0)
    q_poe = F.softmax(log_poe, dim=-1)

    # Normalized Jensen-Shannon disagreement in [0, 1]
    h_moe = -(q_moe * q_moe.clamp_min(eps).log()).sum(dim=-1)
    h_each = -(p * p.log()).sum(dim=-1)
    js_div = (h_moe - (w * h_each).sum(dim=0)).clamp_min(0.0)
    js_norm = (js_div / math.log(20.0)).clamp(0.0, 1.0)

    if mode == 'poe':
        lam_moe = torch.zeros_like(js_norm)
        q_fuse = q_poe
    elif mode == 'moe':
        lam_moe = torch.ones_like(js_norm)
        q_fuse = q_moe
    else:
        lam_moe = (js_norm / float(js_threshold)).clamp(0.0, 1.0)
        q_fuse = (1.0 - lam_moe.unsqueeze(-1)) * q_poe + lam_moe.unsqueeze(-1) * q_moe
        q_fuse = q_fuse / q_fuse.sum(dim=-1, keepdim=True)

    return dict(
        q_fuse=q_fuse,
        q_poe=q_poe,
        q_moe=q_moe,
        js_div=js_div,
        js_norm=js_norm,
        lambda_moe=lam_moe,
    )


# ---------------------------------------------------------------------------
# 3. Closed-Form Zero-Variance AA20 OPD Divergence Losses
# ---------------------------------------------------------------------------


def compute_opd_divergence(
    student_logits_aa20: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    loss_type: str = 'skew_reverse_kl',
    temperature: float = 1.5,
    skew_alpha: float = 0.15,
    position_weights: torch.Tensor | None = None,
    eps: float = 1e-7,
) -> dict[str, torch.Tensor]:
    """Compute exact closed-form AA20 distillation divergence over N masked sites.

    Supports:
      - 'skew_reverse_kl': T^2 * KL(p_T || (1-alpha)*q_T + alpha*p_T)  [default]
      - 'reverse_kl':      T^2 * KL(p_T || q_T)                        [TOPD / PoE]
      - 'forward_kl':      T^2 * KL(q_T || p_T)                        [MoE / SFT-like]
      - 'jsd':             0.5 * T^2 * (KL(p_T||m) + KL(q_T||m))
      - 'zscore_kl':       Sun et al. CVPR 2024 Z-score logit standardization + Reverse-KL
    """
    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(f'Unsupported loss_type: {loss_type}')
    if student_logits_aa20.shape != target_probs.shape or student_logits_aa20.shape[-1] != 20:
        raise ValueError(
            f'Shape mismatch: student {tuple(student_logits_aa20.shape)} vs target {tuple(target_probs.shape)}'
        )
    n_sites = student_logits_aa20.shape[0]
    if n_sites == 0:
        zero = student_logits_aa20.sum() * 0.0
        return dict(loss_sum=zero, weight_sum=zero.detach(), mean_entropy=zero.detach())

    T = float(temperature)
    z_s = student_logits_aa20.float()
    q_raw = target_probs.float().clamp_min(eps)
    q_raw = q_raw / q_raw.sum(dim=-1, keepdim=True)

    if loss_type == 'zscore_kl':
        # Logit Standardization (Sun et al., CVPR 2024) on both student and teacher log-probs
        z_s_std = (z_s - z_s.mean(dim=-1, keepdim=True)) / z_s.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        log_q_raw = q_raw.log()
        z_t_std = (log_q_raw - log_q_raw.mean(dim=-1, keepdim=True)) / log_q_raw.std(
            dim=-1, keepdim=True, unbiased=False
        ).clamp_min(1e-5)
        log_p_T = F.log_softmax(z_s_std / T, dim=-1)
        p_T = log_p_T.exp()
        log_q_T = F.log_softmax(z_t_std / T, dim=-1)
        per_site = (T * T) * (p_T * (log_p_T - log_q_T)).sum(dim=-1)
    else:
        log_p_T = F.log_softmax(z_s / T, dim=-1)
        p_T = log_p_T.exp()
        log_q_T = F.log_softmax(q_raw.log() / T, dim=-1)
        q_T = log_q_T.exp()

        if loss_type == 'reverse_kl':
            per_site = (T * T) * (p_T * (log_p_T - log_q_T)).sum(dim=-1)
        elif loss_type == 'forward_kl':
            per_site = (T * T) * (q_T * (log_q_T - log_p_T)).sum(dim=-1)
        elif loss_type == 'skew_reverse_kl':
            a = float(skew_alpha)
            mix = ((1.0 - a) * q_T + a * p_T).clamp_min(eps)
            per_site = (T * T) * (p_T * (log_p_T - mix.log())).sum(dim=-1)
        elif loss_type == 'jsd':
            mix = (0.5 * q_T + 0.5 * p_T).clamp_min(eps)
            log_mix = mix.log()
            per_site = 0.5 * (T * T) * (
                (p_T * (log_p_T - log_mix)).sum(dim=-1) + (q_T * (log_q_T - log_mix)).sum(dim=-1)
            )
        else:
            raise AssertionError(loss_type)

    per_site = per_site.clamp_min(0.0)
    if position_weights is not None:
        w = position_weights.float().to(per_site.device)
        loss_sum = (per_site * w).sum()
        weight_sum = w.sum().detach()
    else:
        loss_sum = per_site.sum()
        weight_sum = torch.tensor(float(n_sites), device=per_site.device, dtype=torch.float32)

    with torch.no_grad():
        p1 = F.softmax(z_s, dim=-1)
        mean_entropy = -(p1 * p1.clamp_min(eps).log()).sum(dim=-1).mean()

    return dict(loss_sum=loss_sum, weight_sum=weight_sum, mean_entropy=mean_entropy)


def compute_wt_anchored_llr_loss(
    student_logits_aa20: torch.Tensor,
    target_probs: torch.Tensor,
    wt_aa20_idx: torch.Tensor,
    *,
    huber_delta: float = 1.0,
    llr_clip: float = 12.0,
    position_weights: torch.Tensor | None = None,
    eps: float = 1e-7,
) -> dict[str, torch.Tensor]:
    """Wild-Type anchored 20-AA Log-Likelihood Ratio Huber regression.

    Aligns student's full 20-amino-acid mutational fitness landscape
      Delta_s(a) = log p_s(a) - log p_s(wt) = z_s(a) - z_s(wt)
    against the calibrated teacher's
      Delta_t(a) = clamp(log q_t(a) - log q_t(wt), -llr_clip, +llr_clip).

    Recovers fine-grained negative-LLR mutation ranking that Reverse-KL ignores.
    """
    if student_logits_aa20.shape != target_probs.shape or student_logits_aa20.shape[-1] != 20:
        raise ValueError(
            f'Shape mismatch: student {tuple(student_logits_aa20.shape)} vs target {tuple(target_probs.shape)}'
        )
    valid = wt_aa20_idx.ge(0) & wt_aa20_idx.lt(20)
    if not valid.any():
        zero = student_logits_aa20.sum() * 0.0
        return dict(loss_sum=zero, weight_sum=zero.detach())

    z_s = student_logits_aa20[valid].float()
    q_raw = target_probs[valid].float().clamp_min(eps)
    q_raw = q_raw / q_raw.sum(dim=-1, keepdim=True)
    wt = wt_aa20_idx[valid].long().unsqueeze(-1)

    log_p_s = F.log_softmax(z_s, dim=-1)
    delta_s = log_p_s - log_p_s.gather(-1, wt)

    log_q_t = q_raw.log()
    delta_t = (log_q_t - log_q_t.gather(-1, wt)).clamp(-float(llr_clip), float(llr_clip)).detach()

    # Mean across the 20 amino acids per supervised site
    per_site = F.huber_loss(delta_s, delta_t, delta=float(huber_delta), reduction='none').mean(dim=-1)
    if position_weights is not None:
        w = position_weights[valid].float().to(per_site.device)
        loss_sum = (per_site * w).sum()
        weight_sum = w.sum().detach()
    else:
        loss_sum = per_site.sum()
        weight_sum = torch.tensor(float(per_site.numel()), device=per_site.device, dtype=torch.float32)
    return dict(loss_sum=loss_sum, weight_sum=weight_sum)


# ---------------------------------------------------------------------------
# 4. On-Policy Student BERT Diffusion Rollout (State A + State B)
# ---------------------------------------------------------------------------


def _sample_without_replacement(
    weights: torch.Tensor,
    k: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Weighted sampling without replacement (1D positive weights -> k indices)."""
    n = int(weights.numel())
    k = max(0, min(k, n))
    if k == 0:
        return torch.empty((0,), dtype=torch.long, device=weights.device)
    probs = weights.float().clamp_min(1e-8)
    probs = probs / probs.sum()
    return torch.multinomial(probs, num_samples=k, replacement=False, generator=generator)


@torch.no_grad()
def student_diffusion_rollout(
    model: V12Model,
    raw_batch: Mapping[str, torch.Tensor],
    *,
    recipe: OPDRecipe | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Run K-step stochastic confidence-guided unmasking with Student BERT.

    Produces two strictly on-policy supervision states on the same batch:
      - State A (`state_a_input_ids`, `state_a_opd_mask`, `state_a_mask_ratio`):
        Intermediate denoising trace state x^(k) containing early student fills;
        supervise on remaining masked sites (pure TOPD).
      - State B (`state_b_input_ids`, `state_b_opd_mask`, `state_b_mask_ratio`):
        Completed student rollout x_hat re-masked at `remask_ratio` (default 15%),
        prioritizing student-mutated positions and CDR positions so ALL heterogeneous
        teachers (MLM + Diffusion + AR + BFN) score in-distribution.

    Never corrupts special tokens, padding, antigen chains, or reveals explicit
    `<binding>` / `<nonbinding>` relation tokens (always masked).
    """
    rec = recipe or OPDRecipe()
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        tok = model.tokenizer
        mask_id = tok.mask_token_id
        aa20_ids = torch.tensor(tok.encode_residues(AMINO_ACIDS), device=device, dtype=torch.long)

        clean_ids = raw_batch['input_ids'].to(device).clone()
        bsz, seqlen = clean_ids.shape
        attn = raw_batch['attention_mask'].to(device).bool()
        res = raw_batch['residue_mask'].to(device).bool()
        roles = raw_batch['role_ids'].to(device)
        cdrs = raw_batch.get('cdr_region_ids', torch.zeros_like(clean_ids)).to(device)
        rel = raw_batch.get('explicit_relation_mask', torch.zeros_like(clean_ids, dtype=torch.bool)).to(device).bool()

        # Respect Scheme A on complexes so binding-complex CDRs stay protected
        cpu_batch = {k: v.detach().cpu() for k, v in raw_batch.items() if isinstance(v, torch.Tensor)}
        scheme_a = compute_complex_scheme_a_mask(cpu_batch, tok).to(device)
        is_ab = torch.zeros_like(res)
        for rid in AB_RECEPTOR_ROLE_IDS:
            is_ab |= roles.eq(rid)
        eligible = scheme_a & is_ab & attn & res & torch.isin(clean_ids, aa20_ids)

        # Always mask explicit relation tokens during rollout so no label leaks
        cur_ids = clean_ids.masked_fill(rel, mask_id)
        init_mask = torch.zeros((bsz, seqlen), dtype=torch.bool, device=device)

        base_feats = {
            name: val.to(device)
            for name, val in model.feature_args(raw_batch).items()
            if name != 'input_ids'
        }

        # Optional entropy + conservation smart site weights (1 cheap no_grad forward)
        smart_weight_grid = None
        if rec.smart_mask:
            clean_logits, _ = model.denoise(**dict(base_feats, input_ids=cur_ids))
            clean_aa_logits = clean_logits.index_select(-1, aa20_ids).float()
            p_clean = F.softmax(clean_aa_logits, dim=-1)
            ent_clean = -(p_clean * p_clean.clamp_min(1e-7).log()).sum(dim=-1)  # [B, L]
            # Map clean_ids to aa20 index [0..19] for WT confidence lookup
            vocab_to_aa20 = torch.full((tok.vocab_size,), 0, dtype=torch.long, device=device)
            vocab_to_aa20[aa20_ids] = torch.arange(20, dtype=torch.long, device=device)
            wt_idx = vocab_to_aa20[clean_ids.clamp(0, tok.vocab_size - 1)]
            wt_prob = p_clean.gather(-1, wt_idx.unsqueeze(-1)).squeeze(-1)
            smart_weight_grid = (ent_clean + 0.15).pow(float(rec.entropy_mask_alpha))
            ultra_conserved = (wt_prob > float(rec.conserved_wt_cutoff)) & (cdrs == 0)
            smart_weight_grid = torch.where(ultra_conserved, smart_weight_grid * 0.1, smart_weight_grid)

        # Draw CDR-tilted (and optionally entropy-guided) initial masks M_0 with r_0 ~ U[min, max]
        for r_i in range(bsz):
            elig_idx = eligible[r_i].nonzero(as_tuple=False).flatten()
            n_elig = int(elig_idx.numel())
            if n_elig == 0:
                continue
            u = float(torch.rand((), generator=generator, device=device).item())
            ratio = rec.mask_ratio_min + u * (rec.mask_ratio_max - rec.mask_ratio_min)
            n_mask = max(1, min(n_elig, int(round(ratio * n_elig))))
            w = (
                smart_weight_grid[r_i, elig_idx].clone()
                if smart_weight_grid is not None
                else torch.ones((n_elig,), dtype=torch.float32, device=device)
            )
            w = torch.where(cdrs[r_i, elig_idx] > 0, w * float(rec.cdr_oversample), w)
            chosen = elig_idx[_sample_without_replacement(w, n_mask, generator=generator)]
            init_mask[r_i, chosen] = True

        cur_ids = cur_ids.masked_fill(init_mask, mask_id)
        remaining_mask = init_mask.clone()

        k_steps = max(1, int(rec.rollout_steps))
        snap_step = max(1, k_steps // 2) if k_steps > 1 else 1
        state_a_ids = cur_ids.clone()
        state_a_mask = remaining_mask.clone()

        for step in range(1, k_steps + 1):
            feats = dict(base_feats, input_ids=cur_ids)
            logits, _ = model.denoise(**feats)
            aa_logits = logits.index_select(-1, aa20_ids).float()
            probs_roll = F.softmax(aa_logits / float(rec.rollout_temp), dim=-1)
            conf = F.softmax(aa_logits, dim=-1).max(dim=-1).values

            for r_i in range(bsz):
                rem_idx = remaining_mask[r_i].nonzero(as_tuple=False).flatten()
                n_rem = int(rem_idx.numel())
                if n_rem == 0:
                    continue
                steps_left = k_steps - step + 1
                n_unmask = n_rem if steps_left == 1 else max(1, int(math.ceil(n_rem / steps_left)))
                order = torch.argsort(conf[r_i, rem_idx], descending=True)
                pick = rem_idx[order[:n_unmask]]
                sampled_aa = torch.multinomial(
                    probs_roll[r_i, pick], num_samples=1, generator=generator
                ).squeeze(-1)
                cur_ids[r_i, pick] = aa20_ids[sampled_aa]
                remaining_mask[r_i, pick] = False

            if step == snap_step and k_steps > 1:
                state_a_ids = cur_ids.clone()
                state_a_mask = remaining_mask.clone()

        # Terminal completed rollout x_hat
        completed_ids = cur_ids.clone()
        mutated_mask = eligible & completed_ids.ne(clean_ids)

        # Build State B: re-mask `remask_ratio` prioritizing mutated, CDR, and (if smart_mask) high-entropy / local span
        state_b_mask = torch.zeros((bsz, seqlen), dtype=torch.bool, device=device)
        for r_i in range(bsz):
            elig_idx = eligible[r_i].nonzero(as_tuple=False).flatten()
            n_elig = int(elig_idx.numel())
            if n_elig == 0:
                continue
            n_remask = max(1, min(n_elig, int(round(rec.remask_ratio * n_elig))))
            w = (
                smart_weight_grid[r_i, elig_idx].clone()
                if smart_weight_grid is not None
                else torch.ones((n_elig,), dtype=torch.float32, device=device)
            )
            w = torch.where(cdrs[r_i, elig_idx] > 0, w * float(rec.cdr_remask_weight), w)
            w = torch.where(mutated_mask[r_i, elig_idx], w * float(rec.mutated_remask_weight), w)

            picked = torch.zeros((n_elig,), dtype=torch.bool, device=device)
            if rec.smart_mask and rec.span_mask_prob > 0.0 and n_remask >= 3:
                u_span = float(torch.rand((), generator=generator, device=device).item())
                if u_span < float(rec.span_mask_prob):
                    span_len = 2 if float(torch.rand((), generator=generator, device=device).item()) < 0.5 else 3
                    center_local = int(_sample_without_replacement(w, 1, generator=generator).item())
                    start_local = max(0, min(n_elig - span_len, center_local - span_len // 2))
                    # Only take contiguous token positions (never jump across chain boundary)
                    base_tok = int(elig_idx[start_local].item())
                    for off in range(span_len):
                        if int(elig_idx[start_local + off].item()) == base_tok + off:
                            picked[start_local + off] = True
            rem_budget = n_remask - int(picked.sum().item())
            if rem_budget > 0:
                avail_local = (~picked).nonzero(as_tuple=False).flatten()
                if avail_local.numel() > 0:
                    extra = avail_local[
                        _sample_without_replacement(w[avail_local], min(rem_budget, int(avail_local.numel())), generator=generator)
                    ]
                    picked[extra] = True
            state_b_mask[r_i, elig_idx[picked]] = True

        state_b_ids = completed_ids.masked_fill(state_b_mask, mask_id)

        elig_counts = eligible.sum(dim=1).clamp_min(1).float()
        ratio_a = state_a_mask.sum(dim=1).float() / elig_counts
        ratio_b = state_b_mask.sum(dim=1).float() / elig_counts

        return dict(
            eligible_mask=eligible,
            init_mask=init_mask,
            completed_input_ids=completed_ids,
            mutated_mask=mutated_mask,
            state_a_input_ids=state_a_ids,
            state_a_opd_mask=state_a_mask,
            state_a_mask_ratio=ratio_a,
            state_b_input_ids=state_b_ids,
            state_b_opd_mask=state_b_mask,
            state_b_mask_ratio=ratio_b,
        )
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# 5. Anti-Anisotropy Guardrail & V12OPDModel
# ---------------------------------------------------------------------------


def compute_anti_anisotropy_loss(
    hidden: torch.Tensor,
    residue_mask: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    tau: float = 0.82,
) -> torch.Tensor:
    """Sequence-level anti-anisotropy penalty on final hidden states (prevents rank collapse)."""
    rmask = (residue_mask & attention_mask).bool()
    denom = rmask.sum(dim=1, keepdim=True).clamp_min(1).float()
    pooled = (hidden.float() * rmask.unsqueeze(-1).float()).sum(dim=1) / denom
    if pooled.shape[0] <= 1:
        return hidden.sum() * 0.0
    pn = F.normalize(pooled, dim=-1)
    cos_m = pn @ pn.T
    off = ~torch.eye(pn.shape[0], dtype=torch.bool, device=hidden.device)
    return F.relu(cos_m[off] - float(tau)).pow(2).mean()


class V12OPDModel(V12Model):
    """V12Model trained with Multi-Teacher Diffusion OPD + real-data MLM anchor + L_iso."""

    schema = SCHEMA
    objective = OBJECTIVE
    architecture_options = OPTIONS

    def __init__(self, config: FixedChainConfig, opd_recipe: OPDRecipe | None = None):
        super().__init__(config)
        self.opd_recipe = opd_recipe or OPDRecipe()
        self.recipe = self.opd_recipe.to_dict()
        aa_ids = torch.tensor(self.tokenizer.encode_residues(AMINO_ACIDS), dtype=torch.long)
        self.register_buffer('aa20_token_ids', aa_ids, persistent=False)

    @classmethod
    def from_parent(cls, directory: str | Path, opd_recipe: OPDRecipe | None = None) -> 'V12OPDModel':
        """Initialize strictly from V12 BERT checkpoint-82688 or V12VESMModel."""
        from safetensors.torch import load_file
        directory = Path(directory)
        settings = json.loads((directory / 'research_config.json').read_text())
        if settings.get('schema') not in ACCEPTABLE_PARENT_SCHEMAS:
            raise ValueError('Unsupported parent checkpoint schema: ' + str(settings.get('schema')))
        if settings.get('options') != OPTIONS:
            raise ValueError('Parent V12 architecture options differ')
        base = json.loads((directory / 'immune_config.json').read_text())
        if settings.get('base') != base:
            raise ValueError('Parent immune_config.json disagrees with research_config.json')
        model = cls(FixedChainConfig(**base), opd_recipe=opd_recipe)
        if json.loads((directory / 'vocabulary.json').read_text()) != [
            model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)
        ]:
            raise ValueError('Parent V12 vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> 'V12OPDModel':
        from safetensors.torch import load_file
        directory = Path(directory)
        settings = json.loads((directory / 'research_config.json').read_text())
        if (
            settings.get('schema') != SCHEMA
            or settings.get('variant') != OBJECTIVE
            or settings.get('options') != cls.architecture_options
            or settings.get('base') != json.loads((directory / 'immune_config.json').read_text())
        ):
            raise ValueError('Not a matching V12 OPD checkpoint')
        model = cls(FixedChainConfig(**settings['base']), OPDRecipe(**settings['recipe']))
        if json.loads((directory / 'vocabulary.json').read_text()) != [
            model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)
        ]:
            raise ValueError('V12 OPD vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model

    def _denoise_with_ln_f(self, features: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        captured: list[torch.Tensor] = []
        hook = self.backbone.transformer.ln_f.register_forward_hook(
            lambda _m, _inp, out: captured.append(out)
        )
        try:
            logits, _ = self.denoise(**features)
        finally:
            hook.remove()
        if not captured:
            raise RuntimeError('Failed to capture ln_f hidden states')
        return logits, captured[-1]

    def forward(
        self,
        *,
        mlm_batch: Mapping[str, torch.Tensor],
        opd_input_ids: torch.Tensor,
        opd_mask: torch.Tensor,
        teacher_probs: torch.Tensor,
        opd_features: Mapping[str, torch.Tensor] | None = None,
        cdr_region_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run joint Real-MLM anchor + On-Policy Diffusion OPD + Anti-Anisotropy step.

        Args:
            mlm_batch: Corrupted real-sequence batch (from `region_mlm.corrupt`).
            opd_input_ids: [B, L] on-policy masked state (State A or State B).
            opd_mask: [B, L] boolean mask of supervised masked sites.
            teacher_probs: [B, L, 20] fused calibrated AA20 target probabilities.
            opd_features: Optional non-input_ids V12 feature tensors for OPD branch
                (defaults to `mlm_batch`).
            cdr_region_ids: Optional [B, L] IMGT CDR indicator (>0 receives `cdr_weight`).
        """
        rec = self.opd_recipe

        # Branch 1: Real-sequence V12 MLM anchor (+ ln_f capture for L_iso)
        mlm_feats = self.feature_args(mlm_batch)
        logits_mlm, h_mlm = self._denoise_with_ln_f(mlm_feats)
        mlm_loss_sum = selected_loss(logits_mlm, mlm_batch['labels'])
        mlm_selected = mlm_batch['labels'].ne(-100)
        mlm_tokens = mlm_selected.sum()

        # Branch 2: On-Policy Diffusion OPD over masked sites
        feat_src = opd_features if opd_features is not None else mlm_batch
        if 'explicit_relation_mask' in feat_src:
            rel = feat_src['explicit_relation_mask'].bool()
            if opd_input_ids[rel].ne(self.tokenizer.mask_token_id).any():
                raise ValueError('Explicit relation tokens must remain masked in OPD branch')
        opd_feats = {name: (opd_input_ids if name == 'input_ids' else feat_src[name]) for name in INPUT_FEATURES}
        logits_opd, _ = self.denoise(**opd_feats)

        sel_mask = opd_mask.bool()
        sel_logits_aa20 = logits_opd[sel_mask].index_select(-1, self.aa20_token_ids)
        sel_target_probs = teacher_probs[sel_mask]

        pos_w = None
        if cdr_region_ids is not None and sel_mask.any():
            pos_w = torch.where(
                cdr_region_ids[sel_mask] > 0,
                torch.full((int(sel_mask.sum()),), float(rec.cdr_weight), device=logits_opd.device),
                torch.ones((int(sel_mask.sum()),), device=logits_opd.device),
            )

        opd_out = compute_opd_divergence(
            sel_logits_aa20,
            sel_target_probs,
            loss_type=rec.loss_type,
            temperature=rec.temperature,
            skew_alpha=rec.skew_alpha,
            position_weights=pos_w,
        )

        # Branch 3: Anti-anisotropy guardrail on real-sequence final hidden states
        iso_loss = compute_anti_anisotropy_loss(
            h_mlm,
            mlm_batch['residue_mask'],
            mlm_batch['attention_mask'],
            tau=rec.iso_tau,
        )

        mlm_mean = mlm_loss_sum / mlm_tokens.clamp_min(1).float()
        opd_mean = opd_out['loss_sum'] / opd_out['weight_sum'].clamp_min(1.0)
        total_loss = rec.lambda_opd * opd_mean + rec.lambda_mlm * mlm_mean + rec.lambda_iso * iso_loss

        return dict(
            loss=total_loss,
            opd_loss=opd_mean,
            opd_loss_sum=opd_out['loss_sum'],
            opd_weight_sum=opd_out['weight_sum'],
            opd_mean_entropy=opd_out['mean_entropy'],
            mlm_loss=mlm_mean,
            mlm_loss_sum=mlm_loss_sum,
            mlm_tokens=mlm_tokens,
            iso_loss=iso_loss,
        )


def compute_student_opd_step(
    model: nn.Module,
    recipe: OPDRecipe,
    *,
    mlm_batch: Mapping[str, torch.Tensor],
    opd_input_ids: torch.Tensor,
    opd_mask: torch.Tensor,
    teacher_probs: torch.Tensor,
    opd_features: Mapping[str, torch.Tensor] | None = None,
    cdr_region_ids: torch.Tensor | None = None,
    wt_input_ids: torch.Tensor | None = None,
    parent_model: nn.Module | None = None,
    cadd_ref_input_ids: torch.Tensor | None = None,
    cadd_generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Model-agnostic OPD + optional 20-AA WT-anchored LLR + Real-MLM anchor + Parent-KL + ln_f anti-anisotropy."""
    device = opd_input_ids.device
    aa20_ids = torch.tensor(model.tokenizer.encode_residues(AMINO_ACIDS), device=device, dtype=torch.long)

    # Branch 1: Real-sequence MLM anchor (+ capture final ln_f hidden states for L_iso)
    captured: list[torch.Tensor] = []
    hook = model.backbone.transformer['ln_f'].register_forward_hook(
        lambda _m, _inp, out: captured.append(out)
    )
    mlm_feats = model.feature_args(mlm_batch)
    try:
        logits_mlm, _ = model.denoise(**mlm_feats)
    finally:
        hook.remove()
    if not captured:
        raise RuntimeError('Failed to capture ln_f hidden states')
    h_mlm = captured[-1]

    mlm_loss_sum = selected_loss(logits_mlm, mlm_batch['labels'])
    mlm_selected = mlm_batch['labels'].ne(-100)
    mlm_tokens = mlm_selected.sum()

    # Optional Branch 1b: Frozen Parent Reference-Policy KL Anchor on real-sequence masked AA20 sites
    # For CADD diffusion models (cadd_continuous_prob > 0), both student and frozen parent evaluate
    # the exact same noisy continuous latent state on masked target slots, preserving CADD's continuous decoder.
    parent_kl_mean = torch.zeros((), device=device, dtype=torch.float32)
    if recipe.lambda_parent_kl > 0.0 and parent_model is not None:
        aa_sel = mlm_selected & torch.isin(mlm_batch['labels'], aa20_ids)
        if aa_sel.any():
            use_cadd_pkl = (
                recipe.cadd_continuous_prob > 0.0
                and hasattr(model, 'denoise_continuous')
                and hasattr(parent_model, 'denoise_continuous')
                and hasattr(model, 'diffusion_recipe')
                and cadd_ref_input_ids is not None
                and float(torch.rand((), generator=cadd_generator, device=device).item()) < float(recipe.cadd_continuous_prob)
            )
            if use_cadd_pkl:
                with torch.no_grad():
                    wte_ref = parent_model.backbone.transformer['wte']
                    clean_emb = wte_ref(cadd_ref_input_ids.to(device))
                    noise = torch.randn(
                        clean_emb.shape, device=device, dtype=clean_emb.dtype, generator=cadd_generator
                    )
                    valid_slot = mlm_feats['attention_mask'].bool() & mlm_feats['target_slot_mask'].bool()
                    c_mask = mlm_feats['input_ids'].eq(model.tokenizer.mask_token_id) & valid_slot & (~mlm_batch.get('explicit_relation_mask', torch.zeros_like(valid_slot)).bool())
                    t_draw = (0.15 + 0.70 * torch.rand((clean_emb.shape[0], 1, 1), generator=cadd_generator, device=device)).to(clean_emb.dtype)
                    noise_scale = float(getattr(model.diffusion_recipe, 'noise_scale', 1.0))
                    c_state = (1.0 - t_draw) * clean_emb + t_draw * noise_scale * noise
                    parent_logits_cadd = parent_model.denoise_continuous(mlm_feats, c_state, c_mask)
                    p_ref_aa = parent_logits_cadd[aa_sel].index_select(-1, aa20_ids).float()
                    log_q_ref = F.log_softmax(p_ref_aa, dim=-1)
                s_logits_cadd = model.denoise_continuous(mlm_feats, c_state.to(h_mlm.dtype), c_mask)
                s_cur_aa = s_logits_cadd[aa_sel].index_select(-1, aa20_ids).float()
            else:
                with torch.no_grad():
                    parent_logits_mlm, _ = parent_model.denoise(**mlm_feats)
                    p_ref_aa = parent_logits_mlm[aa_sel].index_select(-1, aa20_ids).float()
                    log_q_ref = F.log_softmax(p_ref_aa, dim=-1)
                s_cur_aa = logits_mlm[aa_sel].index_select(-1, aa20_ids).float()
            log_p_cur = F.log_softmax(s_cur_aa, dim=-1)
            p_cur = log_p_cur.exp()
            parent_kl_mean = (p_cur * (log_p_cur - log_q_ref)).sum(dim=-1).clamp_min(0.0).mean()

    # Branch 2: On-Policy Diffusion OPD over masked sites (discrete <mask> matches all teachers' conditioning)
    feat_src = opd_features if opd_features is not None else mlm_batch
    if 'explicit_relation_mask' in feat_src:
        rel = feat_src['explicit_relation_mask'].bool()
        if opd_input_ids[rel].ne(model.tokenizer.mask_token_id).any():
            raise ValueError('Explicit relation tokens must remain masked in OPD branch')
    opd_feats = {
        name: (opd_input_ids if name == 'input_ids' else val)
        for name, val in model.feature_args(feat_src).items()
    }
    logits_opd, _ = model.denoise(**opd_feats)

    sel_mask = opd_mask.bool()
    sel_logits_aa20 = logits_opd[sel_mask].index_select(-1, aa20_ids)
    sel_target_probs = teacher_probs[sel_mask]

    pos_w = None
    if cdr_region_ids is not None and sel_mask.any():
        pos_w = torch.where(
            cdr_region_ids[sel_mask] > 0,
            torch.full((int(sel_mask.sum()),), float(recipe.cdr_weight), device=device),
            torch.ones((int(sel_mask.sum()),), device=device),
        )

    opd_out = compute_opd_divergence(
        sel_logits_aa20,
        sel_target_probs,
        loss_type=recipe.loss_type,
        temperature=recipe.temperature,
        skew_alpha=recipe.skew_alpha,
        position_weights=pos_w,
    )

    # Optional Branch 2b: Wild-Type anchored 20-AA LLR Huber regression (zero extra forwards!)
    llr_mean = torch.zeros((), device=device, dtype=torch.float32)
    if recipe.lambda_llr > 0.0 and wt_input_ids is not None and sel_mask.any():
        vocab_to_aa20 = torch.full((model.tokenizer.vocab_size,), -1, dtype=torch.long, device=device)
        vocab_to_aa20[aa20_ids] = torch.arange(20, dtype=torch.long, device=device)
        sel_wt_idx = vocab_to_aa20[wt_input_ids.to(device)[sel_mask].clamp(0, model.tokenizer.vocab_size - 1)]
        llr_out = compute_wt_anchored_llr_loss(
            sel_logits_aa20,
            sel_target_probs,
            sel_wt_idx,
            huber_delta=recipe.llr_huber_delta,
            llr_clip=recipe.llr_clip,
            position_weights=pos_w,
        )
        llr_mean = llr_out['loss_sum'] / llr_out['weight_sum'].clamp_min(1.0)

    # Branch 3: Anti-anisotropy guardrail on real-sequence final hidden states
    iso_loss = compute_anti_anisotropy_loss(
        h_mlm,
        mlm_batch['residue_mask'],
        mlm_batch['attention_mask'],
        tau=recipe.iso_tau,
    )

    mlm_mean = mlm_loss_sum / mlm_tokens.clamp_min(1).float()
    opd_mean = opd_out['loss_sum'] / opd_out['weight_sum'].clamp_min(1.0)
    total_loss = (
        recipe.lambda_opd * opd_mean
        + recipe.lambda_llr * llr_mean
        + recipe.lambda_mlm * mlm_mean
        + recipe.lambda_parent_kl * parent_kl_mean
        + recipe.lambda_iso * iso_loss
    )

    return dict(
        loss=total_loss,
        opd_loss=opd_mean,
        llr_loss=llr_mean,
        parent_kl_loss=parent_kl_mean,
        opd_loss_sum=opd_out['loss_sum'],
        opd_weight_sum=opd_out['weight_sum'],
        opd_mean_entropy=opd_out['mean_entropy'],
        mlm_loss=mlm_mean,
        mlm_loss_sum=mlm_loss_sum,
        mlm_tokens=mlm_tokens,
        iso_loss=iso_loss,
    )


def prepare_opd_real_anchor_batch(
    raw_batch: Mapping[str, torch.Tensor],
    tokenizer,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Corrupt real sequences using native V12 Region-MLM for the anchor branch."""
    return v12_corrupt(dict(raw_batch), tokenizer, generator)
