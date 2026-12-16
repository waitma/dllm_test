"""V14.2 Noise- & Domain-Aware Multi-Teacher Distillation core primitives.

Strictly isolated from frozen V10-V14.2 model/collator/trainer modules.
Implements:
  - Canonical 20-AA alignment between V14Tokenizer (ESM token order) and
    alphabetical `AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'` used by external teachers.
  - Pure discrete absorbing `<mask>` KD view construction (zero continuous noise
    injection; strictly excludes conditioning contexts `antigen`/`peptide`/`mhc`,
    `<eos>` tails, `<pad>`, `<cdr3>`, and `nonbinding` rows).
  - Row-level domain & chain extraction covering all V11 domains:
      `ab_full`, `ab_ag`, `tcr_full`, `tcr_short` (TCR-beta/CDR3),
      `tcr_pmhc_full`, `tcr_pmhc_short`, `nb_vhh`, `nb_ag`, `nb_vnar`.
  - Noise-regime gating (`gate_mlm`, `gate_ar`), AA20 forward-KL distillation,
    frozen parent self-anchor KL, and `ln_f` anti-anisotropy regularization.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from ..data.records import CHAIN_ROLE_TO_ID

AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
ID_TO_CHAIN_ROLE = {v: k for k, v in CHAIN_ROLE_TO_ID.items()}

RECEPTOR_ROLE_NAMES = frozenset({
    'antibody_heavy',
    'antibody_light',
    'tcr_beta',
    'tcr_alpha',
    'nanobody_vhh',
    'nanobody_vnar',
})

CONTEXT_ROLE_NAMES = frozenset({
    'antigen',
    'peptide',
    'mhc',
})

# Default 6-domain distillation sampling weights over V11 (~10.73M train rows).
# In a 5k-step x 512-batch run (2.56M draws), complex=0.06 sees ~0.40x epoch of
# the 382k unique complex rows (zero overfitting) while ensuring every global
# batch contains active Ab-Ag and TCR-pMHC examples for MAGE_V1 and Pep2Tcr.
V142_DISTILL_DOMAIN_WEIGHTS = {
    'ab_full': 0.29,
    'tcr_full': 0.30,
    'nb_vhh': 0.19,
    'tcr_short': 0.15,
    'complex': 0.06,
    'nb_vnar': 0.01,
}


@dataclass(frozen=True)
class V142DistillRecipe:
    """Hyperparameters for V14.2 noise-regime multi-teacher distillation."""

    low_max: float = 0.20
    med_max: float = 0.60
    high_max: float = 0.90
    low_min: float = 0.05
    # Regime draw probabilities (low, medium, high) for the absorbing KD view.
    regime_probs: tuple[float, float, float] = (0.40, 0.50, 0.10)
    # Gating profile across mask_ratio r in [0, 1].
    mlm_med_end_gate: float = 0.20
    mlm_high_gate: float = 0.0
    ar_low_gate: float = 0.0
    ar_high_gate: float = 0.15
    # Loss weights
    lambda_dlm: float = 1.0
    lambda_mlm: float = 0.50
    lambda_ar: float = 0.35
    lambda_anchor: float = 0.20
    lambda_iso: float = 0.05
    iso_tau: float = 0.82
    # M4 / M4.1 / M4.2 / M4.3 Clean-View AM-RADIO / Orthogonal Procrustes RepKD
    lambda_repkd: float = 0.0
    repkd_w_tok: float = 0.35
    repkd_w_chain: float = 0.45
    repkd_w_rel: float = 0.20
    repkd_centered: bool = False
    repkd_projector_mode: str = 'linear'  # 'linear' | 'orthogonal'
    repkd_align_mode: str = 'cos_l1'      # 'cos_l1' | 'procrustes'
    repkd_rel_mode: str = 'gram_mse'      # 'gram_mse' | 'cka' | 'cos_cka'
    # M4.1 / M4.2 Cross-sequence clean receptor anti-collapse guardrail & norm/logit anchor
    lambda_seq_iso: float = 0.0
    seq_iso_tau: float = 0.72
    seq_iso_per_domain: bool = False
    lambda_norm_anchor: float = 0.0
    lambda_clean_anchor: float = 0.0
    # Distillation temperatures & CrossDLM parameters
    kd_temp: float = 1.5
    anchor_temp: float = 1.0
    crossdlm_k: int = 4
    crossdlm_beta: float = 0.5
    crossdlm_gamma_sfx: float = 1.0
    crossdlm_proposal_temp: float = 1.0
    ar_mode: str = 'crossdlm'  # 'crossdlm' | 'causal' | 'none'

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChainSpan:
    """Observed contiguous residue span for one chain in a collated row."""

    role: str
    chain_id: int
    sequence: str
    token_positions: list[int]  # indices into the row's sequence axis
    is_target: bool
    is_eligible: bool


@dataclass
class RowDomainInfo:
    """Structured per-row chain & domain routing metadata extracted from a batch."""

    row_idx: int
    domain: str
    source: str
    has_cdr3_marker: bool
    eligible: bool
    chains_by_role: dict[str, list[ChainSpan]]

    def first_chain(self, role: str) -> ChainSpan | None:
        spans = self.chains_by_role.get(role)
        return spans[0] if spans else None


def student_aa20_token_ids(tokenizer) -> list[int]:
    """Return student vocabulary token IDs aligned strictly to `AMINO_ACIDS` order."""
    if hasattr(tokenizer, 'encode_residues'):
        ids = [int(x) for x in tokenizer.encode_residues(AMINO_ACIDS)]
    else:
        ids = [int(tokenizer.token_to_id[aa]) for aa in AMINO_ACIDS]
    if len(ids) != 20 or len(set(ids)) != 20:
        raise ValueError(f'Invalid AA20 token IDs in student tokenizer: {ids}')
    for aa, tid in zip(AMINO_ACIDS, ids):
        if tokenizer.token(tid) != aa:
            raise ValueError(f'AA20 alignment mismatch: {aa} -> {tid} ({tokenizer.token(tid)})')
    return ids


def is_clean_aa20(seq: str) -> bool:
    return bool(seq) and all(ch in AA_TO_IDX for ch in seq)


def gate_mlm(mask_ratio: torch.Tensor, recipe: V142DistillRecipe) -> torch.Tensor:
    """Noise-regime gate for MLM teachers: 1.0 on low noise, decaying on medium, 0 on high."""
    r = mask_ratio.float()
    low_m = r <= recipe.low_max
    med_m = (r > recipe.low_max) & (r <= recipe.med_max)
    span = max(recipe.med_max - recipe.low_max, 1e-6)
    med_val = 1.0 - (1.0 - recipe.mlm_med_end_gate) * ((r - recipe.low_max) / span).clamp(0.0, 1.0)
    out = torch.full_like(r, float(recipe.mlm_high_gate))
    out = torch.where(med_m, med_val, out)
    out = torch.where(low_m, torch.ones_like(r), out)
    return out


def gate_ar(mask_ratio: torch.Tensor, recipe: V142DistillRecipe) -> torch.Tensor:
    """Noise-regime gate for CrossDLM AR teachers: active primarily on medium noise (20-60%)."""
    r = mask_ratio.float()
    low_m = r <= recipe.low_max
    med_m = (r > recipe.low_max) & (r <= recipe.med_max)
    out = torch.full_like(r, float(recipe.ar_high_gate))
    out = torch.where(med_m, torch.ones_like(r), out)
    out = torch.where(low_m, torch.full_like(r, float(recipe.ar_low_gate)), out)
    return out


def extract_row_chains(
    raw_batch: dict,
    tokenizer,
    sources: Sequence[str] | None = None,
) -> list[RowDomainInfo]:
    """Extract per-row observed chains and canonical domain label from a collated batch.

    Domain labels distinguish full-length vs CDR3/short TCRs directly from observed
    collated layout (`<cdr3>` marker or chain length <= 45) so fragment datasets
    such as `tcrdiff_repertoire_paired` and `tcrdesign_beta_repertoire_clustered`
    always route to short-TCR / TCR-beta teachers, while full-length `ots` and
    `v11_tcr_pmhc_fullchain` route to full-length paired TCR teachers.
    """
    input_ids = raw_batch['input_ids']
    attn_mask = raw_batch['attention_mask'].bool()
    res_mask = raw_batch['residue_mask'].bool() & attn_mask
    role_ids = raw_batch['role_ids']
    chain_ids = raw_batch['chain_ids']
    target_slot = raw_batch['target_slot_mask'].bool()
    eligible_mask = raw_batch['eligible_mask'].bool()
    cdr3_tok_id = int(tokenizer.token_to_id.get('<cdr3>', -1))

    bsz = input_ids.shape[0]
    if sources is not None and len(sources) != bsz:
        raise ValueError(f'sources length {len(sources)} != batch size {bsz}')

    out: list[RowDomainInfo] = []
    for r in range(bsz):
        src = str(sources[r]) if sources is not None else ''
        row_ids = input_ids[r].tolist()
        has_cdr3 = (cdr3_tok_id >= 0) and (cdr3_tok_id in row_ids)
        row_res = res_mask[r]
        row_cids = chain_ids[r]
        row_roles = role_ids[r]
        row_tgt = target_slot[r]
        row_elig = eligible_mask[r]

        chains_by_role: dict[str, list[ChainSpan]] = {}
        any_eligible_receptor = False
        if row_res.any():
            for cid in row_cids[row_res].unique(sorted=True).tolist():
                if cid < 0:
                    continue
                pos = torch.nonzero(row_res & row_cids.eq(cid), as_tuple=False).squeeze(-1).tolist()
                if not pos:
                    continue
                rid = int(row_roles[pos[0]].item())
                role_name = ID_TO_CHAIN_ROLE.get(rid, f'role_{rid}')
                seq = ''.join(tokenizer.token(row_ids[p]) for p in pos)
                is_tgt = bool(row_tgt[pos].all().item())
                is_elig = bool(row_elig[pos].all().item())
                if role_name in RECEPTOR_ROLE_NAMES and is_tgt and is_elig:
                    any_eligible_receptor = True
                span = ChainSpan(
                    role=role_name,
                    chain_id=int(cid),
                    sequence=seq,
                    token_positions=pos,
                    is_target=is_tgt,
                    is_eligible=is_elig,
                )
                chains_by_role.setdefault(role_name, []).append(span)

        has_ag = 'antigen' in chains_by_role
        has_pep_or_mhc = ('peptide' in chains_by_role) or ('mhc' in chains_by_role)
        has_ab = ('antibody_heavy' in chains_by_role) or ('antibody_light' in chains_by_role)
        has_nb = ('nanobody_vhh' in chains_by_role) or ('nanobody_vnar' in chains_by_role)
        has_tcr = ('tcr_beta' in chains_by_role) or ('tcr_alpha' in chains_by_role)

        if has_ab:
            domain = 'ab_ag' if has_ag else 'ab_full'
        elif has_nb:
            if has_ag:
                domain = 'nb_ag'
            elif src == 'vnar_repertoire' or ('nanobody_vnar' in chains_by_role):
                domain = 'nb_vnar'
            else:
                domain = 'nb_vhh'
        elif has_tcr:
            tcr_lens = [
                len(sp.sequence)
                for rname in ('tcr_beta', 'tcr_alpha')
                for sp in chains_by_role.get(rname, [])
            ]
            max_tcr_len = max(tcr_lens) if tcr_lens else 0
            is_short_tcr = has_cdr3 or (max_tcr_len <= 45)
            if has_pep_or_mhc:
                domain = 'tcr_pmhc_short' if is_short_tcr else 'tcr_pmhc_full'
            else:
                domain = 'tcr_short' if is_short_tcr else 'tcr_full'
        else:
            domain = 'other'

        out.append(RowDomainInfo(
            row_idx=r,
            domain=domain,
            source=src,
            has_cdr3_marker=has_cdr3,
            eligible=any_eligible_receptor,
            chains_by_role=chains_by_role,
        ))
    return out


def build_absorbing_kd_view(
    raw_batch: dict,
    tokenizer,
    generator: torch.Generator,
    recipe: V142DistillRecipe | None = None,
    *,
    force_regime: int | None = None,
    force_mask_ratio: float | None = None,
) -> dict:
    """Build a pure discrete absorbing `<mask>` view for external teacher KD.

    Invariants enforced:
      1. Zero continuous noise (`continuous_mask` is all-False).
      2. Only eligible AA20 residues inside receptor `target_slot_mask` can be masked
         for KD (`kd_mask`).
      3. Conditioning chains (`antigen`, `peptide`, `mhc`), `<eos>` terminals/tails,
         `<pad>`, `<cdr3>`, `<sep>`, and `nonbinding` rows are NEVER in `kd_mask`
         and their input residue tokens are NEVER modified.
      4. Explicit relation tokens (`explicit_relation_mask`) are masked just like
         standard V14.2 inference so relation labels never leak into KD logits.
    """
    recipe = recipe or V142DistillRecipe()
    clean_ids = raw_batch['input_ids']
    if clean_ids.device.type != 'cpu':
        raise ValueError('build_absorbing_kd_view expects CPU tensors with a CPU generator')

    aa20_ids = torch.tensor(student_aa20_token_ids(tokenizer), dtype=clean_ids.dtype)
    is_aa20 = torch.isin(clean_ids, aa20_ids)
    eligible_res = (
        raw_batch['residue_mask'].bool()
        & raw_batch['attention_mask'].bool()
        & raw_batch['target_slot_mask'].bool()
        & raw_batch['eligible_mask'].bool()
        & is_aa20
    )

    bsz, seq_len = clean_ids.shape
    regime_probs = torch.tensor(recipe.regime_probs, dtype=torch.float32)
    regime_probs = regime_probs / regime_probs.sum().clamp_min(1e-8)

    if force_regime is not None:
        if force_regime not in (0, 1, 2):
            raise ValueError('force_regime must be 0 (low), 1 (med), or 2 (high)')
        regime_ids = torch.full((bsz,), int(force_regime), dtype=torch.long)
    else:
        regime_ids = torch.multinomial(regime_probs, num_samples=bsz, replacement=True, generator=generator)

    target_ratios = torch.empty((bsz,), dtype=torch.float32)
    u = torch.rand((bsz,), generator=generator)
    if force_mask_ratio is not None:
        target_ratios.fill_(float(force_mask_ratio))
    else:
        for b in range(bsz):
            reg = int(regime_ids[b].item())
            if reg == 0:
                target_ratios[b] = recipe.low_min + (recipe.low_max - recipe.low_min) * u[b]
            elif reg == 1:
                target_ratios[b] = recipe.low_max + (recipe.med_max - recipe.low_max) * u[b]
            else:
                target_ratios[b] = recipe.med_max + (recipe.high_max - recipe.med_max) * u[b]

    draws = torch.rand((bsz, seq_len), generator=generator)
    kd_mask = eligible_res & (draws < target_ratios.unsqueeze(1))

    # Guarantee at least 1 masked AA20 residue on every eligible row (avoid empty rows)
    for b in range(bsz):
        elig_pos = torch.nonzero(eligible_res[b], as_tuple=False).squeeze(-1)
        if elig_pos.numel() == 0:
            continue
        if not kd_mask[b].any():
            pick = int(torch.randint(0, elig_pos.numel(), (), generator=generator).item())
            kd_mask[b, elig_pos[pick]] = True

    rel_mask = raw_batch['explicit_relation_mask'].bool()
    corrupted_ids = clean_ids.masked_fill(kd_mask | rel_mask, tokenizer.mask_token_id)

    elig_counts = eligible_res.sum(dim=1).float()
    actual_ratio = torch.where(
        elig_counts > 0,
        kd_mask.sum(dim=1).float() / elig_counts.clamp_min(1.0),
        torch.zeros_like(elig_counts),
    )

    view = dict(raw_batch)
    view['input_ids'] = corrupted_ids
    view['clean_input_ids'] = clean_ids
    view['kd_mask'] = kd_mask
    view['eligible_aa_mask'] = eligible_res
    view['mask_ratio'] = actual_ratio
    view['target_mask_ratio'] = target_ratios
    view['regime_id'] = regime_ids
    view['continuous_mask'] = torch.zeros_like(kd_mask)
    return view


def aa20_forward_kl_loss(
    student_logits: torch.Tensor,
    target_probs_aa20: torch.Tensor,
    site_mask: torch.Tensor,
    aa20_ids: torch.Tensor,
    row_weights: torch.Tensor | None = None,
    *,
    temp: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Compute forward KL(target || student) restricted strictly to the AA20 slice.

    Args:
        student_logits: `[B, T, V]` full student vocabulary logits.
        target_probs_aa20: `[B, T, 20]` probability distributions (detached) over `AMINO_ACIDS`.
        site_mask: `[B, T]` bool mask selecting valid supervised sites.
        aa20_ids: `[20]` long tensor mapping `AMINO_ACIDS` -> student vocab IDs.
        row_weights: optional `[B]` per-row scalar weights (e.g. noise-regime gate).
        temp: temperature scaling applied to student logits (scaled by `temp**2` per Hinton KD).
    Returns:
        `(loss_scalar, n_active_sites)`. Always connected to `student_logits` graph
        (returns `0.0 * student_logits.sum()` when `n_active_sites == 0`) for DDP safety.
    """
    active = site_mask.bool()
    if row_weights is not None:
        active = active & (row_weights.unsqueeze(1) > 0)

    n_sites = int(active.sum().item())
    if n_sites == 0:
        # Select strictly finite AA20 slice; full student_logits contains -inf on disallowed tokens (-inf * 0 = NaN!)
        return student_logits.index_select(-1, aa20_ids).sum() * 0.0, 0

    stu_aa = student_logits.index_select(-1, aa20_ids).float()
    t = float(temp)
    stu_logp = F.log_softmax(stu_aa / t, dim=-1)

    tgt = target_probs_aa20.detach().float().clamp_min(1e-8)
    tgt = tgt / tgt.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    kl_pos = (tgt * (tgt.log() - stu_logp)).sum(dim=-1)  # [B, T] >= 0

    if row_weights is not None:
        w = row_weights.float().unsqueeze(1).expand_as(kl_pos)
        w_active = torch.where(active, w, torch.zeros_like(w))
        denom = w_active.sum().clamp_min(1e-8)
        loss = (kl_pos * w_active).sum() / denom
    else:
        loss = kl_pos[active].mean()

    return loss * (t * t), n_sites


def self_anchor_kl_loss(
    student_logits: torch.Tensor,
    anchor_logits: torch.Tensor,
    site_mask: torch.Tensor,
    aa20_ids: torch.Tensor,
    *,
    temp: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Forward KL against frozen V14.2 parent logits on AA20 to prevent representation drift."""
    with torch.no_grad():
        anc_aa = anchor_logits.index_select(-1, aa20_ids).float()
        anc_probs = F.softmax(anc_aa / float(temp), dim=-1)
    return aa20_forward_kl_loss(
        student_logits, anc_probs, site_mask, aa20_ids, row_weights=None, temp=temp
    )


def ln_f_isotropy_loss(
    hidden: torch.Tensor,
    residue_mask: torch.Tensor,
    *,
    tau: float = 0.82,
    max_tokens_per_row: int = 64,
) -> torch.Tensor:
    """Anti-anisotropy regularizer penalizing excessive pairwise cosine similarity in `ln_f` hidden states.

    Penalizes `ReLU(cos(h_i, h_j) - tau)^2` across distinct observed residue tokens
    within each sequence to prevent representation cone collapse (protecting
    Nanobody Tm and Antibody HIC linear probe geometry).
    """
    bsz = hidden.shape[0]
    row_losses = []
    for b in range(bsz):
        pos = torch.nonzero(residue_mask[b].bool(), as_tuple=False).squeeze(-1)
        n = int(pos.numel())
        if n < 2:
            continue
        if n > max_tokens_per_row:
            stride = max(1, n // max_tokens_per_row)
            pos = pos[::stride][:max_tokens_per_row]
            n = int(pos.numel())
        h = F.normalize(hidden[b, pos].float(), dim=-1, eps=1e-6)
        sim = h @ h.transpose(0, 1)  # [n, n]
        eye = torch.eye(n, device=sim.device, dtype=torch.bool)
        off_diag = sim.masked_select(~eye)
        excess = F.relu(off_diag - float(tau))
        row_losses.append((excess * excess).mean())
    if not row_losses:
        return hidden.sum() * 0.0
    return torch.stack(row_losses).mean()


def _canonical_iso_domain(domain: str) -> str:
    if domain in ('ab_full', 'ab_ag'):
        return 'ab'
    if domain in ('nb_vhh', 'nb_ag', 'nb_vnar'):
        return 'nb'
    if domain in ('tcr_full', 'tcr_pmhc_full'):
        return 'tcr_full'
    if domain in ('tcr_short', 'tcr_pmhc_short'):
        return 'tcr_short'
    return domain or 'other'


def ln_f_seq_isotropy_loss(
    hidden: torch.Tensor,
    receptor_mask: torch.Tensor,
    *,
    tau_seq: float = 0.72,
    domain_labels: Sequence[str] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Cross-sequence anti-anisotropy guardrail on clean (`t=0`) receptor pooled states.

    Computes per-sequence receptor mean embeddings `z_b = mean_{t in receptor(b)} h_{b,t}`
    and penalizes `ReLU(cos(z_i, z_j) - tau_seq)^2` across distinct sequences `i != j`.
    When `domain_labels` is provided (M4.2), applies the penalty strictly within each
    canonical immune domain group (`ab`, `nb`, `tcr_full`, `tcr_short`) so cross-domain
    and cross-lineage structure is never over-dispersed.
    """
    bsz = hidden.shape[0]
    device = hidden.device
    fp32_ctx = torch.amp.autocast('cuda', enabled=False) if device.type == 'cuda' else nullcontext()
    with fp32_ctx:
        z_list: list[torch.Tensor] = []
        valid_domains: list[str] = []
        for b in range(bsz):
            pos = torch.nonzero(receptor_mask[b].bool(), as_tuple=False).squeeze(-1)
            if pos.numel() == 0:
                continue
            z_list.append(hidden[b].index_select(0, pos).float().mean(dim=0))
            if domain_labels is not None:
                valid_domains.append(_canonical_iso_domain(str(domain_labels[b])))
        if len(z_list) < 2:
            zero = hidden.float().sum() * 0.0
            return zero, dict(
                n_seqs=len(z_list),
                seq_cos_off=0.0,
                dom_cos_off=0.0,
                seq_cos_max=0.0,
                seq_norm=float(z_list[0].detach().norm().item()) if z_list else 0.0,
                seq_mu_over_std=0.0,
            )
        z = torch.stack(z_list, dim=0)  # [N, D]
        z_n = F.normalize(z, dim=-1, eps=1e-6)
        sim = z_n @ z_n.transpose(0, 1)  # [N, N]
        eye = torch.eye(z.shape[0], device=device, dtype=torch.bool)
        off_diag = sim.masked_select(~eye)

        dom_cos_vals: list[float] = []
        if domain_labels is not None:
            groups: dict[str, list[int]] = {}
            for idx, dkey in enumerate(valid_domains):
                groups.setdefault(dkey, []).append(idx)
            group_losses: list[torch.Tensor] = []
            for idxs in groups.values():
                if len(idxs) < 2:
                    continue
                idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
                sub_sim = sim.index_select(0, idx_t).index_select(1, idx_t)
                sub_eye = torch.eye(len(idxs), device=device, dtype=torch.bool)
                sub_off = sub_sim.masked_select(~sub_eye)
                sub_exc = F.relu(sub_off - float(tau_seq))
                group_losses.append((sub_exc * sub_exc).mean())
                dom_cos_vals.append(float(sub_off.detach().mean().item()))
            loss = torch.stack(group_losses).mean() if group_losses else (hidden.float().sum() * 0.0)
        else:
            excess = F.relu(off_diag - float(tau_seq))
            loss = (excess * excess).mean()

        if not torch.isfinite(loss):
            loss = hidden.float().sum() * 0.0
        with torch.no_grad():
            z_det = z.detach()
            z_mu = z_det.mean(dim=0, keepdim=True)
            mu_norm = float(z_mu.norm().item())
            std_norm = float((z_det - z_mu).norm(dim=-1).mean().item())
            seq_cos_off_val = float(off_diag.detach().mean().item())
            diag = dict(
                n_seqs=int(z.shape[0]),
                seq_cos_off=seq_cos_off_val,
                dom_cos_off=float(sum(dom_cos_vals) / len(dom_cos_vals)) if dom_cos_vals else seq_cos_off_val,
                seq_cos_max=float(off_diag.detach().max().item()),
                seq_norm=float(z_det.norm(dim=-1).mean().item()),
                seq_mu_over_std=float(mu_norm / max(std_norm, 1e-8)),
            )
    return loss, diag


def ln_f_norm_anchor_loss(
    student_hidden: torch.Tensor,
    anchor_hidden: torch.Tensor,
    receptor_mask: torch.Tensor,
) -> torch.Tensor:
    """Preserve clean (`t=0`) receptor pooled hidden-state L2 norm against frozen parent anchor.

    Prevents isotropy regularization from shrinking `||ln_f||` (which degrades `lm_head`
    logit sharpness on multi-step CADD sampling); forces isotropy gains to come from
    expanding discriminative variance rather than collapsing representation magnitude.
    """
    bsz = student_hidden.shape[0]
    device = student_hidden.device
    fp32_ctx = torch.amp.autocast('cuda', enabled=False) if device.type == 'cuda' else nullcontext()
    with fp32_ctx:
        s_norms: list[torch.Tensor] = []
        a_norms: list[torch.Tensor] = []
        for b in range(bsz):
            pos = torch.nonzero(receptor_mask[b].bool(), as_tuple=False).squeeze(-1)
            if pos.numel() == 0:
                continue
            zs = student_hidden[b].index_select(0, pos).float().mean(dim=0)
            za = anchor_hidden[b].index_select(0, pos).detach().float().mean(dim=0)
            s_norms.append(zs.norm(p=2))
            a_norms.append(za.norm(p=2))
        if not s_norms:
            return student_hidden.float().sum() * 0.0
        loss = F.smooth_l1_loss(torch.stack(s_norms), torch.stack(a_norms), beta=0.5)
        if not torch.isfinite(loss):
            return student_hidden.float().sum() * 0.0
    return loss


# ---------------------------------------------------------------------------
# M4 / M4.1 Clean-View AM-RADIO Representation Distillation (RepKD)
# ---------------------------------------------------------------------------


def build_clean_repkd_view(raw_batch: dict, tokenizer) -> dict:
    """Build a zero-noise, zero-residue-mask clean forward view matching downstream evaluation.

    Only `explicit_relation_mask` tokens are masked so relation labels never leak,
    while every observed receptor & context residue remains clean (`t = 0`).
    """
    clean_ids = raw_batch['input_ids']
    rel_mask = raw_batch['explicit_relation_mask'].bool()
    inp = clean_ids.masked_fill(rel_mask, tokenizer.mask_token_id)
    view = dict(raw_batch)
    view['input_ids'] = inp
    view['clean_input_ids'] = clean_ids
    view['continuous_mask'] = torch.zeros_like(rel_mask)
    return view


class RepKDProjectorBank(nn.Module):
    """AM-RADIO / Orthogonal Procrustes per-teacher projectors (discarded on checkpoint export).

    - `projector_mode='linear'`: `LayerNorm(d_student) -> Linear(d_student, d_teacher)`.
    - `projector_mode='orthogonal'` (M4.3): exact row-orthonormal Stiefel map `Q`
      (`Q Q^T = I_{d_teacher}`, `matrix_exp` parametrization, zero `LayerNorm` distortion)
      for `d_teacher <= d_student`, making Ridge / linear probes 100% invariant to dropping `Q`
      and transferring ALL principal components (PC 1..5 AND PC 6..50) losslessly to raw `ln_f`.
    """

    def __init__(
        self,
        d_student: int,
        teacher_dims: dict[str, int],
        *,
        projector_mode: str = 'linear',
    ):
        super().__init__()
        self.d_student = int(d_student)
        self.projector_mode = str(projector_mode)
        self.teacher_dims = {str(k): int(v) for k, v in sorted(teacher_dims.items())}
        modules: dict[str, nn.Module] = {}
        for name, dim in self.teacher_dims.items():
            if self.projector_mode == 'orthogonal' and dim <= self.d_student:
                modules[name] = nn.utils.parametrizations.orthogonal(
                    nn.Linear(self.d_student, dim, bias=False),
                    orthogonal_map='matrix_exp',
                )
            elif self.projector_mode in ('linear', 'orthogonal'):
                modules[name] = nn.Sequential(
                    nn.LayerNorm(self.d_student),
                    nn.Linear(self.d_student, dim, bias=True),
                )
            else:
                raise ValueError(f'Unknown projector_mode: {self.projector_mode}')
        self.projectors = nn.ModuleDict(modules)

    def project(self, teacher_name: str, h: torch.Tensor) -> torch.Tensor:
        return self.projectors[teacher_name](h)

    def zero_touch(self) -> torch.Tensor:
        """DDP zero-loss touch ensuring every projector participates in autograd."""
        acc = None
        for p in self.parameters():
            term = p.sum() * 0.0
            acc = term if acc is None else (acc + term)
        return acc if acc is not None else torch.tensor(0.0)


@dataclass
class CleanRepKDTarget:
    """Clean-view teacher hidden targets for one batch row."""

    row_idx: int
    domain: str
    teacher_name: str
    # list of `(student_token_positions, teacher_hidden [L_c, D_t])` for each matched receptor chain
    chains: list[tuple[list[int], torch.Tensor]]


def _cos_smooth_l1(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    p = F.normalize(pred.float(), dim=-1, eps=1e-6)
    t = F.normalize(tgt.detach().float(), dim=-1, eps=1e-6)
    cos_loss = (1.0 - (p * t).sum(dim=-1)).mean()
    l1_loss = F.smooth_l1_loss(p, t, beta=0.1)
    return cos_loss + 0.5 * l1_loss


def _procrustes_cos_mse(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """RMS-normalized Orthogonal Procrustes MSE + directional cosine loss (M4.3).

    Aligns the FULL centered singular value spectrum (PC 1..5 AND PC 6..50+) with linear
    eigenvalue weighting (sigma^2) rather than CKA's sigma^4 top-PC dominance, while a
    paired directional cosine term protects rare/low-norm sequences.
    """
    p = pred.float()
    t = tgt.detach().float()
    rms_p = torch.sqrt((p * p).sum(dim=-1).mean().clamp_min(1e-8))
    rms_t = torch.sqrt((t * t).sum(dim=-1).mean().clamp_min(1e-8))
    l_mse = (((p / rms_p) - (t / rms_t)) ** 2).sum(dim=-1).mean()
    return 0.5 * l_mse + 0.5 * _cos_smooth_l1(p, t)


def _robust_channel_std(x: torch.Tensor, *, min_std: float = 1e-3, rel_floor: float = 0.1) -> torch.Tensor:
    """Compute per-channel std with an adaptive floor so dead channels never amplify noise."""
    std = x.detach().float().std(dim=0, unbiased=False, keepdim=True)
    med = float(std.median().item()) if std.numel() > 0 else 0.0
    floor = max(float(min_std), float(rel_floor) * med)
    return std.clamp_min(floor)


def _center_align_pair(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    *,
    teacher_std: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-center student projection and center+standardize teacher targets (AM-RADIO)."""
    p = pred.float()
    t = tgt.detach().float()
    p = p - p.mean(dim=0, keepdim=True)
    t = t - t.mean(dim=0, keepdim=True)
    if teacher_std is not None:
        t = t / teacher_std
    return p, t


def _linear_cka_loss(zs: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
    """1 - Linear CKA(Z_S, Z_T) on batch-centered raw student and teacher matrices `[N, D]`.

    Scale- and orthogonal-rotation-invariant: directly aligns the unprojected student
    linear kernel `K_S = Z_S Z_S^T` (including singular-value ratios used by Ridge probes)
    to the teacher without any discarded linear projector.
    """
    xs = zs.float()
    xt = zt.detach().float()
    xs = xs - xs.mean(dim=0, keepdim=True)
    xt = xt - xt.mean(dim=0, keepdim=True)
    gs = xs @ xs.transpose(0, 1)
    gt = xt @ xt.transpose(0, 1)
    hsic_st = (gs * gt).sum()
    norm_s = torch.linalg.matrix_norm(gs, ord='fro').clamp_min(1e-6)
    norm_t = torch.linalg.matrix_norm(gt, ord='fro').clamp_min(1e-6)
    cka = (hsic_st / (norm_s * norm_t)).clamp(-1.0, 1.0)
    return 1.0 - cka


def _cos_sphere_cka_loss(zs: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
    """Unit-sphere centered CKA: equalizes sample norms to curb top-1 PC dominance."""
    xs = zs.float()
    xt = zt.detach().float()
    xs = F.normalize(xs - xs.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
    xt = F.normalize(xt - xt.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
    return _linear_cka_loss(xs, xt)


def clean_repkd_loss(
    student_hidden: torch.Tensor,
    targets: Sequence[CleanRepKDTarget],
    projector_bank: RepKDProjectorBank,
    *,
    w_tok: float = 0.35,
    w_chain: float = 0.45,
    w_rel: float = 0.20,
    centered: bool = False,
    align_mode: str = 'cos_l1',
    rel_mode: str = 'gram_mse',
) -> tuple[torch.Tensor, dict]:
    """AM-RADIO clean-view multi-teacher representation distillation + raw-space kernel matching.

    Combines three complementary objectives on clean (`t=0`) receptor hidden states:
      1. Residue-level Cosine + Smooth-L1 through teacher-specific linear projector.
      2. Per-chain (`VH`, `VL`, `VHH`, `TCR-b`, `TCR-a`) AND full-receptor pooled alignment
         through teacher-specific linear projector (matches exact downstream readout).
      3. Raw-space Relational Gram Matrix MSE (`|| Z_S Z_S^T - Z_T Z_T^T ||_F^2`, NO projector!)
         across rows routed to the same teacher, directly aligning the unprojected 1280-d
         student Ridge kernel `K_S` to `Ophiuchus-Ab` (Titer) and `ESM2-650M` (thermo-tm).

    When `centered=True` (M4.1), applies true AM-RADIO batch-mean centering to student
    projections and batch-centering + robust token-level per-channel standardization to
    teacher targets so shared teacher DC offsets and outlier channels cannot induce
    cross-sequence cone collapse.
    """
    zero = student_hidden.float().sum() * 0.0 + projector_bank.zero_touch().to(student_hidden.device)
    if not targets:
        return zero, dict(n_rows=0, n_chains=0, n_rel_groups=0, loss_tok=0.0, loss_chain=0.0, loss_rel=0.0, domains={})

    by_teacher: dict[str, list[CleanRepKDTarget]] = {}
    dom_counts: dict[str, int] = {}
    for item in targets:
        if not item.chains or item.teacher_name not in projector_bank.projectors:
            continue
        by_teacher.setdefault(item.teacher_name, []).append(item)
        dom_counts[item.domain] = dom_counts.get(item.domain, 0) + 1

    if not by_teacher:
        return zero, dict(n_rows=0, n_chains=0, n_rel_groups=0, loss_tok=0.0, loss_chain=0.0, loss_rel=0.0, domains={})

    tok_losses: list[torch.Tensor] = []
    chain_losses: list[torch.Tensor] = []
    rel_losses: list[torch.Tensor] = []
    n_rows = 0
    n_chains = 0
    device = student_hidden.device
    fp32_ctx = torch.amp.autocast('cuda', enabled=False) if device.type == 'cuda' else nullcontext()

    with fp32_ctx:
        for tname, items in by_teacher.items():
            stu_tok_list: list[torch.Tensor] = []
            tgt_tok_list: list[torch.Tensor] = []
            stu_chain_list: list[torch.Tensor] = []
            tgt_chain_list: list[torch.Tensor] = []
            stu_row_raw_list: list[torch.Tensor] = []
            tgt_row_list: list[torch.Tensor] = []

            for item in items:
                row_stu_parts: list[torch.Tensor] = []
                row_tgt_parts: list[torch.Tensor] = []
                for pos_list, t_hid in item.chains:
                    if not pos_list or t_hid.numel() == 0 or len(pos_list) != t_hid.shape[0]:
                        continue
                    if not torch.isfinite(t_hid).all():
                        continue
                    pos_t = torch.tensor(pos_list, dtype=torch.long, device=device)
                    s_hid = student_hidden[item.row_idx].index_select(0, pos_t).float()
                    t_dev = t_hid.to(device=device, dtype=torch.float32)
                    stu_tok_list.append(s_hid)
                    tgt_tok_list.append(t_dev)
                    stu_chain_list.append(s_hid.mean(dim=0))
                    tgt_chain_list.append(t_dev.mean(dim=0))
                    row_stu_parts.append(s_hid)
                    row_tgt_parts.append(t_dev)
                    n_chains += 1
                if row_stu_parts:
                    # Full observed-receptor mean (exact GDPa1 / Specificity / NbBench / TCR readout)
                    s_full = torch.cat(row_stu_parts, dim=0).mean(dim=0)
                    t_full = torch.cat(row_tgt_parts, dim=0).mean(dim=0)
                    stu_row_raw_list.append(s_full)
                    tgt_row_list.append(t_full)
                    if len(row_stu_parts) > 1:
                        # Also explicitly supervise the combined VH+VL / alpha+beta pooled summary
                        stu_chain_list.append(s_full)
                        tgt_chain_list.append(t_full)
                    n_rows += 1

            align_fn = _procrustes_cos_mse if align_mode == 'procrustes' else _cos_smooth_l1
            if align_mode not in ('cos_l1', 'procrustes'):
                raise ValueError(f'Unknown repkd align_mode: {align_mode}')

            tok_std: torch.Tensor | None = None
            if stu_tok_list:
                s_cat = torch.cat(stu_tok_list, dim=0)
                t_cat = torch.cat(tgt_tok_list, dim=0)
                p_cat = projector_bank.project(tname, s_cat)
                if centered and s_cat.shape[0] >= 2:
                    if t_cat.shape[0] >= 16:
                        tok_std = _robust_channel_std(t_cat)
                    p_cat, t_cat = _center_align_pair(p_cat, t_cat, teacher_std=tok_std)
                tok_losses.append(align_fn(p_cat, t_cat))

            if stu_chain_list:
                if (not centered) or len(stu_chain_list) >= 2:
                    sc_cat = torch.stack(stu_chain_list, dim=0)
                    tc_cat = torch.stack(tgt_chain_list, dim=0)
                    pc_cat = projector_bank.project(tname, sc_cat)
                    if centered:
                        pc_cat, tc_cat = _center_align_pair(pc_cat, tc_cat, teacher_std=tok_std)
                    chain_losses.append(align_fn(pc_cat, tc_cat))

            # Raw-space Relational Kernel / Linear CKA / Unit-Sphere CKA alignment (NO projector!)
            min_rel_rows = 3 if (centered or rel_mode in ('cka', 'cos_cka')) else 2
            if len(stu_row_raw_list) >= min_rel_rows:
                zs = torch.stack(stu_row_raw_list, dim=0)  # [N, D_s]
                zt = torch.stack(tgt_row_list, dim=0)      # [N, D_t]
                if rel_mode in ('cka', 'cos_cka'):
                    rel_fn = _cos_sphere_cka_loss if rel_mode == 'cos_cka' else _linear_cka_loss
                    zt_adj = (zt - zt.mean(dim=0, keepdim=True)) / tok_std if (centered and tok_std is not None) else zt
                    row_cka = rel_fn(zs, zt_adj)
                    # For paired-chain domains (Ab VH/VL, TCR b/a), also align per-chain raw CKA!
                    if len(stu_chain_list) > len(stu_row_raw_list) and len(stu_chain_list) >= 4:
                        zsc = torch.stack(stu_chain_list, dim=0)
                        ztc = torch.stack(tgt_chain_list, dim=0)
                        ztc_adj = (ztc - ztc.mean(dim=0, keepdim=True)) / tok_std if (centered and tok_std is not None) else ztc
                        rel_losses.append(0.5 * row_cka + 0.5 * rel_fn(zsc, ztc_adj))
                    else:
                        rel_losses.append(row_cka)
                elif rel_mode == 'gram_mse':
                    if centered or zs.shape[0] >= 4:
                        zs = zs - zs.mean(dim=0, keepdim=True)
                        zt = zt - zt.mean(dim=0, keepdim=True)
                        if centered and tok_std is not None:
                            zt = zt / tok_std
                    zs_n = F.normalize(zs, dim=-1, eps=1e-6)
                    zt_n = F.normalize(zt.detach(), dim=-1, eps=1e-6)
                    gs = zs_n @ zs_n.transpose(0, 1)
                    gt = zt_n @ zt_n.transpose(0, 1)
                    rel_losses.append(F.mse_loss(gs, gt))
                else:
                    raise ValueError(f'Unknown repkd rel_mode: {rel_mode}')

        l_tok = torch.stack(tok_losses).mean() if tok_losses else zero
        l_chain = torch.stack(chain_losses).mean() if chain_losses else zero
        l_rel = torch.stack(rel_losses).mean() if rel_losses else zero

        total = float(w_tok) * l_tok + float(w_chain) * l_chain + float(w_rel) * l_rel + projector_bank.zero_touch().to(device)
        if not torch.isfinite(total):
            total = zero
    diag = dict(
        n_rows=n_rows,
        n_chains=n_chains,
        n_rel_groups=len(rel_losses),
        loss_tok=float(l_tok.detach().item()) if tok_losses else 0.0,
        loss_chain=float(l_chain.detach().item()) if chain_losses else 0.0,
        loss_rel=float(l_rel.detach().item()) if rel_losses else 0.0,
        domains=dom_counts,
    )
    return total, diag
