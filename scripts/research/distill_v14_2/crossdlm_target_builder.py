"""CrossDLM-style Autoregressive Teacher Target Builder for Immune Protein Sequences.

Implements the exact mathematical formulation of CrossDLM (arXiv:2612.03006,
Eqs. 11-16 and Appendix A.5-A.12) specialized to the 20 canonical amino acids:

  1. Exact 20-AA Replacement Scoring (`exact_20aa_replacement_scores`):
     Evaluates exact `log p_AR(z_{i <- v} | ctx)` for all 20 amino acids `v` at
     each masked site `i` (used in M0 validation audits and unit tests).

  2. First-Order Taylor Suffix Approximation (`taylor_suffix_scores_batch`):
     One teacher forward + one backward wrt input token embeddings `e` gives
       Delta_hat_i(v; z) = [log p_AR(v | z^{<i}) - log p_AR(z^i | z^{<i})]
                           + gamma_sfx * g_i(z)^T (e_v - e_{z^i})
     where `g_i(z) = grad_{e_{z^i}} log p_AR(target | ctx)` captures the exact
     suffix sensitivity `sum_{t > i} log p_AR(z^t | z^{<t})`.
     Then `G_hat_i(v; z) = softmax_v(Delta_hat_i / temp)` and
     `log B_i(z) = logsumexp_v(Delta_hat_i / temp)`.

  3. Rao-Blackwellized Importance-Sampled Target Marginals (`build_crossdlm_marginals`):
     Draws K parallel one-step completions `z^{(1)},...,z^{(K)} ~ Q_theta(. | s)`
     from the detached student AA20 head, evaluates Taylor suffix scores on all
     K completions, and combines them with log-space IS weights:
       log w_{ik} = log p_AR(z^{(k)} | ctx) / temp + log B_{ik}
                    - sum_{j in M \\ {i}} log F^j(z^{(k),j} | s)
       alpha_{ik} = softmax_k(beta * log w_{ik})
       pi_hat_i(v | s) = sum_k alpha_{ik} * G_hat_i(v; z^{(k)})
     Also computes live ESS diagnostics (`ess_mean`, `ess_min`, `max_alpha_mean`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import torch
import torch.nn.functional as F

from dllm.pipelines.immune_llada.fixed_chain.v14_2_distill import AA_TO_IDX, AMINO_ACIDS


@dataclass(frozen=True)
class ARSequenceItem:
    """One sequence context submitted to an AR teacher.

    Attributes:
        target_seq: Target amino acid sequence (clean AA20) being scored/completed.
        masked_positions: Sorted 0-based indices into `target_seq` that are masked.
        context_prefix: Optional conditioning prefix (e.g. antigen for MAGE_V1,
            or peptide for Pep2Tcr-TCRGen).
        secondary_seq: Optional paired second target chain (e.g. VL after VH for
            paired antibody AR teachers such as p-IgGen / MAGE_V1).
        secondary_masked_positions: Sorted 0-based masked indices into `secondary_seq`.
        domain: Optional domain tag for diagnostics.
    """

    target_seq: str
    masked_positions: list[int]
    context_prefix: str | None = None
    secondary_seq: str | None = None
    secondary_masked_positions: list[int] | None = None
    domain: str = ''

    def combined_masked_count(self) -> int:
        return len(self.masked_positions) + len(self.secondary_masked_positions or [])


@dataclass
class ARSuffixOutput:
    """Outputs of one teacher forward (+ optional input-embedding backward) for one item.

    All tensors correspond to the flat list of queried target positions
    (first `masked_positions` in `target_seq`, then `secondary_masked_positions` in `secondary_seq`):
      - `seq_logp`: scalar conditional log-prob `log p_AR(target | ctx)` (float32).
      - `causal_aa20_logp`: `[M, 20]` exact causal `log p_AR(v | z^{<i})` at each queried position.
      - `cur_aa20_idx`: `[M]` long tensor of current token AA20 index `0..19` at each position.
      - `suffix_dot`: `[M, 20]` first-order Taylor suffix delta `g_i^T (e_v - e_{z^i})` (zeros if causal-only).
    """

    seq_logp: torch.Tensor
    causal_aa20_logp: torch.Tensor
    cur_aa20_idx: torch.Tensor
    suffix_dot: torch.Tensor


class ARTeacherProtocol(Protocol):
    name: str
    device: torch.device

    def score_batch_with_suffix_grad(
        self,
        items: Sequence[ARSequenceItem],
        *,
        need_suffix_grad: bool = True,
    ) -> list[ARSuffixOutput | None]:
        ...

    def score_exact_sequence_logps(
        self,
        items: Sequence[ARSequenceItem],
    ) -> list[float | None]:
        ...


@dataclass
class CrossDLMMarginalResult:
    """Per-item CrossDLM target marginal over AA20 and IS diagnostics."""

    probs_aa20: torch.Tensor  # [M, 20], detached float32 probability distribution
    ess_per_pos: torch.Tensor  # [M], effective sample size in [1, K]
    max_alpha_per_pos: torch.Tensor  # [M], max IS weight in [1/K, 1]
    unique_completion_frac: float


def _mutate_sequence(seq: str, positions: Sequence[int], aa_indices: Sequence[int]) -> str:
    chars = list(seq)
    for pos, aidx in zip(positions, aa_indices):
        chars[pos] = AMINO_ACIDS[int(aidx)]
    return ''.join(chars)


@torch.no_grad()
def exact_20aa_replacement_scores(
    ar_teacher: ARTeacherProtocol,
    item: ARSequenceItem,
    *,
    temp: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute EXACT 20-AA replacement log-ratios, Gibbs marginals, and log B_i.

    For each masked position `i` in `item`, evaluates all 20 single-site mutations
    `z_{i <- v}` through `ar_teacher.score_exact_sequence_logps` and computes:
      Delta_exact_i(v; z) = log p_AR(z_{i <- v} | ctx) - log p_AR(z | ctx)
      G_exact_i(v; z)     = softmax_v(Delta_exact_i(v; z) / temp)
      log B_exact_i(z)    = logsumexp_v(Delta_exact_i(v; z) / temp)

    Returns:
      `(delta_exact [M, 20], G_exact [M, 20], log_B_exact [M])` on CPU float32.
    """
    m1 = list(item.masked_positions)
    m2 = list(item.secondary_masked_positions or [])
    total_m = len(m1) + len(m2)
    if total_m == 0:
        empty = torch.zeros((0, 20), dtype=torch.float32)
        return empty, empty, torch.zeros((0,), dtype=torch.float32)

    base_scores = ar_teacher.score_exact_sequence_logps([item])
    if base_scores[0] is None:
        raise ValueError(f'AR teacher {ar_teacher.name} failed to score base item')
    base_logp = float(base_scores[0])

    mut_items: list[ARSequenceItem] = []
    for pos in m1:
        for aidx in range(20):
            mut_seq = _mutate_sequence(item.target_seq, [pos], [aidx])
            mut_items.append(ARSequenceItem(
                target_seq=mut_seq,
                masked_positions=[pos],
                context_prefix=item.context_prefix,
                secondary_seq=item.secondary_seq,
                secondary_masked_positions=[],
                domain=item.domain,
            ))
    if item.secondary_seq is not None:
        for pos in m2:
            for aidx in range(20):
                mut_sec = _mutate_sequence(item.secondary_seq, [pos], [aidx])
                mut_items.append(ARSequenceItem(
                    target_seq=item.target_seq,
                    masked_positions=[],
                    context_prefix=item.context_prefix,
                    secondary_seq=mut_sec,
                    secondary_masked_positions=[pos],
                    domain=item.domain,
                ))

    mut_logps = ar_teacher.score_exact_sequence_logps(mut_items)
    if any(x is None for x in mut_logps):
        raise ValueError(f'AR teacher {ar_teacher.name} returned None on mutated item')
    logp_mat = torch.tensor(mut_logps, dtype=torch.float32).view(total_m, 20)
    delta_exact = logp_mat - base_logp
    scaled = delta_exact / float(temp)
    log_B = torch.logsumexp(scaled, dim=-1)
    G_exact = F.softmax(scaled, dim=-1)
    return delta_exact, G_exact, log_B


def taylor_gibbs_from_suffix_output(
    out: ARSuffixOutput,
    *,
    gamma_sfx: float = 1.0,
    temp: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute CrossDLM Eq. (13)-(14) Delta_hat, G_hat, log B from teacher suffix output."""
    m = out.cur_aa20_idx.shape[0]
    if m == 0:
        dev = out.causal_aa20_logp.device
        empty = torch.zeros((0, 20), dtype=torch.float32, device=dev)
        return empty, empty, torch.zeros((0,), dtype=torch.float32, device=dev)

    cur_logp = out.causal_aa20_logp.gather(
        -1, out.cur_aa20_idx.unsqueeze(-1)
    )  # [M, 1]
    causal_delta = out.causal_aa20_logp - cur_logp  # [M, 20], 0 at cur_aa20_idx
    sfx = torch.where(torch.isfinite(out.suffix_dot), out.suffix_dot, torch.zeros_like(out.suffix_dot))
    delta_hat = causal_delta + float(gamma_sfx) * sfx
    # Clamp extreme Taylor outliers for numerical safety on long chains
    delta_hat = delta_hat.clamp(-30.0, 30.0)
    scaled = delta_hat / float(temp)
    log_B = torch.logsumexp(scaled, dim=-1)
    G_hat = F.softmax(scaled, dim=-1)
    return delta_hat, G_hat, log_B


def build_crossdlm_marginals(
    ar_teacher: ARTeacherProtocol,
    items: Sequence[ARSequenceItem],
    student_aa20_probs: Sequence[torch.Tensor],
    *,
    k: int = 4,
    beta: float = 0.5,
    gamma_sfx: float = 1.0,
    teacher_temp: float = 1.0,
    proposal_temp: float = 1.0,
    ar_mode: str = 'crossdlm',
    generator: torch.Generator | None = None,
) -> list[CrossDLMMarginalResult | None]:
    """Build CrossDLM Rao-Blackwellized IS target marginals for a batch of items.

    Args:
        ar_teacher: Frozen AR teacher implementing `ARTeacherProtocol`.
        items: Clean sequence items with `masked_positions` (and optional `secondary_masked_positions`).
        student_aa20_probs: List of `[M_i, 20]` detached student AA20 probability tensors
            at the masked positions (ordered as `masked_positions + secondary_masked_positions`).
        k: Number of parallel one-step completions per sequence (`K >= 1`).
        beta: Importance weight tempering exponent `beta in (0, 1]` (CrossDLM Appendix A.8).
        gamma_sfx: Suffix Taylor gradient weight (`1.0` = full CrossDLM; `0.0` = causal prefix only).
        teacher_temp: Calibrated scalar temperature for the AR teacher.
        proposal_temp: Optional temperature on the student proposal `Q_theta(. | s)`.
        ar_mode: `'crossdlm'` (Taylor suffix + K-sample IS) or `'causal'` (single-pass causal teacher
            on ground-truth/sampled completion, zero suffix grad — useful for ablation).
        generator: Optional CPU torch.Generator for reproducible proposal sampling.
    """
    if len(items) != len(student_aa20_probs):
        raise ValueError('items and student_aa20_probs must have identical length')
    results: list[CrossDLMMarginalResult | None] = [None] * len(items)
    if not items:
        return results

    if ar_mode == 'causal':
        # Single-pass causal ablation: evaluate causal log-probs on 1 sampled completion (or clean seq)
        # without Taylor suffix correction or multi-sample IS.
        outs = ar_teacher.score_batch_with_suffix_grad(items, need_suffix_grad=False)
        for idx, out in enumerate(outs):
            if out is None or out.causal_aa20_logp.shape[0] == 0:
                continue
            probs = F.softmax(out.causal_aa20_logp.float() / float(teacher_temp), dim=-1).detach()
            m = probs.shape[0]
            results[idx] = CrossDLMMarginalResult(
                probs_aa20=probs,
                ess_per_pos=torch.ones((m,), dtype=torch.float32, device=probs.device),
                max_alpha_per_pos=torch.ones((m,), dtype=torch.float32, device=probs.device),
                unique_completion_frac=1.0,
            )
        return results

    if ar_mode != 'crossdlm':
        raise ValueError(f'Unsupported ar_mode: {ar_mode}')
    if k < 1:
        raise ValueError('k must be >= 1')

    # Step 1: Sample K parallel one-step completions per item from detached student head
    flat_comp_items: list[ARSequenceItem] = []
    # Per valid item: (orig_idx, sampled_aa [K, M], log_q_sum_excl [K, M], uniq_frac)
    plan: list[tuple[int, int, torch.Tensor, float]] = []

    for orig_idx, (item, stu_p) in enumerate(zip(items, student_aa20_probs)):
        m1 = item.masked_positions
        m2 = item.secondary_masked_positions or []
        m_tot = len(m1) + len(m2)
        if m_tot == 0 or stu_p.shape != (m_tot, 20):
            continue

        with torch.no_grad():
            p = stu_p.detach().float().cpu().clamp_min(1e-6)
            if abs(float(proposal_temp) - 1.0) > 1e-6:
                p = F.softmax(p.log() / float(proposal_temp), dim=-1).clamp_min(1e-6)
            p = p / p.sum(dim=-1, keepdim=True)
            log_p = p.log()  # [M, 20]

            # Sample K independent completions per position -> [M, K] -> transpose to [K, M]
            sampled = torch.multinomial(p, num_samples=k, replacement=True, generator=generator).t()  # [K, M]
            # log F^j(z^{(k),j} | s) -> [K, M]
            log_f = log_p.unsqueeze(0).expand(k, m_tot, 20).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
            # Exclude position i from proposal denominator: sum_{j != i} log F^j
            total_log_f = log_f.sum(dim=-1, keepdim=True)  # [K, 1]
            log_q_excl_i = total_log_f - log_f  # [K, M]

            uniq_keys = {tuple(sampled[c].tolist()) for c in range(k)}
            uniq_frac = len(uniq_keys) / float(k)

            start_flat = len(flat_comp_items)
            for c in range(k):
                a_list = sampled[c].tolist()
                new_t1 = _mutate_sequence(item.target_seq, m1, a_list[:len(m1)])
                new_t2 = (
                    _mutate_sequence(item.secondary_seq, m2, a_list[len(m1):])
                    if item.secondary_seq is not None else None
                )
                flat_comp_items.append(ARSequenceItem(
                    target_seq=new_t1,
                    masked_positions=m1,
                    context_prefix=item.context_prefix,
                    secondary_seq=new_t2,
                    secondary_masked_positions=m2 if item.secondary_seq is not None else None,
                    domain=item.domain,
                ))
            plan.append((orig_idx, start_flat, log_q_excl_i, uniq_frac))

    if not flat_comp_items:
        return results

    # Step 2: Score all B * K completions in batched teacher forward + input-emb backward
    flat_outs = ar_teacher.score_batch_with_suffix_grad(
        flat_comp_items, need_suffix_grad=(abs(float(gamma_sfx)) > 1e-8)
    )

    # Step 3: Rao-Blackwellized log-space IS aggregation per item (CrossDLM Eqs. 15-16 & App. A.8/A.10)
    t_scale = float(teacher_temp)
    b_scale = float(beta)
    for orig_idx, start_flat, log_q_excl_i, uniq_frac in plan:
        sub_outs = flat_outs[start_flat:start_flat + k]
        if any(o is None for o in sub_outs):
            continue

        G_list = []
        log_w_list = []
        dev = sub_outs[0].causal_aa20_logp.device
        log_q_dev = log_q_excl_i.to(dev)  # [K, M]

        for c, out in enumerate(sub_outs):
            _, G_hat, log_B = taylor_gibbs_from_suffix_output(
                out, gamma_sfx=gamma_sfx, temp=t_scale
            )
            # log w_{ik} = log p_AR(z^{(k)} | ctx) / tau + log B_{ik} - sum_{j != i} log F^j(z^{(k),j} | s)
            log_w_c = (out.seq_logp.float() / t_scale) + log_B - log_q_dev[c]  # [M]
            G_list.append(G_hat)  # [M, 20]
            log_w_list.append(log_w_c)

        G_stack = torch.stack(G_list, dim=0)  # [K, M, 20]
        log_w = torch.stack(log_w_list, dim=0)  # [K, M]

        # Tempered IS weights alpha_{ik} = softmax_k(beta * log w_{ik})
        if not torch.isfinite(log_w).all() or not torch.isfinite(G_stack).all():
            continue
        alpha = F.softmax(b_scale * log_w, dim=0)  # [K, M]
        pi_hat = (alpha.unsqueeze(-1) * G_stack).sum(dim=0)  # [M, 20]
        pi_hat = pi_hat / pi_hat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        if not torch.isfinite(pi_hat).all():
            continue

        ess = 1.0 / (alpha * alpha).sum(dim=0).clamp_min(1e-8)  # [M] in [1, K]
        max_alpha = alpha.max(dim=0).values  # [M]

        results[orig_idx] = CrossDLMMarginalResult(
            probs_aa20=pi_hat.detach(),
            ess_per_pos=ess.detach(),
            max_alpha_per_pos=max_alpha.detach(),
            unique_completion_frac=uniq_frac,
        )

    return results
