"""Use with train_full_ab_opd --teacher-target complement or matched to test complementary teacher logits."""
import math

import torch

from scripts.research.fit_bert_onestep_opd_projection import conditional_targets


def auxiliary_mass_credit(extra, cut):
    """Split the removed probability mass evenly among tied supporting teachers."""
    votes = extra.eq(extra.amax(0)) & extra.gt(0)
    return cut[None] * votes / votes.sum(0).clamp_min(1)


def complementary_targets(probs, valid, labels, student_scores, observed):
    """Keep the best teacher as anchor. Let other teachers suppress specific student confusions."""
    base, covered, anchor, ranks, conditioned, available = conditional_targets(
        probs, valid, labels, student_scores, observed, True)
    truth = labels[:, None]
    blocked = torch.zeros_like(student_scores, dtype=torch.bool).scatter_(1, truth, True)
    blocked |= torch.arange(base.size(1), device=base.device)[None, :].eq(observed[:, None])
    distractors = student_scores.masked_fill(blocked, -torch.inf).topk(3, dim=1).indices
    teacher_truth = conditioned.gather(2, truth.expand(len(probs), -1, -1))
    teacher_alt = conditioned.gather(2, distractors.expand(len(probs), -1, -1))
    teacher_margin = teacher_truth.clamp_min(1e-8).log() - teacher_alt.clamp_min(1e-8).log()
    base_truth = base.gather(1, truth)
    base_alt = base.gather(1, distractors)
    base_margin = base_truth.clamp_min(1e-8).log() - base_alt.clamp_min(1e-8).log()
    student_margin = student_scores.gather(1, truth) - student_scores.gather(1, distractors)
    candidates = available & covered[None, :] & anchor.eq(0) & ranks.le(5)
    reliable = candidates[:, :, None] & teacher_margin.gt(0) & teacher_margin.gt(student_margin)
    extra = (teacher_margin - base_margin).clamp(0, math.log(2)).masked_fill(~reliable, 0)
    strongest = extra.amax(0)
    cut = base_alt * (-torch.expm1(-strongest))
    boost = cut.sum(1, keepdim=True)
    mixed = base.scatter_add(1, distractors, -cut).scatter_add(1, truth, boost)
    # Give the control exactly the same truth mass; preserve the anchor's relative odds over alternatives.
    rest = base.scatter(1, truth, 0.)
    matched = rest * (1 - boost / rest.sum(1, keepdim=True).clamp_min(1e-12)).clamp_min(0.)
    matched.scatter_(1, truth, base_truth + boost)
    return mixed, matched, covered, anchor, (extra, cut, base_alt, ranks, available)
