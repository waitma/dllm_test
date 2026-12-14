"""Use in pllm with train_full_ab_opd --teacher-target split-six --edit-gate /abs/gate.json.

Distil a binary edit decision and score replacement logits conditional on making an edit.
"""
import json

import torch
from torch.nn import functional as F


def load_gate(path, mode, teacher_names, device):
    key = {'split-student': 'student', 'split-six': 'all'}[mode]
    spec = json.loads(path.read_text())[key]
    expected = ['student'] if key == 'student' else ['student', *teacher_names]
    params = torch.tensor(spec['params'], dtype=torch.float32, device=device)
    if spec['models'] != expected or params.shape != (3 * len(expected) + 1,) or not params.isfinite().all():
        raise ValueError('Invalid calibrated detector or model order')
    return params


def edit_log_odds(logits, observed):
    return logits.masked_fill(observed, -torch.inf).logsumexp(-1) - logits.masked_select(observed)


@torch.no_grad()
def edit_posterior(probs, valid, observed, params):
    copy = (probs * observed).sum(-1)
    alt = probs.masked_fill(observed, 0).amax(-1)
    odds = torch.logit(copy.clamp(1e-6, 1 - 1e-6))
    margin = alt.clamp_min(1e-6).log() - copy.clamp_min(1e-6).log()
    features = torch.stack((odds.masked_fill(~valid, 0), margin.masked_fill(~valid, 0), valid.float()), -1)
    features = features.transpose(0, 1).reshape(copy.size(1), params.numel() - 1)
    with torch.autocast(probs.device.type, enabled=False):
        return (features.float() @ params[:-1] + params[-1]).sigmoid()


def replacement_kl(logits, target, observed_class):
    allowed = torch.arange(logits.size(1), device=logits.device) != observed_class[:, None]
    width = logits.size(1) - 1
    alternatives = logits[allowed].reshape(-1, width)
    q = target[allowed].reshape(-1, width).clamp_min(0)
    q = q / q.sum(-1, keepdim=True).clamp_min(1e-12)
    return F.kl_div(alternatives.log_softmax(-1), q, reduction='sum')
