"""Fit one BERT output-projection update in pllm: python -m scripts.research.fit_bert_onestep_opd_projection --out-dir /abs/new.
Inputs are partial fills from the original student. Accumulate regularized linear systems and commit one update to the last FFN and optionally the output head.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from scripts.research.train_bert_onestep_opd import (
    AMINO_ACIDS, IndexedPreparedDataset, OPDRecipe, TEACHER_PARADIGM, V11_INDEX_PATH, V141_BERT_77M_DEFAULT,
    build_antibody_subindex_json, compute_opd_divergence, draw_training_batch, evaluate,
    load_simple_teacher, load_student_and_data_tools, one_step_state, reference_ranks, route_targets, teacher_predictions,
)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str)+'\n')


def collect_observations(features, shift, residues, pooled_weight):
    """Each sequence has unit total token weight plus an explicit pooled observation."""
    sizes = residues.sum(1, keepdim=True)
    if sizes.min() == 0:
        raise ValueError('An empty sequence cannot supply a pooled target')
    weight = sizes.float().rsqrt().expand_as(residues)[residues].unsqueeze(-1)
    def stack(values):
        pooled = (values * residues.unsqueeze(-1)).sum(1) / sizes
        return torch.cat((values[residues] * weight, pooled * math.sqrt(pooled_weight)))
    return stack(features), stack(shift)


def projection_update(gram, cross, damping, fraction):
    """Solve (X'X + lambda I) B = X'Y; the Linear weight matrix stores B transposed."""
    matrix = gram.clone()
    ridge = damping * gram.diagonal().mean()
    if not torch.isfinite(ridge) or ridge <= 0:
        raise ValueError('Degenerate or non-finite projection features')
    matrix.diagonal().add_(ridge)
    solution = torch.cholesky_solve(cross, torch.linalg.cholesky(matrix))
    if not torch.isfinite(solution).all():
        raise FloatingPointError('Non-finite projection update')
    return fraction * solution.T, float(ridge)


def conditional_targets(probs, valid, labels, student_scores, observed, choose_best):
    """Compare normalized teacher predictions over the amino acids still possible during supervision."""
    impossible = F.one_hot(observed.clamp_min(0), probs.shape[-1]).bool() & observed.ge(0)[:, None]
    allowed_probs = probs.masked_fill(impossible, 0)
    mass = allowed_probs.sum(-1, keepdim=True)
    conditioned = allowed_probs / mass.clamp_min(torch.finfo(probs.dtype).tiny)
    available = valid & mass.squeeze(-1).gt(0)
    reference = labels[None, :, None].expand(len(probs), -1, 1)
    ranks = reference_ranks(conditioned, reference)
    student_rank = reference_ranks(student_scores.masked_fill(impossible, -torch.inf), labels[:, None])
    eligible = available & (ranks <= 5) & (ranks <= student_rank)
    if choose_best:
        confidence = conditioned.gather(-1, reference).squeeze(-1).masked_fill(~eligible, -torch.inf)
        eligible = eligible & confidence.eq(confidence.amax(0))
    weights = eligible.float() / eligible.sum(0).clamp_min(1)
    target = (weights.unsqueeze(-1) * conditioned).sum(0)
    return target, eligible.any(0), weights, ranks, conditioned, available


def routing_examples(probs, valid, target, weights, ranks, labels, observed, names):
    """Record individual teacher decisions and the selected AA20 soft target for a few sites."""
    examples = {}
    winners = weights.gt(0).sum(0)
    for kind, sites in [('mask', observed.lt(0)), ('error', observed.ge(0))]:
        for choice, subset in [('single', winners.eq(1)), ('tie', winners.gt(1)), ('abstain', winners.eq(0))]:
            sites_found = (sites & subset).nonzero().flatten()
            if not len(sites_found):
                continue
            j = int(sites_found[0])
            truth = int(labels[j])
            obs = int(observed[j])
            example = dict(reference=AMINO_ACIDS[truth], visible=AMINO_ACIDS[obs] if obs >= 0 else '<mask>',
                           selected=[n for n,w in zip(names, weights[:, j]) if w > 0], teachers={})
            for i, name in enumerate(names):
                if valid[i, j]:
                    example['teachers'][name] = dict(reference_rank=float(ranks[i, j]),
                                                      reference_probability=float(probs[i, j, truth]),
                                                      visible_probability=float(probs[i, j, obs]) if obs >= 0 else None)
            example['target_probability'] = dict(zip(AMINO_ACIDS, target[j].tolist())) if winners[j] else None
            examples[kind + '_' + choice] = example
    return examples


def external_correction_loss(logits, labels, is_mask, aa_logits=None, target=None, covered=None):
    """Give mask and visible-error groups equal total weight; abstentions retain their CE."""
    ce = F.cross_entropy(logits, labels, reduction='none')
    total = logits.sum() * 0
    for group in (is_mask, ~is_mask):
        if group.any():
            loss = ce[group].sum()
            if aa_logits is not None:
                use = group & covered
                loss = loss + compute_opd_divergence(
                    aa_logits[use], target[use], loss_type='forward_kl', temperature=1.0)['loss_sum']
            total = total + loss / group.sum()
    return total


def head_observations(features, logits, truth, mask, errors, residues, target=None, covered=None):
    """Generate linear output-layer observations; other visible residues anchor their original logits."""
    query = mask | errors
    prior = logits.detach().float().softmax(-1).clamp_min(1e-8)
    reference = F.one_hot(truth, prior.shape[-1]).float()
    supervision = reference
    if target is not None:
        supervision = torch.where(covered[:, None], (reference + target) / 2, reference)
    change = ((prior + supervision) / 2).log() - prior.log()
    change = change - change.mean(-1, keepdim=True)

    weights = torch.zeros_like(residues, dtype=torch.float32)
    for group in (mask, errors, residues & ~query):
        weights += group.float() / group.sum(1, keepdim=True).clamp_min(1)
    x = features.detach().float()[residues] * weights[residues].sqrt().unsqueeze(-1)
    cross = features.detach().float()[query].T @ (weights[query].unsqueeze(-1) * change)
    return x.T @ x, cross


def batch_statistics(student, native, teachers, state, clean, mask, errors, aa, args, trace=False):
    block = student.backbone.transformer.blocks[-1]
    ln = student.backbone.transformer.ln_f
    capture = []
    def remember(_module, inputs):
        capture.append(inputs[0])
    modules = [block.fc2, ln]
    if args.head_target:
        modules.append(student.backbone.lm_head[-1])
    handles = [module.register_forward_pre_hook(remember) for module in modules]
    try:
        logits, _ = student.denoise(**student.feature_args(state))
    finally:
        for handle in handles:
            handle.remove()
    features, residual = capture[:2]
    base = residual.detach().float()
    native_logits = None
    if native is None:
        shift = torch.zeros_like(base)
    else:
        with torch.no_grad():
            native_logits, hidden = native.denoise(**native.feature_args(state), output_hidden_states=True)
            # Choose a pre-LayerNorm target with the original student's token mean and variance.
            desired = F.layer_norm(hidden.float() / ln.weight.float(), (hidden.shape[-1],))
            shift = desired * (base.var(-1, keepdim=True, unbiased=False) + ln.eps).sqrt() + base.mean(-1, keepdim=True) - base

    query = mask | errors
    head_stats = None
    residues = state['residue_mask'].bool() & state['attention_mask'].bool()
    info = dict(mask_sites=int(mask.sum()), error_sites=int(errors.sum()))
    if args.target != 'hidden-only' and query.any():
        z = logits[query].float()
        labels = clean[query]
        z_aa = target = covered = None
        if args.target != 'ce':
            z_aa = z.index_select(-1, aa)
            classes = (labels[:, None] == aa).long().argmax(1)
            observed = (state['input_ids'][query][:, None] == aa).long().argmax(1).masked_fill(mask[query], -1)
            probs, valid = teacher_predictions(teachers, state, mask, errors, student.tokenizer)
            names = [teacher.name for teacher in teachers]
            if native_logits is not None:
                native_q = native_logits[query].float().index_select(-1, aa).softmax(-1)
                probs = torch.cat((probs, native_q[None]))
                valid = torch.cat((valid, torch.ones_like(valid[:1])))
                names.append('native_bert')
            distributions = probs
            available = valid
            if args.target in ('conditional-best','conditional-mean'):
                target, covered, weights, ranks, distributions, available = conditional_targets(
                    probs, valid, classes, z_aa, observed, choose_best=args.target == 'conditional-best')
            else:
                target, covered, weights, ranks = route_targets(probs, valid, classes, z_aa, observed, args.target)
            if trace:
                info['examples'] = routing_examples(distributions, available, target, weights, ranks, classes, observed, names)
            info.update(covered=int(covered.sum()), mask_covered=int((mask[query] & covered).sum()),
                        error_covered=int((errors[query] & covered).sum()),
                        teacher_site_weights=dict(zip(names, weights.sum(1).tolist())),
                        error_teacher_weights=dict(zip(names, weights[:, errors[query]].sum(1).tolist())))

        if args.head_target:
            aa_scores = z.index_select(-1, aa)
            truth = (labels[:, None] == aa).long().argmax(1)
            head_stats = head_observations(capture[2], aa_scores, truth, mask, errors, residues,
                                           target if args.head_target == 'teacher' else None, covered)
        if native is None:
            objective = external_correction_loss(z, labels, mask[query], z_aa, target, covered)
            step_rms = args.logits_relative_rms * base[query].square().mean().sqrt()
        else:
            kd = compute_opd_divergence(z_aa[covered], target[covered], loss_type='forward_kl', temperature=1.0)
            objective = F.cross_entropy(z, labels, reduction='sum') + kd['loss_sum']
            step_rms = args.correction_scale * shift[query].square().mean().sqrt()
        grad = torch.autograd.grad(objective, residual)[0].detach()[query].float()
        factor = step_rms / grad.square().mean().sqrt().clamp_min(1e-8)
        shift[query] -= factor * grad
        info['correction_scale'] = float(factor)
    x, y = collect_observations(features.detach().float(), shift, residues, args.pooled_weight)
    return x.T @ x, x.T @ y, info, head_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--parent-dir', type=Path, default=V141_BERT_77M_DEFAULT)
    parser.add_argument('--native-teacher', type=Path, default=V141_BERT_77M_DEFAULT.parent/'checkpoint-62000')
    parser.add_argument('--data-index', type=Path, default=V11_INDEX_PATH)
    parser.add_argument('--target', choices=['best-rank','mean','hidden-only','ce','conditional-best','conditional-mean'], default='best-rank')
    parser.add_argument('--head-target', choices=['teacher','reference'],
                        help='Also fit the output head in the same update using soft targets or reference-only control')
    parser.add_argument('--supervision', choices=['native-and-logits', 'external-logits'], default='native-and-logits')
    parser.add_argument('--logits-relative-rms', type=float, default=0.05,
                        help='External-logits mode: target correction RMS relative to the student residual RMS')
    parser.add_argument('--teachers', nargs='+', choices=sorted(TEACHER_PARADIGM), default=['ophiuchus_ab','ablang2','igbert'])
    parser.add_argument('--seed', type=int, default=20261203)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--batches', type=int, default=16)
    parser.add_argument('--valid-samples', type=int, default=128)
    parser.add_argument('--damping', type=float, default=1.0)
    parser.add_argument('--fraction', type=float, default=0.75)
    parser.add_argument('--correction-scale', type=float, default=0.5)
    parser.add_argument('--pooled-weight', type=float, help='Default 4 with a native target, 0 for external logits')
    args = parser.parse_args()
    if args.pooled_weight is None:
        args.pooled_weight = 0.0 if args.supervision == 'external-logits' else 4.0
    if (min(args.batch_size, args.batches, args.valid_samples) < 1 or not 0 < args.fraction <= 1
            or not math.isfinite(args.damping) or args.damping <= 0
            or not all(math.isfinite(x) and x >= 0 for x in (args.correction_scale, args.pooled_weight, args.logits_relative_rms))):
        parser.error('Invalid sample count or fit parameters')
    if args.target == 'hidden-only' and args.supervision == 'external-logits':
        parser.error('Hidden-only training requires a native teacher')
    if args.head_target and args.target == 'hidden-only':
        parser.error('A joint output update needs a logit or reference objective')
    if args.head_target == 'teacher' and args.target == 'ce':
        parser.error('A teacher head target requires a teacher objective')
    if args.target == 'ce' and args.supervision != 'external-logits':
        parser.error('CE comparison uses the external-logits mode')
    if len(args.teachers) != len(set(args.teachers)):
        parser.error('Duplicate teacher')
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Choose a fresh output directory: {out}')
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    student, collator, _, family = load_student_and_data_tools(args.parent_dir, OPDRecipe(), device)
    if family != 'v14_1_bert':
        raise ValueError('Expected a V14.1 BERT student')
    native = None
    if args.supervision == 'native-and-logits':
        native, _, _, teacher_family = load_student_and_data_tools(args.native_teacher, OPDRecipe(), device)
        if family != teacher_family or student.config != native.config:
            raise ValueError('Expected a native teacher with matching configuration')
        if (args.native_teacher/'vocabulary.json').read_bytes() != (args.parent_dir/'vocabulary.json').read_bytes():
            raise ValueError('Different token vocabularies')
        native.eval().requires_grad_(False)
    else:
        args.native_teacher = None
    student.eval().requires_grad_(False)
    if student.backbone.transformer.ln_f.weight.abs().min() < 1e-6:
        raise ValueError('Degenerate LayerNorm gain')
    projection = student.backbone.transformer.blocks[-1].fc2.weight
    projection.requires_grad_(True)
    teachers = [] if args.target in ('hidden-only', 'ce') else [
        load_simple_teacher(name, device, bf16=device.type == 'cuda') for name in args.teachers]
    write_json(out/'config.json', dict(vars(args), optimizer_updates=1, family=family))
    index = build_antibody_subindex_json(args.data_index, out/'ab_index.json')
    train, valid = (IndexedPreparedDataset(index, split=split) for split in ('train','valid'))
    aa = torch.tensor(student.tokenizer.encode_residues(AMINO_ACIDS), device=device)
    val_ids = random.Random(args.seed+2).sample(range(len(valid)), min(args.valid_samples,len(valid)))
    val_rng = torch.Generator(device=device).manual_seed(args.seed+1)
    fixed = []
    for i in range(0, len(val_ids), args.batch_size):
        raw = collator([valid[j] for j in val_ids[i:i+args.batch_size]])
        fixed.append(one_step_state(student, raw, aa, val_rng, 0.25, 0.5))
    before = evaluate(student, fixed)
    data_rng = random.Random(args.seed+3)
    rng = torch.Generator(device=device).manual_seed(args.seed+4)
    gram = projection.new_zeros(projection.shape[1], projection.shape[1])
    cross = projection.new_zeros(projection.shape[1], projection.shape[0])
    head_weight = student.backbone.lm_head[-1].weight
    if args.head_target:
        head_gram = head_weight.new_zeros(head_weight.shape[1], head_weight.shape[1])
        head_cross = head_weight.new_zeros(head_weight.shape[1], len(aa))
    digests = []
    with (out/'batches.jsonl').open('x') as log:
        for batch_id in range(args.batches):
            recs = draw_training_batch(train, data_rng, args.batch_size, True, student.config)
            digests.extend(hashlib.sha256('|'.join(c.sequence for c in r.chains).encode()).hexdigest() for r in recs)
            state, clean, mask, errors = one_step_state(student, collator(recs), aa, rng, 0.25, 0.5)
            g, c, info, head_stats = batch_statistics(student, native, teachers, state, clean, mask, errors, aa, args,
                                          trace=batch_id == 0)
            if 'examples' in info:
                write_json(out/'routing_examples.json', info.pop('examples'))
            gram.add_(g)
            cross.add_(c)
            if head_stats is not None:
                head_gram.add_(head_stats[0])
                head_cross.add_(head_stats[1])
            log.write(json.dumps(dict(batch=batch_id, **info), allow_nan=False)+'\n')
            log.flush()
    delta, ridge = projection_update(gram, cross, args.damping, args.fraction)
    parameters, changes = [projection], [delta]
    if args.head_target:
        head_delta, _ = projection_update(head_gram, head_cross, args.damping, args.fraction)
        parameters.append(head_weight)
        changes.append(torch.zeros_like(head_weight).index_copy_(0, aa, head_delta))
    with torch.no_grad():
        torch._foreach_add_(parameters, changes)
    after = evaluate(student, fixed)
    ckpt = out/'checkpoint-1'
    student.save_pretrained(ckpt)
    write_json(ckpt/'state.json',dict(step=1, parent_dir=str(args.parent_dir.resolve()),student_family=family))
    write_json(out/'validation.json',dict(parent=str(args.parent_dir.resolve()),checkpoint=str(ckpt.resolve()),
               valid_indices=val_ids,before=before,after=after,training_pair_hashes=digests,
               ridge=ridge, delta_rms=float(delta.square().mean().sqrt())))
    print(json.dumps(dict(before=before,after=after)),flush=True)


if __name__ == '__main__':
    main()
