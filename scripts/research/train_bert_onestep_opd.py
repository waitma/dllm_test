"""In pllm run python -m scripts.research.train_bert_onestep_opd --out-dir /absolute/new_run.
One on-policy partial fill per batch. Default is one optimizer update. Use --target mean or ce for matched controls.
"""
import argparse
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from dllm.pipelines.immune_llada.fixed_chain.region_mlm import AMINO_ACIDS
from dllm.pipelines.immune_llada.fixed_chain.v12_opd import OPDRecipe, compute_opd_divergence
from scripts.research.ab_vesm_teachers import apply_teacher_override
from scripts.research.train_ab_opd_simple_v1 import (
    H_ROLE, L_ROLE, TEACHER_PARADIGM, V11_INDEX_PATH, V141_BERT_77M_DEFAULT,
    IndexedPreparedDataset, build_antibody_subindex_json, compute_complex_scheme_a_mask,
    extract_teacher_items, load_simple_teacher, load_student_and_data_tools, scatter_teacher_probs,
)


@torch.no_grad()
def one_step_state(model, raw, aa_ids, rng, mask_rate, reveal_fraction):
    """Start masked, then reveal one sample from the current student's distribution at some sites."""
    batch = {k: v.to(aa_ids.device) for k, v in raw.items()}
    clean = batch['input_ids']
    roles = batch['role_ids']
    eligible = (compute_complex_scheme_a_mask(batch, model.tokenizer) & batch['eligible_mask'].bool()
                & (roles.eq(H_ROLE) | roles.eq(L_ROLE)))
    mask_id = model.tokenizer.mask_token_id
    masked = torch.zeros_like(eligible)
    reveal = torch.zeros_like(eligible)
    for row, elig in enumerate(eligible):
        sites = elig.nonzero().flatten()
        if sites.numel() == 0:
            continue
        count = min(len(sites), max(2, round(len(sites) * mask_rate)))
        chosen = sites[torch.randperm(len(sites), generator=rng, device=sites.device)[:count]]
        masked[row, chosen] = True
        if count >= 2:
            reveal[row, chosen[:max(1, min(count - 1, round(count * reveal_fraction)))]] = True
    state = clean.masked_fill(masked | batch['explicit_relation_mask'].bool(), mask_id)
    if reveal.any():
        was_training = model.training
        model.eval()
        try:
            logits, _ = model.denoise(**model.feature_args(dict(batch, input_ids=state)))
        finally:
            model.train(was_training)
        policy = logits[reveal].index_select(-1, aa_ids).float().softmax(-1)
        draws = torch.multinomial(policy, 1, generator=rng).squeeze(-1)
        state[reveal] = aa_ids[draws]
    errors = reveal & state.ne(clean)
    return dict(batch, input_ids=state), clean, masked & ~reveal, errors


def reference_ranks(scores, reference):
    value = scores.gather(-1, reference)
    # Midrank prevents flat distributions from counting as rank 1.
    return 1 + (scores > value).sum(-1) + 0.5 * ((scores == value).sum(-1) - 1)


def route_targets(probs, valid, labels, student_scores, observed, mode):
    """At an error site require support for correcting it. Reference labels are training-only."""
    reference = labels[None, :, None].expand(len(probs), -1, 1)
    ranks = reference_ranks(probs, reference).masked_fill(~valid, float('inf'))
    selected = valid
    if mode == 'best-rank':
        student_rank = reference_ranks(student_scores.detach(), labels[:, None])
        reference_prob = probs.gather(-1, reference).squeeze(-1)
        wrong = observed.clamp_min(0)[None, :, None].expand_as(reference)
        favors_correction = reference_prob > probs.gather(-1, wrong).squeeze(-1)
        # A teacher should place the reference in its top five and at least as high as the student.
        eligible = valid & (ranks <= 5) & (ranks <= student_rank)
        eligible &= observed.lt(0) | favors_correction
        best_rank = ranks.masked_fill(~eligible, float('inf')).amin(0)
        selected = eligible & ranks.eq(best_rank)
    weights = selected.float() / selected.sum(0).clamp_min(1)
    return (weights.unsqueeze(-1) * probs).sum(0), selected.any(0), weights, ranks


@torch.no_grad()
def teacher_predictions(teachers, state, mask, errors, tokenizer, paired_embeddings=None):
    query = mask | errors
    ids = state['input_ids']
    # A neutral placeholder is overwritten with the teacher's native mask before every forward.
    ref = ids.masked_fill(mask, tokenizer.encode_residues('A')[0])
    items, maps = extract_teacher_items(state, ref, query, tokenizer)
    mask_cpu = mask.cpu()
    masked_sites = [(mask_cpu[r, h].nonzero().flatten().tolist(), mask_cpu[r, l].nonzero().flatten().tolist())
                    for r, (h, l) in enumerate(maps)]
    probs, valid = [], []
    for teacher in teachers:
        scored = teacher.score_masked_pairs(
            items, mask_indices=masked_sites,
            paired_embeddings=paired_embeddings if teacher.name == 'ophiuchus_ab' else None,
        )
        grid, covered = scatter_teacher_probs(scored, items, maps, ids.shape, teacher.temperature, ids.device)
        if not torch.isfinite(grid[covered]).all():
            raise ValueError(f'Non-finite logits from {teacher.name}')
        probs.append(grid[query])
        valid.append(covered[query])
    return torch.stack(probs), torch.stack(valid)


def embedding_alignment(student_pooled, teacher_pooled):
    """Match centered linear kernels, invariant to global feature scale and rotation."""
    if len(teacher_pooled) < 3:
        raise ValueError('At least three scored VH/VL pairs are needed for embedding alignment')
    rows = sorted(teacher_pooled)
    matrices = (student_pooled[rows].float(), torch.stack([teacher_pooled[i] for i in rows]).detach().float())
    kernels = []
    for matrix in matrices:
        centered = matrix - matrix.mean(0)
        kernels.append((centered @ centered.T).flatten())
    return 1 - F.cosine_similarity(*kernels, dim=0)


def pooled_residues(hidden, state):
    residues = state['residue_mask'].bool() & state['attention_mask'].bool()
    return (hidden.float() * residues.unsqueeze(-1)).sum(1) / residues.sum(1, keepdim=True).clamp_min(1)


def centered_feature_loss(student_features, teacher_features):
    """Mean squared teacher error, relative to between-record variance in the same native basis."""
    student_centered = student_features - student_features.mean(0)
    frozen = teacher_features.detach()
    teacher_centered = frozen - frozen.mean(0)
    return F.mse_loss(student_centered, teacher_centered) / teacher_centered.square().mean().clamp_min(1e-8)


def training_loss(student, state, clean, mask, errors, teachers, aa_ids, args, native_teacher=None):
    query = mask | errors
    labels = clean[query]
    logits, hidden = student.denoise(**student.feature_args(state), output_hidden_states=bool(args.relation_weight or args.native_weight))
    logits = logits[query].float()
    ce = F.cross_entropy(logits, labels)
    info = dict(mask_sites=int(mask.sum()), error_sites=int(errors.sum()), ce=float(ce.detach()))
    if args.target == 'ce':
        return ce, info
    classes = (labels[:, None] == aa_ids).long().argmax(1)
    paired_embeddings = {} if args.relation_weight else None
    probs, valid = teacher_predictions(teachers, state, mask, errors, student.tokenizer, paired_embeddings)
    teacher_names = [teacher.name for teacher in teachers]
    if native_teacher is not None:
        with torch.no_grad():
            native_logits, native_hidden = native_teacher.denoise(
                **native_teacher.feature_args(state), output_hidden_states=bool(args.native_weight))
            native_probs = native_logits[query].float().index_select(-1, aa_ids).softmax(-1)
        probs = torch.cat((probs, native_probs.unsqueeze(0)))
        valid = torch.cat((valid, torch.ones_like(valid[:1])))
        teacher_names.append('native_bert')
    student_aa = logits.index_select(-1, aa_ids)
    observed = (state['input_ids'][query][:, None] == aa_ids).long().argmax(1)
    observed = observed.masked_fill(mask[query], -1)
    target, covered, weights, ranks = route_targets(probs, valid, classes, student_aa, observed, args.target)
    kd = compute_opd_divergence(student_aa[covered], target[covered], loss_type='forward_kl', temperature=1.0)
    # Uncovered sites contribute only reference CE.
    loss = ce + args.kd_weight * kd['loss_sum'] / len(labels)
    if paired_embeddings is not None:
        relation = embedding_alignment(pooled_residues(hidden, state), paired_embeddings)
        loss = loss + args.relation_weight * relation
        info.update(relation_loss=float(relation.detach()), paired_rows=len(paired_embeddings))
    if args.native_weight:
        native_loss = centered_feature_loss(pooled_residues(hidden, state), pooled_residues(native_hidden, state))
        loss = loss + args.native_weight * native_loss
        info['native_alignment_loss'] = float(native_loss.detach())
    info.update(kd=float(kd['loss_sum'].detach()) / max(1, int(covered.sum())), covered=int(covered.sum()),
                mask_kd_sites=int((covered & mask[query]).sum()), error_kd_sites=int((covered & errors[query]).sum()),
                abstained=int((~covered).sum()), teacher_site_weights={name: float(weights[i].sum()) for i, name in enumerate(teacher_names)})
    info['example_sites'] = []
    for name, candidates in [('mask', mask[query] & covered), ('error', errors[query] & covered),
                             ('abstained', ~covered)]:
        candidates = candidates.nonzero().flatten()
        if not len(candidates):
            continue
        j = int(candidates[0])
        values, top = target[j].topk(3)
        info['example_sites'].append(dict(
            kind=name, visible=('<mask>' if observed[j] < 0 else AMINO_ACIDS[int(observed[j])]),
            reference=AMINO_ACIDS[int(classes[j])],
            teacher_reference_rank={name: float(ranks[i, j]) for i, name in enumerate(teacher_names) if valid[i, j]},
            selected=[name for i, name in enumerate(teacher_names) if weights[i, j] > 0],
            target_top3={AMINO_ACIDS[idx]: float(v) for idx, v in zip(top.tolist(), values.tolist())} if covered[j] else {}))
    return loss, info


def visible_correct_mask(state, clean, aa_ids):
    return (state['residue_mask'].bool() & state['eligible_mask'].bool() & state['attention_mask'].bool()
            & torch.isin(clean, aa_ids) & state['input_ids'].eq(clean))


@torch.no_grad()
def evaluate(model, fixed, *, include_visible=False):
    model.eval()
    sums = {kind: [0, 0.0, 0] for kind in ('mask', 'error')}
    if include_visible:
        aa_ids = torch.tensor(model.tokenizer.encode_residues(AMINO_ACIDS), device=next(model.parameters()).device)
        sums['visible_correct'] = [0, 0.0, 0]
    for state, clean, mask, errors in fixed:
        logits, _ = model.denoise(**model.feature_args(state))
        groups = [('mask', mask), ('error', errors)]
        if include_visible:
            groups.append(('visible_correct', visible_correct_mask(state, clean, aa_ids)))
        for kind, select in groups:
            if select.any():
                z, y = logits[select].float(), clean[select]
                acc = sums[kind]
                acc[0] += len(y)
                acc[1] += float(F.cross_entropy(z, y, reduction='sum'))
                acc[2] += int(z.argmax(1).eq(y).sum())
    return {k: dict(sites=n, nll=loss/n if n else None, accuracy=correct/n if n else None)
            for k, (n, loss, correct) in sums.items()}


def draw_training_batch(train, data_rng, batch_size, paired, config):
    if not paired:
        return [train[i] for i in data_rng.sample(range(len(train)), batch_size)]
    records = []
    for _ in range(1000 * batch_size):
        record = train[data_rng.randrange(len(train))]
        if record.chain_roles != ['antibody_heavy', 'antibody_light']:
            continue
        limits = (config.first_chain_capacity, config.second_chain_capacity)
        if any(len(c.sequence) + 1 > limit or not set(c.sequence).issubset(AMINO_ACIDS)
               or any(c.metadata.get('synthetic_residue_mask', []))
               for c, limit in zip(record.chains, limits)):
            continue
        records.append(record)
        if len(records) == batch_size:
            return records
    raise RuntimeError('Unable to draw enough full observed heavy/light pairs from the training split')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-dir', type=Path, default=V141_BERT_77M_DEFAULT)
    parser.add_argument('--data-index', type=Path, default=V11_INDEX_PATH)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--teachers', nargs='+', choices=sorted(TEACHER_PARADIGM),
                        default=['ophiuchus_ab', 'ablang2', 'igbert'])
    parser.add_argument('--teacher-delta', action='append', default=[], metavar='NAME=FILE')
    parser.add_argument('--target', choices=['best-rank', 'mean', 'ce'], default='best-rank')
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--valid-samples', type=int, default=128)
    parser.add_argument('--mask-rate', type=float, default=0.25)
    parser.add_argument('--reveal-fraction', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=4e-6)
    parser.add_argument('--native-teacher', type=Path, help='Later frozen BERT from the same training lineage, also a logit candidate')
    parser.add_argument('--native-weight', type=float, default=0.0, help='Weight of centered paired representation alignment to native teacher')
    parser.add_argument('--paired-train', action='store_true', help='Draw observed paired VH/VL training records')
    parser.add_argument('--relation-weight', type=float, default=0.0,
                        help='Additional Ophiuchus-Ab paired embedding alignment on the same corrupted batch')
    parser.add_argument('--kd-weight', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=20261203)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.valid_samples) < 1 or not 0 < args.reveal_fraction < 1 or not 0 < args.mask_rate <= 1:
        parser.error('steps, batch sizes and corruption fractions must be positive; reveal fraction must be below 1')
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.kd_weight) or args.kd_weight < 0:
        parser.error('Invalid learning rate or KD weight')
    if not math.isfinite(args.native_weight) or args.native_weight < 0:
        parser.error('Native teacher weight must be finite and nonnegative')
    if args.native_weight and (not args.native_teacher or not args.paired_train or args.batch_size < 3):
        parser.error('Native alignment requires a native teacher and paired training with at least three records')
    if args.native_teacher and args.target == 'ce':
        parser.error('CE has no teachers')
    if not math.isfinite(args.relation_weight) or args.relation_weight < 0:
        parser.error('Relation weight must be finite and nonnegative')
    if args.relation_weight and (not args.paired_train or args.batch_size < 3 or args.target == 'ce'
                                 or 'ophiuchus_ab' not in args.teachers):
        parser.error('Embedding alignment requires paired training, batch size >= 3 and Ophiuchus-Ab distillation')
    if len(set(args.teachers)) != len(args.teachers):
        parser.error('Duplicate teacher')
    deltas = {}
    for entry in args.teacher_delta:
        name, sep, path = entry.partition('=')
        if not sep or name not in args.teachers or name in deltas or not Path(path).is_file():
            parser.error(f'Invalid teacher delta: {entry}')
        deltas[name] = Path(path).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any(args.out_dir.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {args.out_dir}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    student, collator, _, family = load_student_and_data_tools(args.parent_dir, OPDRecipe(), device)
    if family not in ('v12_bert', 'v13_bert', 'v14_1_bert'):
        raise ValueError(f'Expected a native V12, V13 or V14.1 BERT checkpoint, got {family}')
    ab_index = build_antibody_subindex_json(args.data_index, args.out_dir/'ab_index.json')
    train = IndexedPreparedDataset(ab_index, split='train')
    valid = IndexedPreparedDataset(ab_index, split='valid')
    native_teacher = None
    if args.native_teacher:
        native_teacher, _, _, teacher_family = load_student_and_data_tools(args.native_teacher, OPDRecipe(), device)
        if teacher_family != family or native_teacher.config != student.config:
            raise ValueError('Native teacher and student must have identical configurations and BERT family')
        if (args.native_teacher/'vocabulary.json').read_bytes() != (args.parent_dir/'vocabulary.json').read_bytes():
            raise ValueError('Native teacher vocabulary does not match the student')
        native_teacher.eval().requires_grad_(False)
    teachers = []
    if args.target != 'ce':
        for name in args.teachers:
            teacher = load_simple_teacher(name, device, bf16=device.type == 'cuda')
            if name in deltas:
                apply_teacher_override(teacher.adapter, deltas[name])
            teachers.append(teacher)
    config = dict(vars(args), schema=family, method='bert_one_partial_fill_opd', target_rank_cutoff=5, teacher_deltas=deltas)
    (args.out_dir/'config.json').write_text(json.dumps(config, default=str, indent=2) + '\n')
    aa = torch.tensor(student.tokenizer.encode_residues(AMINO_ACIDS), device=device)
    val_rng = torch.Generator(device=device).manual_seed(args.seed+1)
    fixed = []
    val_ids = random.Random(args.seed+2).sample(range(len(valid)), min(args.valid_samples, len(valid)))
    for i in range(0, len(val_ids), args.batch_size):
        raw = collator([valid[j] for j in val_ids[i:i+args.batch_size]])
        fixed.append(one_step_state(student, raw, aa, val_rng, args.mask_rate, args.reveal_fraction))
    before = evaluate(student, fixed)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)
    data_rng = random.Random(args.seed+3)
    rng = torch.Generator(device=device).manual_seed(args.seed+4)
    torch.manual_seed(args.seed+5)
    with (args.out_dir/'metrics.jsonl').open('x') as log:
        for step in range(1, args.steps+1):
            student.train()
            for _ in range(100):
                raw = collator(draw_training_batch(train, data_rng, args.batch_size, args.paired_train, student.config))
                state, clean, mask, errors = one_step_state(student, raw, aa, rng, args.mask_rate, args.reveal_fraction)
                if mask.any() or errors.any():
                    break
            else:
                raise RuntimeError('No eligible antibody residues in 100 consecutive batches')
            optimizer.zero_grad(set_to_none=True)
            loss, info = training_loss(student, state, clean, mask, errors, teachers, aa, args, native_teacher)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            info.update(step=step, loss=float(loss.detach()), grad_norm=float(norm))
            log.write(json.dumps(info, allow_nan=False)+'\n')
            log.flush()
    after = evaluate(student, fixed)
    ckpt = args.out_dir/f'checkpoint-{args.steps}'
    student.save_pretrained(ckpt)
    snapshot = dict(step=args.steps, parent_dir=str(args.parent_dir.resolve()), student_family=family)
    (ckpt/'state.json').write_text(json.dumps(snapshot, indent=2)+'\n')
    report = dict(parent=str(args.parent_dir.resolve()), checkpoint=str(ckpt.resolve()),
                  valid_indices=val_ids, before=before, after=after)
    (args.out_dir/'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(before=before, after=after, checkpoint=str(ckpt)), indent=2))


if __name__ == '__main__':
    main()
