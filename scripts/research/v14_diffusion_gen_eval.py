"""Real multi-step CADD diffusion generative evaluation for V14 (Ab 6-CDR, Ab H<->L Pairing, TCR CDR3).

Activate pllm, then run standalone:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/v14_diffusion_gen_eval.py \
    --checkpoint /abs/path/to/checkpoint --steps 32

Evaluates genuine multi-step diffusion generation via `v12_diffusion.sample(...)`:
  1. Ab SAb23H2 6-CDR & CDR-H3 fixed-length inpainting AAR (allow_eos=False).
  2. Ab SAb23H2 H->L and L->H unknown-length full-chain pairing (allow_eos=True):
     EOS termination rate, mean |len_pred - len_true|, and position-wise AAR.
  3. TCR CDR-beta3 & CDR-alpha3 fixed-length inpainting AAR (allow_eos=False).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample as _sample_v14
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import (
    DIFF_SCHEMA as V141_DIFF_SCHEMA,
    V141DiffusionCollator,
    V141DiffusionModel,
    generation_batch_v141,
    sample_v141,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_2 import (
    DIFF_SCHEMA as V142_DIFF_SCHEMA,
    V142DiffusionCollator,
    V142DiffusionModel,
    V142FixedContextDiffusionModel,
    generation_batch_v142,
    sample_v142,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_3 import (
    DIFF_SCHEMA as V143_DIFF_SCHEMA,
    V143DiffusionCollator,
    V143DiffusionModel,
    generation_batch_v143,
    sample_v143,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_diffusion import (
    V14Collator,
    V14DiffusionModel,
    generation_batch as _generation_batch_v14,
)
from scripts.research.v13_zeroshot_eval import SAB23H2_DIR, TCR_CDR_DIR


def _dispatch_v14_family(model: V14DiffusionModel):
    if isinstance(model, V143DiffusionModel):
        return V143DiffusionCollator, generation_batch_v143, sample_v143
    if isinstance(model, V142FixedContextDiffusionModel):
        return V142DiffusionCollator, generation_batch_v141, sample_v141
    if isinstance(model, V142DiffusionModel):
        return V142DiffusionCollator, generation_batch_v142, sample_v142
    if isinstance(model, V141DiffusionModel):
        return V141DiffusionCollator, generation_batch_v141, sample_v141
    return V14Collator, _generation_batch_v14, _sample_v14


@torch.no_grad()
def _eval_cdr_diffusion_subset(
    model: V14DiffusionModel,
    collator: V14Collator,
    items: list[tuple[BioSeqRecord, str, int, int]],
    device: torch.device,
    rank: int,
    world: int,
    steps: int,
    batch_size: int,
    seed_offset: int,
) -> tuple[int, int]:
    """Multi-step CADD diffusion inpainting on (record, role_name, s0_incl, e0_incl)."""
    local = items[rank::world]
    correct, total = 0, 0
    for start in range(0, len(local), batch_size):
        sub = local[start:start + batch_size]
        raw = collator([x[0] for x in sub])
        batch = {k: v.to(device) for k, v in raw.items()}
        scope = torch.zeros_like(batch['attention_mask'], dtype=torch.bool)
        for bi, (_, role_name, s0, e0) in enumerate(sub):
            rid = CHAIN_ROLE_TO_ID[role_name]
            pos = batch['position_ids'][bi]
            scope[bi] = (
                batch['role_ids'][bi].eq(rid)
                & batch['residue_mask'][bi].bool()
                & batch['attention_mask'][bi].bool()
                & pos.ge(s0 + 1)
                & pos.le(e0 + 1)
            )
        _, _, sample_fn = _dispatch_v14_family(model)
        out = sample_fn(model, batch, scope, steps=steps, seed=seed_offset + start, temperature=1.0,
                        estimator='weighted', algorithm='entropy', allow_eos=False)
        pred = out['input_ids']
        truth = batch['input_ids']
        correct += int(pred[scope].eq(truth[scope]).sum())
        total += int(scope.sum())
    if world > 1:
        t = torch.tensor([correct, total], dtype=torch.long, device=device)
        dist.all_reduce(t)
        correct, total = int(t[0]), int(t[1])
    return correct, total


@torch.no_grad()
def _eval_ab_cdr_inpainting(
    model: V14DiffusionModel,
    collator: V14Collator,
    device: torch.device,
    rank: int,
    world: int,
    steps: int = 32,
    batch_size: int = 32,
) -> dict:
    """Multi-step CADD diffusion inpainting of all 6 CDRs on SAb23H2."""
    regions = (
        ('cdrh1', 'antibody_heavy'),
        ('cdrh2', 'antibody_heavy'),
        ('cdrh3', 'antibody_heavy'),
        ('cdrl1', 'antibody_light'),
        ('cdrl2', 'antibody_light'),
        ('cdrl3', 'antibody_light'),
    )
    aars = {}
    for ri, (region, role_name) in enumerate(regions):
        path = SAB23H2_DIR / region / 'test.json'
        items = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            h, l = row['heavy_chain_seq'], row['light_chain_seq']
            s0, e0 = row[f'{region}_pos']
            if len(h) + 1 > model.config.first_chain_capacity or len(l) + 1 > model.config.second_chain_capacity:
                continue
            rec = BioSeqRecord(
                [BioSeqChain(h, 'antibody_heavy'), BioSeqChain(l, 'antibody_light')],
                task_type='antibody', source='sab23h2',
            )
            items.append((rec, role_name, int(s0), int(e0)))
        correct, total = _eval_cdr_diffusion_subset(
            model, collator, items, device, rank, world, steps=steps, batch_size=batch_size, seed_offset=42 + ri * 1000,
        )
        aars[region] = float(correct / max(1, total))
    aars['macro_aar'] = float(np.mean([aars[r] for r, _ in regions]))
    return aars


@torch.no_grad()
def _eval_ab_pairing_generation(
    model: V14DiffusionModel,
    device: torch.device,
    rank: int,
    world: int,
    steps: int = 32,
    max_records: int = 32,
    batch_size: int = 16,
) -> dict:
    """Unknown-length full-chain pairing generation (H->L and L->H) with allow_eos=True."""
    path = SAB23H2_DIR / 'cdrh3' / 'test.json'
    recs = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        vh, vl = row['heavy_chain_seq'], row['light_chain_seq']
        if len(vh) + 1 <= model.config.first_chain_capacity and len(vl) + 1 <= model.config.second_chain_capacity:
            recs.append((vh, vl, BioSeqRecord(
                [BioSeqChain(vh, 'antibody_heavy'), BioSeqChain(vl, 'antibody_light')],
                task_type='antibody', source='sab23h2_pair',
            )))
        if len(recs) >= max_records:
            break

    tok = model.tokenizer
    _, gen_batch_fn, sample_fn = _dispatch_v14_family(model)
    out_summary = {}
    for direction, target_role in (('h_to_l', 'antibody_light'), ('l_to_h', 'antibody_heavy')):
        stats = torch.zeros(5, dtype=torch.float64, device=device)  # [n, eos_ok, len_err_sum, aa_correct, aa_total]
        local = recs[rank::world]
        for start in range(0, len(local), batch_size):
            chunk = local[start:start + batch_size]
            gb = gen_batch_fn(model.config, [x[2] for x in chunk], target_roles={target_role})
            gb = {k: v.to(device) for k, v in gb.items()}
            scope = gb['target_slot_mask'] & gb['attention_mask']
            gen = sample_fn(model, gb, scope, steps=steps, seed=100 + start, temperature=1.0,
                            estimator='weighted', algorithm='entropy', allow_eos=True)
            pred_ids = gen['input_ids'].cpu()
            scope_cpu = scope.cpu()
            for bi, (vh, vl, _) in enumerate(chunk):
                true_seq = vl if target_role == 'antibody_light' else vh
                true_ids = tok.encode_residues(true_seq)
                slot_tokens = pred_ids[bi, scope_cpu[bi]].tolist()
                eos_positions = [j for j, tid in enumerate(slot_tokens) if tid == tok.eos_token_id]
                stats[0] += 1.0
                if eos_positions:
                    stats[1] += 1.0
                    pred_seq_ids = slot_tokens[:eos_positions[0]]
                else:
                    pred_seq_ids = [tid for tid in slot_tokens if tid != tok.mask_token_id]
                stats[2] += abs(len(pred_seq_ids) - len(true_ids))
                m_len = min(len(pred_seq_ids), len(true_ids))
                if m_len > 0:
                    stats[3] += sum(1 for a, b in zip(pred_seq_ids[:m_len], true_ids[:m_len]) if a == b)
                stats[4] += len(true_ids)
        if world > 1:
            dist.all_reduce(stats)
        n = max(1.0, float(stats[0]))
        out_summary[direction] = dict(
            eos_rate=float(stats[1] / n),
            mean_len_err=float(stats[2] / n),
            aar=float(stats[3] / max(1.0, float(stats[4]))),
            records=int(stats[0]),
        )
    return out_summary


@torch.no_grad()
def _eval_tcr_cdr3_inpainting(
    model: V14DiffusionModel,
    collator: V14Collator,
    device: torch.device,
    rank: int,
    world: int,
    steps: int = 32,
    max_records: int = 64,
    batch_size: int = 32,
) -> dict:
    """Multi-step CADD diffusion inpainting of TCR CDR-beta3 and CDR-alpha3."""
    specs = (
        ('cdr_beta3', 'tcr_beta'),
        ('cdr_alpha3', 'tcr_alpha'),
    )
    aars = {}
    for ri, (region, role_name) in enumerate(specs):
        path = TCR_CDR_DIR / region / 'fold_0' / 'test.json'
        items = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            a, b = row['alpha_chain_seq'], row['beta_chain_seq']
            s0, e0 = row[f'{region}_pos']
            if len(b) + 1 > model.config.first_chain_capacity or len(a) + 1 > model.config.second_chain_capacity:
                continue
            rec = BioSeqRecord(
                [BioSeqChain(b, 'tcr_beta'), BioSeqChain(a, 'tcr_alpha')],
                task_type='tcr', source='tcr_cdr',
            )
            items.append((rec, role_name, int(s0), int(e0)))
            if len(items) >= max_records:
                break
        correct, total = _eval_cdr_diffusion_subset(
            model, collator, items, device, rank, world, steps=steps, batch_size=batch_size, seed_offset=200 + ri * 1000,
        )
        aars[region] = float(correct / max(1, total))
    return aars


@torch.no_grad()
def generative_validation(
    model: V14DiffusionModel,
    device: torch.device,
    rank: int = 0,
    world: int = 1,
    steps: int = 32,
) -> dict:
    """Run all 3 multi-step CADD diffusion generative benchmarks."""
    t0 = time.time()
    was_training = model.training
    model.eval()
    collator_cls, _, _ = _dispatch_v14_family(model)
    collator = collator_cls(model.config)
    try:
        ab_cdr = _eval_ab_cdr_inpainting(model, collator, device, rank, world, steps=steps)
        ab_pair = _eval_ab_pairing_generation(model, device, rank, world, steps=steps)
        tcr_cdr = _eval_tcr_cdr3_inpainting(model, collator, device, rank, world, steps=steps)
    finally:
        model.train(was_training)

    elapsed = round(time.time() - t0, 2)
    flat = {
        'gen/ab_cdrh3_aar': ab_cdr['cdrh3'],
        'gen/ab_6cdr_macro_aar': ab_cdr['macro_aar'],
        'gen/ab_h2l_eos_rate': ab_pair['h_to_l']['eos_rate'],
        'gen/ab_h2l_len_err': ab_pair['h_to_l']['mean_len_err'],
        'gen/ab_h2l_aar': ab_pair['h_to_l']['aar'],
        'gen/ab_l2h_eos_rate': ab_pair['l_to_h']['eos_rate'],
        'gen/ab_l2h_len_err': ab_pair['l_to_h']['mean_len_err'],
        'gen/ab_l2h_aar': ab_pair['l_to_h']['aar'],
        'gen/tcr_cdr_beta3_aar': tcr_cdr['cdr_beta3'],
        'gen/tcr_cdr_alpha3_aar': tcr_cdr['cdr_alpha3'],
        'gen/elapsed_seconds': elapsed,
    }
    return dict(flat=flat, ab_cdr=ab_cdr, ab_pairing=ab_pair, tcr_cdr=tcr_cdr, elapsed_seconds=elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    rcfg = json.loads((args.checkpoint / 'research_config.json').read_text())
    if rcfg.get('schema') == V143_DIFF_SCHEMA:
        model = V143DiffusionModel.from_pretrained(args.checkpoint).to(device).eval()
    elif rcfg.get('schema') in (V142_DIFF_SCHEMA, V142FixedContextDiffusionModel.schema):
        model = V142DiffusionModel.from_pretrained(args.checkpoint).to(device).eval()
    elif rcfg.get('schema') == V141_DIFF_SCHEMA:
        model = V141DiffusionModel.from_pretrained(args.checkpoint).to(device).eval()
    else:
        model = V14DiffusionModel.from_pretrained(args.checkpoint).to(device).eval()
    res = generative_validation(model, device, rank=0, world=1, steps=args.steps)
    print(json.dumps(res['flat'], indent=2))


if __name__ == '__main__':
    main()
