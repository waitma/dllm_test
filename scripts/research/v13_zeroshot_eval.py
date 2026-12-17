"""Fast online Ab + TCR zero-shot evaluation suite for V12/V13 BERT pretraining.

Activate pllm, then run standalone verification on GPU/CPU:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/v13_zeroshot_eval.py \
    --smoke-random

Covers 5 pure zero-shot benchmarks (no supervised probe fitting):
  1. Ab m396 mutational affinity (single WT forward LLR Spearman)
  2. Ab-Ag binding (relation-slot logit(<binding>)-logit(<nonbinding>) AUROC/AUPRC)
  3. Ab SAb23H2 CDR1-3 H/L infilling (1-step masked argmax AAR)
  4. TCR IMMREP25 TCR-pMHC binding (20-group macro AUROC via relation logit)
  5. TCR CDR-alpha3 & CDR-beta3 infilling (1-step masked argmax AAR)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.region_mlm import AMINO_ACIDS
from scripts.research.bert_mlm_objectives import for_model

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
AB_AG_BINDING_PATH = ROOT / 'data/downstream/ab_antigen_sequence_v1/binding.jsonl'
SAB23H2_DIR = ROOT / 'data/downstream/cdr_infilling/sab23h2_converted'
TCR_CDR_DIR = ROOT / 'data/downstream/cdr_infilling/tcr'
IMMREP25_PATH = ROOT / 'data/downstream/immrep25/immrep2025_for_release.tsv'
M396_CSV_PATH = ROOT / 'data/downstream/in_silico/Desautels_insilico_data.csv'
M396_WT_FASTA = ROOT / 'data/downstream/in_silico/rcsb_pdb_2G75_vr.fasta'
GDPA1_CSV_PATH = ROOT / 'data/downstream/dev/GDPa1_v1.2_20250814.csv'
SPECIFICITY_CSV_PATH = ROOT / 'data/downstream/specificity/hd-0_flu-1_cov-2.csv'
GDPA1_MAIN_PROPS = ('HIC', 'PR_CHO', 'AC-SINS_pH7.4', 'Tm2')
GDPA1_ALL_PROPS = ('HIC', 'PR_CHO', 'AC-SINS_pH7.4', 'Tm2', 'Titer')
M396_FAB_HEAVY_SPLIT = 247
M396_SCORE_COLS = (
    'FoldX_Average_Whole_Model_DDG',
    'FoldX_Average_Interface_Only_DDG',
    'Rosetta_Flex_DDG',
    'Rosetta_Total_Energy_DDG',
    'MMGBSA',
    'Statium',
)

_CACHE: dict[str, object] = {}


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Tie-aware average ranks (1-based) in pure numpy."""
    order = np.argsort(x, kind='mergesort')
    sorted_x = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearmanr(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _average_ranks(x), _average_ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0 else 0.0


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _average_ranks(y_score)
    pos_rank_sum = float(np.sum(ranks[y_true == 1]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind='mergesort')
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def _autocast(device: torch.device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


def _gather_list(local_items: list, rank: int, world: int) -> list:
    if world <= 1:
        return local_items
    packets = [None] * world
    torch.distributed.all_gather_object(packets, local_items)
    merged = []
    for pkt in packets:
        if pkt:
            merged.extend(pkt)
    return merged


def _load_m396_data() -> tuple[str, str, list[tuple[str, str]], dict[str, np.ndarray]]:
    if 'm396' not in _CACHE:
        lines = [ln.strip() for ln in M396_WT_FASTA.read_text().splitlines() if ln.strip()]
        wt_h, wt_l = None, None
        for i in range(0, len(lines), 2):
            hdr, seq = lines[i].lower(), lines[i + 1].strip()
            if 'heavy' in hdr:
                wt_h = seq
            elif 'light' in hdr:
                wt_l = seq
        if not wt_h or not wt_l:
            raise ValueError(f'Missing m396 WT chains in {M396_WT_FASTA}')
        muts = []
        energies = {col: [] for col in M396_SCORE_COLS}
        with M396_CSV_PATH.open() as handle:
            for row in csv.DictReader(handle):
                if any(not (row.get(c) or '').strip() for c in M396_SCORE_COLS):
                    continue
                vals = [float(row[c]) for c in M396_SCORE_COLS]
                if not all(np.isfinite(vals)):
                    continue
                full_seq = row['Antibody_Sequence']
                muts.append((full_seq[:len(wt_h)], full_seq[M396_FAB_HEAVY_SPLIT:M396_FAB_HEAVY_SPLIT + len(wt_l)]))
                for col, v in zip(M396_SCORE_COLS, vals):
                    energies[col].append(-v)
        _CACHE['m396'] = (wt_h, wt_l, muts, {c: np.array(v, dtype=np.float64) for c, v in energies.items()})
    return _CACHE['m396']


def _eval_m396(model, collator, device: torch.device, rank: int, world: int) -> dict:
    """Zero-shot WT unmasked LLR Spearman on Desautels m396 (rank 0 only, <0.5s)."""
    result = None
    if rank == 0:
        wt_h, wt_l, muts, neg_energies = _load_m396_data()
        rec = BioSeqRecord(
            [BioSeqChain(wt_h, 'antibody_heavy'), BioSeqChain(wt_l, 'antibody_light')],
            task_type='antibody',
            source='m396_wt',
        )
        raw = collator([rec])
        batch = {k: v.to(device) for k, v in raw.items()}
        with _autocast(device):
            logits, _ = model.denoise(**model.feature_args(batch))
        aa_ids = torch.tensor(model.tokenizer.encode_residues(AMINO_ACIDS), device=logits.device, dtype=torch.long)
        aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

        def chain_llr(seq: str, role_name: str) -> np.ndarray:
            mask = (
                raw['role_ids'][0].eq(CHAIN_ROLE_TO_ID[role_name])
                & raw['residue_mask'][0].bool()
                & raw['attention_mask'][0].bool()
            )
            chain_logits = logits[0, mask][:, aa_ids].float()
            if chain_logits.shape != (len(seq), 20):
                raise ValueError(f'm396 {role_name} shape mismatch: {tuple(chain_logits.shape)}')
            logp = F.log_softmax(chain_logits, dim=-1)
            wt_idx = torch.tensor([aa_to_idx[c] for c in seq], device=logp.device, dtype=torch.long)
            llr = (logp - logp.gather(-1, wt_idx.unsqueeze(-1))).cpu().numpy().astype(np.float32)
            llr[np.arange(len(seq)), wt_idx.cpu().numpy()] = 0.0
            return llr

        llr_h = chain_llr(wt_h, 'antibody_heavy')
        llr_l = chain_llr(wt_l, 'antibody_light')
        scores = np.zeros(len(muts), dtype=np.float64)
        for i, (mh, ml) in enumerate(muts):
            s = 0.0
            for pos, (w_ch, m_ch) in enumerate(zip(wt_h, mh)):
                if w_ch != m_ch and m_ch in aa_to_idx:
                    s += float(llr_h[pos, aa_to_idx[m_ch]])
            for pos, (w_ch, m_ch) in enumerate(zip(wt_l, ml)):
                if w_ch != m_ch and m_ch in aa_to_idx:
                    s += float(llr_l[pos, aa_to_idx[m_ch]])
            scores[i] = s
        result = {col: _spearmanr(scores, neg_energies[col]) for col in M396_SCORE_COLS}
        result['mean_spearman_favorable'] = float(np.mean([result[c] for c in M396_SCORE_COLS]))
    if world > 1:
        box = [result]
        torch.distributed.broadcast_object_list(box, src=0)
        result = box[0]
    return result


def _load_ab_ag_binding() -> list[dict]:
    if 'ab_ag_binding' not in _CACHE:
        rows = []
        for line in AB_AG_BINDING_PATH.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('antigen') and (r.get('heavy') or r.get('light')):
                rows.append(r)
        _CACHE['ab_ag_binding'] = rows
    return _CACHE['ab_ag_binding']


def _score_relation_records(
    model,
    collator,
    records: list[BioSeqRecord],
    device: torch.device,
    batch_size: int,
    *,
    expected_relations: int = 1,
) -> list[float]:
    tok = model.tokenizer
    mask_id = tok.mask_token_id
    bind_id = tok.special_id('<binding>')
    nonbind_id = tok.special_id('<nonbinding>')
    scores = []
    for start in range(0, len(records), batch_size):
        sub = records[start:start + batch_size]
        raw = collator(sub)
        rel_mask = raw['explicit_relation_mask'].bool()
        inp = raw['input_ids'].masked_fill(rel_mask, mask_id)
        batch = {k: (inp if k == 'input_ids' else v).to(device) for k, v in raw.items()}
        with _autocast(device):
            logits, _ = model.denoise(**model.feature_args(batch))
        logits_f = logits.float()
        for row_i in range(len(sub)):
            pos = rel_mask[row_i].nonzero(as_tuple=True)[0]
            if len(pos) != expected_relations:
                raise ValueError(f'Expected {expected_relations} relation slot(s), found {len(pos)}')
            p = int(pos[-1])
            scores.append(float(logits_f[row_i, p, bind_id] - logits_f[row_i, p, nonbind_id]))
    return scores


def _eval_ab_ag_binding(model, collator, device: torch.device, rank: int, world: int, batch_size: int) -> dict:
    rows = _load_ab_ag_binding()
    max_len = model.config.max_length
    valid_items = []
    for idx, r in enumerate(rows):
        chains = [BioSeqChain(r['antigen'], 'antigen')]
        if r.get('heavy'):
            chains.append(BioSeqChain(r['heavy'], 'antibody_heavy'))
        if r.get('light'):
            chains.append(BioSeqChain(r['light'], 'antibody_light'))
        # Skip records whose antigen would exceed max_length budget
        if sum(len(c.sequence) for c in chains) + 400 > max_len:
            continue
        rec = BioSeqRecord(chains, task_type='antibody_antigen', source='ab_ag_binding',
                           labels={'relation': 'binding'})
        valid_items.append((idx, rec, int(float(r['label']) > 0.5)))

    local_slice = valid_items[rank::world]
    local_scores = _score_relation_records(
        model, collator, [x[1] for x in local_slice], device, batch_size, expected_relations=1
    )
    local_out = [(local_slice[i][0], local_slice[i][2], local_scores[i]) for i in range(len(local_slice))]
    merged = _gather_list(local_out, rank, world)
    y_true = np.array([x[1] for x in merged], dtype=np.int64)
    y_score = np.array([x[2] for x in merged], dtype=np.float64)
    return dict(
        auroc=_roc_auc(y_true, y_score),
        auprc=_average_precision(y_true, y_score),
        records=int(len(merged)),
    )


def _eval_cdr_infilling_subset(
    model,
    collator,
    items: list[tuple[BioSeqRecord, str, int, int]],
    device: torch.device,
    rank: int,
    world: int,
    batch_size: int,
) -> tuple[int, int]:
    """1-step whole-CDR masked argmax recovery on (record, role_name, start_0idx, end_0idx_incl)."""
    tok = model.tokenizer
    mask_id = tok.mask_token_id
    local = items[rank::world]
    correct, total = 0, 0
    for start in range(0, len(local), batch_size):
        sub = local[start:start + batch_size]
        raw = collator([x[0] for x in sub])
        truth = raw['input_ids'].clone()
        inp = raw['input_ids'].clone()
        if 'explicit_relation_mask' in raw:
            inp.masked_fill_(raw['explicit_relation_mask'].bool(), mask_id)
        span_mask = torch.zeros_like(truth, dtype=torch.bool)
        for row_i, (_, role_name, s0, e0) in enumerate(sub):
            role_id = CHAIN_ROLE_TO_ID[role_name]
            # position_ids are 1-indexed per chain
            m = (
                raw['role_ids'][row_i].eq(role_id)
                & raw['residue_mask'][row_i].bool()
                & raw['attention_mask'][row_i].bool()
                & raw['position_ids'][row_i].ge(s0 + 1)
                & raw['position_ids'][row_i].le(e0 + 1)
            )
            span_mask[row_i] = m
        inp.masked_fill_(span_mask, mask_id)
        batch = {k: (inp if k == 'input_ids' else v).to(device) for k, v in raw.items()}
        with _autocast(device):
            logits, _ = model.denoise(**model.feature_args(batch))
        preds = logits.argmax(-1).cpu()
        correct += int(preds[span_mask].eq(truth[span_mask]).sum())
        total += int(span_mask.sum())
    if world > 1:
        t = torch.tensor([correct, total], dtype=torch.long, device=device)
        torch.distributed.all_reduce(t)
        correct, total = int(t[0]), int(t[1])
    return correct, total


def _eval_sab23h2_cdr(model, collator, device: torch.device, rank: int, world: int, batch_size: int) -> dict:
    regions = (
        ('cdrh1', 'antibody_heavy'),
        ('cdrh2', 'antibody_heavy'),
        ('cdrh3', 'antibody_heavy'),
        ('cdrl1', 'antibody_light'),
        ('cdrl2', 'antibody_light'),
        ('cdrl3', 'antibody_light'),
    )
    aars = {}
    for region, role_name in regions:
        key = f'sab23h2_{region}'
        if key not in _CACHE:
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
                    task_type='antibody',
                    source='sab23h2',
                )
                items.append((rec, role_name, int(s0), int(e0)))
            _CACHE[key] = items
        correct, total = _eval_cdr_infilling_subset(model, collator, _CACHE[key], device, rank, world, batch_size)
        aars[region] = float(correct / max(1, total))
    aars['macro_aar'] = float(np.mean([aars[r] for r, _ in regions]))
    return aars


def _eval_tcr_cdr(model, collator, device: torch.device, rank: int, world: int, batch_size: int) -> dict:
    specs = (
        ('cdr_beta3', 'tcr_beta'),
        ('cdr_alpha3', 'tcr_alpha'),
    )
    aars = {}
    for region, role_name in specs:
        key = f'tcr_{region}'
        if key not in _CACHE:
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
                    task_type='tcr',
                    source='tcr_cdr',
                )
                items.append((rec, role_name, int(s0), int(e0)))
            _CACHE[key] = items
        correct, total = _eval_cdr_infilling_subset(model, collator, _CACHE[key], device, rank, world, batch_size)
        aars[region] = float(correct / max(1, total))
    return aars


def _load_immrep25() -> list[tuple[int, BioSeqRecord, str, int]]:
    if 'immrep25' not in _CACHE:
        items = []
        with IMMREP25_PATH.open() as handle:
            for idx, row in enumerate(csv.DictReader(handle, delimiter='\t')):
                chains = [
                    BioSeqChain(row['peptide'], 'peptide'),
                    BioSeqChain(row['hla_sequence'], 'mhc'),
                    BioSeqChain(row['tcrb_trimmed'], 'tcr_beta'),
                    BioSeqChain(row['tcra_trimmed'], 'tcr_alpha'),
                ]
                rec = BioSeqRecord(chains, task_type='tcr_pmhc', source='immrep25',
                                   labels={'relation': 'binding'})
                group = f"{row['hla']}|{row['peptide']}"
                items.append((idx, rec, group, int(row['label'])))
        _CACHE['immrep25'] = items
    return _CACHE['immrep25']


def _eval_immrep25(model, collator, device: torch.device, rank: int, world: int, batch_size: int) -> dict:
    items = _load_immrep25()
    local_slice = items[rank::world]
    local_scores = _score_relation_records(
        model, collator, [x[1] for x in local_slice], device, batch_size, expected_relations=2
    )
    local_out = [(local_slice[i][0], local_slice[i][2], local_slice[i][3], local_scores[i])
                 for i in range(len(local_slice))]
    merged = _gather_list(local_out, rank, world)
    by_group: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    all_y, all_s = [], []
    for _, grp, y, s in merged:
        by_group[grp][0].append(y)
        by_group[grp][1].append(s)
        all_y.append(y)
        all_s.append(s)
    group_aurocs = {grp: _roc_auc(ys, ss) for grp, (ys, ss) in sorted(by_group.items())}
    return dict(
        macro_auroc=float(np.mean(list(group_aurocs.values()))),
        global_auroc=_roc_auc(all_y, all_s),
        groups=len(group_aurocs),
        records=int(len(merged)),
    )


def _make_collator_for_model(model, *, representation: bool = False):
    """Build the matching collator for V12/V13/V14/V14.1/V14.2/V14.3 BERT or Diffusion clean representation."""
    from dllm.pipelines.immune_llada.fixed_chain.v14_3 import V143DiffusionCollator, V143DiffusionModel
    if isinstance(model, V143DiffusionModel):
        collator = V143DiffusionCollator(model.config)
        if representation:
            collator.mode = 'representation'
        return collator
    from dllm.pipelines.immune_llada.fixed_chain.v14_1 import V141DiffusionCollator, V141DiffusionModel
    if isinstance(model, V141DiffusionModel):
        collator = V141DiffusionCollator(model.config)
        if representation:
            collator.mode = 'representation'
        return collator
    from dllm.pipelines.immune_llada.fixed_chain.v14_diffusion import V14Collator, V14DiffusionModel
    if isinstance(model, V14DiffusionModel):
        collator = V14Collator(model.config)
        if representation:
            collator.mode = 'representation'
        return collator
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import V12DiffusionModel
    if isinstance(model, V12DiffusionModel):
        from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator
        collator = V12Collator(model.config)
        if representation:
            collator.mode = 'representation'
        return collator
    collator_cls, _, _, _ = for_model(model)
    return collator_cls(model.config)


@torch.no_grad()
def zeroshot_validation(model, device: torch.device, rank: int = 0, world: int = 1, batch_size: int = 32) -> dict:
    """Run all 5 Ab + TCR zero-shot benchmarks across DDP ranks and return flat + nested dicts."""
    t0 = time.time()
    collator = _make_collator_for_model(model, representation=False)
    was_training = model.training
    model.eval()
    try:
        m396 = _eval_m396(model, collator, device, rank, world)
        ab_ag = _eval_ab_ag_binding(model, collator, device, rank, world, batch_size)
        sab23h2 = _eval_sab23h2_cdr(model, collator, device, rank, world, batch_size)
        immrep25 = _eval_immrep25(model, collator, device, rank, world, batch_size)
        tcr_cdr = _eval_tcr_cdr(model, collator, device, rank, world, batch_size)
    finally:
        model.train(was_training)

    elapsed = round(time.time() - t0, 2)
    flat = {
        'zeroshot/ab_m396_mean_spearman': m396['mean_spearman_favorable'],
        'zeroshot/ab_ag_binding_auroc': ab_ag['auroc'],
        'zeroshot/ab_ag_binding_auprc': ab_ag['auprc'],
        'zeroshot/ab_sab23h2_cdrh3_aar': sab23h2['cdrh3'],
        'zeroshot/ab_sab23h2_macro_aar': sab23h2['macro_aar'],
        'zeroshot/tcr_immrep25_macro_auroc': immrep25['macro_auroc'],
        'zeroshot/tcr_immrep25_global_auroc': immrep25['global_auroc'],
        'zeroshot/tcr_cdr_beta3_aar': tcr_cdr['cdr_beta3'],
        'zeroshot/tcr_cdr_alpha3_aar': tcr_cdr['cdr_alpha3'],
        'zeroshot/elapsed_seconds': elapsed,
    }
    return dict(
        flat=flat,
        ab_m396=m396,
        ab_ag_binding=ab_ag,
        ab_sab23h2=sab23h2,
        tcr_immrep25=immrep25,
        tcr_cdr=tcr_cdr,
        elapsed_seconds=elapsed,
    )


@torch.no_grad()
def _extract_clean_embeddings(model, collator, records: list[BioSeqRecord], device: torch.device, batch_size: int = 32) -> np.ndarray:
    """Clean frozen-backbone observed-residue mean-pool embeddings [N, D]."""
    mask_id = model.tokenizer.mask_token_id
    vecs = []
    for start in range(0, len(records), batch_size):
        sub = records[start:start + batch_size]
        raw = collator(sub)
        inp = raw['input_ids'].clone()
        if 'explicit_relation_mask' in raw:
            inp.masked_fill_(raw['explicit_relation_mask'].bool(), mask_id)
        batch = {k: (inp if k == 'input_ids' else v).to(device) for k, v in raw.items()}
        with _autocast(device):
            _, hidden = model.denoise(**model.feature_args(batch), output_hidden_states=True)
        res_mask = (raw['residue_mask'].bool() & raw['attention_mask'].bool()).to(device)
        pooled = (hidden.float() * res_mask.unsqueeze(-1)).sum(1) / res_mask.sum(1, keepdim=True).clamp_min(1)
        vecs.append(pooled.cpu().numpy())
    return np.concatenate(vecs, axis=0).astype(np.float64)


def _standardize(x_tr: np.ndarray, x_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (x_tr - mu) / sd, (x_va - mu) / sd


def _ridge_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, alpha: float = 100.0) -> np.ndarray:
    x_tr_s, x_va_s = _standardize(x_tr, x_va)
    y_mu = y_tr.mean()
    y_c = y_tr - y_mu
    n, d = x_tr_s.shape
    if n < d:
        # Dual form: X^T (X X^T + alpha I)^-1 y
        gram = x_tr_s @ x_tr_s.T + alpha * np.eye(n, dtype=np.float64)
        dual = np.linalg.solve(gram, y_c)
        return x_va_s @ (x_tr_s.T @ dual) + y_mu
    a = x_tr_s.T @ x_tr_s + alpha * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(a, x_tr_s.T @ y_c)
    return x_va_s @ w + y_mu


def _logreg_probs(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, n_classes: int, l2: float = 10.0) -> np.ndarray:
    """Deterministic L2-regularized multinomial/binary logistic regression in pure PyTorch."""
    x_tr_s, x_va_s = _standardize(x_tr, x_va)
    xt = torch.from_numpy(x_tr_s).float()
    yt = torch.from_numpy(y_tr).long()
    xv = torch.from_numpy(x_va_s).float()
    w = torch.zeros((xt.shape[1], n_classes), dtype=torch.float32, requires_grad=True)
    b = torch.zeros(n_classes, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=100, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        logits = xt @ w + b
        loss = F.cross_entropy(logits, yt) + 0.5 * (l2 / len(yt)) * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return F.softmax(xv @ w + b, dim=-1).numpy()


@torch.no_grad()
def _eval_specificity_probe(model, collator, device, batch_size):
    """Score the existing five-fold HD/Flu/CoV specificity probe."""
    spec_recs, spec_labels = [], []
    with SPECIFICITY_CSV_PATH.open() as handle:
        for row in csv.DictReader(handle):
            h, l = row['h_sequence'].strip(), row['l_sequence'].strip()
            if (not h or not l or len(h) + 1 > model.config.first_chain_capacity
                    or len(l) + 1 > model.config.second_chain_capacity):
                continue
            spec_recs.append(BioSeqRecord(
                [BioSeqChain(h, 'antibody_heavy'), BioSeqChain(l, 'antibody_light')],
                task_type='antibody', source='specificity',
            ))
            spec_labels.append(int(row['label']))
    spec_x = _extract_clean_embeddings(model, collator, spec_recs, device, batch_size)
    spec_y = np.array(spec_labels, dtype=np.int64)
    spec_n = int(len(spec_y))
    # Deterministic 5-fold stratified assignment
    folds = np.zeros(len(spec_y), dtype=np.int64)
    for cls_id in (0, 1, 2):
        cls_idx = np.where(spec_y == cls_id)[0]
        folds[cls_idx] = np.arange(len(cls_idx)) % 5
    spec_preds = np.zeros(len(spec_y), dtype=np.int64)
    for fold in range(5):
        tr, va = (folds != fold), (folds == fold)
        probs = _logreg_probs(spec_x[tr], spec_y[tr], spec_x[va], n_classes=3, l2=10.0)
        spec_preds[va] = probs.argmax(axis=-1)
    spec_acc = float(np.mean(spec_preds == spec_y))
    f1s = []
    for cls_id in (0, 1, 2):
        tp = float(np.sum((spec_preds == cls_id) & (spec_y == cls_id)))
        fp = float(np.sum((spec_preds == cls_id) & (spec_y != cls_id)))
        fn = float(np.sum((spec_preds != cls_id) & (spec_y == cls_id)))
        f1s.append(2 * tp / max(1.0, 2 * tp + fp + fn))
    spec_macro_f1 = float(np.mean(f1s))
    return spec_acc, spec_macro_f1, spec_n


@torch.no_grad()
def representation_probe_validation(
    model,
    index: dict | None,
    device: torch.device,
    batch_size: int = 32,
    gdpa1_only: bool = False,
) -> dict:
    """Clean frozen-backbone representation probes (GDPa1, optionally Specificity & V10 TCR/Relation Probe)."""
    t0 = time.time()
    collator = _make_collator_for_model(model, representation=True)
    was_training = model.training
    model.eval()
    spec_acc, spec_macro_f1, spec_n = None, None, 0
    probe_sources = {}
    probe_macro_auroc = None
    try:
        # 1. GDPa1 Developability (5-fold hierarchical_cluster_fold Ridge Spearman)
        gdp_recs, gdp_folds, gdp_vals = [], [], {p: [] for p in GDPA1_ALL_PROPS}
        with GDPA1_CSV_PATH.open() as handle:
            for row in csv.DictReader(handle):
                vh, vl = row['vh_protein_sequence'].strip(), row['vl_protein_sequence'].strip()
                if (not vh or not vl or len(vh) + 1 > model.config.first_chain_capacity
                        or len(vl) + 1 > model.config.second_chain_capacity):
                    continue
                gdp_recs.append(BioSeqRecord(
                    [BioSeqChain(vh, 'antibody_heavy'), BioSeqChain(vl, 'antibody_light')],
                    task_type='antibody', source='gdpa1',
                ))
                gdp_folds.append(int(row['hierarchical_cluster_fold']))
                for p in GDPA1_ALL_PROPS:
                    raw_v = (row.get(p) or '').strip()
                    gdp_vals[p].append(float(raw_v) if raw_v else float('nan'))
        gdp_x = _extract_clean_embeddings(model, collator, gdp_recs, device, batch_size)
        gdp_folds_arr = np.array(gdp_folds, dtype=np.int64)
        gdp_scores = {}
        for prop in GDPA1_ALL_PROPS:
            y = np.array(gdp_vals[prop], dtype=np.float64)
            valid = np.isfinite(y)
            preds = np.full_like(y, np.nan)
            for fold in sorted(set(gdp_folds_arr[valid].tolist())):
                tr = valid & (gdp_folds_arr != fold)
                va = valid & (gdp_folds_arr == fold)
                if tr.sum() > 5 and va.sum() > 0:
                    preds[va] = _ridge_predict(gdp_x[tr], y[tr], gdp_x[va], alpha=100.0)
            ok = valid & np.isfinite(preds)
            gdp_scores[prop] = _spearmanr(preds[ok], y[ok])
        gdp_scores['main4_mean_spearman'] = float(np.mean([gdp_scores[p] for p in GDPA1_MAIN_PROPS]))

        if not gdpa1_only:
            spec_acc, spec_macro_f1, spec_n = _eval_specificity_probe(model, collator, device, batch_size)

            # 3. V10 TCR/Relation Frozen-Backbone Linear Probe (if index provided)
            if index is not None and 'files' in index and 'probe_train' in index['files']:
                tr_rows = [json.loads(ln) for ln in Path(index['files']['probe_train']['path']).read_text().splitlines() if ln.strip()]
                va_rows = [json.loads(ln) for ln in Path(index['files']['probe_valid']['path']).read_text().splitlines() if ln.strip()]
                tr_x = _extract_clean_embeddings(model, collator, [BioSeqRecord.from_prepared_dict(r['record']) for r in tr_rows], device, batch_size)
                va_x = _extract_clean_embeddings(model, collator, [BioSeqRecord.from_prepared_dict(r['record']) for r in va_rows], device, batch_size)
                for src in sorted({r['source_group'] for r in va_rows}):
                    tr_i = [i for i, r in enumerate(tr_rows) if r['source_group'] == src]
                    va_i = [i for i, r in enumerate(va_rows) if r['source_group'] == src]
                    y_tr = np.array([tr_rows[i]['record']['labels']['relation'] == 'binding' for i in tr_i], dtype=np.int64)
                    y_va = np.array([va_rows[i]['record']['labels']['relation'] == 'binding' for i in va_i], dtype=np.int64)
                    if len(set(y_tr.tolist())) == 2 and len(set(y_va.tolist())) == 2:
                        probs = _logreg_probs(tr_x[tr_i], y_tr, va_x[va_i], n_classes=2, l2=10.0)[:, 1]
                        probe_sources[src] = dict(auroc=_roc_auc(y_va, probs), auprc=_average_precision(y_va, probs))
                if probe_sources:
                    probe_macro_auroc = float(np.mean([v['auroc'] for v in probe_sources.values()]))
    finally:
        model.train(was_training)

    elapsed = round(time.time() - t0, 2)
    flat = {
        'repr/ab_gdpa1_main4_spearman': gdp_scores['main4_mean_spearman'],
        'repr/elapsed_seconds': elapsed,
    }
    if spec_acc is not None:
        flat['repr/ab_specificity_acc'] = spec_acc
        flat['repr/ab_specificity_macro_f1'] = spec_macro_f1
    if probe_macro_auroc is not None:
        flat['repr/tcr_relation_probe_macro_auroc'] = probe_macro_auroc
    return dict(
        flat=flat,
        gdpa1=gdp_scores,
        specificity=None if spec_acc is None else dict(accuracy=spec_acc, macro_f1=spec_macro_f1, records=spec_n),
        relation_probe=None if gdpa1_only else dict(sources=probe_sources, macro_auroc=probe_macro_auroc),
        elapsed_seconds=elapsed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--smoke-random', action='store_true')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.smoke_random:
        from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
        from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import V13Model, model_dimensions
        cfg = replace(FixedChainConfig(), **model_dimensions('77m'))
        model = V13Model(cfg).to(device).eval()
    elif args.checkpoint:
        from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import V13Model
        model = V13Model.from_pretrained(args.checkpoint).to(device).eval()
    else:
        raise ValueError('Provide --checkpoint or --smoke-random')
    res = zeroshot_validation(model, device, rank=0, world=1, batch_size=args.batch_size)
    print(json.dumps(res['flat'], indent=2))


if __name__ == '__main__':
    main()
