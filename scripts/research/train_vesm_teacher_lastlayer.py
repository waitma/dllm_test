"""Unified External-Teacher Last-Layer VESM Co-Distillation Trainer (Ab / Nb / TCR).

Strictly follows official VESM Round-1 protocol:
- Freezes ALL parameters except the last 1 transformer layer + final norm + MLM head.
- Refuses to update frozen general protein anchors (esmc_600m, esm2_650m, dplm_650m).
- Trains directly on the shared Jagged Memmap LLR Cache exported for V12 (zero duplicate cache).
- Re-maps cached consensus LLR into each teacher's native (mu_T, sigma_T) scale so there is
  zero scale shock at step 0, using pure non-WT LLR MSE loss (head_lr_mult=2.0).
- Supports 1-GPU local smoke tests and 8-GPU DDP on Zenith low_priority with atomic receipts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any

import numpy as np
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator
from scripts.research.ab_vesm_teachers import (
    AMINO_ACIDS,
    TeacherEnsembleSpec,
    is_clean_aa20,
    non_wt_stats,
    observed_chain_seq,
    shard_cache_name,
)
from scripts.research.immune_vesm_domain_teachers import (
    CDR3_ONLY_TCR_TEACHERS,
    TCRA_ROLE_ID,
    TCRB_ROLE_ID,
    VHH_ROLE_ID,
    VNAR_ROLE_ID,
    load_domain_teacher,
)

FROZEN_ANCHOR_TEACHERS = frozenset({'esmc_600m', 'esm2_650m', 'dplm_650m'})

AB_H_ROLE = CHAIN_ROLE_TO_ID['antibody_heavy']
AB_L_ROLE = CHAIN_ROLE_TO_ID['antibody_light']


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def _split_decay_params(named_params: list[tuple[str, torch.nn.Parameter]]) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    decay, no_decay = [], []
    for n, p in named_params:
        if not p.requires_grad:
            continue
        if n.endswith('.bias') or n == 'bias' or 'layernorm' in n.lower() or 'layer_norm' in n.lower() or '.norm.' in n.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return decay, no_decay


def unfreeze_last_layers_and_head(
    teacher_name: str,
    model: torch.nn.Module,
    num_last_layers: int = 1,
) -> dict[str, Any]:
    """Freeze all parameters, then unfreeze ONLY last `num_last_layers` transformer blocks + final LN + MLM head."""
    if teacher_name in FROZEN_ANCHOR_TEACHERS:
        raise ValueError(f'Teacher {teacher_name} is a frozen general protein anchor and MUST NOT be updated')
    if num_last_layers < 1:
        raise ValueError(f'num_last_layers must be >= 1, got {num_last_layers}')

    for p in model.parameters():
        p.requires_grad = False

    all_names = [n for n, _ in model.named_parameters()]

    # Detect max layer index for the transformer stack
    layer_patterns = [
        r'^(AbRep\.encoder_blocks)\.(\d+)\.',
        r'^(bert\.encoder\.layer)\.(\d+)\.',
        r'^(roformer\.encoder\.layer)\.(\d+)\.',
        r'^(roberta\.encoder\.layer)\.(\d+)\.',
        r'^(esm\.encoder\.layer)\.(\d+)\.',
        r'^(blocks)\.(\d+)\.',
        r'^(layers)\.(\d+)\.',
    ]
    matched_prefix = None
    layer_indices: set[int] = set()
    for pat in layer_patterns:
        rx = re.compile(pat)
        for n in all_names:
            m = rx.match(n)
            if m:
                matched_prefix = m.group(1)
                layer_indices.add(int(m.group(2)))
        if matched_prefix is not None:
            break
    if matched_prefix is None or not layer_indices:
        raise ValueError(f'Could not detect transformer layer stack for {teacher_name}: tail={all_names[-8:]}')

    sorted_layers = sorted(layer_indices)
    max_idx = sorted_layers[-1]
    if num_last_layers >= len(sorted_layers):
        raise ValueError(
            f'Refusing to unfreeze all {len(sorted_layers)} layers of {teacher_name} '
            f'(requested num_last_layers={num_last_layers}); keep large teachers partial-frozen'
        )
    selected_layers = sorted_layers[-num_last_layers:]
    selected_prefixes = {idx: f'{matched_prefix}.{idx}.' for idx in selected_layers}
    last_block_prefix = f'{matched_prefix}.{max_idx}.'
    head_prefixes = (
        'AbRep.layer_norm_after_encoder_blocks.',
        'AbHead.',
        'cls.predictions.',
        'esm.encoder.emb_layer_norm_after.',
        'emb_layer_norm_after.',
        'lm_head.',
        'norm.',
        'lm_dense.',
        'lm_ln.',
        'lm_out.',
    )

    layer_named_params: dict[int, list[tuple[str, torch.nn.Parameter]]] = {idx: [] for idx in selected_layers}
    head_named_params: list[tuple[str, torch.nn.Parameter]] = []
    body_params: list[torch.nn.Parameter] = []
    head_params: list[torch.nn.Parameter] = []
    trainable_names: list[str] = []

    for n, p in model.named_parameters():
        if 'embedding' in n.lower() or n.startswith('embed.') or n.startswith('embed_tokens.'):
            continue
        matched_layer = None
        for idx, pref in selected_prefixes.items():
            if n.startswith(pref):
                matched_layer = idx
                break
        if matched_layer is not None:
            p.requires_grad = True
            layer_named_params[matched_layer].append((n, p))
            body_params.append(p)
            trainable_names.append(n)
        elif any(n.startswith(hp) for hp in head_prefixes):
            p.requires_grad = True
            head_named_params.append((n, p))
            head_params.append(p)
            trainable_names.append(n)

    total_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not body_params or not head_params or n_trainable <= 0 or n_trainable >= total_params:
        raise ValueError(
            f'Invalid last-layer unfreeze for {teacher_name}: '
            f'body={len(body_params)}, head={len(head_params)}, trainable={n_trainable}/{total_params}'
        )
    return {
        'teacher_name': teacher_name,
        'last_block_prefix': last_block_prefix,
        'selected_layers': selected_layers,
        'num_last_layers': len(selected_layers),
        'n_trainable_tensors': len(trainable_names),
        'n_total_tensors': len(all_names),
        'trainable_params': int(n_trainable),
        'total_params': int(total_params),
        'trainable_names': trainable_names,
        'body_params': body_params,
        'head_params': head_params,
        'layer_named_params': layer_named_params,
        'head_named_params': head_named_params,
    }


# Backwards-compatible alias
unfreeze_last_layer_and_head = unfreeze_last_layers_and_head


class CachedTeacherSampleStream:
    """Iterate over (chain_input, local_positions, wt_aa20, llr_fp16) from V10 index + Jagged LLR cache."""

    def __init__(
        self,
        domain: str,
        teacher_name: str,
        index_path: Path,
        llr_cache_dir: Path,
        v12_config: FixedChainConfig,
        split: str = 'train',
        rank: int = 0,
        world_size: int = 1,
        seed: int = 20261126,
        max_residues: int = 512,
    ):
        self.domain = domain
        self.teacher_name = teacher_name
        self.llr_cache_dir = llr_cache_dir
        self.collator = V12Collator(v12_config)
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.max_residues = int(max_residues)

        idx_data = json.loads(index_path.read_text())
        self.shards = [s for s in idx_data['shards'] if s['split'] == split]
        if not self.shards:
            raise ValueError(f'No {split} shards found in {index_path}')

    def _extract_examples(self, rdict: dict, pos_arr: np.ndarray, wt_arr: np.ndarray, llr_arr: np.ndarray) -> list[dict]:
        """Map V12 token positions to teacher-specific chain sequences and local residue indices."""
        if len(pos_arr) == 0:
            return []
        ren = self.collator([rdict])
        roles_1d = ren['role_ids'][0].numpy()
        cdrs_1d = ren['cdr_region_ids'][0].numpy()
        res_1d = (ren['residue_mask'][0] & ren['attention_mask'][0]).numpy()

        # Build map: v12_pos -> index in (pos_arr, wt_arr, llr_arr)
        pos_to_k = {int(p): k for k, p in enumerate(pos_arr)}
        out = []

        if self.domain == 'ab':
            vh, vl = None, None
            for ci, rn in enumerate(rdict['chain_roles']):
                s, _ = observed_chain_seq(rdict, ci)
                if rn == 'antibody_heavy' and s:
                    vh = s
                elif rn == 'antibody_light' and s:
                    vl = s
            if not vh and not vl:
                return []
            if (len(vh) if vh else 0) + (len(vl) if vl else 0) > self.max_residues:
                return []
            # Paired teachers take (vh, vl)
            h_local, l_local = [], []
            for rid, seq_s, dst in ((AB_H_ROLE, vh, h_local), (AB_L_ROLE, vl, l_local)):
                if not seq_s or len(seq_s) > self.max_residues:
                    continue
                pos_all = np.flatnonzero(res_1d & (roles_1d == rid))
                if len(pos_all) != len(seq_s):
                    continue
                for loc_i, v_p in enumerate(pos_all):
                    k = pos_to_k.get(int(v_p))
                    if k is not None:
                        dst.append((loc_i, k))
            if h_local or l_local:
                out.append({
                    'kind': 'paired_ab',
                    'vh': vh, 'vl': vl,
                    'h_pairs': h_local, 'l_pairs': l_local,
                    'wt': wt_arr, 'llr': llr_arr,
                })
        elif self.domain == 'nb':
            for ci, rn in enumerate(rdict['chain_roles']):
                if rn not in ('nanobody_vhh', 'nanobody_vnar'):
                    continue
                seq_s, _ = observed_chain_seq(rdict, ci)
                if not seq_s or len(seq_s) > self.max_residues:
                    continue
                rid = VHH_ROLE_ID if rn == 'nanobody_vhh' else VNAR_ROLE_ID
                pos_all = np.flatnonzero(res_1d & (roles_1d == rid))
                if len(pos_all) != len(seq_s):
                    continue
                loc_pairs = []
                for loc_i, v_p in enumerate(pos_all):
                    k = pos_to_k.get(int(v_p))
                    if k is not None:
                        loc_pairs.append((loc_i, k))
                if loc_pairs:
                    out.append({
                        'kind': 'single',
                        'seq': seq_s,
                        'pairs': loc_pairs,
                        'wt': wt_arr, 'llr': llr_arr,
                    })
        else:  # tcr
            trb, tra = None, None
            for ci, rn in enumerate(rdict['chain_roles']):
                s, _ = observed_chain_seq(rdict, ci)
                if rn == 'tcr_beta' and s:
                    trb = s
                elif rn == 'tcr_alpha' and s:
                    tra = s
            if self.teacher_name == 'tcrlang_paired':
                if not trb and not tra:
                    return []
                b_local, a_local = [], []
                for rid, seq_s, dst in ((TCRB_ROLE_ID, trb, b_local), (TCRA_ROLE_ID, tra, a_local)):
                    if not seq_s:
                        continue
                    pos_all = np.flatnonzero(res_1d & (roles_1d == rid))
                    if len(pos_all) != len(seq_s):
                        continue
                    for loc_i, v_p in enumerate(pos_all):
                        k = pos_to_k.get(int(v_p))
                        if k is not None:
                            dst.append((loc_i, k))
                if b_local or a_local:
                    out.append({
                        'kind': 'paired_tcr',
                        'trb': trb, 'tra': tra,
                        'b_pairs': b_local, 'a_pairs': a_local,
                        'wt': wt_arr, 'llr': llr_arr,
                    })
            elif self.teacher_name in CDR3_ONLY_TCR_TEACHERS:
                max_len = 43 if self.teacher_name == 'tcr_bert_mlm' else 60
                for rid, seq_s in ((TCRB_ROLE_ID, trb), (TCRA_ROLE_ID, tra)):
                    if not seq_s:
                        continue
                    pos_all = np.flatnonzero(res_1d & (roles_1d == rid))
                    if len(pos_all) != len(seq_s):
                        continue
                    pos_c3 = np.flatnonzero(res_1d & (roles_1d == rid) & (cdrs_1d == 3))
                    if 0 < len(pos_c3) <= max_len:
                        local_idx = np.searchsorted(pos_all, pos_c3)
                        sub_s = ''.join(seq_s[i] for i in local_idx)
                        target_vp = pos_c3
                    elif len(seq_s) <= max_len and not np.any(cdrs_1d[pos_all] > 0):
                        sub_s = seq_s
                        target_vp = pos_all
                    else:
                        continue
                    if not is_clean_aa20(sub_s):
                        continue
                    loc_pairs = []
                    for loc_i, v_p in enumerate(target_vp):
                        k = pos_to_k.get(int(v_p))
                        if k is not None:
                            loc_pairs.append((loc_i, k))
                    if loc_pairs:
                        out.append({
                            'kind': 'single',
                            'seq': sub_s,
                            'pairs': loc_pairs,
                            'wt': wt_arr, 'llr': llr_arr,
                        })
            else:  # decodertcr_600m (single-chain TCR beta/alpha)
                for rid, seq_s in ((TCRB_ROLE_ID, trb), (TCRA_ROLE_ID, tra)):
                    if not seq_s:
                        continue
                    pos_all = np.flatnonzero(res_1d & (roles_1d == rid))
                    if len(pos_all) != len(seq_s):
                        continue
                    loc_pairs = []
                    for loc_i, v_p in enumerate(pos_all):
                        k = pos_to_k.get(int(v_p))
                        if k is not None:
                            loc_pairs.append((loc_i, k))
                    if loc_pairs:
                        out.append({
                            'kind': 'single',
                            'seq': seq_s,
                            'pairs': loc_pairs,
                            'wt': wt_arr, 'llr': llr_arr,
                        })
        return out

    def iter_epoch(self, epoch: int, max_records: int = 0):
        rng = random.Random(self.seed + 1009 * epoch)
        order = list(range(len(self.shards)))
        rng.shuffle(order)
        yielded = 0
        try:
            import orjson
            loads = orjson.loads
        except ImportError:
            loads = json.loads

        for s_idx in order:
            sh = self.shards[s_idx]
            cache_dir = self.llr_cache_dir / shard_cache_name(sh)
            if not (cache_dir / 'shard_receipt.json').is_file():
                continue
            byte_offsets = np.load(sh['index'], mmap_mode='r')
            res_offsets = np.load(cache_dir / 'offsets.npy', mmap_mode='r')
            n_rec = len(byte_offsets)
            n_res = int(res_offsets[-1])
            if n_res == 0:
                continue
            pos_mm = np.memmap(cache_dir / 'positions.bin', dtype=np.uint16, mode='r', shape=(n_res,))
            wt_mm = np.memmap(cache_dir / 'wt_aa20.bin', dtype=np.uint8, mode='r', shape=(n_res,))
            llr_mm = np.memmap(cache_dir / 'llr.fp16.bin', dtype=np.float16, mode='r', shape=(n_res, 20))

            # Shard records across ranks
            rec_indices = list(range(self.rank, n_rec, self.world_size))
            rng.shuffle(rec_indices)
            with Path(sh['path']).open('rb') as f:
                for r_i in rec_indices:
                    st_r, en_r = int(res_offsets[r_i]), int(res_offsets[r_i + 1])
                    if en_r <= st_r:
                        continue
                    f.seek(int(byte_offsets[r_i]))
                    rdict = loads(f.readline())
                    exs = self._extract_examples(
                        rdict,
                        np.array(pos_mm[st_r:en_r], copy=True),
                        np.array(wt_mm[st_r:en_r], copy=True),
                        np.array(llr_mm[st_r:en_r], copy=True),
                    )
                    for ex in exs:
                        yield ex
                        yielded += 1
                        if max_records > 0 and yielded >= max_records:
                            return


def forward_teacher_batch(
    teacher_name: str,
    teacher_adapter: Any,
    ddp_model: torch.nn.Module,
    batch: list[dict],
    device: torch.device,
    target_mu: float,
    target_sigma: float,
    teacher_mu: float,
    teacher_sigma: float,
) -> tuple[torch.Tensor, int]:
    """Run differentiable forward on a batch of cached examples and return (non-WT LLR MSE loss, n_pos)."""
    aa20_ids = teacher_adapter.aa20_ids.to(device)
    cls_name = type(teacher_adapter).__name__

    # Encode sequences into token ids & collect (row_idx, tok_pos, wt_idx, target_llr_20)
    seq_ids_list: list[list[int]] = []
    cid_list: list[list[int]] | None = None
    tt_list: list[list[int]] | None = None
    sel_rows: list[int] = []
    sel_toks: list[int] = []
    sel_wts: list[int] = []
    sel_llrs: list[np.ndarray] = []

    for ex in batch:
        r_idx = len(seq_ids_list)
        if cls_name == 'OphiuchusAbTeacher':
            if ex.get('kind') == 'single':
                vh, vl, h_pairs, l_pairs = ex['seq'], None, ex['pairs'], []
            else:
                vh, vl, h_pairs, l_pairs = ex['vh'], ex['vl'], ex['h_pairs'], ex['l_pairs']
            if (len(vh) if vh else 0) + (len(vl) if vl else 0) > teacher_adapter.max_residues:
                continue
            ids, cids, h_sl, l_sl = teacher_adapter._encode_pair(vh, vl)
            if cid_list is None:
                cid_list = []
            added = False
            if h_sl is not None:
                for loc_i, k in h_pairs:
                    sel_rows.append(r_idx)
                    sel_toks.append(h_sl.start + loc_i)
                    sel_wts.append(int(ex['wt'][k]))
                    sel_llrs.append(ex['llr'][k])
                    added = True
            if l_sl is not None:
                for loc_i, k in l_pairs:
                    sel_rows.append(r_idx)
                    sel_toks.append(l_sl.start + loc_i)
                    sel_wts.append(int(ex['wt'][k]))
                    sel_llrs.append(ex['llr'][k])
                    added = True
            if added:
                seq_ids_list.append(ids)
                cid_list.append(cids)

        elif cls_name == 'CurrAbLikeTeacher':
            if ex.get('kind') == 'single':
                vh, vl, h_pairs, l_pairs = ex['seq'], None, ex['pairs'], []
            else:
                vh, vl, h_pairs, l_pairs = ex['vh'], ex['vl'], ex['h_pairs'], ex['l_pairs']
            if (len(vh) if vh else 0) + (len(vl) if vl else 0) > teacher_adapter.max_residues:
                continue
            ids, h_sl, l_sl = teacher_adapter._encode_pair(vh, vl)
            added = False
            if h_sl is not None:
                for loc_i, k in h_pairs:
                    sel_rows.append(r_idx)
                    sel_toks.append(h_sl.start + loc_i)
                    sel_wts.append(int(ex['wt'][k]))
                    sel_llrs.append(ex['llr'][k])
                    added = True
            if l_sl is not None:
                for loc_i, k in l_pairs:
                    sel_rows.append(r_idx)
                    sel_toks.append(l_sl.start + loc_i)
                    sel_wts.append(int(ex['wt'][k]))
                    sel_llrs.append(ex['llr'][k])
                    added = True
            if added:
                seq_ids_list.append(ids)

        elif cls_name == 'AbLang2Teacher':
            if ex.get('kind') == 'single':
                vh, vl, h_pairs, l_pairs = ex['seq'], None, ex['pairs'], []
            else:
                vh, vl, h_pairs, l_pairs = ex['vh'], ex['vl'], ex['h_pairs'], ex['l_pairs']
            if (len(vh) if vh else 0) + (len(vl) if vl else 0) > teacher_adapter.max_residues:
                continue
            toks, h_sl, l_sl = teacher_adapter._encode_pair(vh, vl)
            ids = toks.tolist()
            added = False
            if h_sl is not None:
                for loc_i, k in h_pairs:
                    sel_rows.append(r_idx)
                    sel_toks.append(h_sl.start + loc_i)
                    sel_wts.append(int(ex['wt'][k]))
                    sel_llrs.append(ex['llr'][k])
                    added = True
            if l_sl is not None:
                for loc_i, k in l_pairs:
                    sel_rows.append(r_idx)
                    sel_toks.append(l_sl.start + loc_i)
                    sel_wts.append(int(ex['wt'][k]))
                    sel_llrs.append(ex['llr'][k])
                    added = True
            if added:
                seq_ids_list.append(ids)

        elif cls_name == 'SpacedPairHFTeacher':
            if ex.get('kind') == 'single':
                vh, vl, h_pairs, l_pairs = ex['seq'], None, ex['pairs'], []
            else:
                vh, vl, h_pairs, l_pairs = ex['vh'], ex['vl'], ex['h_pairs'], ex['l_pairs']
            if (len(vh) if vh else 0) + (len(vl) if vl else 0) > teacher_adapter.max_residues:
                continue
            ids, tt, h_sl, l_sl = teacher_adapter._encode_pair(vh, vl)
            if tt_list is None:
                tt_list = []
            added = False
            if h_sl is not None:
                for loc_i, k in h_pairs:
                    sel_rows.append(r_idx)
                    sel_toks.append(h_sl.start + loc_i)
                    sel_wts.append(int(ex['wt'][k]))
                    sel_llrs.append(ex['llr'][k])
                    added = True
            if l_sl is not None:
                for loc_i, k in l_pairs:
                    sel_rows.append(r_idx)
                    sel_toks.append(l_sl.start + loc_i)
                    sel_wts.append(int(ex['wt'][k]))
                    sel_llrs.append(ex['llr'][k])
                    added = True
            if added:
                seq_ids_list.append(ids)
                tt_list.append(tt)

        elif cls_name == 'TCRLangPairedTeacher':
            trb, tra = ex['trb'], ex['tra']
            if (len(trb) if trb else 0) + (len(tra) if tra else 0) > teacher_adapter.max_residues:
                continue
            ids, b_sl, a_sl = teacher_adapter._encode_tcr(trb, tra)
            added = False
            if b_sl is not None:
                for loc_i, k in ex['b_pairs']:
                    sel_rows.append(r_idx)
                    sel_toks.append(b_sl.start + loc_i)
                    sel_wts.append(int(ex['wt'][k]))
                    sel_llrs.append(ex['llr'][k])
                    added = True
            if a_sl is not None:
                for loc_i, k in ex['a_pairs']:
                    sel_rows.append(r_idx)
                    sel_toks.append(a_sl.start + loc_i)
                    sel_wts.append(int(ex['wt'][k]))
                    sel_llrs.append(ex['llr'][k])
                    added = True
            if added:
                seq_ids_list.append(ids)

        elif cls_name == 'NativeESMC600MTeacher':
            seq = ex['seq']
            if len(seq) > teacher_adapter.max_residues:
                continue
            ids, _ = teacher_adapter.tokenizer.encode_chain(seq)
            for loc_i, k in ex['pairs']:
                sel_rows.append(r_idx)
                sel_toks.append(1 + loc_i)
                sel_wts.append(int(ex['wt'][k]))
                sel_llrs.append(ex['llr'][k])
            seq_ids_list.append(ids)

        elif cls_name == 'SaNanoTeacher':
            seq = ex['seq']
            if len(seq) > teacher_adapter.max_residues:
                continue
            # SaNano sequence-only '#' mode: each residue -> 2 chars (AA + '#'), 1 token per residue after <cls>
            combined = ''.join(f'{c}#' for c in seq)
            ids = teacher_adapter.tokenizer.encode(combined, add_special_tokens=True)
            if len(ids) != len(seq) + 2:
                continue
            for loc_i, k in ex['pairs']:
                sel_rows.append(r_idx)
                sel_toks.append(1 + loc_i)
                sel_wts.append(int(ex['wt'][k]))
                sel_llrs.append(ex['llr'][k])
            seq_ids_list.append(ids)

        elif cls_name == 'SingleChainHFTeacher':
            seq = ex['seq']
            if len(seq) > teacher_adapter.max_residues:
                continue
            text = ' '.join(seq) if teacher_adapter.spaced else seq
            ids = teacher_adapter.tokenizer.encode(text, add_special_tokens=True)
            if len(ids) != len(seq) + 2:
                continue
            for loc_i, k in ex['pairs']:
                sel_rows.append(r_idx)
                sel_toks.append(1 + loc_i)
                sel_wts.append(int(ex['wt'][k]))
                sel_llrs.append(ex['llr'][k])
            seq_ids_list.append(ids)
        else:
            raise ValueError(f'Unsupported teacher adapter class: {cls_name}')

    if not seq_ids_list or not sel_rows:
        return torch.zeros((), device=device, requires_grad=True), 0

    max_l = max(len(x) for x in seq_ids_list)
    if cls_name == 'AbLang2Teacher':
        pad_id = int(teacher_adapter.tokenizer.pad_token)
    elif cls_name in ('TCRLangPairedTeacher', 'OphiuchusAbTeacher'):
        pad_id = int(teacher_adapter.pad_id)
    elif cls_name == 'NativeESMC600MTeacher':
        pad_id = int(teacher_adapter.tokenizer.pad_token_id)
    else:
        pad_id = int(teacher_adapter.tokenizer.pad_token_id or 0)

    inp = torch.full((len(seq_ids_list), max_l), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((len(seq_ids_list), max_l), dtype=torch.long, device=device)
    for r, ids in enumerate(seq_ids_list):
        inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        attn[r, :len(ids)] = 1

    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
        if cls_name == 'OphiuchusAbTeacher':
            cid_t = torch.zeros((len(seq_ids_list), max_l), dtype=torch.long, device=device)
            assert cid_list is not None
            for r, cids in enumerate(cid_list):
                cid_t[r, :len(cids)] = torch.tensor(cids, dtype=torch.long, device=device)
            logits = ddp_model(inp, cid_t, repr_layers=[])['logits']
        elif cls_name in ('AbLang2Teacher', 'TCRLangPairedTeacher'):
            logits = ddp_model(inp)
        elif cls_name == 'NativeESMC600MTeacher':
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
                logits = ddp_model(inp, attn.bool())
        elif cls_name == 'SpacedPairHFTeacher':
            kwargs = dict(input_ids=inp, attention_mask=attn)
            if getattr(teacher_adapter, 'uses_token_type', False) and tt_list is not None:
                tt_t = torch.zeros((len(seq_ids_list), max_l), dtype=torch.long, device=device)
                for r, tt in enumerate(tt_list):
                    tt_t[r, :len(tt)] = torch.tensor(tt, dtype=torch.long, device=device)
                kwargs['token_type_ids'] = tt_t
            logits = ddp_model(**kwargs).logits
        else:
            logits = ddp_model(input_ids=inp, attention_mask=attn).logits

    row_t = torch.tensor(sel_rows, dtype=torch.long, device=device)
    tok_t = torch.tensor(sel_toks, dtype=torch.long, device=device)
    wt_t = torch.tensor(sel_wts, dtype=torch.long, device=device)
    tgt_raw = torch.from_numpy(np.stack(sel_llrs, axis=0)).to(device=device, dtype=torch.float32)

    # Re-map cached consensus LLR into teacher's native (mu_T, sigma_T) scale (zero scale shock)
    z_tgt = (tgt_raw - float(target_mu)) / max(float(target_sigma), 1e-6)
    tgt_native = z_tgt * float(teacher_sigma) + float(teacher_mu)

    sel_logits = logits[row_t, tok_t].index_select(-1, aa20_ids).float()
    logp = F.log_softmax(sel_logits, dim=-1)
    pred_llr = logp - logp.gather(-1, wt_t.unsqueeze(-1))

    non_wt = torch.ones_like(pred_llr, dtype=torch.bool)
    non_wt.scatter_(1, wt_t.unsqueeze(-1), False)
    loss = F.mse_loss(pred_llr[non_wt], tgt_native[non_wt])
    return loss, len(sel_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--domain', choices=('ab', 'nb', 'tcr'), required=True)
    ap.add_argument('--teacher', required=True)
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--llr-cache', type=Path, required=True)
    ap.add_argument('--ensemble', type=Path, required=True)
    ap.add_argument('--v12-config', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--max-steps', type=int, default=4000)
    ap.add_argument('--micro-batch', type=int, default=16)
    ap.add_argument('--grad-accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--head-lr-mult', type=float, default=2.0)
    ap.add_argument('--num-last-layers', type=int, default=1,
                    help='Number of top transformer blocks to unfreeze (VESM R1=1, R2=3)')
    ap.add_argument('--layer-lr-decay', type=float, default=0.9,
                    help='Per-layer LR decay from top block downward (official VESM default 0.9)')
    ap.add_argument('--init-delta', type=Path, default=None,
                    help='Optional Round-1 lastlayer_delta.safetensors to warm-start Round-2 evolution')
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=20261126)
    ap.add_argument('--log-every', type=int, default=50)
    args = ap.parse_args()

    if args.teacher in FROZEN_ANCHOR_TEACHERS:
        raise ValueError(f'Refusing to train frozen anchor teacher: {args.teacher}')

    complete_path = args.out_dir / 'COMPLETE.json'
    if complete_path.is_file():
        print(f'[SKIP] {args.teacher} already complete: {complete_path}', flush=True)
        return

    distributed = int(os.environ.get('WORLD_SIZE', '1')) > 1
    if distributed:
        local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        torch.cuda.set_device(local_rank)
        dist.init_process_group('nccl', timeout=timedelta(minutes=30))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device('cuda', local_rank)
    else:
        rank, world_size = 0, 1
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cuda.enable_cudnn_sdp(False)

    ensemble = TeacherEnsembleSpec.from_dict(json.loads(args.ensemble.read_text()))
    if args.teacher not in ensemble.teacher_stats:
        raise ValueError(f'Teacher {args.teacher} missing from ensemble.teacher_stats')
    t_stat = ensemble.teacher_stats[args.teacher]
    v12_cfg = FixedChainConfig(**json.loads(args.v12_config.read_text()))

    adapter = load_domain_teacher(
        args.teacher,
        device=device,
        bf16=True,
        override_path=args.init_delta,
    )
    info = unfreeze_last_layers_and_head(
        args.teacher, adapter.model, num_last_layers=int(args.num_last_layers)
    )
    adapter.model.train()

    if rank == 0:
        print(
            f'[VESM-Teacher-LastLayer] domain={args.domain} teacher={args.teacher} '
            f'layers={info["selected_layers"]} (n={info["num_last_layers"]}) '
            f'init_delta={args.init_delta} trainable={info["trainable_params"]/1e6:.2f}M/'
            f'{info["total_params"]/1e6:.1f}M ({info["n_trainable_tensors"]}/{info["n_total_tensors"]} tensors)',
            flush=True,
        )

    ddp_model: torch.nn.Module = adapter.model
    if distributed:
        ddp_model = DDP(adapter.model, device_ids=[device.index], find_unused_parameters=True)

    # Official VESM layer-wise LR decay + split weight decay (no decay on bias / LayerNorm)
    opt_groups = []
    top_layer_idx = info['selected_layers'][-1]
    for l_idx in info['selected_layers']:
        dist_from_top = top_layer_idx - l_idx
        lr_i = float(args.lr) * (float(args.layer_lr_decay) ** dist_from_top)
        dec, nd = _split_decay_params(info['layer_named_params'][l_idx])
        if dec:
            opt_groups.append({'params': dec, 'lr': lr_i, 'weight_decay': args.weight_decay})
        if nd:
            opt_groups.append({'params': nd, 'lr': lr_i, 'weight_decay': 0.0})
    head_lr = float(args.lr) * float(args.head_lr_mult)
    h_dec, h_nd = _split_decay_params(info['head_named_params'])
    if h_dec:
        opt_groups.append({'params': h_dec, 'lr': head_lr, 'weight_decay': args.weight_decay})
    if h_nd:
        opt_groups.append({'params': h_nd, 'lr': head_lr, 'weight_decay': 0.0})

    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.999), eps=1e-8)
    warmup = max(1, int(0.05 * args.max_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.max_steps - warmup))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    stream = CachedTeacherSampleStream(
        domain=args.domain,
        teacher_name=args.teacher,
        index_path=args.index,
        llr_cache_dir=args.llr_cache,
        v12_config=v12_cfg,
        split='train',
        rank=rank,
        world_size=world_size,
        seed=args.seed,
        max_residues=int(getattr(adapter, 'max_residues', 512)),
    )

    metrics_path = args.out_dir / 'metrics.jsonl'
    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    epoch = 0
    running_loss = 0.0
    running_steps = 0
    t0 = time.time()
    buf: list[dict] = []
    accum_i = 0
    opt.zero_grad(set_to_none=True)

    while step < args.max_steps:
        epoch += 1
        for ex in stream.iter_epoch(epoch):
            buf.append(ex)
            if len(buf) < args.micro_batch:
                continue
            sync_ctx = ddp_model.no_sync() if (distributed and accum_i + 1 < args.grad_accum) else torch.enable_grad()
            with sync_ctx:
                loss, n_pos = forward_teacher_batch(
                    args.teacher,
                    adapter,
                    ddp_model,
                    buf,
                    device,
                    target_mu=ensemble.target_mu,
                    target_sigma=ensemble.target_sigma,
                    teacher_mu=t_stat['mu'],
                    teacher_sigma=t_stat['sigma'],
                )
                buf = []
                (loss / float(args.grad_accum)).backward()
            accum_i += 1
            if accum_i < args.grad_accum:
                continue
            accum_i = 0
            torch.nn.utils.clip_grad_norm_(info['body_params'] + info['head_params'], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            running_loss += float(loss.detach().item())
            running_steps += 1
            if rank == 0 and (step == 1 or step % args.log_every == 0 or step == args.max_steps):
                avg_l = running_loss / max(1, running_steps)
                elapsed = time.time() - t0
                lrs = sched.get_last_lr()
                top_lr = lrs[-1] if lrs else 0.0
                body_lr = lrs[0] if lrs else 0.0
                print(
                    f'[{args.domain}:{args.teacher}] step={step}/{args.max_steps} ep={epoch} '
                    f'loss={avg_l:.5f} body_lr={body_lr:.2e} head_lr={top_lr:.2e} elapsed={elapsed:.1f}s',
                    flush=True,
                )
                with metrics_path.open('a') as mf:
                    mf.write(json.dumps({
                        'step': step,
                        'epoch': epoch,
                        'loss': round(avg_l, 6),
                        'body_lr': body_lr,
                        'head_lr': top_lr,
                        'num_last_layers': info['num_last_layers'],
                        'elapsed_s': round(elapsed, 2),
                    }) + '\n')
                running_loss, running_steps = 0.0, 0
            if step >= args.max_steps:
                break

    if distributed:
        dist.barrier()

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        delta_state = {
            n: p.detach().cpu().contiguous()
            for n, p in adapter.model.named_parameters()
            if p.requires_grad
        }
        delta_path = args.out_dir / 'lastlayer_delta.safetensors'
        save_safetensors(delta_state, str(delta_path))
        receipt = {
            'status': 'complete',
            'domain': args.domain,
            'teacher': args.teacher,
            'steps': step,
            'epochs_touched': epoch,
            'num_last_layers': info['num_last_layers'],
            'selected_layers': info['selected_layers'],
            'layer_lr_decay': float(args.layer_lr_decay),
            'init_delta': str(args.init_delta) if args.init_delta else None,
            'trainable_params': info['trainable_params'],
            'total_params': info['total_params'],
            'last_block_prefix': info['last_block_prefix'],
            'delta_path': str(delta_path),
            'delta_sha256': _sha256(delta_path),
            'n_delta_tensors': len(delta_state),
            'metrics_path': str(metrics_path),
            'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        }
        _write_json(complete_path, receipt)
        print(f'[DONE] Saved {args.teacher} Last-{info["num_last_layers"]}-Layer delta -> {delta_path}', flush=True)

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
