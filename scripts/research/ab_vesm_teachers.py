"""Unified antibody/general teacher adapters, scale-aligned fusion, and Jagged Memmap LLR cache.

Activate pllm, then verify ESMC parity and teacher adapters:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/ab_vesm_teachers.py --self-check
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dllm.pipelines.immune_llada.data.esm_encoding import HuggingFaceEsmTokenizerAdapter
from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.region_mlm import AMINO_ACIDS
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import INPUT_FEATURES, V12Collator, V12Model
from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import (
    AB_RECEPTOR_ROLE_IDS,
    ANTIGEN_ROLE_ID,
    SCHEMA as VESM_SCHEMA,
    V12VESMModel,
    compute_complex_scheme_a_mask,
    prepare_vesm_batch,
)
from scripts.research.bert_mlm_data import IndexedPreparedDataset, sha, write_json

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
TEACHER_WEIGHTS_ROOT = ROOT / 'model_weights/ab_teachers_20261124'
ESMC_600M_DIR = ROOT / 'model_weights/esmc/ESMC-600M'
ESM2_650M_DIR = ROOT / 'model_weights/esm2/esm2_t33_650M_UR50D'
OPHIUCHUS_AB_CKPT = ROOT / 'model_weights/ophiuchus_ab/Ophiuchus-Ab/Ophiuchus-Ab.ckpt'
PARENT_82688_DIR = ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'

AA_SET = frozenset(AMINO_ACIDS)
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}
AB_SOURCES = frozenset(('oas', 'asd_antibody', 'inferred_antigen_antibody', 'igdesign_antibody'))


def is_clean_aa20(seq: str | None) -> bool:
    return bool(seq) and all(ch in AA_SET for ch in seq)


def assert_valid_llr_array(llr: np.ndarray, seq: str, teacher_name: str) -> None:
    """Enforce the 4 Stage-0 alignment gates on every teacher output."""
    if llr.shape != (len(seq), 20):
        raise ValueError(f'{teacher_name}: LLR shape {llr.shape} != ({len(seq)}, 20)')
    if llr.dtype != np.float32 or not np.isfinite(llr).all():
        raise ValueError(f'{teacher_name}: non-finite or non-fp32 LLR output')
    wt_indices = np.fromiter((AA_TO_IDX[ch] for ch in seq), dtype=np.int64, count=len(seq))
    wt_vals = llr[np.arange(len(seq)), wt_indices]
    max_wt_err = float(np.max(np.abs(wt_vals))) if len(seq) else 0.0
    if max_wt_err >= 1e-4:
        raise ValueError(f'{teacher_name}: |LLR[wt]| max {max_wt_err:.3e} >= 1e-4')
    llr[np.arange(len(seq)), wt_indices] = 0.0


def logits_to_aa20_llr(aa20_logits: torch.Tensor, seq: str) -> np.ndarray:
    """Compute exact FP32 log_softmax - wt_log_prob for one chain [L, 20]."""
    if aa20_logits.shape != (len(seq), 20):
        raise ValueError(f'Expected ({len(seq)}, 20) logits, got {tuple(aa20_logits.shape)}')
    logp = F.log_softmax(aa20_logits.float(), dim=-1)
    wt = torch.tensor([AA_TO_IDX[ch] for ch in seq], device=logp.device, dtype=torch.long)
    wt_logp = logp.gather(-1, wt.unsqueeze(-1))
    llr = (logp - wt_logp).detach().cpu().numpy().astype(np.float32, copy=False)
    llr[np.arange(len(seq)), wt.cpu().numpy()] = 0.0
    return llr


# ---------------------------------------------------------------------------
# Pure-PyTorch ESMC-600M (100% self-contained in pllm, exact Biohub parity)
# ---------------------------------------------------------------------------


def _esmc_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class _ESMCRotary(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k: [B, S, H, D]
        seqlen = q.shape[1]
        t = torch.arange(seqlen, device=q.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).unsqueeze(1).to(q.dtype)
        sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).unsqueeze(1).to(q.dtype)
        q_out = q * cos + _esmc_rotate_half(q) * sin
        k_out = k * cos + _esmc_rotate_half(k) * sin
        return q_out, k_out


class _ESMCBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, scaling_factor: float):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scaling_factor = scaling_factor
        ffn_dim = ((int(8 * d_model / 3) + 255) // 256) * 256
        self.attn_ln = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_ln = nn.LayerNorm(d_model, bias=False)
        self.k_ln = nn.LayerNorm(d_model, bias=False)
        self.rotary = _ESMCRotary(self.d_head)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn_ln = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, k, v = self.qkv(self.attn_ln(x)).chunk(3, dim=-1)
        q = self.q_ln(q).to(q.dtype).view(b, s, self.n_heads, self.d_head)
        k = self.k_ln(k).to(k.dtype).view(b, s, self.n_heads, self.d_head)
        v = v.view(b, s, self.n_heads, self.d_head)
        q, k = self.rotary(q, k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        # Match Biohub ESMC MultiHeadAttention: mask_BLL = seq_id[:, :, None] == seq_id[:, None, :]
        attn_mask = (valid_mask.unsqueeze(-1) == valid_mask.unsqueeze(-2)).unsqueeze(1)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        ctx = ctx.transpose(1, 2).reshape(b, s, d)
        x = x + self.out_proj(ctx) / self.scaling_factor
        g, u = self.fc1(self.ffn_ln(x)).chunk(2, dim=-1)
        x = x + self.fc2(F.silu(g) * u) / self.scaling_factor
        return x


class NativeESMCForMaskedLM(nn.Module):
    """Exact PyTorch ESMCForMaskedLM matching model_weights/esmc/ESMC-600M safetensors."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int, vocab_size: int = 64):
        super().__init__()
        scale = math.sqrt(n_layers / 36.0)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_ESMCBlock(d_model, n_heads, scale) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model, bias=False)
        self.lm_dense = nn.Linear(d_model, d_model)
        self.lm_ln = nn.LayerNorm(d_model)
        self.lm_out = nn.Linear(d_model, vocab_size)

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> 'NativeESMCForMaskedLM':
        from safetensors.torch import load_file
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / 'config.json').read_text())
        model = cls(
            d_model=int(cfg['d_model']),
            n_heads=int(cfg['n_heads']),
            n_layers=int(cfg['n_layers']),
            vocab_size=int(cfg.get('vocab_size', 64)),
        )
        raw = load_file(str(model_dir / 'model.safetensors'), device='cpu')
        mapped = {
            'embed.weight': raw['esmc.embed.weight'],
            'norm.weight': raw['esmc.transformer.norm.weight'],
            'lm_dense.weight': raw['lm_head.0.weight'],
            'lm_dense.bias': raw['lm_head.0.bias'],
            'lm_ln.weight': raw['lm_head.2.weight'],
            'lm_ln.bias': raw['lm_head.2.bias'],
            'lm_out.weight': raw['lm_head.3.weight'],
            'lm_out.bias': raw['lm_head.3.bias'],
        }
        for i in range(int(cfg['n_layers'])):
            p = f'esmc.transformer.blocks.{i}'
            mapped[f'blocks.{i}.attn_ln.weight'] = raw[f'{p}.attn.layernorm_qkv.layer_norm_weight']
            mapped[f'blocks.{i}.attn_ln.bias'] = raw[f'{p}.attn.layernorm_qkv.layer_norm_bias']
            mapped[f'blocks.{i}.qkv.weight'] = raw[f'{p}.attn.layernorm_qkv.weight']
            mapped[f'blocks.{i}.q_ln.weight'] = raw[f'{p}.attn.q_ln.weight']
            mapped[f'blocks.{i}.k_ln.weight'] = raw[f'{p}.attn.k_ln.weight']
            mapped[f'blocks.{i}.out_proj.weight'] = raw[f'{p}.attn.out_proj.weight']
            mapped[f'blocks.{i}.ffn_ln.weight'] = raw[f'{p}.ffn.layer_norm_weight']
            mapped[f'blocks.{i}.ffn_ln.bias'] = raw[f'{p}.ffn.layer_norm_bias']
            mapped[f'blocks.{i}.fc1.weight'] = raw[f'{p}.ffn.fc1_weight']
            mapped[f'blocks.{i}.fc2.weight'] = raw[f'{p}.ffn.fc2_weight']
        model.load_state_dict(mapped, strict=True)
        return model

    def forward(self, input_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for blk in self.blocks:
            x = blk(x, valid_mask)
        x = self.norm(x)
        x = self.lm_ln(F.gelu(self.lm_dense(x)))
        return self.lm_out(x)


# ---------------------------------------------------------------------------
# Teacher Adapters
# ---------------------------------------------------------------------------


class TeacherAdapter:
    """Common interface for paired antibody and single-chain MLM teachers."""

    name: str = 'base'
    supports_paired: bool = True
    max_residues: int = 2040

    def __init__(self, device: str | torch.device = 'cuda', bf16: bool = True):
        self.device = torch.device(device)
        self.bf16 = bf16 and self.device.type == 'cuda'

    def _autocast(self):
        return torch.autocast('cuda', dtype=torch.bfloat16) if self.bf16 else nullcontext()

    def score_paired_antibodies(
        self,
        pairs: Sequence[tuple[str | None, str | None]],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        raise NotImplementedError

    def score_single_chains(
        self,
        chains: Sequence[str],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[np.ndarray | None]:
        pairs = [(seq, None) for seq in chains]
        scored = self.score_paired_antibodies(
            pairs, stepwise_masking=stepwise_masking, batch_size=batch_size
        )
        return [h for h, _ in scored]


class V12ParentTeacher(TeacherAdapter):
    """Our pretrained V12 BERT (checkpoint-82688 or Round-1 V12VESMModel)."""

    supports_paired = True

    def __init__(
        self,
        checkpoint_dir: str | Path = PARENT_82688_DIR,
        device: str | torch.device = 'cuda',
        bf16: bool = True,
        name: str = 'ours_v12_82688',
    ):
        super().__init__(device=device, bf16=bf16)
        self.name = name
        self.checkpoint_dir = Path(checkpoint_dir)
        settings = json.loads((self.checkpoint_dir / 'research_config.json').read_text())
        if settings.get('schema') == VESM_SCHEMA:
            self.model = V12VESMModel.from_pretrained(self.checkpoint_dir)
        else:
            self.model = V12Model.from_pretrained(self.checkpoint_dir)
        self.model = self.model.to(self.device).eval().requires_grad_(False)
        self.collator = V12Collator(self.model.config)
        self.aa20_ids = torch.tensor(
            self.model.tokenizer.encode_residues(AMINO_ACIDS),
            device=self.device,
            dtype=torch.long,
        )
        self.h_cap = self.model.config.first_chain_capacity - 1
        self.l_cap = self.model.config.second_chain_capacity - 1

    @torch.no_grad()
    def score_paired_antibodies(
        self,
        pairs: Sequence[tuple[str | None, str | None]],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 64,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        results: list[tuple[np.ndarray | None, np.ndarray | None]] = [(None, None)] * len(pairs)
        valid_indices = []
        records = []
        for idx, (vh, vl) in enumerate(pairs):
            ok_h = vh is not None and is_clean_aa20(vh) and len(vh) <= self.h_cap
            ok_l = vl is not None and is_clean_aa20(vl) and len(vl) <= self.l_cap
            if vh is not None and not ok_h:
                vh = None
            if vl is not None and not ok_l:
                vl = None
            if vh is None and vl is None:
                continue
            chains = []
            if vh is not None:
                chains.append(BioSeqChain(vh, 'antibody_heavy'))
            if vl is not None:
                chains.append(BioSeqChain(vl, 'antibody_light'))
            records.append(BioSeqRecord(chains, task_type='antibody', source='vesm_teacher'))
            valid_indices.append((idx, vh, vl))

        if not records:
            return results

        h_role = CHAIN_ROLE_TO_ID['antibody_heavy']
        l_role = CHAIN_ROLE_TO_ID['antibody_light']
        mask_id = self.model.tokenizer.mask_token_id

        for start in range(0, len(records), batch_size):
            sub_recs = records[start:start + batch_size]
            sub_meta = valid_indices[start:start + batch_size]
            raw = self.collator(sub_recs)
            rel = raw['explicit_relation_mask'].bool()
            raw['input_ids'] = raw['input_ids'].masked_fill(rel, mask_id)
            dev_batch = {k: v.to(self.device) for k, v in raw.items()}

            if not stepwise_masking:
                with self._autocast():
                    logits, _ = self.model.denoise(**self.model.feature_args(dev_batch))
                aa_logits = logits.index_select(-1, self.aa20_ids).float()
                for row_i, (orig_idx, vh, vl) in enumerate(sub_meta):
                    res_mask = dev_batch['residue_mask'][row_i] & dev_batch['attention_mask'][row_i]
                    llr_h, llr_l = None, None
                    if vh is not None:
                        pos_h = res_mask & dev_batch['role_ids'][row_i].eq(h_role)
                        llr_h = logits_to_aa20_llr(aa_logits[row_i, pos_h], vh)
                        assert_valid_llr_array(llr_h, vh, self.name)
                    if vl is not None:
                        pos_l = res_mask & dev_batch['role_ids'][row_i].eq(l_role)
                        llr_l = logits_to_aa20_llr(aa_logits[row_i, pos_l], vl)
                        assert_valid_llr_array(llr_l, vl, self.name)
                    results[orig_idx] = (llr_h, llr_l)
            else:
                for row_i, (orig_idx, vh, vl) in enumerate(sub_meta):
                    single = {k: v[row_i:row_i + 1] for k, v in dev_batch.items()}
                    res_pos = (
                        single['residue_mask'][0] & single['attention_mask'][0]
                    ).nonzero(as_tuple=False).flatten()
                    total_p = len(res_pos)
                    gathered = torch.empty((total_p, 20), device=self.device, dtype=torch.float32)
                    step_bs = 64
                    for p_start in range(0, total_p, step_bs):
                        chunk_pos = res_pos[p_start:p_start + step_bs]
                        n_c = len(chunk_pos)
                        rep = {name: single[name].expand(n_c, -1).clone() for name in INPUT_FEATURES}
                        rep['input_ids'][torch.arange(n_c, device=self.device), chunk_pos] = mask_id
                        with self._autocast():
                            out_l, _ = self.model.denoise(**rep)
                        sel_l = out_l[torch.arange(n_c, device=self.device), chunk_pos]
                        gathered[p_start:p_start + step_bs] = sel_l.index_select(-1, self.aa20_ids).float()
                    roles_at_pos = single['role_ids'][0, res_pos]
                    llr_h, llr_l = None, None
                    if vh is not None:
                        llr_h = logits_to_aa20_llr(gathered[roles_at_pos.eq(h_role)], vh)
                        assert_valid_llr_array(llr_h, vh, self.name)
                    if vl is not None:
                        llr_l = logits_to_aa20_llr(gathered[roles_at_pos.eq(l_role)], vl)
                        assert_valid_llr_array(llr_l, vl, self.name)
                    results[orig_idx] = (llr_h, llr_l)
        return results


class CurrAbLikeTeacher(TeacherAdapter):
    """HuggingFace EsmForMaskedLM paired antibody models (CurrAb & BALM-paired)."""

    supports_paired = True

    def __init__(
        self,
        model_dir: str | Path,
        name: str,
        sep_mode: str = 'cls',
        device: str | torch.device = 'cuda',
        bf16: bool = True,
    ):
        super().__init__(device=device, bf16=bf16)
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.name = name
        self.model_dir = Path(model_dir)
        self.sep_mode = sep_mode
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForMaskedLM.from_pretrained(
            str(self.model_dir), local_files_only=True
        ).to(self.device).eval().requires_grad_(False)
        self.aa20_ids = torch.tensor(
            [self.tokenizer.convert_tokens_to_ids(aa) for aa in AMINO_ACIDS],
            device=self.device,
            dtype=torch.long,
        )
        self.aa_tok_map = {aa: int(self.tokenizer.convert_tokens_to_ids(aa)) for aa in AMINO_ACIDS}
        max_pos = int(getattr(self.model.config, 'max_position_embeddings', 1024))
        self.max_residues = max_pos - 4

    def _encode_pair(self, vh: str | None, vl: str | None) -> tuple[list[int], slice | None, slice | None]:
        cls_id = int(self.tokenizer.cls_token_id)
        eos_id = int(self.tokenizer.eos_token_id)
        h_ids = [self.aa_tok_map[ch] for ch in vh] if vh else []
        l_ids = [self.aa_tok_map[ch] for ch in vl] if vl else []
        if self.sep_mode == 'cls':
            # CurrAb: ["VQ..SS<cls>EV..IK"], ["VQ..SS<cls>"], ["<cls>EV..IK"] with outer <cls> ... <eos>
            mid = [cls_id]
            ids = [cls_id] + h_ids + mid + l_ids + [eos_id]
            h_slice = slice(1, 1 + len(h_ids)) if vh else None
            l_start = 1 + len(h_ids) + len(mid)
            l_slice = slice(l_start, l_start + len(l_ids)) if vl else None
        elif self.sep_mode == 'eos':
            # BALM-paired README: "HEAVY_CHAIN</s>LIGHT_CHAIN" -> <s> HEAVY </s> LIGHT </s>
            bos_id = int(self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else cls_id)
            if vh and vl:
                ids = [bos_id] + h_ids + [eos_id] + l_ids + [eos_id]
                h_slice = slice(1, 1 + len(h_ids))
                l_start = 1 + len(h_ids) + 1
                l_slice = slice(l_start, l_start + len(l_ids))
            elif vh:
                ids = [bos_id] + h_ids + [eos_id]
                h_slice, l_slice = slice(1, 1 + len(h_ids)), None
            else:
                ids = [bos_id] + l_ids + [eos_id]
                h_slice, l_slice = None, slice(1, 1 + len(l_ids))
        else:
            raise ValueError('Unknown sep_mode: ' + str(self.sep_mode))
        return ids, h_slice, l_slice

    @torch.no_grad()
    def score_paired_antibodies(
        self,
        pairs: Sequence[tuple[str | None, str | None]],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        results: list[tuple[np.ndarray | None, np.ndarray | None]] = [(None, None)] * len(pairs)
        items = []
        for idx, (vh, vl) in enumerate(pairs):
            vh_ok = vh if (vh and is_clean_aa20(vh)) else None
            vl_ok = vl if (vl and is_clean_aa20(vl)) else None
            if vh_ok is None and vl_ok is None:
                continue
            total_len = (len(vh_ok) if vh_ok else 0) + (len(vl_ok) if vl_ok else 0)
            if total_len > self.max_residues:
                continue
            ids, h_sl, l_sl = self._encode_pair(vh_ok, vl_ok)
            items.append((idx, vh_ok, vl_ok, ids, h_sl, l_sl))
        if not stepwise_masking:
            items.sort(key=lambda x: len(x[3]))

        pad_id = int(self.tokenizer.pad_token_id)
        mask_id = int(self.tokenizer.mask_token_id)

        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            if not stepwise_masking:
                max_l = max(len(x[3]) for x in chunk)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=self.device)
                attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.device)
                for r, (_, _, _, ids, _, _) in enumerate(chunk):
                    inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                    attn[r, :len(ids)] = 1
                with self._autocast():
                    logits = self.model(input_ids=inp, attention_mask=attn).logits
                aa_logits = logits.index_select(-1, self.aa20_ids).float()
                for r, (orig_idx, vh_ok, vl_ok, ids, h_sl, l_sl) in enumerate(chunk):
                    llr_h, llr_l = None, None
                    if vh_ok and h_sl is not None:
                        assert ids[h_sl] == [self.aa_tok_map[c] for c in vh_ok]
                        llr_h = logits_to_aa20_llr(aa_logits[r, h_sl], vh_ok)
                        assert_valid_llr_array(llr_h, vh_ok, self.name)
                    if vl_ok and l_sl is not None:
                        assert ids[l_sl] == [self.aa_tok_map[c] for c in vl_ok]
                        llr_l = logits_to_aa20_llr(aa_logits[r, l_sl], vl_ok)
                        assert_valid_llr_array(llr_l, vl_ok, self.name)
                    results[orig_idx] = (llr_h, llr_l)
            else:
                for orig_idx, vh_ok, vl_ok, ids, h_sl, l_sl in chunk:
                    base_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
                    positions = []
                    if h_sl is not None:
                        positions.extend(range(h_sl.start, h_sl.stop))
                    if l_sl is not None:
                        positions.extend(range(l_sl.start, l_sl.stop))
                    pos_t = torch.tensor(positions, dtype=torch.long, device=self.device)
                    gathered = torch.empty((len(positions), 20), dtype=torch.float32, device=self.device)
                    for ps in range(0, len(positions), 64):
                        sub_p = pos_t[ps:ps + 64]
                        rep = base_ids.unsqueeze(0).repeat(len(sub_p), 1)
                        rep[torch.arange(len(sub_p), device=self.device), sub_p] = mask_id
                        attn = torch.ones_like(rep)
                        with self._autocast():
                            out_l = self.model(input_ids=rep, attention_mask=attn).logits
                        sel = out_l[torch.arange(len(sub_p), device=self.device), sub_p]
                        gathered[ps:ps + 64] = sel.index_select(-1, self.aa20_ids).float()
                    cursor = 0
                    llr_h, llr_l = None, None
                    if vh_ok and h_sl is not None:
                        n_h = len(vh_ok)
                        llr_h = logits_to_aa20_llr(gathered[cursor:cursor + n_h], vh_ok)
                        assert_valid_llr_array(llr_h, vh_ok, self.name)
                        cursor += n_h
                    if vl_ok and l_sl is not None:
                        n_l = len(vl_ok)
                        llr_l = logits_to_aa20_llr(gathered[cursor:cursor + n_l], vl_ok)
                        assert_valid_llr_array(llr_l, vl_ok, self.name)
                    results[orig_idx] = (llr_h, llr_l)
        return results


class SpacedPairHFTeacher(TeacherAdapter):
    """Space-tokenized paired HF MLM teachers (Exscientia/IgBert & alchemab/antiberta2)."""

    supports_paired = True

    def __init__(
        self,
        model_dir: str | Path,
        name: str,
        chain_prefixes: tuple[str, str] | None = None,
        single_string_sep: bool = False,
        device: str | torch.device = 'cuda',
        bf16: bool = True,
    ):
        super().__init__(device=device, bf16=bf16)
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.name = name
        self.model_dir = Path(model_dir)
        self.chain_prefixes = chain_prefixes
        self.single_string_sep = single_string_sep
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForMaskedLM.from_pretrained(
            str(self.model_dir), local_files_only=True
        ).to(self.device).eval().requires_grad_(False)
        self.aa20_ids = torch.tensor(
            [self.tokenizer.convert_tokens_to_ids(aa) for aa in AMINO_ACIDS],
            device=self.device,
            dtype=torch.long,
        )
        self.aa_tok_map = {aa: int(self.tokenizer.convert_tokens_to_ids(aa)) for aa in AMINO_ACIDS}
        max_pos = int(getattr(self.model.config, 'max_position_embeddings', 1024))
        self.max_residues = min(2040, max_pos - 6)

    def _encode_pair(
        self, vh: str | None, vl: str | None
    ) -> tuple[list[int], list[int], slice | None, slice | None]:
        hp = (self.chain_prefixes[0] + ' ') if (self.chain_prefixes and vh) else ''
        lp = (self.chain_prefixes[1] + ' ') if (self.chain_prefixes and vl) else ''
        h_off = 1 if (self.chain_prefixes and vh) else 0
        l_off = 1 if (self.chain_prefixes and vl) else 0
        if vh and vl:
            if self.single_string_sep:
                # IgBert README: ' '.join(vh) + ' [SEP] ' + ' '.join(vl) with all-zero token_type_ids
                text = hp + ' '.join(vh) + f' {self.tokenizer.sep_token} ' + lp + ' '.join(vl)
                enc = self.tokenizer(text, add_special_tokens=True)
                ids = list(enc['input_ids'])
                tids = [0] * len(ids)
            else:
                enc = self.tokenizer(hp + ' '.join(vh), text_pair=lp + ' '.join(vl), add_special_tokens=True)
                ids = list(enc['input_ids'])
                tids = list(enc.get('token_type_ids', [0] * len(ids)))
        elif vh:
            enc = self.tokenizer(hp + ' '.join(vh), add_special_tokens=True)
            ids = list(enc['input_ids'])
            tids = [0] * len(ids)
        else:
            enc = self.tokenizer(lp + ' '.join(vl), add_special_tokens=True)
            ids = list(enc['input_ids'])
            tids = [0] * len(ids)
        if vh and vl:
            h_start = 1 + h_off
            h_sl = slice(h_start, h_start + len(vh))
            after_h = h_start + len(vh)
            sep_gap = 2 if ids[after_h:after_h + 2] == [self.tokenizer.sep_token_id] * 2 else 1
            l_start = after_h + sep_gap + l_off
            l_sl = slice(l_start, l_start + len(vl))
        elif vh:
            h_sl, l_sl = slice(1 + h_off, 1 + h_off + len(vh)), None
        else:
            h_sl, l_sl = None, slice(1 + l_off, 1 + l_off + len(vl))
        if vh and ids[h_sl] != [self.aa_tok_map[c] for c in vh]:
            raise ValueError(f'{self.name}: heavy token alignment mismatch')
        if vl and ids[l_sl] != [self.aa_tok_map[c] for c in vl]:
            raise ValueError(f'{self.name}: light token alignment mismatch')
        return ids, tids, h_sl, l_sl

    @torch.no_grad()
    def score_paired_antibodies(
        self,
        pairs: Sequence[tuple[str | None, str | None]],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        results: list[tuple[np.ndarray | None, np.ndarray | None]] = [(None, None)] * len(pairs)
        items = []
        for idx, (vh, vl) in enumerate(pairs):
            vh_ok = vh if (vh and is_clean_aa20(vh)) else None
            vl_ok = vl if (vl and is_clean_aa20(vl)) else None
            if vh_ok is None and vl_ok is None:
                continue
            if (len(vh_ok) if vh_ok else 0) + (len(vl_ok) if vl_ok else 0) > self.max_residues:
                continue
            ids, tids, h_sl, l_sl = self._encode_pair(vh_ok, vl_ok)
            items.append((idx, vh_ok, vl_ok, ids, tids, h_sl, l_sl))
        if not stepwise_masking:
            items.sort(key=lambda x: len(x[3]))

        pad_id = int(self.tokenizer.pad_token_id)
        mask_id = int(self.tokenizer.mask_token_id)
        uses_token_type = 'token_type_ids' in self.tokenizer.model_input_names

        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            if not stepwise_masking:
                max_l = max(len(x[3]) for x in chunk)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=self.device)
                attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.device)
                ttype = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.device)
                for r, (_, _, _, ids, tids, _, _) in enumerate(chunk):
                    inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                    attn[r, :len(ids)] = 1
                    ttype[r, :len(tids)] = torch.tensor(tids, dtype=torch.long, device=self.device)
                kwargs = dict(input_ids=inp, attention_mask=attn)
                if uses_token_type:
                    kwargs['token_type_ids'] = ttype
                with self._autocast():
                    logits = self.model(**kwargs).logits
                aa_logits = logits.index_select(-1, self.aa20_ids).float()
                for r, (orig_idx, vh_ok, vl_ok, _, _, h_sl, l_sl) in enumerate(chunk):
                    llr_h, llr_l = None, None
                    if vh_ok and h_sl is not None:
                        llr_h = logits_to_aa20_llr(aa_logits[r, h_sl], vh_ok)
                        assert_valid_llr_array(llr_h, vh_ok, self.name)
                    if vl_ok and l_sl is not None:
                        llr_l = logits_to_aa20_llr(aa_logits[r, l_sl], vl_ok)
                        assert_valid_llr_array(llr_l, vl_ok, self.name)
                    results[orig_idx] = (llr_h, llr_l)
            else:
                for orig_idx, vh_ok, vl_ok, ids, tids, h_sl, l_sl in chunk:
                    base_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
                    base_tt = torch.tensor(tids, dtype=torch.long, device=self.device)
                    positions = []
                    if h_sl is not None:
                        positions.extend(range(h_sl.start, h_sl.stop))
                    if l_sl is not None:
                        positions.extend(range(l_sl.start, l_sl.stop))
                    pos_t = torch.tensor(positions, dtype=torch.long, device=self.device)
                    gathered = torch.empty((len(positions), 20), dtype=torch.float32, device=self.device)
                    for ps in range(0, len(positions), 64):
                        sub_p = pos_t[ps:ps + 64]
                        rep = base_ids.unsqueeze(0).repeat(len(sub_p), 1)
                        rep[torch.arange(len(sub_p), device=self.device), sub_p] = mask_id
                        kwargs = dict(input_ids=rep, attention_mask=torch.ones_like(rep))
                        if uses_token_type:
                            kwargs['token_type_ids'] = base_tt.unsqueeze(0).repeat(len(sub_p), 1)
                        with self._autocast():
                            out_l = self.model(**kwargs).logits
                        sel = out_l[torch.arange(len(sub_p), device=self.device), sub_p]
                        gathered[ps:ps + 64] = sel.index_select(-1, self.aa20_ids).float()
                    cursor = 0
                    llr_h, llr_l = None, None
                    if vh_ok and h_sl is not None:
                        llr_h = logits_to_aa20_llr(gathered[cursor:cursor + len(vh_ok)], vh_ok)
                        assert_valid_llr_array(llr_h, vh_ok, self.name)
                        cursor += len(vh_ok)
                    if vl_ok and l_sl is not None:
                        llr_l = logits_to_aa20_llr(gathered[cursor:cursor + len(vl_ok)], vl_ok)
                        assert_valid_llr_array(llr_l, vl_ok, self.name)
                    results[orig_idx] = (llr_h, llr_l)
        return results


class AbLang2Teacher(TeacherAdapter):
    """Paired Focal-Loss anti-germline-bias teacher (oxpig/AbLang2)."""

    name = 'ablang2'
    supports_paired = True
    max_residues = 1020

    def __init__(
        self,
        pkg_dir: str | Path = TEACHER_WEIGHTS_ROOT / 'ablang2_pkg',
        device: str | torch.device = 'cuda',
        bf16: bool = True,
    ):
        super().__init__(device=device, bf16=bf16)
        pkg_str = str(Path(pkg_dir))
        if pkg_str not in sys.path:
            sys.path.insert(0, pkg_str)
        import ablang2
        self.wrapper = ablang2.pretrained(model_to_use='ablang2-paired', device='cpu')
        self.model = self.wrapper.AbLang.to(self.device).eval().requires_grad_(False)
        self.tokenizer = self.wrapper.tokenizer
        self.aa20_ids = torch.tensor(
            [int(self.tokenizer.aa_to_token[aa]) for aa in AMINO_ACIDS],
            device=self.device,
            dtype=torch.long,
        )

    def _encode_pair(self, vh: str | None, vl: str | None) -> tuple[torch.Tensor, slice | None, slice | None]:
        h_str = vh or ''
        l_str = vl or ''
        formatted = f'<{h_str}>|<{l_str}>'.replace('<>', '')
        toks = self.tokenizer.encode(formatted, w_extra_tkns=False, device='cpu')
        if vh and vl:
            h_sl = slice(1, 1 + len(vh))
            l_start = 1 + len(vh) + 3  # '>', '|', '<'
            l_sl = slice(l_start, l_start + len(vl))
        elif vh:
            h_sl, l_sl = slice(1, 1 + len(vh)), None
        else:
            # '|<{vl}>' -> '|' at 0, '<' at 1
            h_sl, l_sl = None, slice(2, 2 + len(vl))
        if vh and formatted[h_sl] != vh:
            raise ValueError('AbLang2 heavy slice mismatch')
        if vl and formatted[l_sl] != vl:
            raise ValueError('AbLang2 light slice mismatch')
        return toks, h_sl, l_sl

    @torch.no_grad()
    def score_paired_antibodies(
        self,
        pairs: Sequence[tuple[str | None, str | None]],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 64,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        results: list[tuple[np.ndarray | None, np.ndarray | None]] = [(None, None)] * len(pairs)
        items = []
        for idx, (vh, vl) in enumerate(pairs):
            vh_ok = vh if (vh and is_clean_aa20(vh)) else None
            vl_ok = vl if (vl and is_clean_aa20(vl)) else None
            if vh_ok is None and vl_ok is None:
                continue
            if (len(vh_ok) if vh_ok else 0) + (len(vl_ok) if vl_ok else 0) > self.max_residues:
                continue
            toks, h_sl, l_sl = self._encode_pair(vh_ok, vl_ok)
            items.append((idx, vh_ok, vl_ok, toks, h_sl, l_sl))
        if not stepwise_masking:
            items.sort(key=lambda x: len(x[3]))

        pad_id = int(self.tokenizer.pad_token)
        mask_id = int(self.tokenizer.mask_token)

        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            if not stepwise_masking:
                padded = torch.nn.utils.rnn.pad_sequence(
                    [x[3] for x in chunk], batch_first=True, padding_value=pad_id
                ).to(self.device)
                with self._autocast():
                    logits = self.model(padded)
                aa_logits = logits.index_select(-1, self.aa20_ids).float()
                for r, (orig_idx, vh_ok, vl_ok, _, h_sl, l_sl) in enumerate(chunk):
                    llr_h, llr_l = None, None
                    if vh_ok and h_sl is not None:
                        llr_h = logits_to_aa20_llr(aa_logits[r, h_sl], vh_ok)
                        assert_valid_llr_array(llr_h, vh_ok, self.name)
                    if vl_ok and l_sl is not None:
                        llr_l = logits_to_aa20_llr(aa_logits[r, l_sl], vl_ok)
                        assert_valid_llr_array(llr_l, vl_ok, self.name)
                    results[orig_idx] = (llr_h, llr_l)
            else:
                for orig_idx, vh_ok, vl_ok, toks, h_sl, l_sl in chunk:
                    base_ids = toks.to(self.device)
                    positions = []
                    if h_sl is not None:
                        positions.extend(range(h_sl.start, h_sl.stop))
                    if l_sl is not None:
                        positions.extend(range(l_sl.start, l_sl.stop))
                    pos_t = torch.tensor(positions, dtype=torch.long, device=self.device)
                    gathered = torch.empty((len(positions), 20), dtype=torch.float32, device=self.device)
                    for ps in range(0, len(positions), 64):
                        sub_p = pos_t[ps:ps + 64]
                        rep = base_ids.unsqueeze(0).repeat(len(sub_p), 1)
                        rep[torch.arange(len(sub_p), device=self.device), sub_p] = mask_id
                        with self._autocast():
                            out_l = self.model(rep)
                        sel = out_l[torch.arange(len(sub_p), device=self.device), sub_p]
                        gathered[ps:ps + 64] = sel.index_select(-1, self.aa20_ids).float()
                    cursor = 0
                    llr_h, llr_l = None, None
                    if vh_ok and h_sl is not None:
                        llr_h = logits_to_aa20_llr(gathered[cursor:cursor + len(vh_ok)], vh_ok)
                        assert_valid_llr_array(llr_h, vh_ok, self.name)
                        cursor += len(vh_ok)
                    if vl_ok and l_sl is not None:
                        llr_l = logits_to_aa20_llr(gathered[cursor:cursor + len(vl_ok)], vl_ok)
                        assert_valid_llr_array(llr_l, vl_ok, self.name)
                    results[orig_idx] = (llr_h, llr_l)
        return results


class NativeESMC600MTeacher(TeacherAdapter):
    """Single-chain general protein teacher (ESMC-600M) for Ag (1.0) and Ab FR (0.15)."""

    name = 'esmc_600m'
    supports_paired = False
    max_residues = 2046

    def __init__(
        self,
        model_dir: str | Path = ESMC_600M_DIR,
        device: str | torch.device = 'cuda',
        bf16: bool = True,
    ):
        super().__init__(device=device, bf16=bf16)
        self.model_dir = Path(model_dir)
        self.tokenizer = HuggingFaceEsmTokenizerAdapter.from_pretrained(self.model_dir)
        self.model = NativeESMCForMaskedLM.from_pretrained(self.model_dir).to(self.device).eval().requires_grad_(False)
        self.aa20_ids = torch.tensor(
            [self.tokenizer.token_id(aa) for aa in AMINO_ACIDS],
            device=self.device,
            dtype=torch.long,
        )

    @torch.no_grad()
    def score_single_chains(
        self,
        chains: Sequence[str],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[np.ndarray | None]:
        results: list[np.ndarray | None] = [None] * len(chains)
        items = []
        for idx, seq in enumerate(chains):
            if not is_clean_aa20(seq) or len(seq) > self.max_residues:
                continue
            ids, _ = self.tokenizer.encode_chain(seq)
            items.append((idx, seq, ids))
        # Sort by sequence length for minimal padding waste
        items.sort(key=lambda x: len(x[2]))
        pad_id = self.tokenizer.pad_token_id
        mask_id = self.tokenizer.mask_token_id

        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            if not stepwise_masking:
                max_l = max(len(x[2]) for x in chunk)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=self.device)
                valid = torch.zeros((len(chunk), max_l), dtype=torch.bool, device=self.device)
                for r, (_, _, ids) in enumerate(chunk):
                    inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                    valid[r, :len(ids)] = True
                with self._autocast():
                    logits = self.model(inp, valid)
                aa_logits = logits.index_select(-1, self.aa20_ids).float()
                for r, (orig_idx, seq, _) in enumerate(chunk):
                    llr = logits_to_aa20_llr(aa_logits[r, 1:1 + len(seq)], seq)
                    assert_valid_llr_array(llr, seq, self.name)
                    results[orig_idx] = llr
            else:
                for orig_idx, seq, ids in chunk:
                    base_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
                    pos_t = torch.arange(1, 1 + len(seq), dtype=torch.long, device=self.device)
                    gathered = torch.empty((len(seq), 20), dtype=torch.float32, device=self.device)
                    for ps in range(0, len(seq), 64):
                        sub_p = pos_t[ps:ps + 64]
                        rep = base_ids.unsqueeze(0).repeat(len(sub_p), 1)
                        rep[torch.arange(len(sub_p), device=self.device), sub_p] = mask_id
                        valid = torch.ones_like(rep, dtype=torch.bool)
                        with self._autocast():
                            out_l = self.model(rep, valid)
                        sel = out_l[torch.arange(len(sub_p), device=self.device), sub_p]
                        gathered[ps:ps + 64] = sel.index_select(-1, self.aa20_ids).float()
                    llr = logits_to_aa20_llr(gathered, seq)
                    assert_valid_llr_array(llr, seq, self.name)
                    results[orig_idx] = llr
        return results

    def score_paired_antibodies(
        self,
        pairs: Sequence[tuple[str | None, str | None]],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        flat_seqs: list[str] = []
        refs: list[tuple[int, int]] = []
        for idx, (vh, vl) in enumerate(pairs):
            if vh and is_clean_aa20(vh) and len(vh) <= self.max_residues:
                refs.append((idx, 0))
                flat_seqs.append(vh)
            if vl and is_clean_aa20(vl) and len(vl) <= self.max_residues:
                refs.append((idx, 1))
                flat_seqs.append(vl)
        scored = self.score_single_chains(flat_seqs, stepwise_masking=stepwise_masking, batch_size=batch_size)
        out = [[None, None] for _ in range(len(pairs))]
        for (idx, side), arr in zip(refs, scored):
            out[idx][side] = arr
        return [(x[0], x[1]) for x in out]


class ESM2SingleChainTeacher(TeacherAdapter):
    """ESM-2 650M single-chain general protein baseline for Stage-0 comparison."""

    name = 'esm2_650m'
    supports_paired = False
    max_residues = 1022

    def __init__(
        self,
        model_dir: str | Path = ESM2_650M_DIR,
        device: str | torch.device = 'cuda',
        bf16: bool = True,
    ):
        super().__init__(device=device, bf16=bf16)
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.model_dir = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForMaskedLM.from_pretrained(
            str(self.model_dir), local_files_only=True
        ).to(self.device).eval().requires_grad_(False)
        self.aa20_ids = torch.tensor(
            [self.tokenizer.convert_tokens_to_ids(aa) for aa in AMINO_ACIDS],
            device=self.device,
            dtype=torch.long,
        )

    @torch.no_grad()
    def score_single_chains(
        self,
        chains: Sequence[str],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[np.ndarray | None]:
        results: list[np.ndarray | None] = [None] * len(chains)
        items = []
        for idx, seq in enumerate(chains):
            if not is_clean_aa20(seq) or len(seq) > self.max_residues:
                continue
            ids = self.tokenizer.encode(seq, add_special_tokens=True)
            items.append((idx, seq, ids))
        items.sort(key=lambda x: len(x[2]))
        pad_id = int(self.tokenizer.pad_token_id)
        mask_id = int(self.tokenizer.mask_token_id)
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            if not stepwise_masking:
                max_l = max(len(x[2]) for x in chunk)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=self.device)
                attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.device)
                for r, (_, _, ids) in enumerate(chunk):
                    inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                    attn[r, :len(ids)] = 1
                with self._autocast():
                    logits = self.model(input_ids=inp, attention_mask=attn).logits
                aa_logits = logits.index_select(-1, self.aa20_ids).float()
                for r, (orig_idx, seq, _) in enumerate(chunk):
                    llr = logits_to_aa20_llr(aa_logits[r, 1:1 + len(seq)], seq)
                    assert_valid_llr_array(llr, seq, self.name)
                    results[orig_idx] = llr
            else:
                for orig_idx, seq, ids in chunk:
                    base_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
                    pos_t = torch.arange(1, 1 + len(seq), dtype=torch.long, device=self.device)
                    gathered = torch.empty((len(seq), 20), dtype=torch.float32, device=self.device)
                    for ps in range(0, len(seq), 64):
                        sub_p = pos_t[ps:ps + 64]
                        rep = base_ids.unsqueeze(0).repeat(len(sub_p), 1)
                        rep[torch.arange(len(sub_p), device=self.device), sub_p] = mask_id
                        with self._autocast():
                            out_l = self.model(input_ids=rep, attention_mask=torch.ones_like(rep)).logits
                        sel = out_l[torch.arange(len(sub_p), device=self.device), sub_p]
                        gathered[ps:ps + 64] = sel.index_select(-1, self.aa20_ids).float()
                    llr = logits_to_aa20_llr(gathered, seq)
                    assert_valid_llr_array(llr, seq, self.name)
                    results[orig_idx] = llr
        return results

    def score_paired_antibodies(
        self,
        pairs: Sequence[tuple[str | None, str | None]],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        flat_seqs: list[str] = []
        refs: list[tuple[int, int]] = []
        for idx, (vh, vl) in enumerate(pairs):
            if vh and is_clean_aa20(vh) and len(vh) <= self.max_residues:
                refs.append((idx, 0))
                flat_seqs.append(vh)
            if vl and is_clean_aa20(vl) and len(vl) <= self.max_residues:
                refs.append((idx, 1))
                flat_seqs.append(vl)
        scored = self.score_single_chains(flat_seqs, stepwise_masking=stepwise_masking, batch_size=batch_size)
        out = [[None, None] for _ in range(len(pairs))]
        for (idx, side), arr in zip(refs, scored):
            out[idx][side] = arr
        return [(x[0], x[1]) for x in out]


class OphiuchusAbTeacher(TeacherAdapter):
    """Official Ophiuchus-Ab (813M MINT ESM2 with multimer cross-chain attention)."""

    supports_paired = True

    def __init__(
        self,
        ckpt_path: str | Path = OPHIUCHUS_AB_CKPT,
        device: str | torch.device = 'cuda',
        bf16: bool = True,
    ):
        super().__init__(device=device, bf16=bf16)
        from dllm.pipelines.bioseq.ophiuchus.model import OphiuchusAbBackbone

        self.name = 'ophiuchus_ab'
        self.ckpt_path = Path(ckpt_path)
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f'Missing Ophiuchus-Ab checkpoint: {self.ckpt_path}')

        backbone = OphiuchusAbBackbone(use_multimer=True, token_dropout=True)
        self.model = backbone.model
        self.tokenizer = backbone.tokenizer

        raw_ckpt = torch.load(self.ckpt_path, map_location='cpu', weights_only=False)
        state = raw_ckpt.get('state_dict', raw_ckpt)
        expected = set(self.model.state_dict().keys())
        matched = None
        for prefix in ('model.net.model.', 'model.', ''):
            if all(k.startswith(prefix) for k in state):
                cand = {k[len(prefix):]: v for k, v in state.items()}
                if set(cand.keys()) == expected:
                    matched = cand
                    break
        if matched is None:
            raise ValueError(f'Ophiuchus-Ab checkpoint keys do not match ESM2 multimer model: {self.ckpt_path}')
        self.model.load_state_dict(matched, strict=True)
        self.model.to(self.device).eval().requires_grad_(False)

        self.aa_tok_map = {aa: int(self.tokenizer.token_to_id[aa]) for aa in AMINO_ACIDS}
        self.aa20_ids = torch.tensor(
            [self.aa_tok_map[aa] for aa in AMINO_ACIDS],
            device=self.device,
            dtype=torch.long,
        )
        self.pad_id = int(self.tokenizer.pad_token_id)
        self.cls_id = int(self.tokenizer.cls_token_id)
        self.eos_id = int(self.tokenizer.eos_token_id)
        self.mask_id = int(self.tokenizer.mask_token_id)
        self.max_residues = 1020

    def _encode_pair(
        self, vh: str | None, vl: str | None
    ) -> tuple[list[int], list[int], slice | None, slice | None]:
        if vh and vl:
            h_toks = [self.cls_id] + [self.aa_tok_map[ch] for ch in vh] + [self.eos_id]
            l_toks = [self.cls_id] + [self.aa_tok_map[ch] for ch in vl] + [self.eos_id]
            ids = h_toks + l_toks
            cids = [0] * len(h_toks) + [1] * len(l_toks)
            h_slice = slice(1, 1 + len(vh))
            l_slice = slice(len(h_toks) + 1, len(h_toks) + 1 + len(vl))
            return ids, cids, h_slice, l_slice
        if vh:
            ids = [self.cls_id] + [self.aa_tok_map[ch] for ch in vh] + [self.eos_id]
            return ids, [0] * len(ids), slice(1, 1 + len(vh)), None
        if vl:
            ids = [self.cls_id] + [self.aa_tok_map[ch] for ch in vl] + [self.eos_id]
            return ids, [0] * len(ids), None, slice(1, 1 + len(vl))
        raise ValueError('At least one of vh or vl must be provided')

    @torch.no_grad()
    def score_paired_antibodies(
        self,
        pairs: Sequence[tuple[str | None, str | None]],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        results: list[tuple[np.ndarray | None, np.ndarray | None]] = [(None, None)] * len(pairs)
        items = []
        for idx, (vh, vl) in enumerate(pairs):
            vh_ok = vh if (vh and is_clean_aa20(vh)) else None
            vl_ok = vl if (vl and is_clean_aa20(vl)) else None
            if vh_ok is None and vl_ok is None:
                continue
            total_len = (len(vh_ok) if vh_ok else 0) + (len(vl_ok) if vl_ok else 0)
            if total_len > self.max_residues:
                continue
            ids, cids, h_sl, l_sl = self._encode_pair(vh_ok, vl_ok)
            items.append((idx, vh_ok, vl_ok, ids, cids, h_sl, l_sl))
        if not stepwise_masking:
            items.sort(key=lambda x: len(x[3]))

        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            if not stepwise_masking:
                max_l = max(len(x[3]) for x in chunk)
                inp = torch.full((len(chunk), max_l), self.pad_id, device=self.device, dtype=torch.long)
                cid_t = torch.zeros((len(chunk), max_l), device=self.device, dtype=torch.long)
                for row, (_, _, _, ids, cids, _, _) in enumerate(chunk):
                    inp[row, :len(ids)] = torch.tensor(ids, device=self.device, dtype=torch.long)
                    cid_t[row, :len(cids)] = torch.tensor(cids, device=self.device, dtype=torch.long)
                with self._autocast():
                    logits = self.model(inp, cid_t, repr_layers=[])['logits']
                aa_logits = logits.index_select(-1, self.aa20_ids).float()
                for row, (orig_idx, vh_ok, vl_ok, _, _, h_sl, l_sl) in enumerate(chunk):
                    llr_h = logits_to_aa20_llr(aa_logits[row, h_sl], vh_ok) if (vh_ok and h_sl) else None
                    llr_l = logits_to_aa20_llr(aa_logits[row, l_sl], vl_ok) if (vl_ok and l_sl) else None
                    if llr_h is not None:
                        assert_valid_llr_array(llr_h, vh_ok, self.name)
                    if llr_l is not None:
                        assert_valid_llr_array(llr_l, vl_ok, self.name)
                    results[orig_idx] = (llr_h, llr_l)
            else:
                for orig_idx, vh_ok, vl_ok, ids, cids, h_sl, l_sl in chunk:
                    positions = []
                    if h_sl is not None:
                        positions.extend(range(h_sl.start, h_sl.stop))
                    if l_sl is not None:
                        positions.extend(range(l_sl.start, l_sl.stop))
                    base_ids = torch.tensor(ids, device=self.device, dtype=torch.long)
                    base_cids = torch.tensor(cids, device=self.device, dtype=torch.long)
                    gathered = torch.empty((len(positions), 20), device=self.device, dtype=torch.float32)
                    for m_start in range(0, len(positions), batch_size):
                        sub_pos = positions[m_start:m_start + batch_size]
                        rep = base_ids.unsqueeze(0).repeat(len(sub_pos), 1)
                        rep_c = base_cids.unsqueeze(0).repeat(len(sub_pos), 1)
                        for b_i, pos in enumerate(sub_pos):
                            rep[b_i, pos] = self.mask_id
                        with self._autocast():
                            logits = self.model(rep, rep_c, repr_layers=[])['logits']
                        row_i = torch.arange(len(sub_pos), device=self.device)
                        pos_t = torch.tensor(sub_pos, device=self.device, dtype=torch.long)
                        gathered[m_start:m_start + len(sub_pos)] = (
                            logits[row_i, pos_t].index_select(-1, self.aa20_ids).float()
                        )
                    cursor = 0
                    llr_h, llr_l = None, None
                    if vh_ok and h_sl is not None:
                        n_h = h_sl.stop - h_sl.start
                        llr_h = logits_to_aa20_llr(gathered[cursor:cursor + n_h], vh_ok)
                        assert_valid_llr_array(llr_h, vh_ok, self.name)
                        cursor += n_h
                    if vl_ok and l_sl is not None:
                        n_l = l_sl.stop - l_sl.start
                        llr_l = logits_to_aa20_llr(gathered[cursor:cursor + n_l], vl_ok)
                        assert_valid_llr_array(llr_l, vl_ok, self.name)
                    results[orig_idx] = (llr_h, llr_l)
        return results

    @torch.no_grad()
    def score_single_chains(
        self,
        seqs: Sequence[str],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[np.ndarray | None]:
        pairs = [(s, None) for s in seqs]
        scored = self.score_paired_antibodies(pairs, stepwise_masking=stepwise_masking, batch_size=batch_size)
        return [x[0] for x in scored]


def load_teacher_by_name(
    name: str,
    device: str | torch.device = 'cuda',
    bf16: bool = True,
    *,
    v12_parent_dir: Path = PARENT_82688_DIR,
) -> TeacherAdapter:
    if name == 'ours_v12_82688':
        return V12ParentTeacher(v12_parent_dir, device=device, bf16=bf16, name=name)
    if name == 'ophiuchus_ab':
        return OphiuchusAbTeacher(OPHIUCHUS_AB_CKPT, device=device, bf16=bf16)
    if name == 'currab':
        return CurrAbLikeTeacher(TEACHER_WEIGHTS_ROOT / 'CurrAb', 'currab', sep_mode='cls', device=device, bf16=bf16)
    if name == 'balm_paired':
        return CurrAbLikeTeacher(
            TEACHER_WEIGHTS_ROOT / 'BALM-paired', 'balm_paired', sep_mode='eos', device=device, bf16=bf16
        )
    if name == 'igbert':
        return SpacedPairHFTeacher(
            TEACHER_WEIGHTS_ROOT / 'IgBert', 'igbert', single_string_sep=True, device=device, bf16=bf16
        )
    if name == 'antiberta2':
        return SpacedPairHFTeacher(
            TEACHER_WEIGHTS_ROOT / 'antiberta2', 'antiberta2',
            chain_prefixes=('Ḣ', 'Ḷ'), device=device, bf16=bf16,
        )
    if name == 'ablang2':
        return AbLang2Teacher(TEACHER_WEIGHTS_ROOT / 'ablang2_pkg', device=device, bf16=bf16)
    if name == 'esmc_600m':
        return NativeESMC600MTeacher(ESMC_600M_DIR, device=device, bf16=bf16)
    if name == 'esm2_650m':
        return ESM2SingleChainTeacher(ESM2_650M_DIR, device=device, bf16=bf16)
    raise ValueError('Unknown teacher name: ' + str(name))


# ---------------------------------------------------------------------------
# Scale-aligned Multi-Teacher Fusion & Jagged Memmap LLR Cache
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TeacherEnsembleSpec:
    """Frozen Stage-0 teacher weights, (mu, sigma) calibration, and clip range."""

    ab_teachers: tuple[str, ...]
    general_teacher: str
    fr_weights: dict[str, float]
    cdr_weights: dict[str, float]
    ag_weights: dict[str, float]
    teacher_stats: dict[str, dict[str, float]]  # {teacher: {"mu": float, "sigma": float}}
    target_mu: float
    target_sigma: float
    clip_min: float = -24.0
    clip_max: float = 6.0
    agg_mode: str = 'mean'  # 'mean' (weighted avg) or 'min' (VESM R1 elementwise min)
    teacher_overrides: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = json.loads(json.dumps(asdict(self)))
        if d.get('agg_mode') == 'mean':
            d.pop('agg_mode', None)
        if not d.get('teacher_overrides'):
            d.pop('teacher_overrides', None)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> 'TeacherEnsembleSpec':
        d = dict(data)
        d['ab_teachers'] = tuple(d['ab_teachers'])
        if 'agg_mode' not in d:
            d['agg_mode'] = 'mean'
        if 'teacher_overrides' not in d or d['teacher_overrides'] is None:
            d['teacher_overrides'] = {}
        return cls(**d)


def apply_teacher_override(teacher_obj: TeacherAdapter, override_path: str | Path) -> TeacherAdapter:
    """Load a Round-1 evolved Last-Layer delta (.safetensors) or full V12 checkpoint into teacher_obj."""
    from safetensors.torch import load_file as load_sf
    p = Path(override_path)
    if p.is_dir():
        sf = p / 'model.safetensors'
        if not sf.is_file():
            raise FileNotFoundError(f'Override dir missing model.safetensors: {p}')
        state = load_sf(str(sf), device='cpu')
        missing, unexpected = teacher_obj.model.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f'Unexpected keys loading full override {p}: {unexpected[:5]}')
        if missing:
            raise ValueError(f'Missing keys loading full override {p}: {missing[:5]}')
    elif p.is_file():
        delta = load_sf(str(p), device='cpu')
        if not delta:
            raise ValueError(f'Empty delta safetensors: {p}')
        cur = teacher_obj.model.state_dict()
        unknown = [k for k in delta if k not in cur]
        if unknown:
            raise ValueError(f'Unknown keys in delta {p}: {unknown[:5]}')
        for k, v in delta.items():
            if tuple(cur[k].shape) != tuple(v.shape):
                raise ValueError(f'Shape mismatch for {k}: {cur[k].shape} vs {v.shape}')
        teacher_obj.model.load_state_dict(delta, strict=False)
    else:
        raise FileNotFoundError(f'Teacher override path not found: {p}')
    teacher_obj.model.to(teacher_obj.device).eval().requires_grad_(False)
    return teacher_obj


def non_wt_stats(llr_list: Sequence[np.ndarray], seq_list: Sequence[str]) -> dict[str, float]:
    """Compute mean and std over the 19 non-WT mutations across sequences."""
    vals = []
    for llr, seq in zip(llr_list, seq_list):
        if llr is None or not seq:
            continue
        mask = np.ones((len(seq), 20), dtype=bool)
        wt = np.fromiter((AA_TO_IDX[c] for c in seq), dtype=np.int64, count=len(seq))
        mask[np.arange(len(seq)), wt] = False
        vals.append(llr[mask])
    cat = np.concatenate(vals, axis=0)
    return {'mu': float(np.mean(cat)), 'sigma': float(np.std(cat))}


def standardize_chain_llr(llr: np.ndarray, seq: str, mu: float, sigma: float) -> np.ndarray:
    """Standardize non-WT entries to zero-mean unit-variance while keeping WT=0."""
    z = (llr.astype(np.float32) - np.float32(mu)) / np.float32(max(sigma, 1e-6))
    wt = np.fromiter((AA_TO_IDX[c] for c in seq), dtype=np.int64, count=len(seq))
    z[np.arange(len(seq)), wt] = 0.0
    return z


def destandardize_and_clip(
    z: np.ndarray, wt_indices: np.ndarray, target_mu: float, target_sigma: float,
    clip_min: float = -24.0, clip_max: float = 6.0,
) -> np.ndarray:
    out = z * np.float32(target_sigma) + np.float32(target_mu)
    out = np.clip(out, clip_min, clip_max)
    if len(wt_indices):
        out[np.arange(len(wt_indices)), wt_indices] = 0.0
    return out.astype(np.float16)


def observed_chain_seq(row_dict: dict, chain_idx: int) -> tuple[str | None, bool]:
    """Return observed sequence if 100% real observed AA20 (no synthetic template)."""
    seq = row_dict['chains'][chain_idx]
    syn = row_dict.get('chain_metadata', {}).get(str(chain_idx), {}).get('synthetic_residue_mask', [])
    if syn and any(syn):
        return None, True
    if not is_clean_aa20(seq):
        return None, False
    return seq, False


def export_shard_llr_cache(
    shard_spec: dict,
    out_shard_dir: Path,
    config: FixedChainConfig,
    ensemble: TeacherEnsembleSpec,
    loaded_teachers: dict[str, TeacherAdapter],
    *,
    chunk_records: int = 2048,
    teacher_batch_size: int = 64,
) -> dict:
    """Export one V10 antibody shard to atomic Jagged Memmap LLR cache."""
    receipt_path = out_shard_dir / 'shard_receipt.json'
    ensemble_hash = hashlib.sha256(
        json.dumps(ensemble.to_dict(), sort_keys=True).encode()
    ).hexdigest()
    if receipt_path.is_file():
        existing = json.loads(receipt_path.read_text())
        if (existing.get('status') == 'complete'
                and existing.get('shard_sha256') == shard_spec['sha256']
                and existing.get('records') == shard_spec['records']
                and existing.get('ensemble_sha256') == ensemble_hash):
            return existing

    tmp_dir = out_shard_dir.parent / f'.{out_shard_dir.name}.tmp.{os.getpid()}'
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    collator = V12Collator(config)
    tok = collator.tokenizer
    aa_ids = tok.encode_residues(AMINO_ACIDS)
    vocab_to_aa20 = np.full(tok.vocab_size, -1, dtype=np.int16)
    for idx, tid in enumerate(aa_ids):
        vocab_to_aa20[tid] = idx

    shard_path = Path(shard_spec['path'])
    byte_offsets = np.load(shard_spec['index'], mmap_mode='r')
    n_records = len(byte_offsets)
    if n_records != shard_spec['records']:
        raise ValueError('Shard offset length mismatch: ' + str(shard_path))

    try:
        import orjson
        loads = orjson.loads
    except ImportError:
        loads = json.loads

    res_offsets = np.zeros(n_records + 1, dtype=np.int64)
    pos_file = (tmp_dir / 'positions.bin').open('wb')
    wt_file = (tmp_dir / 'wt_aa20.bin').open('wb')
    llr_file = (tmp_dir / 'llr.fp16.bin').open('wb')

    cursor_residues = 0
    h_role = CHAIN_ROLE_TO_ID['antibody_heavy']
    l_role = CHAIN_ROLE_TO_ID['antibody_light']

    with shard_path.open('rb') as handle:
        for chunk_start in range(0, n_records, chunk_records):
            chunk_end = min(n_records, chunk_start + chunk_records)
            rows_raw = []
            for r_idx in range(chunk_start, chunk_end):
                handle.seek(int(byte_offsets[r_idx]))
                rows_raw.append(loads(handle.readline()))

            # Identify eligible rows & collect teacher work queues
            row_plans = []
            ab_pair_inputs: list[tuple[str | None, str | None]] = []
            ab_pair_row_map: list[int] = []
            ag_single_inputs: list[str] = []
            ag_single_map: list[tuple[int, int]] = []  # (local_row, physical_chain_id)

            for local_i, rdict in enumerate(rows_raw):
                rel_label = (rdict.get('labels') or {}).get('relation')
                if rel_label == 'nonbinding':
                    row_plans.append(None)
                    continue
                rendered_1 = collator([rdict])
                scheme_mask = compute_complex_scheme_a_mask(rendered_1, tok)[0]
                if not scheme_mask.any():
                    row_plans.append(None)
                    continue

                # Extract observed receptor sequences (skipping synthetic placeholders)
                vh_seq, vl_seq = None, None
                ag_chains_seq: list[str] = []
                for c_i, role_name in enumerate(rdict['chain_roles']):
                    seq_obs, _ = observed_chain_seq(rdict, c_i)
                    if role_name == 'antibody_heavy' and seq_obs:
                        vh_seq = seq_obs
                    elif role_name == 'antibody_light' and seq_obs:
                        vl_seq = seq_obs
                    elif role_name == 'antigen' and seq_obs:
                        ag_chains_seq.append(seq_obs)

                ab_q_idx = None
                if vh_seq or vl_seq:
                    ab_q_idx = len(ab_pair_inputs)
                    ab_pair_inputs.append((vh_seq, vl_seq))
                    ab_pair_row_map.append(local_i)

                ag_q_indices = []
                for ag_k, ag_s in enumerate(ag_chains_seq):
                    ag_q_indices.append((ag_k, len(ag_single_inputs), ag_s))
                    ag_single_inputs.append(ag_s)
                    ag_single_map.append((local_i, ag_k))

                row_plans.append({
                    'rendered': rendered_1,
                    'scheme_mask': scheme_mask.numpy(),
                    'vh_seq': vh_seq,
                    'vl_seq': vl_seq,
                    'ab_q_idx': ab_q_idx,
                    'ag_q_indices': ag_q_indices,
                })

            # Score unique receptor pairs across all needed teachers
            ab_needed = set(ensemble.ab_teachers)
            if ensemble.fr_weights.get(ensemble.general_teacher, 0.0) > 0.0:
                ab_needed.add(ensemble.general_teacher)

            ab_scores: dict[str, list[tuple[np.ndarray | None, np.ndarray | None]]] = {}
            if ab_pair_inputs:
                for t_name in sorted(ab_needed):
                    ab_scores[t_name] = loaded_teachers[t_name].score_paired_antibodies(
                        ab_pair_inputs, batch_size=teacher_batch_size
                    )

            ag_scores: list[np.ndarray | None] = []
            if ag_single_inputs:
                ag_scores = loaded_teachers[ensemble.general_teacher].score_single_chains(
                    ag_single_inputs, batch_size=max(8, teacher_batch_size // 2)
                )

            # Assemble fused per-position LLR in exact V12Collator token order
            for local_i, plan in enumerate(row_plans):
                global_r = chunk_start + local_i
                if plan is None:
                    res_offsets[global_r + 1] = cursor_residues
                    continue

                ren = plan['rendered']
                ids_1d = ren['input_ids'][0].numpy()
                roles_1d = ren['role_ids'][0].numpy()
                chains_1d = ren['chain_ids'][0].numpy()
                cdrs_1d = ren['cdr_region_ids'][0].numpy()
                res_1d = (ren['residue_mask'][0] & ren['attention_mask'][0]).numpy()
                smask = plan['scheme_mask'].copy()
                L_row = len(ids_1d)
                row_llr_z = np.zeros((L_row, 20), dtype=np.float32)
                row_has_llr = np.zeros(L_row, dtype=bool)

                # 1. Antigen physical chains (physical chain_ids 0 .. num_ag - 1)
                for ag_k, ag_q_idx, ag_seq in plan['ag_q_indices']:
                    ag_arr = ag_scores[ag_q_idx]
                    if ag_arr is None:
                        continue
                    pos_ag = np.flatnonzero(res_1d & (roles_1d == ANTIGEN_ROLE_ID) & (chains_1d == ag_k))
                    if len(pos_ag) != len(ag_seq):
                        raise ValueError(f'Antigen token length {len(pos_ag)} != {len(ag_seq)}')
                    st = ensemble.teacher_stats[ensemble.general_teacher]
                    z_ag = standardize_chain_llr(ag_arr, ag_seq, st['mu'], st['sigma'])
                    row_llr_z[pos_ag] = z_ag
                    row_has_llr[pos_ag] = True

                # 2. Antibody Heavy / Light chains
                ab_q = plan['ab_q_idx']
                if ab_q is not None:
                    for side_idx, (role_id, seq_str) in enumerate(
                        ((h_role, plan['vh_seq']), (l_role, plan['vl_seq']))
                    ):
                        if not seq_str:
                            continue
                        pos_ab = np.flatnonzero(res_1d & (roles_1d == role_id))
                        if len(pos_ab) != len(seq_str):
                            raise ValueError(f'Receptor token length {len(pos_ab)} != {len(seq_str)}')
                        chain_cdrs = cdrs_1d[pos_ab]
                        has_annot = bool(np.any(chain_cdrs > 0))
                        is_fr = (chain_cdrs == 0) if has_annot else np.zeros(len(seq_str), dtype=bool)

                        if ensemble.agg_mode == 'min':
                            acc = np.full((len(seq_str), 20), np.inf, dtype=np.float32)
                            covered = np.zeros(len(seq_str), dtype=bool)
                            for t_name in sorted(ab_needed):
                                t_arr = ab_scores[t_name][ab_q][side_idx]
                                if t_arr is None:
                                    continue
                                st = ensemble.teacher_stats[t_name]
                                z_t = standardize_chain_llr(t_arr, seq_str, st['mu'], st['sigma'])
                                w_fr = float(ensemble.fr_weights.get(t_name, 0.0))
                                w_cdr = float(ensemble.cdr_weights.get(t_name, 0.0))
                                active = np.where(is_fr, w_fr > 0.0, w_cdr > 0.0)
                                if np.any(active):
                                    acc[active] = np.minimum(acc[active], z_t[active])
                                    covered |= active
                            if np.any(covered):
                                row_llr_z[pos_ab[covered]] = acc[covered]
                                row_has_llr[pos_ab[covered]] = True
                        else:
                            # Weighted average over standardized available teachers
                            acc = np.zeros((len(seq_str), 20), dtype=np.float32)
                            w_sum = np.zeros((len(seq_str), 1), dtype=np.float32)
                            for t_name in sorted(ab_needed):
                                t_arr = ab_scores[t_name][ab_q][side_idx]
                                if t_arr is None:
                                    continue
                                st = ensemble.teacher_stats[t_name]
                                z_t = standardize_chain_llr(t_arr, seq_str, st['mu'], st['sigma'])
                                w_fr = float(ensemble.fr_weights.get(t_name, 0.0))
                                w_cdr = float(ensemble.cdr_weights.get(t_name, 0.0))
                                w_vec = np.where(is_fr, w_fr, w_cdr).astype(np.float32)[:, None]
                                acc += w_vec * z_t
                                w_sum += w_vec

                            covered = (w_sum[:, 0] > 1e-6)
                            if np.any(covered):
                                acc[covered] /= w_sum[covered]
                                row_llr_z[pos_ab[covered]] = acc[covered]
                                row_has_llr[pos_ab[covered]] = True

                final_mask = smask & row_has_llr
                sel_pos = np.flatnonzero(final_mask).astype(np.uint16)
                if len(sel_pos):
                    sel_wt = vocab_to_aa20[ids_1d[sel_pos]]
                    if np.any(sel_wt < 0):
                        raise ValueError('Selected LLR position is not a canonical AA20 token')
                    sel_wt_u8 = sel_wt.astype(np.uint8)
                    sel_fp16 = destandardize_and_clip(
                        row_llr_z[sel_pos],
                        sel_wt_u8,
                        ensemble.target_mu,
                        ensemble.target_sigma,
                        ensemble.clip_min,
                        ensemble.clip_max,
                    )
                    pos_file.write(sel_pos.tobytes())
                    wt_file.write(sel_wt_u8.tobytes())
                    llr_file.write(sel_fp16.tobytes())
                    cursor_residues += len(sel_pos)

                res_offsets[global_r + 1] = cursor_residues

    pos_file.close()
    wt_file.close()
    llr_file.close()
    np.save(tmp_dir / 'offsets.npy', res_offsets)

    files_meta = {
        name: sha(tmp_dir / name)
        for name in ('offsets.npy', 'positions.bin', 'wt_aa20.bin', 'llr.fp16.bin')
    }
    receipt = dict(
        status='complete',
        shard_path=str(shard_path),
        shard_sha256=shard_spec['sha256'],
        split=shard_spec['split'],
        source=shard_spec['source'],
        records=n_records,
        supervised_residues=int(cursor_residues),
        ensemble_sha256=ensemble_hash,
        files=files_meta,
    )
    write_json(tmp_dir / 'shard_receipt.json', receipt)
    out_shard_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_shard_dir.exists():
        shutil.rmtree(out_shard_dir)
    tmp_dir.rename(out_shard_dir)
    return receipt


class ShardLLRCacheReader:
    """Zero-copy per-worker memmap reader for a single shard's Jagged LLR cache."""

    def __init__(self, shard_dir: str | Path, expected_records: int):
        self.shard_dir = Path(shard_dir)
        receipt = json.loads((self.shard_dir / 'shard_receipt.json').read_text())
        if receipt.get('status') != 'complete' or receipt.get('records') != expected_records:
            raise ValueError('Incomplete or mismatched LLR shard cache: ' + str(self.shard_dir))
        self.offsets = np.load(self.shard_dir / 'offsets.npy', mmap_mode='r')
        self.total_residues = int(receipt['supervised_residues'])
        if int(self.offsets[-1]) != self.total_residues or len(self.offsets) != expected_records + 1:
            raise ValueError('Corrupted LLR cache offsets: ' + str(self.shard_dir))
        self._pid = None
        self._pos = None
        self._wt = None
        self._llr = None

    def _ensure_open(self):
        pid = os.getpid()
        if self._pid != pid:
            if self.total_residues > 0:
                self._pos = np.memmap(
                    self.shard_dir / 'positions.bin', dtype=np.uint16, mode='r', shape=(self.total_residues,)
                )
                self._wt = np.memmap(
                    self.shard_dir / 'wt_aa20.bin', dtype=np.uint8, mode='r', shape=(self.total_residues,)
                )
                self._llr = np.memmap(
                    self.shard_dir / 'llr.fp16.bin', dtype=np.float16, mode='r', shape=(self.total_residues, 20)
                )
            else:
                self._pos = np.zeros((0,), dtype=np.uint16)
                self._wt = np.zeros((0,), dtype=np.uint8)
                self._llr = np.zeros((0, 20), dtype=np.float16)
            self._pid = pid

    def get(self, row_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._ensure_open()
        s = int(self.offsets[row_idx])
        e = int(self.offsets[row_idx + 1])
        if s == e:
            return (
                np.empty((0,), dtype=np.uint16),
                np.empty((0,), dtype=np.uint8),
                np.empty((0, 20), dtype=np.float16),
            )
        return (
            np.array(self._pos[s:e], copy=True),
            np.array(self._wt[s:e], copy=True),
            np.array(self._llr[s:e], copy=True),
        )


def shard_cache_name(shard_spec: dict) -> str:
    return f"{shard_spec['split']}_{Path(shard_spec['path']).stem}"


class AntibodyVESMDataset(IndexedPreparedDataset):
    """Pairs each indexed V10 antibody record with its memmap teacher LLR slice."""

    def __init__(self, index_path: str | Path, cache_root: str | Path, split: str = 'train'):
        super().__init__(index_path, split=split)
        index = json.loads(Path(index_path).read_text())
        cache_root = Path(cache_root)
        self._llr_readers: list[ShardLLRCacheReader] = []
        for shard in index['shards']:
            if shard['split'] != split:
                continue
            sdir = cache_root / shard_cache_name(shard)
            self._llr_readers.append(ShardLLRCacheReader(sdir, shard['records']))
        if len(self._llr_readers) != len(self._shards):
            raise ValueError('Shard reader count mismatch')

    def __getitem__(self, index: int):
        from bisect import bisect_right
        if index < 0:
            index += self._length
        if not 0 <= index < self._length:
            raise IndexError(index)
        shard_idx = bisect_right(self._cumulative_counts, index)
        prev = 0 if shard_idx == 0 else self._cumulative_counts[shard_idx - 1]
        local_idx = index - prev
        record = super().__getitem__(index)
        pos, wt, llr = self._llr_readers[shard_idx].get(local_idx)
        return record, pos, wt, llr


class AntibodyVESMCollator:
    """Collate `(record, pos, wt, llr)` tuples and verify exact WT token alignment."""

    def __init__(self, config: FixedChainConfig):
        self.v12_collator = V12Collator(config)
        self.tokenizer = self.v12_collator.tokenizer
        aa_ids = self.tokenizer.encode_residues(AMINO_ACIDS)
        lookup = torch.full((self.tokenizer.vocab_size,), -1, dtype=torch.long)
        lookup[torch.tensor(aa_ids, dtype=torch.long)] = torch.arange(len(AMINO_ACIDS), dtype=torch.long)
        self.vocab_to_aa20 = lookup

    def __call__(self, items):
        records = [it[0] for it in items]
        raw = self.v12_collator(records)
        bsz, max_l = raw['input_ids'].shape
        teacher_llr = torch.zeros((bsz, max_l, 20), dtype=torch.float16)
        teacher_mask = torch.zeros((bsz, max_l), dtype=torch.bool)

        for r, (_, pos_np, wt_np, llr_np) in enumerate(items):
            if len(pos_np) == 0:
                continue
            pos = torch.from_numpy(pos_np.astype(np.int64))
            expected_wt = torch.from_numpy(wt_np.astype(np.int64))
            actual_wt = self.vocab_to_aa20[raw['input_ids'][r, pos]]
            if not torch.equal(actual_wt, expected_wt):
                raise ValueError('Teacher LLR cache wild-type residue disagrees with collated input_ids')
            teacher_llr[r, pos] = torch.from_numpy(llr_np)
            teacher_mask[r, pos] = True

        raw['cached_teacher_llr'] = teacher_llr
        raw['cached_teacher_mask'] = teacher_mask
        return raw


def materialize_training_batch(raw_with_cache: dict, tokenizer, generator: torch.Generator, *, mode: str | None = None) -> dict:
    """Convert collated CPU batch + cached LLR into two-branch `V12VESMModel` inputs."""
    base = {k: v for k, v in raw_with_cache.items() if k not in ('cached_teacher_llr', 'cached_teacher_mask')}
    return prepare_vesm_batch(
        base,
        tokenizer,
        generator,
        teacher_llr=raw_with_cache['cached_teacher_llr'],
        teacher_llr_mask=raw_with_cache['cached_teacher_mask'],
        mode=mode,
    )


def _self_check():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    esmc = NativeESMC600MTeacher(device=device, bf16=False)
    res = esmc.score_single_chains(['EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK'])
    assert res[0] is not None and res[0].shape[1] == 20
    v12 = V12ParentTeacher(device=device, bf16=True)
    pair_res = v12.score_paired_antibodies([('EVQLVESGGGLVQPGGSLRLSCAAS', 'DIQMTQSPSSLSASVGDRVTITCRAS')])
    assert pair_res[0][0].shape == (25, 20) and pair_res[0][1].shape == (26, 20)
    print(json.dumps({
        'status': 'passed',
        'device': device,
        'esmc_600m_shape': list(res[0].shape),
        'v12_82688_pair_shapes': [list(pair_res[0][0].shape), list(pair_res[0][1].shape)],
    }))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        _self_check()
