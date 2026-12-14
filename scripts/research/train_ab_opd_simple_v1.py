"""Minimal v1 Online Random-Teacher Diffusion OPD for V12 Antibody BERT (single A100).

Activate pllm, then run a quick 10-step real-data smoke test on local A100:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/train_ab_opd_simple_v1.py \
    --out-dir /project_c20250601/251105016/project/dllm_test/output/diagnostics/ab_opd_simple_v1_smoke_20261201 \
    --teachers ablang2,currab,igbert,ophiuchus_ab,dplm_650m \
    --max-steps 10 --batch-size 16 --grad-accum 2 --calibrate-samples 64

Design philosophy (Simple v1):
  - NO multi-teacher logit fusion layer, NO offline disk cache, NO humanization models.
  - Each optimizer step randomly picks ONE frozen pure-sequence antibody teacher m:
      * Diffusion teacher (ophiuchus_ab, dplm_650m):
          Student runs K-step stochastic unmasking -> intermediate trace state x^(k) (TOPD).
      * BERT / MLM teacher (ablang2, currab, igbert, balm_paired, antiberta2):
          Student completes rollout x_hat -> re-masks 15% (prioritizing student edits & CDRs).
      * Optional AR teacher (--ar-teacher name=/abs/path):
          Student completes rollout x_hat -> KV-cache exact bidirectional marginal on 4~6 sites.
  - Mathematically, random 1-teacher-per-step Reverse-KL has the exact same expected
    gradient as PoE multi-teacher Reverse-KL (and Forward-KL == MoE), while keeping every
    teacher inside its own native conditioning regime.
  - Fits V12-82688 (77M) + 5 frozen bf16 teachers simultaneously on 1x A100-80GB (~6.5 GB).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F

from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.region_mlm import AMINO_ACIDS
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import (
    SCHEMA as V12_BERT_SCHEMA,
    V12Collator,
    V12Model,
)
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import (
    SCHEMA as V12_CADD_SCHEMA,
    V12DiffusionModel,
)
from dllm.pipelines.immune_llada.fixed_chain.v12_opd import (
    OPDRecipe,
    V12OPDModel,
    calibrate_teacher_probs,
    compute_student_opd_step,
    fit_teacher_temperature,
    prepare_opd_real_anchor_batch,
    student_diffusion_rollout,
)
from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import compute_complex_scheme_a_mask
from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import (
    SCHEMA as V13_BERT_SCHEMA,
    V13Collator,
    V13Model,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import (
    BERT_SCHEMA as V141_BERT_SCHEMA,
    DIFF_SCHEMA as V141_DIFF_SCHEMA,
    V141BERTCollator,
    V141BERTModel,
    V141DiffusionCollator,
    V141DiffusionModel,
    v141_bert_corrupt,
)
from scripts.research.ab_opd_v1_demo import score_ar_exact_bidirectional_marginal
from scripts.research.ab_vesm_teachers import (
    AB_SOURCES,
    AbLang2Teacher,
    CurrAbLikeTeacher,
    NativeESMC600MTeacher,
    OphiuchusAbTeacher,
    PARENT_82688_DIR,
    ROOT,
    SpacedPairHFTeacher,
    is_clean_aa20,
    load_teacher_by_name,
)
from scripts.research.bert_mlm_data import IndexedPreparedDataset
from scripts.research.immune_vesm_domain_teachers import SingleChainHFTeacher

V11_INDEX_PATH = ROOT / 'output/immune_v11_unified_20261130/data/index.json'
V10_INDEX_PATH = ROOT / 'output/immune_v10_nbheldout_20261106/data/index.json'
V141_BERT_77M_DEFAULT = (
    ROOT / 'output/bert_v14_1_77m_v11_gb1024_low_20261130/auto_eval_snapshots/checkpoint-34000'
)
ALL_AB_SOURCES = AB_SOURCES | frozenset(('v11_ab_ag_complex', 'v11_ab_patent_paired'))
DPLM_650M_DIR = ROOT / 'model_weights/gen_teachers_20261125/dplm_650m'
H_ROLE = CHAIN_ROLE_TO_ID['antibody_heavy']
L_ROLE = CHAIN_ROLE_TO_ID['antibody_light']

TEACHER_PARADIGM = {
    'ablang2': 'mlm',
    'currab': 'mlm',
    'igbert': 'mlm',
    'balm_paired': 'mlm',
    'antiberta2': 'mlm',
    'ophiuchus_ab': 'diffusion',
    'dplm_650m': 'diffusion',
    'esmc_600m': 'mlm',
}


# ---------------------------------------------------------------------------
# Masked-Sequence AA20 Logit Scoring Wrappers (Reusing Existing Local Adapters)
# ---------------------------------------------------------------------------


class MaskedAntibodyTeacher:
    """Thin wrapper giving any local MLM / Diffusion teacher masked-site AA20 logits."""

    def __init__(self, name: str, adapter, paradigm: str, device: torch.device, bf16: bool = True):
        self.name = name
        self.adapter = adapter
        self.paradigm = paradigm
        self.device = device
        self.bf16 = bf16 and device.type == 'cuda'
        self.temperature: float = 1.0
        # Keep frozen teacher weights in bf16 on GPU to save VRAM (~5x smaller than fp32)
        if self.bf16 and hasattr(self.adapter, 'model'):
            self.adapter.model.to(dtype=torch.bfloat16)

    def _autocast(self):
        return torch.autocast('cuda', dtype=torch.bfloat16) if self.bf16 else nullcontext()

    @torch.no_grad()
    def score_masked_pairs(
        self,
        items: Sequence[tuple[str | None, list[int], str | None, list[int]]],
        *, mask_indices: Sequence[tuple[list[int], list[int]]] | None = None,
        paired_embeddings: dict[int, torch.Tensor] | None = None,
    ) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
        """Score masked antibody pairs -> list of (vh_logits [|M_h|, 20], vl_logits [|M_l|, 20]).

        Each item is (vh_unmasked_ref, vh_mask_indices, vl_unmasked_ref, vl_mask_indices).
        By default all queries are masked. Supply mask_indices to read logits at visible
        substitutions while applying native mask tokens only at the remaining mask sites.
        """
        # Read out all queried sites. Only the designated subset receives a native mask.
        if mask_indices is None:
            mask_indices = [(mh, ml) for _, mh, _, ml in items]
        if len(items) != len(mask_indices):
            raise ValueError('Expected one mask-index pair per antibody')
        items = [(*item, *mask_sites) for item, mask_sites in zip(items, mask_indices)]
        ad = self.adapter
        if paired_embeddings is not None and not isinstance(ad, OphiuchusAbTeacher):
            raise ValueError('Paired embedding readout requires Ophiuchus-Ab')
        if isinstance(ad, (SingleChainHFTeacher, NativeESMC600MTeacher)):
            return self._score_single_chain(items)
        if isinstance(ad, OphiuchusAbTeacher):
            return self._score_ophiuchus(items, paired_embeddings)
        if isinstance(ad, AbLang2Teacher):
            return self._score_ablang2(items)
        if isinstance(ad, CurrAbLikeTeacher):
            return self._score_currab_like(items)
        if isinstance(ad, SpacedPairHFTeacher):
            return self._score_spaced_pair(items)
        raise TypeError(f'Unsupported teacher adapter class for {self.name}: {type(ad)}')

    def _score_currab_like(self, items):
        ad = self.adapter
        pad_id = int(ad.tokenizer.pad_token_id)
        mask_id = int(ad.tokenizer.mask_token_id)
        encoded = []
        results: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * len(items)
        for idx, (vh, mh, vl, ml, mask_h, mask_l) in enumerate(items):
            if not mh and not ml:
                continue
            vh_ok = vh if (vh and is_clean_aa20(vh)) else None
            vl_ok = vl if (vl and is_clean_aa20(vl)) else None
            if vh_ok is None and vl_ok is None:
                continue
            if (len(vh_ok) if vh_ok else 0) + (len(vl_ok) if vl_ok else 0) > ad.max_residues:
                continue
            ids, h_sl, l_sl = ad._encode_pair(vh_ok, vl_ok)
            ids = list(ids)
            h_pos = [h_sl.start + i for i in mh] if (vh_ok and h_sl and mh) else []
            l_pos = [l_sl.start + i for i in ml] if (vl_ok and l_sl and ml) else []
            if vh_ok and h_sl:
                for i in mask_h:
                    ids[h_sl.start + i] = mask_id
            if vl_ok and l_sl:
                for i in mask_l:
                    ids[l_sl.start + i] = mask_id
            encoded.append((idx, ids, h_pos, l_pos))
        if not encoded:
            return results
        max_l = max(len(x[1]) for x in encoded)
        inp = torch.full((len(encoded), max_l), pad_id, dtype=torch.long, device=self.device)
        attn = torch.zeros((len(encoded), max_l), dtype=torch.long, device=self.device)
        for r, (_, ids, _, _) in enumerate(encoded):
            inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
            attn[r, :len(ids)] = 1
        with self._autocast():
            logits = ad.model(input_ids=inp, attention_mask=attn).logits
        aa_logits = logits.index_select(-1, ad.aa20_ids).float()
        for r, (orig_idx, _, h_pos, l_pos) in enumerate(encoded):
            lh = aa_logits[r, h_pos] if h_pos else None
            ll = aa_logits[r, l_pos] if l_pos else None
            results[orig_idx] = (lh, ll)
        return results

    def _score_spaced_pair(self, items):
        ad = self.adapter
        pad_id = int(ad.tokenizer.pad_token_id)
        mask_id = int(ad.tokenizer.mask_token_id)
        uses_tt = 'token_type_ids' in ad.tokenizer.model_input_names
        encoded = []
        results: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * len(items)
        for idx, (vh, mh, vl, ml, mask_h, mask_l) in enumerate(items):
            if not mh and not ml:
                continue
            vh_ok = vh if (vh and is_clean_aa20(vh)) else None
            vl_ok = vl if (vl and is_clean_aa20(vl)) else None
            if vh_ok is None and vl_ok is None:
                continue
            if (len(vh_ok) if vh_ok else 0) + (len(vl_ok) if vl_ok else 0) > ad.max_residues:
                continue
            ids, tids, h_sl, l_sl = ad._encode_pair(vh_ok, vl_ok)
            ids = list(ids)
            h_pos = [h_sl.start + i for i in mh] if (vh_ok and h_sl and mh) else []
            l_pos = [l_sl.start + i for i in ml] if (vl_ok and l_sl and ml) else []
            if vh_ok and h_sl:
                for i in mask_h:
                    ids[h_sl.start + i] = mask_id
            if vl_ok and l_sl:
                for i in mask_l:
                    ids[l_sl.start + i] = mask_id
            encoded.append((idx, ids, tids, h_pos, l_pos))
        if not encoded:
            return results
        max_l = max(len(x[1]) for x in encoded)
        inp = torch.full((len(encoded), max_l), pad_id, dtype=torch.long, device=self.device)
        attn = torch.zeros((len(encoded), max_l), dtype=torch.long, device=self.device)
        ttype = torch.zeros((len(encoded), max_l), dtype=torch.long, device=self.device)
        for r, (_, ids, tids, _, _) in enumerate(encoded):
            inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
            attn[r, :len(ids)] = 1
            ttype[r, :len(tids)] = torch.tensor(tids, dtype=torch.long, device=self.device)
        kwargs = dict(input_ids=inp, attention_mask=attn)
        if uses_tt:
            kwargs['token_type_ids'] = ttype
        with self._autocast():
            logits = ad.model(**kwargs).logits
        aa_logits = logits.index_select(-1, ad.aa20_ids).float()
        for r, (orig_idx, _, _, h_pos, l_pos) in enumerate(encoded):
            lh = aa_logits[r, h_pos] if h_pos else None
            ll = aa_logits[r, l_pos] if l_pos else None
            results[orig_idx] = (lh, ll)
        return results

    def _score_ablang2(self, items):
        ad = self.adapter
        pad_id = int(ad.tokenizer.pad_token)
        mask_id = int(ad.tokenizer.mask_token)
        encoded = []
        results: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * len(items)
        for idx, (vh, mh, vl, ml, mask_h, mask_l) in enumerate(items):
            if not mh and not ml:
                continue
            vh_ok = vh if (vh and is_clean_aa20(vh)) else None
            vl_ok = vl if (vl and is_clean_aa20(vl)) else None
            if vh_ok is None and vl_ok is None:
                continue
            if (len(vh_ok) if vh_ok else 0) + (len(vl_ok) if vl_ok else 0) > ad.max_residues:
                continue
            toks, h_sl, l_sl = ad._encode_pair(vh_ok, vl_ok)
            toks = toks.clone()
            h_pos = [h_sl.start + i for i in mh] if (vh_ok and h_sl and mh) else []
            l_pos = [l_sl.start + i for i in ml] if (vl_ok and l_sl and ml) else []
            if vh_ok and h_sl:
                for i in mask_h:
                    toks[h_sl.start + i] = mask_id
            if vl_ok and l_sl:
                for i in mask_l:
                    toks[l_sl.start + i] = mask_id
            encoded.append((idx, toks, h_pos, l_pos))
        if not encoded:
            return results
        padded = torch.nn.utils.rnn.pad_sequence(
            [x[1] for x in encoded], batch_first=True, padding_value=pad_id
        ).to(self.device)
        with self._autocast():
            logits = ad.model(padded)
        aa_logits = logits.index_select(-1, ad.aa20_ids).float()
        for r, (orig_idx, _, h_pos, l_pos) in enumerate(encoded):
            lh = aa_logits[r, h_pos] if h_pos else None
            ll = aa_logits[r, l_pos] if l_pos else None
            results[orig_idx] = (lh, ll)
        return results

    def _score_ophiuchus(self, items, paired_embeddings=None):
        ad = self.adapter
        encoded = []
        results: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * len(items)
        for idx, (vh, mh, vl, ml, mask_h, mask_l) in enumerate(items):
            if not mh and not ml:
                continue
            vh_ok = vh if (vh and is_clean_aa20(vh)) else None
            vl_ok = vl if (vl and is_clean_aa20(vl)) else None
            if vh_ok is None and vl_ok is None:
                continue
            if (len(vh_ok) if vh_ok else 0) + (len(vl_ok) if vl_ok else 0) > ad.max_residues:
                continue
            ids, cids, h_sl, l_sl = ad._encode_pair(vh_ok, vl_ok)
            ids = list(ids)
            h_pos = [h_sl.start + i for i in mh] if (vh_ok and h_sl and mh) else []
            l_pos = [l_sl.start + i for i in ml] if (vl_ok and l_sl and ml) else []
            if vh_ok and h_sl:
                for i in mask_h:
                    ids[h_sl.start + i] = ad.mask_id
            if vl_ok and l_sl:
                for i in mask_l:
                    ids[l_sl.start + i] = ad.mask_id
            encoded.append((idx, ids, cids, h_pos, l_pos, h_sl, l_sl))
        if not encoded:
            return results
        max_l = max(len(x[1]) for x in encoded)
        inp = torch.full((len(encoded), max_l), ad.pad_id, dtype=torch.long, device=self.device)
        cid_t = torch.zeros((len(encoded), max_l), dtype=torch.long, device=self.device)
        for r, (_, ids, cids, _, _, _, _) in enumerate(encoded):
            inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
            cid_t[r, :len(cids)] = torch.tensor(cids, dtype=torch.long, device=self.device)
        with self._autocast():
            layers = [ad.model.num_layers] if paired_embeddings is not None else []
            output = ad.model(inp, cid_t, repr_layers=layers)
            logits = output['logits']
        aa_logits = logits.index_select(-1, ad.aa20_ids).float()
        for r, (orig_idx, _, _, h_pos, l_pos, h_sl, l_sl) in enumerate(encoded):
            if paired_embeddings is not None and h_sl is not None and l_sl is not None:
                hidden = output['representations'][ad.model.num_layers][r].float()
                paired_embeddings[orig_idx] = torch.cat((hidden[h_sl].mean(0), hidden[l_sl].mean(0)))
            lh = aa_logits[r, h_pos] if h_pos else None
            ll = aa_logits[r, l_pos] if l_pos else None
            results[orig_idx] = (lh, ll)
        return results

    def _score_single_chain(self, items):
        ad = self.adapter
        native_esmc = isinstance(ad, NativeESMC600MTeacher)
        pad_id = int(ad.tokenizer.pad_token_id)
        mask_id = int(ad.tokenizer.mask_token_id)
        flat = []
        results: list[list[torch.Tensor | None]] = [[None, None] for _ in range(len(items))]
        for idx, (vh, mh, vl, ml, mask_h, mask_l) in enumerate(items):
            for side, (seq, mpos, masked) in enumerate(((vh, mh, mask_h), (vl, ml, mask_l))):
                if not seq or not mpos or not is_clean_aa20(seq) or len(seq) > ad.max_residues:
                    continue
                if native_esmc:
                    ids, _ = ad.tokenizer.encode_chain(seq)
                else:
                    text = ' '.join(seq) if ad.spaced else seq
                    ids = list(ad.tokenizer.encode(text, add_special_tokens=True))
                if len(ids) != len(seq) + 2:
                    continue
                t_pos = [1 + i for i in mpos]
                for i in masked:
                    ids[1 + i] = mask_id
                flat.append((idx, side, ids, t_pos))
        if not flat:
            return [(x[0], x[1]) for x in results]
        max_l = max(len(x[2]) for x in flat)
        inp = torch.full((len(flat), max_l), pad_id, dtype=torch.long, device=self.device)
        attn = torch.zeros((len(flat), max_l), dtype=torch.long, device=self.device)
        for r, (_, _, ids, _) in enumerate(flat):
            inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
            attn[r, :len(ids)] = 1
        with self._autocast():
            if native_esmc:
                logits = ad.model(inp, attn.bool())
            else:
                logits = ad.model(input_ids=inp, attention_mask=attn).logits
        aa_logits = logits.index_select(-1, ad.aa20_ids).float()
        for r, (orig_idx, side, _, t_pos) in enumerate(flat):
            results[orig_idx][side] = aa_logits[r, t_pos]
        return [(x[0], x[1]) for x in results]


class CausalARAntibodyTeacher:
    """Optional HF AutoModelForCausalLM teacher (e.g. p-IgGen, ProGen2-OAS) via exact KV-cache."""

    def __init__(
        self,
        name: str,
        model_dir: str | Path,
        device: torch.device,
        bf16: bool = True,
        max_sites: int = 12,
        seed: int = 20261201,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = name
        self.paradigm = 'ar'
        self.device = device
        self.bf16 = bf16 and device.type == 'cuda'
        self.max_sites = max_sites
        self.temperature: float = 1.0
        self._rng = random.Random(seed + 7919)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
        dtype = torch.bfloat16 if self.bf16 else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=True, dtype=dtype
        ).to(device).eval().requires_grad_(False)
        self.max_positions = int(getattr(self.model.config, 'max_position_embeddings', 1024))
        self.aa20_ids = torch.tensor(
            [int(self.tokenizer.convert_tokens_to_ids(aa)) for aa in AMINO_ACIDS],
            device=device,
            dtype=torch.long,
        )
        vocab = self.tokenizer.get_vocab()
        # p-IgGen / IgGen family uses explicit residue-vocab delimiters '1' (start) and '2' (end)
        # while leaving tokenizer.bos_token_id / eos_token_id as None (and dummy config ids 0/2).
        if (
            self.tokenizer.bos_token_id is None
            and self.tokenizer.eos_token_id is None
            and '1' in vocab
            and '2' in vocab
        ):
            self.bos_id = int(vocab['1'])
            self.eos_id = int(vocab['2'])
        else:
            self.bos_id = (
                self.tokenizer.bos_token_id
                if self.tokenizer.bos_token_id is not None
                else self.tokenizer.eos_token_id
            )
            self.eos_id = self.tokenizer.eos_token_id

    def _select_balanced_sites(self, mh: list[int], ml: list[int]) -> tuple[list[int], list[int]]:
        """Unbiased balanced site subsampling across VH and VL (avoids FR1 N-terminal bias)."""
        if self.max_sites <= 0 or (len(mh) + len(ml) <= self.max_sites):
            return list(mh), list(ml)
        if mh and ml:
            half = max(1, self.max_sites // 2)
            kh = min(len(mh), half)
            kl = min(len(ml), self.max_sites - kh)
            rem = self.max_sites - kh - kl
            if rem > 0 and len(mh) > kh:
                add = min(rem, len(mh) - kh)
                kh += add
                rem -= add
            if rem > 0 and len(ml) > kl:
                kl += min(rem, len(ml) - kl)
        elif mh:
            kh, kl = min(len(mh), self.max_sites), 0
        else:
            kh, kl = 0, min(len(ml), self.max_sites)
        sel_mh = sorted(self._rng.sample(mh, kh)) if kh > 0 else []
        sel_ml = sorted(self._rng.sample(ml, kl)) if kl > 0 else []
        return sel_mh, sel_ml

    @torch.no_grad()
    def score_masked_pairs(
        self,
        items: Sequence[tuple[str | None, list[int], str | None, list[int]]],
    ) -> list[tuple[torch.Tensor | None, torch.Tensor | None, list[int], list[int]]]:
        results: list[tuple[torch.Tensor | None, torch.Tensor | None, list[int], list[int]]] = [
            (None, None, [], [])
        ] * len(items)
        for idx, (vh, mh, vl, ml) in enumerate(items):
            vh_ok = vh if (vh and is_clean_aa20(vh)) else None
            vl_ok = vl if (vl and is_clean_aa20(vl)) else None
            if not vh_ok and not vl_ok:
                continue
            seq_str = (vh_ok or '') + (vl_ok or '')
            raw_ids = [int(self.tokenizer.convert_tokens_to_ids(c)) for c in seq_str]
            prefix = [int(self.bos_id)] if self.bos_id is not None else []
            suffix = [int(self.eos_id)] if self.eos_id is not None else []
            if len(prefix) + len(raw_ids) + len(suffix) > self.max_positions:
                continue
            full_ids = torch.tensor(prefix + raw_ids + suffix, device=self.device, dtype=torch.long)
            offset_h = len(prefix)
            offset_l = len(prefix) + (len(vh_ok) if vh_ok else 0)
            cand_mh = [i for i in (mh if vh_ok else []) if offset_h + i >= 1]
            cand_ml = [i for i in (ml if vl_ok else []) if offset_l + i >= 1]
            sel_mh, sel_ml = self._select_balanced_sites(cand_mh, cand_ml)
            all_pos = [offset_h + i for i in sel_mh] + [offset_l + i for i in sel_ml]
            h_len = len(sel_mh)
            if not all_pos:
                continue
            with torch.autocast('cuda', dtype=torch.bfloat16) if self.bf16 else nullcontext():
                scores = score_ar_exact_bidirectional_marginal(
                    self.model, full_ids, all_pos, self.aa20_ids, use_kv_cache=True
                )
            lh = scores[:h_len] if h_len > 0 else None
            ll = scores[h_len:] if len(all_pos) > h_len else None
            results[idx] = (lh, ll, sel_mh, sel_ml)
        return results

    @torch.no_grad()
    def score_fast_causal_pairs(
        self,
        items: Sequence[tuple[str | None, list[int], str | None, list[int]]],
    ) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
        """Ultra-fast single-pass causal AA20 logits (~5ms/batch) for rollout LLR mutation gating."""
        results: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * len(items)
        for idx, (vh, mh, vl, ml) in enumerate(items):
            vh_ok = vh if (vh and is_clean_aa20(vh)) else None
            vl_ok = vl if (vl and is_clean_aa20(vl)) else None
            if (not vh_ok and not vl_ok) or (not mh and not ml):
                continue
            seq_str = (vh_ok or '') + (vl_ok or '')
            raw_ids = [int(self.tokenizer.convert_tokens_to_ids(c)) for c in seq_str]
            prefix = [int(self.bos_id)] if self.bos_id is not None else []
            suffix = [int(self.eos_id)] if self.eos_id is not None else []
            if len(prefix) + len(raw_ids) + len(suffix) > self.max_positions:
                continue
            full_ids = torch.tensor(prefix + raw_ids + suffix, device=self.device, dtype=torch.long)
            with torch.autocast('cuda', dtype=torch.bfloat16) if self.bf16 else nullcontext():
                logits = self.model(input_ids=full_ids.unsqueeze(0)).logits[0].float()
            aa_logits = logits.index_select(-1, self.aa20_ids)  # [L, 20]
            offset_h = len(prefix)
            offset_l = len(prefix) + (len(vh_ok) if vh_ok else 0)
            lh = aa_logits[[offset_h + i - 1 for i in mh]] if (vh_ok and mh and offset_h >= 1) else None
            ll = aa_logits[[offset_l + i - 1 for i in ml]] if (vl_ok and ml and offset_l >= 1) else None
            results[idx] = (lh, ll)
        return results


class ModelEMA:
    """Shadow Exponential Moving Average of Student weights (eliminates single-teacher eval jitter)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995, warmup: bool = True):
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        d = min(self.decay, float(1 + step) / float(10 + step)) if self.warmup else self.decay
        for p_ema, p_cur in zip(self.model.parameters(), model.parameters()):
            p_ema.lerp_(p_cur.detach(), 1.0 - d)
        for b_ema, b_cur in zip(self.model.buffers(), model.buffers()):
            b_ema.copy_(b_cur.detach())


@torch.no_grad()
def apply_teacher_llr_mutation_gate(
    raw_batch: dict[str, torch.Tensor],
    rollout: dict[str, torch.Tensor],
    ref_ids: torch.Tensor,
    opd_ids: torch.Tensor,
    opd_mask: torch.Tensor,
    teacher: MaskedAntibodyTeacher | CausalARAntibodyTeacher,
    threshold: float,
    tokenizer,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """Verify student rollout mutations via teacher WT-anchored LLR; roll back deleterious ones.

    For every mutated site where LLR_m(mut <- wt) < threshold:
      - Roll back the unmasked context (`ref_ids` and `opd_ids`) to clean WT so bad mutations
        never poison neighboring sites' teacher scoring;
      - Force-include that site in `opd_mask` (masked in `opd_ids`) so the student gets direct
        corrective OPD + 20-AA LLR supervision right where it proposed a deleterious mutation.
    """
    clean_ids = raw_batch['input_ids'].to(device)
    rel = raw_batch['explicit_relation_mask'].to(device).bool()
    mask_id = tokenizer.mask_token_id
    mut_mask = rollout['mutated_mask'].to(device).bool()
    if teacher.paradigm == 'diffusion':
        # Only gate student mutations currently sitting unmasked in State A's context
        mut_mask = mut_mask & (~opd_mask) & opd_ids.ne(clean_ids)
    n_total = int(mut_mask.sum().item())
    if n_total == 0:
        return ref_ids, opd_ids, opd_mask, 0, 0, 0

    clean_ref = clean_ids.masked_fill(rel, mask_id)
    items, token_maps = extract_teacher_items(raw_batch, clean_ref, mut_mask, tokenizer)
    if isinstance(teacher, CausalARAntibodyTeacher):
        scored = teacher.score_fast_causal_pairs(items)
    else:
        scored = teacher.score_masked_pairs(items)
    probs_grid, scored_valid = scatter_teacher_probs(
        scored, items, token_maps, opd_ids.shape, teacher.temperature, device
    )

    aa20_ids = torch.tensor(tokenizer.encode_residues(AMINO_ACIDS), device=device, dtype=torch.long)
    vocab_to_aa20 = torch.full((tokenizer.vocab_size,), -1, dtype=torch.long, device=device)
    vocab_to_aa20[aa20_ids] = torch.arange(20, dtype=torch.long, device=device)

    gate_mask = mut_mask & scored_valid
    if not gate_mask.any():
        return ref_ids, opd_ids, opd_mask, n_total, n_total, 0

    wt_aa = vocab_to_aa20[clean_ids[gate_mask].clamp(0, tokenizer.vocab_size - 1)]
    mut_aa = vocab_to_aa20[ref_ids[gate_mask].clamp(0, tokenizer.vocab_size - 1)]
    ok = wt_aa.ge(0) & mut_aa.ge(0)
    if not ok.any():
        return ref_ids, opd_ids, opd_mask, n_total, n_total, 0

    log_q = probs_grid[gate_mask].clamp_min(1e-7).log()
    llr = log_q[torch.arange(log_q.shape[0], device=device), mut_aa.clamp_min(0)] - log_q[
        torch.arange(log_q.shape[0], device=device), wt_aa.clamp_min(0)
    ]
    bad_flat = ok & llr.lt(float(threshold))

    bad_grid = torch.zeros_like(gate_mask)
    bad_grid[gate_mask] = bad_flat
    n_bad = int(bad_grid.sum().item())
    n_kept = n_total - n_bad

    if n_bad > 0:
        ref_ids = torch.where(bad_grid, clean_ref, ref_ids)
        opd_mask = opd_mask | bad_grid
        opd_ids = torch.where(bad_grid, torch.full_like(opd_ids, mask_id), opd_ids)

    return ref_ids, opd_ids, opd_mask, n_total, n_kept, n_bad


def load_simple_teacher(name: str, device: torch.device, bf16: bool = True) -> MaskedAntibodyTeacher:
    if name not in TEACHER_PARADIGM:
        raise ValueError(f'Unknown local teacher {name!r}; expected one of {sorted(TEACHER_PARADIGM)}')
    if name == 'dplm_650m':
        adapter = SingleChainHFTeacher(DPLM_650M_DIR, 'dplm_650m', spaced=False, device=device, bf16=bf16)
    else:
        adapter = load_teacher_by_name(name, device=device, bf16=bf16)
    return MaskedAntibodyTeacher(name, adapter, TEACHER_PARADIGM[name], device=device, bf16=bf16)


# ---------------------------------------------------------------------------
# Helpers: Extract Chain Pairs & Build Off-Policy / On-Policy Batches
# ---------------------------------------------------------------------------


def build_antibody_subindex_json(data_index: Path, out_path: Path) -> Path:
    idx_data = json.loads(data_index.read_text())
    sub = dict(idx_data)
    sub['shards'] = [s for s in idx_data['shards'] if s['source'] in ALL_AB_SOURCES]
    if not sub['shards']:
        raise ValueError(f'No antibody shards found in {data_index}')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sub, indent=2))
    return out_path


def prepare_absorbing_mask_anchor_batch(raw: dict, tok, gen: torch.Generator) -> dict:
    """Pure <mask>-only anchor (75% 15%-residue-<mask> + 25% whole-CDR <mask>) for absorbing Diffusion/CADD models.

    Unlike BERT 80/10/10 + span_mutation, never injects random unmasked AA replacements (which are
    outside absorbing diffusion models' training support), and preserves V14.1 trailing <eos> slots.
    """
    clean = raw['input_ids']
    attn = raw['attention_mask'].bool()
    res = raw['residue_mask'].bool()
    elig = raw['eligible_mask'].bool()
    trailing = raw.get('trailing_eos_mask', torch.zeros_like(attn))
    rel = raw.get('explicit_relation_mask', torch.zeros_like(attn)).bool()
    regions = raw.get('cdr_region_ids', torch.zeros_like(clean))

    mask_id = tok.mask_token_id
    aa_elig = attn & res & elig & (~trailing) & (~rel)
    selected = (torch.rand(clean.shape, generator=gen, device=clean.device) < 0.15) & aa_elig

    for r_i in range(clean.shape[0]):
        cdr_cand = regions[r_i].gt(0) & aa_elig[r_i]
        chains = raw['chain_ids'][r_i, cdr_cand].unique(sorted=True)
        if len(chains) > 0 and float(torch.rand((), generator=gen, device=clean.device).item()) < 0.25:
            ch = chains[torch.randint(len(chains), (), generator=gen, device=clean.device)]
            ch_mask = cdr_cand & raw['chain_ids'][r_i].eq(ch)
            avail = regions[r_i, ch_mask].unique(sorted=True)
            reg = avail[torch.randint(len(avail), (), generator=gen, device=clean.device)]
            selected[r_i] = ch_mask & regions[r_i].eq(reg)

    noised = clean.masked_fill(selected | rel, mask_id)
    labels = clean.masked_fill(~(selected | rel), -100)
    if trailing.any():
        noised = noised.masked_fill(trailing, tok.eos_token_id)
        labels = labels.masked_fill(trailing, -100)

    out = dict(raw)
    out['input_ids'] = noised
    out['labels'] = labels
    return out


def load_student_and_data_tools(parent_dir: Path, recipe: OPDRecipe, device: torch.device):
    """Auto-load V14.1 BERT/Diff, V13 BERT, V12 BERT, or V12 CADD preserving native checkpoint schema."""
    rc = json.loads((parent_dir / 'research_config.json').read_text())
    schema = rc.get('schema', '')
    if schema == V141_BERT_SCHEMA:
        student = V141BERTModel.from_pretrained(parent_dir).to(device)
        collator = V141BERTCollator(student.config)
        corrupt_fn = lambda raw, tok, gen: v141_bert_corrupt(dict(raw), tok, gen)
        return student, collator, corrupt_fn, 'v14_1_bert'
    if schema == V141_DIFF_SCHEMA:
        student = V141DiffusionModel.from_pretrained(parent_dir).to(device)
        collator = V141DiffusionCollator(student.config)
        return student, collator, prepare_absorbing_mask_anchor_batch, 'v14_1_diff'
    if schema == V13_BERT_SCHEMA:
        student = V13Model.from_pretrained(parent_dir).to(device)
        collator = V13Collator(student.config)
        return student, collator, prepare_opd_real_anchor_batch, 'v13_bert'
    if schema == V12_CADD_SCHEMA:
        student = V12DiffusionModel.from_pretrained(parent_dir).to(device)
        collator = V12Collator(student.config)
        return student, collator, prepare_absorbing_mask_anchor_batch, 'v12_cadd_diff'
    if schema == V12_BERT_SCHEMA:
        student = V12Model.from_pretrained(parent_dir).to(device)
        collator = V12Collator(student.config)
        return student, collator, prepare_opd_real_anchor_batch, 'v12_bert'
    student = V12OPDModel.from_parent(parent_dir, opd_recipe=recipe).to(device)
    collator = V12Collator(student.config)
    corrupt_fn = prepare_opd_real_anchor_batch
    return student, collator, corrupt_fn, 'v12_opd'


def extract_teacher_items(
    raw_batch: dict[str, torch.Tensor],
    ref_input_ids: torch.Tensor,
    opd_mask: torch.Tensor,
    tokenizer,
) -> tuple[list[tuple[str | None, list[int], str | None, list[int]]], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Decode each row's VH/VL strings from ref_input_ids and record masked indices."""
    bsz = int(ref_input_ids.shape[0])
    res_all = (raw_batch['residue_mask'] & raw_batch['attention_mask']).bool().cpu()
    roles_all = raw_batch['role_ids'].cpu()
    ref_cpu = ref_input_ids.detach().cpu()
    mask_cpu = opd_mask.detach().cpu().bool()

    items = []
    token_maps = []
    for r in range(bsz):
        pos_h = (res_all[r] & roles_all[r].eq(H_ROLE)).nonzero(as_tuple=False).flatten()
        pos_l = (res_all[r] & roles_all[r].eq(L_ROLE)).nonzero(as_tuple=False).flatten()
        vh_str = ''.join(tokenizer.token(int(t)) for t in ref_cpu[r, pos_h].tolist()) if len(pos_h) else None
        vl_str = ''.join(tokenizer.token(int(t)) for t in ref_cpu[r, pos_l].tolist()) if len(pos_l) else None
        mh = mask_cpu[r, pos_h].nonzero(as_tuple=False).flatten().tolist() if len(pos_h) else []
        ml = mask_cpu[r, pos_l].nonzero(as_tuple=False).flatten().tolist() if len(pos_l) else []
        items.append((vh_str, mh, vl_str, ml))
        token_maps.append((pos_h, pos_l))
    return items, token_maps


def _unpack_scored_entry(entry, mh: list[int], ml: list[int]):
    """Unpack (lh, ll) or (lh, ll, used_mh, used_ml) seamlessly."""
    if len(entry) == 4:
        lh, ll, used_mh, used_ml = entry
        return lh, ll, used_mh, used_ml
    lh, ll = entry
    used_mh = mh[: len(lh)] if lh is not None else []
    used_ml = ml[: len(ll)] if ll is not None else []
    return lh, ll, used_mh, used_ml


def scatter_teacher_probs(
    scored: list[tuple],
    items: list[tuple[str | None, list[int], str | None, list[int]]],
    token_maps: list[tuple[torch.Tensor, torch.Tensor]],
    shape_bl: tuple[int, int],
    temperature: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter calibrated teacher AA20 probs into [B, L, 20] and return valid_mask [B, L]."""
    bsz, seqlen = shape_bl
    probs_grid = torch.full((bsz, seqlen, 20), 1.0 / 20.0, device=device, dtype=torch.float32)
    valid_mask = torch.zeros((bsz, seqlen), device=device, dtype=torch.bool)
    for r, (entry, (_, mh, _, ml), (pos_h, pos_l)) in enumerate(zip(scored, items, token_maps)):
        lh, ll, used_mh, used_ml = _unpack_scored_entry(entry, mh, ml)
        if lh is not None and len(lh) > 0:
            t_idx = pos_h[used_mh].to(device)
            probs_grid[r, t_idx] = calibrate_teacher_probs(lh, temperature)
            valid_mask[r, t_idx] = True
        if ll is not None and len(ll) > 0:
            t_idx = pos_l[used_ml].to(device)
            probs_grid[r, t_idx] = calibrate_teacher_probs(ll, temperature)
            valid_mask[r, t_idx] = True
    return probs_grid, valid_mask


@torch.no_grad()
def make_off_policy_masked_state(
    raw_batch: dict[str, torch.Tensor],
    tokenizer,
    paradigm: str,
    recipe: OPDRecipe,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Off-policy ablation baseline: random mask directly on real sequences (no student rollout)."""
    mask_id = tokenizer.mask_token_id
    aa20_ids = torch.tensor(tokenizer.encode_residues(AMINO_ACIDS), device=device, dtype=torch.long)
    clean_ids = raw_batch['input_ids'].to(device).clone()
    attn = raw_batch['attention_mask'].to(device).bool()
    res = raw_batch['residue_mask'].to(device).bool()
    roles = raw_batch['role_ids'].to(device)
    rel = raw_batch['explicit_relation_mask'].to(device).bool()
    scheme_a = compute_complex_scheme_a_mask(raw_batch, tokenizer).to(device)
    eligible = scheme_a & (roles.eq(H_ROLE) | roles.eq(L_ROLE)) & attn & res & torch.isin(clean_ids, aa20_ids)

    opd_mask = torch.zeros_like(eligible)
    for r in range(clean_ids.shape[0]):
        idx = eligible[r].nonzero(as_tuple=False).flatten()
        if len(idx) == 0:
            continue
        if paradigm == 'diffusion':
            u = float(torch.rand((), generator=generator, device=device).item())
            ratio = recipe.mask_ratio_min + u * (recipe.mask_ratio_max - recipe.mask_ratio_min)
        else:
            ratio = recipe.remask_ratio
        k = max(1, min(len(idx), int(round(ratio * len(idx)))))
        perm = torch.randperm(len(idx), generator=generator, device=device)[:k]
        opd_mask[r, idx[perm]] = True

    ref_ids = clean_ids.masked_fill(rel, mask_id)
    masked_ids = ref_ids.masked_fill(opd_mask, mask_id)
    return ref_ids, masked_ids, opd_mask


@torch.no_grad()
def calibrate_teachers_on_valid(
    teachers: Sequence[MaskedAntibodyTeacher | CausalARAntibodyTeacher],
    valid_ds: IndexedPreparedDataset,
    collator: V12Collator,
    n_samples: int,
    batch_size: int,
    device: torch.device,
    seed: int = 2026,
) -> dict[str, float]:
    """Fit 1 scalar temperature tau_m per teacher on held-out V10 valid antibodies (~10s)."""
    rng = random.Random(seed)
    n_avail = len(valid_ds)
    indices = rng.sample(range(n_avail), min(n_samples, n_avail))
    recs = [valid_ds[i] for i in indices]

    tok = collator.tokenizer
    aa_ids = tok.encode_residues(AMINO_ACIDS)
    vocab_to_aa20 = torch.full((tok.vocab_size,), -1, dtype=torch.long)
    vocab_to_aa20[torch.tensor(aa_ids, dtype=torch.long)] = torch.arange(20, dtype=torch.long)

    taus: dict[str, float] = {}
    for teacher in teachers:
        all_logits = []
        all_targets = []
        g = torch.Generator(device=device).manual_seed(seed + 17)
        for start in range(0, len(recs), batch_size):
            raw = collator(recs[start: start + batch_size])
            ref_ids, _, opd_mask = make_off_policy_masked_state(
                raw, tok, teacher.paradigm, OPDRecipe(), g, device
            )
            items, token_maps = extract_teacher_items(raw, ref_ids, opd_mask, tok)
            scored = teacher.score_masked_pairs(items)
            for r, (entry, (_, mh, _, ml), (pos_h, pos_l)) in enumerate(zip(scored, items, token_maps)):
                lh, ll, used_mh, used_ml = _unpack_scored_entry(entry, mh, ml)
                if lh is not None and len(lh) > 0:
                    wt = vocab_to_aa20[raw['input_ids'][r, pos_h[used_mh]]]
                    ok = wt.ge(0)
                    if ok.any():
                        all_logits.append(lh.cpu()[ok])
                        all_targets.append(wt[ok])
                if ll is not None and len(ll) > 0:
                    wt = vocab_to_aa20[raw['input_ids'][r, pos_l[used_ml]]]
                    ok = wt.ge(0)
                    if ok.any():
                        all_logits.append(ll.cpu()[ok])
                        all_targets.append(wt[ok])
        if all_logits:
            tau = fit_teacher_temperature(torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0))
        else:
            tau = 1.0
        teacher.temperature = tau
        taus[teacher.name] = round(tau, 4)
    return taus


# ---------------------------------------------------------------------------
# Fast Inline Every-100-Step Antibody Benchmark Evaluator & Live Board
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_fast_ab_eval(model, device: torch.device, batch_size: int = 32) -> dict:
    """Run the regular GDPa1 five-fold probe and the four additional antibody benchmarks."""
    from scripts.research.eval_ab_opd_multi import eval_gdpa1_main4
    from scripts.research.v13_zeroshot_eval import (
        _eval_ab_ag_binding,
        _eval_m396,
        _eval_sab23h2_cdr,
        _eval_specificity_probe,
        _make_collator_for_model,
    )

    t0 = time.time()
    was_training = model.training
    model.eval()
    try:
        zs_col = _make_collator_for_model(model, representation=False)
        m396 = _eval_m396(model, zs_col, device, rank=0, world=1)
        ab_ag = _eval_ab_ag_binding(model, zs_col, device, rank=0, world=1, batch_size=batch_size)
        sab23h2 = _eval_sab23h2_cdr(model, zs_col, device, rank=0, world=1, batch_size=batch_size)
        rep_col = _make_collator_for_model(model, representation=True)
        spec_acc, spec_f1, _ = _eval_specificity_probe(model, rep_col, device, batch_size)
        gdpa1_scores = eval_gdpa1_main4(model, device, batch_size)

        return dict(
            gdpa1_main4=gdpa1_scores['paper_main4'],
            gdpa1_all5=gdpa1_scores['all5'],
            gdpa1_props=gdpa1_scores,
            gdpa1_protocol=gdpa1_scores['protocol'],
            specificity_acc=round(spec_acc, 4),
            specificity_f1=round(spec_f1, 4),
            m396_spearman=round(float(m396['mean_spearman_favorable']), 4),
            abag_auroc=round(float(ab_ag['auroc']), 4),
            sab23h2_cdrh3=round(float(sab23h2['cdrh3']), 4),
            sab23h2_macro=round(float(sab23h2['macro_aar']), 4),
            eval_sec=round(time.time() - t0, 2),
        )
    finally:
        model.train(was_training)


def write_live_eval_board(eval_rows: list[dict], board_path: Path) -> None:
    """Write a clean live markdown table tracking every-100-step delta vs step 0."""
    lines = [
        '# Live Antibody OPD Evaluation Board',
        '',
        'GDPa1 uses AirGen five-fold mean Spearman.',
        '',
        '| Step | GDPa1 4主 (Δ) | GDPa1 5全 | Specificity Acc (Δ) | m396 (Δ) | Ab-Ag AUROC | SAb23H2 H3 | SAb23H2 Macro | Eval(s) |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    base = eval_rows[0] if eval_rows else None
    for row in eval_rows:
        def _fmt(key):
            v = row.get(key)
            if v is None:
                return '-'
            if base is None or row['step'] == base['step'] or base.get(key) is None:
                return f'{v:.4f}'
            d = v - base[key]
            return f'{v:.4f} ({d:+.4f})'
        lines.append(
            f"| {row['step']} | {_fmt('gdpa1_main4')} | {row['gdpa1_all5']:.4f} | "
            f"{_fmt('specificity_acc')} | {_fmt('m396_spearman')} | "
            f"{row['abag_auroc']:.4f} | {row['sab23h2_cdrh3']:.4f} | "
            f"{row['sab23h2_macro']:.4f} | {row['eval_sec']:.1f} |"
        )
    tmp = board_path.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(board_path)


# ---------------------------------------------------------------------------
# Main Online Random-Teacher OPD Training Loop
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent-dir', type=Path, default=V141_BERT_77M_DEFAULT)
    p.add_argument('--data-index', type=Path, default=V11_INDEX_PATH)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--teachers', type=str, default='ablang2,currab,igbert,balm_paired,antiberta2,ophiuchus_ab')
    p.add_argument('--teacher-sampling', type=str, default='random', choices=('random', 'round_robin'))
    p.add_argument('--teacher-weights', type=str, default='',
                   help='Optional comma-separated sampling weights matching loaded teachers (default: uniform)')
    p.add_argument('--ar-teacher', action='append', default=[], help='Optional name=/abs/path causal LM')
    p.add_argument('--ar-max-sites', type=int, default=12, help='Balanced max masked sites/seq for AR KV-cache scoring')
    p.add_argument('--max-steps', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=16, help='Micro-batch size per forward')
    p.add_argument('--grad-accum', type=int, default=4, help='Accumulation steps (effective batch = bs * accum)')
    p.add_argument('--last-block-only', action='store_true',
                   help='Train the final block, final norm and LM head while keeping input embeddings frozen')
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--loss-type', type=str, default='skew_reverse_kl',
                   choices=('skew_reverse_kl', 'reverse_kl', 'forward_kl', 'jsd', 'zscore_kl'))
    p.add_argument('--temperature', type=float, default=1.5)
    p.add_argument('--skew-alpha', type=float, default=0.15)
    p.add_argument('--lambda-opd', type=float, default=1.0)
    p.add_argument('--lambda-mlm', type=float, default=0.4)
    p.add_argument('--lambda-iso', type=float, default=0.05)
    p.add_argument('--lambda-llr', type=float, default=0.0, help='WT-anchored 20-AA LLR Huber weight (0 disables)')
    p.add_argument('--llr-huber-delta', type=float, default=1.0)
    p.add_argument('--lambda-parent-kl', type=float, default=0.0,
                   help='Frozen parent reference-policy KL trust-region anchor weight on real masked AA20 (0 disables)')
    p.add_argument('--rollout-steps', type=int, default=3)
    p.add_argument('--rollout-temp', type=float, default=0.9, help='Sampling temperature during student rollout')
    p.add_argument('--mask-ratio-min', type=float, default=0.15, help='Min initial rollout mask ratio')
    p.add_argument('--mask-ratio-max', type=float, default=0.55, help='Max initial rollout mask ratio')
    p.add_argument('--cdr-weight', type=float, default=2.0, help='Loss weight multiplier on CDR sites (1.0=uniform FR+CDR)')
    p.add_argument('--cdr-oversample', type=float, default=2.5, help='Rollout mask oversample multiplier on CDR sites')
    p.add_argument('--on-policy-prob', type=float, default=1.0,
                   help='DAgger mixing prob of on-policy rollout per micro-batch (1.0=pure on-policy, 0.5=50/50)')
    p.add_argument('--smart-mask', action='store_true', help='Entropy + conservation + local-span guided masking')
    p.add_argument('--conserved-wt-cutoff', type=float, default=0.98)
    p.add_argument('--span-mask-prob', type=float, default=0.25)
    p.add_argument('--llr-gate-threshold', type=float, default=None,
                   help='Teacher LLR cutoff below which deleterious student rollout mutations roll back to WT')
    p.add_argument('--cadd-continuous-prob', type=float, default=0.0,
                   help='Prob of CADD continuous noisy latent Parent-KL anchor on masked target slots (e.g. 0.5)')
    p.add_argument('--ema-decay', type=float, default=0.0, help='Student weight EMA decay (e.g. 0.995; 0 disables)')
    p.add_argument('--ema-no-warmup', action='store_true',
                   help='Keep exact EMA decay from step 1 (prevents early shock on strong pretrained CADD/BERT parents)')
    p.add_argument('--grad-checkpoint', action='store_true',
                   help='Enable block activation checkpointing on student backbone (saves ~55%% VRAM on 300M)')
    p.add_argument('--off-policy', action='store_true', help='Ablation: random mask on real sequences instead of rollout')
    p.add_argument('--calibrate-samples', type=int, default=256, help='0 disables scalar tau calibration')
    p.add_argument('--eval-every', type=int, default=100, help='Run fast Ab benchmark eval every N steps (0 disables)')
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--seed', type=int, default=20261201)
    p.add_argument('--bf16', action='store_true', default=True)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bf16 = bool(args.bf16 and device.type == 'cuda')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ab_index_path = build_antibody_subindex_json(args.data_index, args.out_dir / 'ab_index.json')
    train_ds = IndexedPreparedDataset(ab_index_path, split='train')
    valid_ds = IndexedPreparedDataset(ab_index_path, split='valid')

    on_policy_prob = 0.0 if args.off_policy else float(args.on_policy_prob)
    if not (0.0 <= on_policy_prob <= 1.0):
        raise ValueError(f'on_policy_prob must be in [0, 1], got {on_policy_prob}')

    recipe = OPDRecipe(
        loss_type=args.loss_type,
        temperature=args.temperature,
        skew_alpha=args.skew_alpha,
        lambda_opd=args.lambda_opd,
        lambda_mlm=args.lambda_mlm,
        lambda_iso=args.lambda_iso,
        lambda_llr=args.lambda_llr,
        llr_huber_delta=args.llr_huber_delta,
        lambda_parent_kl=args.lambda_parent_kl,
        rollout_steps=args.rollout_steps,
        rollout_temp=args.rollout_temp,
        mask_ratio_min=args.mask_ratio_min,
        mask_ratio_max=args.mask_ratio_max,
        cdr_weight=args.cdr_weight,
        cdr_oversample=args.cdr_oversample,
        smart_mask=bool(args.smart_mask),
        conserved_wt_cutoff=args.conserved_wt_cutoff,
        span_mask_prob=args.span_mask_prob,
        llr_gate_threshold=args.llr_gate_threshold,
        cadd_continuous_prob=args.cadd_continuous_prob,
    )

    print(f'[init] Loading Student from {args.parent_dir} ...', flush=True)
    student, collator, corrupt_fn, student_family = load_student_and_data_tools(args.parent_dir, recipe, device)
    print(f'[init] Loaded {student_family} ({sum(p.numel() for p in student.parameters()):,} params)', flush=True)
    parent_ref = None
    if args.lambda_parent_kl > 0.0:
        parent_ref = copy.deepcopy(student).eval().requires_grad_(False)
        if bf16:
            parent_ref = parent_ref.to(dtype=torch.bfloat16)
        print(f'[init] Created frozen parent reference model for KL anchor (lambda={args.lambda_parent_kl})', flush=True)
    if args.grad_checkpoint and hasattr(student.backbone, 'set_activation_checkpointing'):
        student.backbone.set_activation_checkpointing('block')
        print('[init] Enabled block activation checkpointing on student backbone', flush=True)

    teacher_names = [t.strip() for t in args.teachers.split(',') if t.strip()]
    teachers: list[MaskedAntibodyTeacher | CausalARAntibodyTeacher] = []
    for t_name in teacher_names:
        print(f'[init] Loading frozen teacher {t_name} ({TEACHER_PARADIGM.get(t_name)}) ...', flush=True)
        teachers.append(load_simple_teacher(t_name, device=device, bf16=bf16))
    for spec in args.ar_teacher:
        t_name, t_path = spec.split('=', 1)
        print(f'[init] Loading frozen AR teacher {t_name} from {t_path} ...', flush=True)
        teachers.append(
            CausalARAntibodyTeacher(
                t_name.strip(),
                t_path.strip(),
                device=device,
                bf16=bf16,
                max_sites=args.ar_max_sites,
                seed=args.seed,
            )
        )

    if not teachers:
        raise ValueError('At least one teacher is required')

    teacher_weights: list[float] | None = None
    if args.teacher_weights.strip():
        teacher_weights = [float(x.strip()) for x in args.teacher_weights.split(',') if x.strip()]
        if len(teacher_weights) != len(teachers) or any(w <= 0.0 for w in teacher_weights):
            raise ValueError(
                f'--teacher-weights must provide {len(teachers)} positive weights matching teachers, got {teacher_weights}'
            )
        w_sum = sum(teacher_weights)
        teacher_weights = [w / w_sum for w in teacher_weights]
        print('[init] Teacher sampling weights: ' + json.dumps(
            {t.name: round(w, 4) for t, w in zip(teachers, teacher_weights)}
        ), flush=True)

    taus = {t.name: 1.0 for t in teachers}
    if args.calibrate_samples > 0:
        t_cal0 = time.time()
        taus = calibrate_teachers_on_valid(
            teachers, valid_ds, collator, args.calibrate_samples, args.batch_size, device, seed=args.seed
        )
        print(f'[calib] Fitted temperatures in {time.time() - t_cal0:.1f}s: {json.dumps(taus)}', flush=True)

    if device.type == 'cuda':
        vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
        print(f'[init] Student + {len(teachers)} teachers loaded; GPU allocated = {vram_gb:.2f} GiB', flush=True)

    if args.last_block_only:
        layers = student.backbone.transformer
        student.requires_grad_(False)
        layers.blocks[-1].requires_grad_(True)
        layers.ln_f.requires_grad_(True)
        if hasattr(student.backbone, 'lm_head'):
            student.backbone.lm_head.requires_grad_(True)
        else:
            # The V12 head projects with the shared token embedding, which stays frozen.
            student.backbone.lm_dense.requires_grad_(True)
            student.backbone.lm_norm.requires_grad_(True)
            student.backbone.lm_bias.requires_grad_(True)
    trainable = [param for param in student.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    ema = ModelEMA(student, decay=args.ema_decay, warmup=not args.ema_no_warmup) if args.ema_decay > 0.0 else None
    warmup = max(1, min(100, args.max_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.max_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    config_summary = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        parent_dir=str(args.parent_dir),
        teachers=[
            {'name': t.name, 'paradigm': t.paradigm, 'tau': t.temperature,
             'weight': round(teacher_weights[i], 4) if teacher_weights is not None else round(1.0 / len(teachers), 4)}
            for i, t in enumerate(teachers)
        ],
        off_policy=bool(args.off_policy),
        last_block_only=bool(args.last_block_only),
        trainable_params=sum(p.numel() for p in trainable),
        on_policy_prob=on_policy_prob,
        ema_decay=float(args.ema_decay),
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        effective_batch=args.batch_size * args.grad_accum,
        lr=args.lr,
        recipe=recipe.to_dict(),
        train_records=len(train_ds),
        valid_records=len(valid_ds),
    )
    (args.out_dir / 'run_config.json').write_text(json.dumps(config_summary, indent=2))

    rng_data = random.Random(args.seed + 101)
    rng_teacher = random.Random(args.seed + 202)
    gen_cpu = torch.Generator().manual_seed(args.seed + 303)
    gen_dev = torch.Generator(device=device).manual_seed(args.seed + 404)

    metrics_path = args.out_dir / 'metrics.jsonl'
    eval_curve_path = args.out_dir / 'eval_curve.jsonl'
    live_board_path = args.out_dir.parent / 'LIVE_BOARD.md'
    eval_history: list[dict] = []

    if args.eval_every > 0:
        eval_model = ema.model if ema is not None else student
        ev0 = dict(step=0, **run_fast_ab_eval(eval_model, device))
        eval_history.append(ev0)
        with eval_curve_path.open('a') as ef:
            ef.write(json.dumps(ev0) + '\n')
        write_live_eval_board(eval_history, live_board_path)
        print('[EVAL step=0] ' + json.dumps({
            k: ev0[k] for k in ('gdpa1_main4', 'gdpa1_all5', 'specificity_acc', 'm396_spearman', 'abag_auroc', 'sab23h2_cdrh3', 'eval_sec')
        }), flush=True)

    n_train = len(train_ds)
    student.train()

    with metrics_path.open('a') as mf:
        for step in range(1, args.max_steps + 1):
            t0 = time.time()
            # Pick ONE teacher for this optimizer step (default: random draw)
            if args.teacher_sampling == 'round_robin':
                teacher = teachers[(step - 1) % len(teachers)]
            elif teacher_weights is not None:
                teacher = rng_teacher.choices(teachers, weights=teacher_weights, k=1)[0]
            else:
                teacher = rng_teacher.choice(teachers)
            optimizer.zero_grad(set_to_none=True)

            acc_total = 0.0
            acc_opd = 0.0
            acc_llr = 0.0
            acc_pkl = 0.0
            acc_mlm = 0.0
            acc_iso = 0.0
            acc_ent = 0.0
            acc_sites = 0
            acc_mut_tot = 0
            acc_mut_kept = 0
            acc_mut_back = 0

            for _ in range(args.grad_accum):
                batch_indices = [rng_data.randrange(n_train) for _ in range(args.batch_size)]
                recs = [train_ds[i] for i in batch_indices]
                raw_batch = collator(recs)

                # 1. Construct masked state matching the sampled teacher's native paradigm
                use_on_policy = (
                    True if on_policy_prob >= 1.0
                    else (False if on_policy_prob <= 0.0 else (rng_data.random() < on_policy_prob))
                )
                if not use_on_policy:
                    ref_ids, opd_ids, opd_mask = make_off_policy_masked_state(
                        raw_batch, student.tokenizer, teacher.paradigm, recipe, gen_dev, device
                    )
                else:
                    rollout = student_diffusion_rollout(student, raw_batch, recipe=recipe, generator=gen_dev)
                    ref_ids = rollout['completed_input_ids']
                    if teacher.paradigm == 'diffusion':
                        opd_ids = rollout['state_a_input_ids']
                        opd_mask = rollout['state_a_opd_mask']
                    else:
                        opd_ids = rollout['state_b_input_ids']
                        opd_mask = rollout['state_b_opd_mask']
                    if recipe.llr_gate_threshold is not None:
                        ref_ids, opd_ids, opd_mask, m_tot, m_kept, m_back = apply_teacher_llr_mutation_gate(
                            raw_batch,
                            rollout,
                            ref_ids,
                            opd_ids,
                            opd_mask,
                            teacher,
                            recipe.llr_gate_threshold,
                            student.tokenizer,
                            device,
                        )
                        acc_mut_tot += m_tot
                        acc_mut_kept += m_kept
                        acc_mut_back += m_back

                # 2. Score ONLY the one randomly sampled teacher
                items, token_maps = extract_teacher_items(raw_batch, ref_ids, opd_mask, student.tokenizer)
                scored = teacher.score_masked_pairs(items)
                teacher_probs, valid_mask = scatter_teacher_probs(
                    scored, items, token_maps, opd_ids.shape, teacher.temperature, device
                )

                # 3. Student forward + backward (OPD + optional LLR + Real MLM + Parent-KL + L_iso)
                mlm_batch = corrupt_fn(raw_batch, student.tokenizer, gen_cpu)
                mlm_dev = {k: v.to(device, non_blocking=True) for k, v in mlm_batch.items()}
                wt_ids_dev = raw_batch['input_ids'].to(device, non_blocking=True)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                    out = compute_student_opd_step(
                        student,
                        recipe,
                        mlm_batch=mlm_dev,
                        opd_input_ids=opd_ids,
                        opd_mask=valid_mask,
                        teacher_probs=teacher_probs,
                        cdr_region_ids=mlm_dev.get('cdr_region_ids'),
                        wt_input_ids=wt_ids_dev,
                        parent_model=parent_ref,
                        cadd_ref_input_ids=wt_ids_dev,
                        cadd_generator=gen_dev,
                    )
                    loss_scaled = out['loss'] / float(args.grad_accum)
                loss_scaled.backward()

                acc_total += float(out['loss'].detach().item()) / args.grad_accum
                acc_opd += float(out['opd_loss'].detach().item()) / args.grad_accum
                acc_llr += float(out['llr_loss'].detach().item()) / args.grad_accum
                acc_pkl += float(out['parent_kl_loss'].detach().item()) / args.grad_accum
                acc_mlm += float(out['mlm_loss'].detach().item()) / args.grad_accum
                acc_iso += float(out['iso_loss'].detach().item()) / args.grad_accum
                acc_ent += float(out['opd_mean_entropy'].detach().item()) / args.grad_accum
                acc_sites += int(valid_mask.sum().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item())
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(student, step)
            dt = time.time() - t0
            peak_gb = (torch.cuda.max_memory_reserved(device) / (1024 ** 3)) if device.type == 'cuda' else 0.0

            rec_log = dict(
                step=step,
                teacher=teacher.name,
                paradigm=teacher.paradigm,
                loss=round(acc_total, 4),
                opd_loss=round(acc_opd, 4),
                llr_loss=round(acc_llr, 4),
                parent_kl_loss=round(acc_pkl, 5),
                mlm_loss=round(acc_mlm, 4),
                iso_loss=round(acc_iso, 6),
                student_entropy=round(acc_ent, 4),
                supervised_sites=acc_sites,
                mut_kept=acc_mut_kept,
                mut_rolled_back=acc_mut_back,
                grad_norm=round(grad_norm, 4),
                lr=round(float(optimizer.param_groups[0]['lr']), 8),
                sec=round(dt, 3),
                peak_vram_gb=round(peak_gb, 2),
            )
            mf.write(json.dumps(rec_log) + '\n')
            mf.flush()
            print(json.dumps(rec_log), flush=True)

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
                eval_model = ema.model if ema is not None else student
                ev = dict(step=step, **run_fast_ab_eval(eval_model, device))
                eval_history.append(ev)
                with eval_curve_path.open('a') as ef:
                    ef.write(json.dumps(ev) + '\n')
                write_live_eval_board(eval_history, live_board_path)
                print(f'[EVAL step={step}] ' + json.dumps({
                    k: ev[k] for k in ('gdpa1_main4', 'gdpa1_all5', 'specificity_acc', 'm396_spearman', 'abag_auroc', 'sab23h2_cdrh3', 'eval_sec')
                }), flush=True)

            if step % args.save_every == 0 or step == args.max_steps:
                ckpt_dir = args.out_dir / f'checkpoint-{step}'
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                save_model = ema.model if ema is not None else student
                save_model.save_pretrained(ckpt_dir)
                (ckpt_dir / 'state.json').write_text(json.dumps({
                    'step': step,
                    'parent_dir': str(args.parent_dir),
                    'student_family': student_family,
                    'ema_decay': float(args.ema_decay),
                }, indent=2) + '\n')
                (ckpt_dir / 'opd_recipe.json').write_text(json.dumps(recipe.to_dict(), indent=2) + '\n')
                (ckpt_dir / 'step_meta.json').write_text(json.dumps(rec_log, indent=2) + '\n')

    print(f'[done] Finished {args.max_steps} steps -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
