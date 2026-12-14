"""Domain-specific VESM Teacher Adapters (Nanobody & TCR) and Jagged Memmap LLR Cache Export.

Reuses V12VESMModel contracts and Jagged Memmap format from ab_vesm_teachers.py
without modifying any frozen antibody or historical files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Sequence

import numpy as np
from scipy.stats import spearmanr
import torch

from dllm.pipelines.immune_llada.data.records import (
    BioSeqChain,
    BioSeqRecord,
    CHAIN_ROLE_TO_ID,
)
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import (
    V12Collator,
    V12Model,
)
from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import (
    compute_complex_scheme_a_mask,
)
from safetensors.torch import load_file as load_safetensors_file
from scripts.research.ab_vesm_teachers import (
    AA_TO_IDX,
    AMINO_ACIDS,
    ANTIGEN_ROLE_ID,
    ESM2_650M_DIR,
    ESMC_600M_DIR,
    PARENT_82688_DIR,
    ROOT,
    TEACHER_WEIGHTS_ROOT,
    TeacherAdapter,
    TeacherEnsembleSpec,
    apply_teacher_override,
    assert_valid_llr_array,
    destandardize_and_clip,
    export_shard_llr_cache,
    is_clean_aa20,
    load_teacher_by_name,
    logits_to_aa20_llr,
    non_wt_stats,
    observed_chain_seq,
    standardize_chain_llr,
)

NB_TEACHER_WEIGHTS_ROOT = ROOT / 'model_weights/nb_teachers_20261125'
TCR_TEACHER_WEIGHTS_ROOT = ROOT / 'model_weights/tcr_teachers_20261125'
V10_INDEX_PATH = ROOT / 'output/immune_v10_nbheldout_20261106/data/index.json'

NB_SOURCES = frozenset({
    'vhh_repertoire',
    'vnar_repertoire',
    'avida_hil6',
    'avida_htnfa',
    'inferred_antigen_nb',
})

TCR_SOURCES = frozenset({
    'ots',
    'tcr_repertoire',
    'tcrdesign_beta_repertoire_clustered',
    'tcrdiff_repertoire_paired',
    'tcr_papers',
    'inferred_tcr_pmhc',
    'tenx_panel_expanded',
    'inferred_tcr_peptide',
    'tcrdesign_alpha_repertoire',
    'trait',
    'tcr_native',
    'tcrdesign_alpha_epitope',
    'tcrdesign_alpha_pmhc',
    'tdc_weber_expanded',
})

VHH_ROLE_ID = CHAIN_ROLE_TO_ID['nanobody_vhh']
VNAR_ROLE_ID = CHAIN_ROLE_TO_ID.get('nanobody_vnar', VHH_ROLE_ID)
TCRB_ROLE_ID = CHAIN_ROLE_TO_ID['tcr_beta']
TCRA_ROLE_ID = CHAIN_ROLE_TO_ID['tcr_alpha']
MHC_ROLE_ID = CHAIN_ROLE_TO_ID['mhc']

NB_SINGLE_CHAIN_TEACHERS = frozenset({
    'nanobert',
    'vhhbert',
    'sanano',
    'evonb_1',
    'human_heavy',
    'dplm_650m',
    'esmc_600m',
    'esm2_650m',
})

CDR3_ONLY_TCR_TEACHERS = frozenset({
    'tcr_bert_mlm',
    'roberttcr',
    'cvc',
    'sccvc',
    'tcr_bert_posloss',
})


class V12DomainParentTeacher(TeacherAdapter):
    """Frozen V12 BERT parent checkpoint-82688 scoring Nb (VHH/VNAR) or TCR (TRB/TRA)."""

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
        cfg = FixedChainConfig(**json.loads((self.checkpoint_dir / 'immune_config.json').read_text()))
        self.model = V12Model(cfg)
        self.model.load_state_dict(load_safetensors_file(str(self.checkpoint_dir / 'model.safetensors')), strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.collator = V12Collator(cfg)
        self.tok = self.model.tokenizer
        self.aa20_ids = torch.tensor(
            self.tok.encode_residues(AMINO_ACIDS), device=self.device, dtype=torch.long
        )

    @torch.no_grad()
    def score_records(
        self,
        records: Sequence[BioSeqRecord],
        role_pairs: Sequence[tuple[int, int | None]],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 32,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        results: list[tuple[np.ndarray | None, np.ndarray | None]] = [(None, None)] * len(records)
        mask_id = self.tok.mask_token_id
        for start in range(0, len(records), batch_size):
            chunk_recs = list(records[start:start + batch_size])
            chunk_roles = list(role_pairs[start:start + batch_size])
            raw = self.collator(chunk_recs)
            clean_ids = raw['input_ids'].masked_fill(raw['explicit_relation_mask'].bool(), mask_id)
            if not stepwise_masking:
                dev = {k: (clean_ids if k == 'input_ids' else v).to(self.device) for k, v in raw.items()}
                with self._autocast():
                    logits, _ = self.model.denoise(**self.model.feature_args(dev))
                aa_logits = logits.index_select(-1, self.aa20_ids).float()
                for r, (rec, (r0, r1)) in enumerate(zip(chunk_recs, chunk_roles)):
                    res_m = (raw['residue_mask'][r] & raw['attention_mask'][r]).bool()
                    roles = raw['role_ids'][r]
                    out_pair = [None, None]
                    for side_i, rid in enumerate((r0, r1)):
                        if rid is None:
                            continue
                        pos = torch.nonzero(res_m & (roles == rid), as_tuple=False).squeeze(-1)
                        if pos.numel() == 0:
                            continue
                        seq = next((c.sequence for c in rec.chains if CHAIN_ROLE_TO_ID[c.role] == rid), None)
                        if not seq or len(pos) != len(seq) or not is_clean_aa20(seq):
                            continue
                        arr = logits_to_aa20_llr(aa_logits[r, pos], seq)
                        assert_valid_llr_array(arr, seq, self.name)
                        out_pair[side_i] = arr
                    results[start + r] = (out_pair[0], out_pair[1])
            else:
                for r, (rec, (r0, r1)) in enumerate(zip(chunk_recs, chunk_roles)):
                    one = self.collator([rec])
                    base_ids = one['input_ids'].masked_fill(one['explicit_relation_mask'].bool(), mask_id)
                    res_m = (one['residue_mask'][0] & one['attention_mask'][0]).bool()
                    roles = one['role_ids'][0]
                    out_pair = [None, None]
                    for side_i, rid in enumerate((r0, r1)):
                        if rid is None:
                            continue
                        pos = torch.nonzero(res_m & (roles == rid), as_tuple=False).squeeze(-1)
                        if pos.numel() == 0:
                            continue
                        seq = next((c.sequence for c in rec.chains if CHAIN_ROLE_TO_ID[c.role] == rid), None)
                        if not seq or len(pos) != len(seq) or not is_clean_aa20(seq):
                            continue
                        gathered = torch.empty((len(pos), 20), dtype=torch.float32, device=self.device)
                        for ps in range(0, len(pos), 32):
                            sub_p = pos[ps:ps + 32]
                            nb = len(sub_p)
                            dev = {k: v.repeat(nb, 1).to(self.device) if v.ndim == 2 else v.repeat(nb).to(self.device)
                                   for k, v in one.items()}
                            dev['input_ids'] = base_ids.repeat(nb, 1).to(self.device)
                            dev['input_ids'][torch.arange(nb, device=self.device), sub_p.to(self.device)] = mask_id
                            with self._autocast():
                                out_l, _ = self.model.denoise(**self.model.feature_args(dev))
                            sel = out_l[torch.arange(nb, device=self.device), sub_p.to(self.device)]
                            gathered[ps:ps + 32] = sel.index_select(-1, self.aa20_ids).float()
                        arr = logits_to_aa20_llr(gathered, seq)
                        assert_valid_llr_array(arr, seq, self.name)
                        out_pair[side_i] = arr
                    results[start + r] = (out_pair[0], out_pair[1])
        return results

    def score_single_nanobodies(
        self, seqs: Sequence[str], role: str = 'nanobody_vhh', *, stepwise_masking: bool = False, batch_size: int = 32
    ) -> list[np.ndarray | None]:
        rid = CHAIN_ROLE_TO_ID[role]
        recs = [BioSeqRecord([BioSeqChain(s, role)], task_type='nanobody', source='nb_screen') for s in seqs]
        out = self.score_records(recs, [(rid, None)] * len(recs), stepwise_masking=stepwise_masking, batch_size=batch_size)
        return [x[0] for x in out]

    def score_paired_tcrs(
        self, pairs: Sequence[tuple[str | None, str | None]], *, stepwise_masking: bool = False, batch_size: int = 32
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        recs, rpairs = [], []
        for trb, tra in pairs:
            chains = []
            if trb:
                chains.append(BioSeqChain(trb, 'tcr_beta'))
            if tra:
                chains.append(BioSeqChain(tra, 'tcr_alpha'))
            recs.append(BioSeqRecord(chains, task_type='tcr', source='tcr_screen'))
            rpairs.append((TCRB_ROLE_ID if trb else None, TCRA_ROLE_ID if tra else None))
        return self.score_records(recs, rpairs, stepwise_masking=stepwise_masking, batch_size=batch_size)

    def score_paired_antibodies(
        self, pairs: Sequence[tuple[str | None, str | None]], *, stepwise_masking: bool = False, batch_size: int = 32
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        h_rid = CHAIN_ROLE_TO_ID['antibody_heavy']
        l_rid = CHAIN_ROLE_TO_ID['antibody_light']
        recs, rpairs = [], []
        for vh, vl in pairs:
            chains = []
            if vh:
                chains.append(BioSeqChain(vh, 'antibody_heavy'))
            if vl:
                chains.append(BioSeqChain(vl, 'antibody_light'))
            recs.append(BioSeqRecord(chains, task_type='antibody', source='ab_screen'))
            rpairs.append((h_rid if vh else None, l_rid if vl else None))
        return self.score_records(recs, rpairs, stepwise_masking=stepwise_masking, batch_size=batch_size)


class SingleChainHFTeacher(TeacherAdapter):
    """Generic HF AutoModelForMaskedLM single-chain teacher (nanoBERT, VHHBERT, TCR-BERT)."""

    supports_paired = False

    def __init__(
        self,
        model_dir: str | Path,
        name: str,
        *,
        spaced: bool = False,
        max_residues: int | None = None,
        device: str | torch.device = 'cuda',
        bf16: bool = True,
    ):
        super().__init__(device=device, bf16=bf16)
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.name = name
        self.model_dir = Path(model_dir)
        self.spaced = spaced
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForMaskedLM.from_pretrained(
            str(self.model_dir), local_files_only=True
        ).to(self.device).eval().requires_grad_(False)
        unk_id = getattr(self.tokenizer, 'unk_token_id', None)
        aa_tok_map = {}
        for aa in AMINO_ACIDS:
            tid = int(self.tokenizer.convert_tokens_to_ids(aa))
            if unk_id is not None and tid == unk_id:
                low_tid = int(self.tokenizer.convert_tokens_to_ids(aa.lower()))
                if low_tid != unk_id:
                    tid = low_tid
            aa_tok_map[aa] = tid
        self.aa_tok_map = aa_tok_map
        self.aa20_ids = torch.tensor(
            [self.aa_tok_map[aa] for aa in AMINO_ACIDS],
            device=self.device,
            dtype=torch.long,
        )
        cfg_max = int(getattr(self.model.config, 'max_position_embeddings', 512))
        # RoBERTa offsets position_ids by pad_token_id + 1 (usually 2)
        is_roberta = getattr(self.model.config, 'model_type', '') == 'roberta'
        safe_max = cfg_max - (4 if is_roberta else 2)
        self.max_residues = min(safe_max, max_residues) if max_residues is not None else safe_max

    @torch.no_grad()
    def score_single_chains(
        self,
        chains: Sequence[str],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 64,
    ) -> list[np.ndarray | None]:
        results: list[np.ndarray | None] = [None] * len(chains)
        items = []
        for idx, seq in enumerate(chains):
            if not seq or not is_clean_aa20(seq) or len(seq) > self.max_residues:
                continue
            text = ' '.join(seq) if self.spaced else seq
            ids = self.tokenizer.encode(text, add_special_tokens=True)
            if len(ids) != len(seq) + 2:
                continue
            if ids[1:1 + len(seq)] != [self.aa_tok_map[c] for c in seq]:
                continue
            items.append((idx, seq, ids))
        if not stepwise_masking:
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


class SaNanoTeacher(TeacherAdapter):
    """Structure-aware VHH 650M teacher (novonordisk-red/SaNano) in sequence-only '#' mode."""

    supports_paired = False

    def __init__(
        self,
        model_dir: str | Path,
        name: str = 'sanano',
        *,
        device: str | torch.device = 'cuda',
        bf16: bool = True,
    ):
        super().__init__(device=device, bf16=bf16)
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.name = name
        self.model_dir = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForMaskedLM.from_pretrained(
            str(self.model_dir), local_files_only=True
        ).to(self.device).eval().requires_grad_(False)
        vocab = self.tokenizer.get_vocab()
        self.aa20_ids = torch.tensor(
            [vocab[f'{aa}#'] for aa in AMINO_ACIDS],
            device=self.device,
            dtype=torch.long,
        )
        self.aa_tok_map = {aa: int(vocab[f'{aa}#']) for aa in AMINO_ACIDS}
        self.max_residues = int(getattr(self.model.config, 'max_position_embeddings', 1026)) - 2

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
            if not seq or not is_clean_aa20(seq) or len(seq) > self.max_residues:
                continue
            text = ''.join(f'{c}#' for c in seq)
            ids = self.tokenizer.encode(text, add_special_tokens=True)
            if len(ids) != len(seq) + 2:
                continue
            if ids[1:1 + len(seq)] != [self.aa_tok_map[c] for c in seq]:
                continue
            items.append((idx, seq, ids))
        if not stepwise_masking:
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


class TCRLangPairedTeacher(TeacherAdapter):
    """Yale-CompBio/tcrlang-hf loaded into AbLang2 architecture (paired <TRB>|<TRA>)."""

    name = 'tcrlang_paired'
    supports_paired = True
    max_residues = 504

    def __init__(
        self,
        model_dir: str | Path = TCR_TEACHER_WEIGHTS_ROOT / 'tcrlang-hf',
        ablang2_pkg_dir: str | Path = TEACHER_WEIGHTS_ROOT / 'ablang2_pkg',
        device: str | torch.device = 'cuda',
        bf16: bool = True,
    ):
        super().__init__(device=device, bf16=bf16)
        from safetensors.torch import load_file
        pkg = str(Path(ablang2_pkg_dir).resolve())
        if pkg not in sys.path:
            sys.path.insert(0, pkg)
        import ablang2
        wrapper = ablang2.pretrained('ablang2-paired', device='cpu')
        sd = load_file(str(Path(model_dir) / 'model.safetensors'))
        mapped = {}
        for k, v in sd.items():
            if k == 'ablang2.embeddings.weight':
                mapped['AbRep.aa_embed_layer.weight'] = v
                mapped['AbHead.weights'] = v
            elif k.startswith('ablang2.layer_norm.'):
                mapped['AbRep.layer_norm_after_encoder_blocks.' + k.split('.', 2)[2]] = v
            elif k.startswith('ablang2.encoder.'):
                parts = k.split('.')
                idx = parts[2]
                rest = '.'.join(parts[3:])
                if rest.startswith('attn.layernorm.'):
                    nk = f'AbRep.encoder_blocks.{idx}.pre_attn_layer_norm.{parts[5]}'
                elif rest.startswith('attn.o_proj.'):
                    nk = f'AbRep.encoder_blocks.{idx}.multihead_attention.out_proj.{parts[5]}'
                elif rest.startswith('attn.rotary.'):
                    nk = f'AbRep.encoder_blocks.{idx}.multihead_attention.rotary_emb.{parts[5]}'
                elif rest.startswith('attn.'):
                    nk = f'AbRep.encoder_blocks.{idx}.multihead_attention.{rest[5:]}'
                elif rest.startswith('ffn.0.'):
                    nk = f'AbRep.encoder_blocks.{idx}.final_layer_norm.{parts[5]}'
                elif rest.startswith('ffn.1.'):
                    nk = f'AbRep.encoder_blocks.{idx}.intermediate_layer.0.{parts[5]}'
                elif rest.startswith('ffn.3.'):
                    nk = f'AbRep.encoder_blocks.{idx}.intermediate_layer.2.{parts[5]}'
                else:
                    raise ValueError('Unhandled tcrlang key: ' + k)
                mapped[nk] = v
            elif k.startswith('mlm_head.dense.'):
                mapped['AbHead.ff.0.' + k.split('.', 2)[2]] = v
            elif k.startswith('mlm_head.layer_norm.'):
                mapped['AbHead.ff.2.' + k.split('.', 2)[2]] = v
            elif k == 'mlm_head.decoder.bias':
                mapped['AbHead.bias'] = v
            else:
                raise ValueError('Unhandled tcrlang key: ' + k)
        wrapper.AbLang.load_state_dict(mapped, strict=True)
        self.model = wrapper.AbLang.to(self.device).eval().requires_grad_(False)
        self.vocab = dict(wrapper.tokenizer.aa_to_token)
        self.pad_id = int(self.vocab['-'])
        self.mask_id = int(self.vocab['*'])
        self.start_id = int(self.vocab['<'])
        self.end_id = int(self.vocab['>'])
        self.sep_id = int(self.vocab['|'])
        self.aa20_ids = torch.tensor(
            [self.vocab[aa] for aa in AMINO_ACIDS], device=self.device, dtype=torch.long
        )

    def _encode_tcr(self, trb: str | None, tra: str | None) -> tuple[list[int], slice | None, slice | None]:
        # Format: <TRB>|<TRA> (beta first, alpha second per TCRLang-paired spec)
        ids = []
        b_sl, a_sl = None, None
        if trb:
            ids.append(self.start_id)
            b_start = len(ids)
            ids.extend(self.vocab[c] for c in trb)
            b_sl = slice(b_start, len(ids))
            ids.append(self.end_id)
        ids.append(self.sep_id)
        if tra:
            ids.append(self.start_id)
            a_start = len(ids)
            ids.extend(self.vocab[c] for c in tra)
            a_sl = slice(a_start, len(ids))
            ids.append(self.end_id)
        return ids, b_sl, a_sl

    @torch.no_grad()
    def score_paired_tcrs(
        self,
        pairs: Sequence[tuple[str | None, str | None]],
        *,
        stepwise_masking: bool = False,
        batch_size: int = 64,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        results: list[tuple[np.ndarray | None, np.ndarray | None]] = [(None, None)] * len(pairs)
        items = []
        for idx, (trb, tra) in enumerate(pairs):
            b_ok = trb if (trb and is_clean_aa20(trb)) else None
            a_ok = tra if (tra and is_clean_aa20(tra)) else None
            if b_ok is None and a_ok is None:
                continue
            if (len(b_ok) if b_ok else 0) + (len(a_ok) if a_ok else 0) > self.max_residues:
                continue
            ids, b_sl, a_sl = self._encode_tcr(b_ok, a_ok)
            items.append((idx, b_ok, a_ok, ids, b_sl, a_sl))
        if not stepwise_masking:
            items.sort(key=lambda x: len(x[3]))

        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            if not stepwise_masking:
                max_l = max(len(x[3]) for x in chunk)
                inp = torch.full((len(chunk), max_l), self.pad_id, dtype=torch.long, device=self.device)
                for r, (_, _, _, ids, _, _) in enumerate(chunk):
                    inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                with self._autocast():
                    logits = self.model(inp)
                aa_logits = logits.index_select(-1, self.aa20_ids).float()
                for r, (orig_idx, b_ok, a_ok, _, b_sl, a_sl) in enumerate(chunk):
                    lb, la = None, None
                    if b_ok and b_sl is not None:
                        lb = logits_to_aa20_llr(aa_logits[r, b_sl], b_ok)
                        assert_valid_llr_array(lb, b_ok, self.name)
                    if a_ok and a_sl is not None:
                        la = logits_to_aa20_llr(aa_logits[r, a_sl], a_ok)
                        assert_valid_llr_array(la, a_ok, self.name)
                    results[orig_idx] = (lb, la)
            else:
                for orig_idx, b_ok, a_ok, ids, b_sl, a_sl in chunk:
                    base_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
                    positions = []
                    if b_sl is not None:
                        positions.extend(range(b_sl.start, b_sl.stop))
                    if a_sl is not None:
                        positions.extend(range(a_sl.start, a_sl.stop))
                    pos_t = torch.tensor(positions, dtype=torch.long, device=self.device)
                    gathered = torch.empty((len(positions), 20), dtype=torch.float32, device=self.device)
                    for ps in range(0, len(positions), 64):
                        sub_p = pos_t[ps:ps + 64]
                        rep = base_ids.unsqueeze(0).repeat(len(sub_p), 1)
                        rep[torch.arange(len(sub_p), device=self.device), sub_p] = self.mask_id
                        with self._autocast():
                            out_l = self.model(rep)
                        sel = out_l[torch.arange(len(sub_p), device=self.device), sub_p]
                        gathered[ps:ps + 64] = sel.index_select(-1, self.aa20_ids).float()
                    cursor = 0
                    lb, la = None, None
                    if b_ok and b_sl is not None:
                        lb = logits_to_aa20_llr(gathered[cursor:cursor + len(b_ok)], b_ok)
                        assert_valid_llr_array(lb, b_ok, self.name)
                        cursor += len(b_ok)
                    if a_ok and a_sl is not None:
                        la = logits_to_aa20_llr(gathered[cursor:cursor + len(a_ok)], a_ok)
                        assert_valid_llr_array(la, a_ok, self.name)
                    results[orig_idx] = (lb, la)
        return results


def load_domain_teacher(
    name: str,
    device: str | torch.device = 'cuda',
    bf16: bool = True,
    *,
    v12_parent_dir: Path = PARENT_82688_DIR,
    override_path: str | Path | None = None,
) -> TeacherAdapter:
    t = _load_domain_teacher_base(name, device=device, bf16=bf16, v12_parent_dir=v12_parent_dir)
    if override_path:
        apply_teacher_override(t, override_path)
    return t


def _load_domain_teacher_base(
    name: str,
    device: str | torch.device = 'cuda',
    bf16: bool = True,
    *,
    v12_parent_dir: Path = PARENT_82688_DIR,
) -> TeacherAdapter:
    if name == 'ours_v12_82688':
        return V12DomainParentTeacher(v12_parent_dir, device=device, bf16=bf16, name=name)
    if name == 'nanobert':
        return SingleChainHFTeacher(
            NB_TEACHER_WEIGHTS_ROOT / 'nanoBERT', 'nanobert', spaced=False, device=device, bf16=bf16
        )
    if name == 'vhhbert':
        return SingleChainHFTeacher(
            NB_TEACHER_WEIGHTS_ROOT / 'VHHBERT', 'vhhbert', spaced=True, device=device, bf16=bf16
        )
    if name == 'sanano':
        return SaNanoTeacher(
            NB_TEACHER_WEIGHTS_ROOT / 'SaNano', 'sanano', device=device, bf16=bf16
        )
    if name == 'evonb_1':
        return SingleChainHFTeacher(
            NB_TEACHER_WEIGHTS_ROOT / 'EvoNB_1', 'evonb_1', spaced=False, device=device, bf16=bf16
        )
    if name == 'human_heavy':
        return SingleChainHFTeacher(
            NB_TEACHER_WEIGHTS_ROOT / 'human_heavy', 'human_heavy', spaced=False, device=device, bf16=bf16
        )
    if name == 'dplm_650m':
        return SingleChainHFTeacher(
            Path('/project_c20250601/251105016/project/dllm_test/model_weights/gen_teachers_20261125/dplm_650m'),
            'dplm_650m',
            spaced=False,
            device=device,
            bf16=bf16,
        )
    if name == 'tcrlang_paired':
        return TCRLangPairedTeacher(
            TCR_TEACHER_WEIGHTS_ROOT / 'tcrlang-hf',
            TEACHER_WEIGHTS_ROOT / 'ablang2_pkg',
            device=device,
            bf16=bf16,
        )
    if name == 'tcr_bert_mlm':
        return SingleChainHFTeacher(
            TCR_TEACHER_WEIGHTS_ROOT / 'tcr-bert-mlm-only',
            'tcr_bert_mlm',
            spaced=True,
            max_residues=43,
            device=device,
            bf16=bf16,
        )
    if name == 'roberttcr':
        return SingleChainHFTeacher(
            TCR_TEACHER_WEIGHTS_ROOT / 'RoBERTtcr',
            'roberttcr',
            spaced=True,
            max_residues=60,
            device=device,
            bf16=bf16,
        )
    if name == 'cvc':
        return SingleChainHFTeacher(
            TCR_TEACHER_WEIGHTS_ROOT / 'CVC',
            'cvc',
            spaced=True,
            max_residues=60,
            device=device,
            bf16=bf16,
        )
    if name == 'sccvc':
        return SingleChainHFTeacher(
            TCR_TEACHER_WEIGHTS_ROOT / 'scCVC',
            'sccvc',
            spaced=True,
            max_residues=60,
            device=device,
            bf16=bf16,
        )
    if name == 'tcr_bert_posloss':
        return SingleChainHFTeacher(
            TCR_TEACHER_WEIGHTS_ROOT / 'TCR-BERT-PositionLoss',
            'tcr_bert_posloss',
            spaced=True,
            max_residues=60,
            device=device,
            bf16=bf16,
        )
    if name == 'decodertcr_650m':
        t = SingleChainHFTeacher(
            ESM2_650M_DIR,
            'decodertcr_650m',
            spaced=False,
            device=device,
            bf16=bf16,
        )
        ckpt_path = TCR_TEACHER_WEIGHTS_ROOT / 'DecoderTCR/DecoderTCR-ESM2-V0.1/650M_DecoderTCR.ckpt'
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        raw = {k[len('model.model.'):]: v for k, v in ckpt['state_dict'].items() if k.startswith('model.model.')}
        mapped = {}
        for k, v in raw.items():
            if k == 'embed_tokens.weight':
                nk = 'esm.embeddings.word_embeddings.weight'
            elif k.startswith('contact_head.'):
                nk = 'esm.' + k
            elif k.startswith('emb_layer_norm_after.'):
                nk = 'esm.encoder.' + k
            elif k.startswith('layers.'):
                parts = k.split('.')
                idx = parts[1]
                rest = '.'.join(parts[2:])
                pref = f'esm.encoder.layer.{idx}.'
                if rest.startswith('self_attn_layer_norm.'):
                    nk = pref + 'attention.LayerNorm.' + rest.split('.', 1)[1]
                elif rest.startswith('self_attn.q_proj.'):
                    nk = pref + 'attention.self.query.' + rest.split('.', 2)[2]
                elif rest.startswith('self_attn.k_proj.'):
                    nk = pref + 'attention.self.key.' + rest.split('.', 2)[2]
                elif rest.startswith('self_attn.v_proj.'):
                    nk = pref + 'attention.self.value.' + rest.split('.', 2)[2]
                elif rest == 'self_attn.rot_emb.inv_freq':
                    nk = pref + 'attention.self.rotary_embeddings.inv_freq'
                elif rest.startswith('self_attn.out_proj.'):
                    nk = pref + 'attention.output.dense.' + rest.split('.', 2)[2]
                elif rest.startswith('final_layer_norm.'):
                    nk = pref + 'LayerNorm.' + rest.split('.', 1)[1]
                elif rest.startswith('fc1.'):
                    nk = pref + 'intermediate.dense.' + rest.split('.', 1)[1]
                elif rest.startswith('fc2.'):
                    nk = pref + 'output.dense.' + rest.split('.', 1)[1]
                else:
                    raise ValueError('Unhandled DecoderTCR-650M layer key: ' + k)
            elif k == 'lm_head.weight':
                nk = 'lm_head.decoder.weight'
            elif k.startswith('lm_head.'):
                nk = k
            else:
                raise ValueError('Unhandled DecoderTCR-650M key: ' + k)
            mapped[nk] = v
        t.model.load_state_dict(mapped, strict=True)
        t.model.to(device=device).eval().requires_grad_(False)
        t.name = 'decodertcr_650m'
        return t
    if name == 'decodertcr_600m':
        t = load_teacher_by_name('esmc_600m', device=device, bf16=bf16, v12_parent_dir=v12_parent_dir)
        ckpt_path = TCR_TEACHER_WEIGHTS_ROOT / 'DecoderTCR/DecoderTCR-ESMC-V0.3/600M.ckpt'
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        raw = {k[len('model.model.'):]: v for k, v in ckpt['state_dict'].items() if k.startswith('model.model.')}
        mapped = {}
        for k, v in raw.items():
            nk = k
            if nk.startswith('transformer.blocks.'):
                nk = nk[len('transformer.'):]
                nk = nk.replace('.attn.layernorm_qkv.0.', '.attn_ln.')
                nk = nk.replace('.attn.layernorm_qkv.1.', '.qkv.')
                nk = nk.replace('.attn.out_proj.', '.out_proj.')
                nk = nk.replace('.attn.q_ln.', '.q_ln.')
                nk = nk.replace('.attn.k_ln.', '.k_ln.')
                nk = nk.replace('.ffn.0.', '.ffn_ln.')
                nk = nk.replace('.ffn.1.', '.fc1.')
                nk = nk.replace('.ffn.3.', '.fc2.')
            elif nk == 'transformer.norm.weight':
                nk = 'norm.weight'
            elif nk.startswith('sequence_head.'):
                nk = nk.replace('sequence_head.0.', 'lm_dense.')
                nk = nk.replace('sequence_head.2.', 'lm_ln.')
                nk = nk.replace('sequence_head.3.', 'lm_out.')
            mapped[nk] = v
        t.model.load_state_dict(mapped, strict=True)
        t.model.to(device=device).eval().requires_grad_(False)
        t.name = 'decodertcr_600m'
        return t
    return load_teacher_by_name(name, device=device, bf16=bf16, v12_parent_dir=v12_parent_dir)


def domain_teacher_weight_files(ensemble: TeacherEnsembleSpec) -> dict[str, str]:
    """Return {resolved_path: sha256} for all teachers in a Nb or TCR ensemble."""
    def _sha(p: Path) -> str:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()

    used = sorted(set(list(ensemble.ab_teachers) + [ensemble.general_teacher]))
    mapping = {
        'ours_v12_82688': [PARENT_82688_DIR / 'model.safetensors', PARENT_82688_DIR / 'research_config.json'],
        'nanobert': [NB_TEACHER_WEIGHTS_ROOT / 'nanoBERT/pytorch_model.bin', NB_TEACHER_WEIGHTS_ROOT / 'nanoBERT/config.json'],
        'vhhbert': [NB_TEACHER_WEIGHTS_ROOT / 'VHHBERT/model.safetensors', NB_TEACHER_WEIGHTS_ROOT / 'VHHBERT/config.json'],
        'sanano': [NB_TEACHER_WEIGHTS_ROOT / 'SaNano/model.safetensors', NB_TEACHER_WEIGHTS_ROOT / 'SaNano/config.json'],
        'evonb_1': [NB_TEACHER_WEIGHTS_ROOT / 'EvoNB_1/model.safetensors', NB_TEACHER_WEIGHTS_ROOT / 'EvoNB_1/config.json'],
        'human_heavy': [NB_TEACHER_WEIGHTS_ROOT / 'human_heavy/pytorch_model.bin', NB_TEACHER_WEIGHTS_ROOT / 'human_heavy/config.json'],
        'dplm_650m': [
            Path('/project_c20250601/251105016/project/dllm_test/model_weights/gen_teachers_20261125/dplm_650m/model.safetensors')
            if Path('/project_c20250601/251105016/project/dllm_test/model_weights/gen_teachers_20261125/dplm_650m/model.safetensors').exists()
            else Path('/project_c20250601/251105016/project/dllm_test/model_weights/gen_teachers_20261125/dplm_650m/pytorch_model.bin'),
            Path('/project_c20250601/251105016/project/dllm_test/model_weights/gen_teachers_20261125/dplm_650m/config.json'),
        ],
        'ablang2': [
            TEACHER_WEIGHTS_ROOT / 'ablang2_pkg/ablang2/model-weights-ablang2-paired/model.pt',
            TEACHER_WEIGHTS_ROOT / 'ablang2_pkg/ablang2/model-weights-ablang2-paired/hparams.json',
        ],
        'igbert': [
            TEACHER_WEIGHTS_ROOT / 'IgBert/model.safetensors'
            if (TEACHER_WEIGHTS_ROOT / 'IgBert/model.safetensors').exists()
            else TEACHER_WEIGHTS_ROOT / 'IgBert/pytorch_model.bin',
            TEACHER_WEIGHTS_ROOT / 'IgBert/config.json',
        ],
        'antiberta2': [TEACHER_WEIGHTS_ROOT / 'antiberta2/model.safetensors', TEACHER_WEIGHTS_ROOT / 'antiberta2/config.json'],
        'currab': [TEACHER_WEIGHTS_ROOT / 'CurrAb/model.safetensors', TEACHER_WEIGHTS_ROOT / 'CurrAb/config.json'],
        'balm_paired': [TEACHER_WEIGHTS_ROOT / 'BALM-paired/model.safetensors', TEACHER_WEIGHTS_ROOT / 'BALM-paired/config.json'],
        'ophiuchus_ab': [ROOT / 'model_weights/ophiuchus_ab/Ophiuchus-Ab/Ophiuchus-Ab.ckpt'],
        'tcrlang_paired': [
            TCR_TEACHER_WEIGHTS_ROOT / 'tcrlang-hf/model.safetensors',
            TCR_TEACHER_WEIGHTS_ROOT / 'tcrlang-hf/config.json',
        ],
        'tcr_bert_mlm': [
            TCR_TEACHER_WEIGHTS_ROOT / 'tcr-bert-mlm-only/pytorch_model.bin',
            TCR_TEACHER_WEIGHTS_ROOT / 'tcr-bert-mlm-only/config.json',
        ],
        'roberttcr': [
            TCR_TEACHER_WEIGHTS_ROOT / 'RoBERTtcr/model.safetensors',
            TCR_TEACHER_WEIGHTS_ROOT / 'RoBERTtcr/config.json',
        ],
        'cvc': [
            TCR_TEACHER_WEIGHTS_ROOT / 'CVC/pytorch_model.bin',
            TCR_TEACHER_WEIGHTS_ROOT / 'CVC/config.json',
        ],
        'sccvc': [
            TCR_TEACHER_WEIGHTS_ROOT / 'scCVC/pytorch_model.bin',
            TCR_TEACHER_WEIGHTS_ROOT / 'scCVC/config.json',
        ],
        'tcr_bert_posloss': [
            TCR_TEACHER_WEIGHTS_ROOT / 'TCR-BERT-PositionLoss/pytorch_model.bin',
            TCR_TEACHER_WEIGHTS_ROOT / 'TCR-BERT-PositionLoss/config.json',
        ],
        'decodertcr_600m': [
            TCR_TEACHER_WEIGHTS_ROOT / 'DecoderTCR/DecoderTCR-ESMC-V0.3/600M.ckpt',
        ],
        'decodertcr_650m': [
            TCR_TEACHER_WEIGHTS_ROOT / 'DecoderTCR/DecoderTCR-ESM2-V0.1/650M_DecoderTCR.ckpt',
        ],
        'esmc_600m': [ESMC_600M_DIR / 'model.safetensors', ESMC_600M_DIR / 'config.json'],
        'esm2_650m': [ESM2_650M_DIR / 'model.safetensors', ESM2_650M_DIR / 'config.json'],
    }
    hashes = {}
    for t_name in used:
        if t_name not in mapping:
            raise ValueError('Unknown domain teacher: ' + t_name)
        for p in mapping[t_name]:
            if not p.is_file():
                raise FileNotFoundError(f'Missing weight file for {t_name}: {p}')
            hashes[str(p.resolve())] = _sha(p)
    return hashes


def export_domain_shard_llr_cache(
    domain: str,
    shard_spec: dict,
    out_shard_dir: Path,
    config: FixedChainConfig,
    ensemble: TeacherEnsembleSpec,
    loaded_teachers: dict[str, TeacherAdapter],
    *,
    chunk_records: int = 2048,
    teacher_batch_size: int = 64,
) -> dict:
    """Export one V10 Ab, Nb, or TCR shard to atomic Jagged Memmap LLR cache."""
    if domain == 'ab':
        return export_shard_llr_cache(
            shard_spec=shard_spec,
            out_shard_dir=out_shard_dir,
            config=config,
            ensemble=ensemble,
            loaded_teachers=loaded_teachers,
            chunk_records=chunk_records,
            teacher_batch_size=teacher_batch_size,
        )
    if domain not in ('nb', 'tcr'):
        raise ValueError('domain must be ab, nb, or tcr')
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

    needed = sorted(set(list(ensemble.ab_teachers) + [ensemble.general_teacher]))
    # Treat VNAR identically to VHH (unified single-domain nanobody teacher pool)
    vnar_allowed = set(needed)

    with shard_path.open('rb') as handle:
        for chunk_start in range(0, n_records, chunk_records):
            chunk_end = min(n_records, chunk_start + chunk_records)
            rows_raw = []
            for r_idx in range(chunk_start, chunk_end):
                handle.seek(int(byte_offsets[r_idx]))
                rows_raw.append(loads(handle.readline()))

            row_plans = []
            # Domain queues
            nb_vhh_seqs: list[str] = []
            nb_vnar_seqs: list[str] = []
            tcr_pairs: list[tuple[str | None, str | None]] = []
            cdr3_seqs: list[str] = []
            bg_single_seqs: list[str] = []  # antigen or mhc

            for rdict in rows_raw:
                rel_label = (rdict.get('labels') or {}).get('relation')
                if rel_label == 'nonbinding':
                    row_plans.append(None)
                    continue
                rendered_1 = collator([rdict])
                scheme_mask = compute_complex_scheme_a_mask(rendered_1, tok)[0]
                if not scheme_mask.any():
                    row_plans.append(None)
                    continue

                bg_q = []  # (role_id, phys_chain_id, q_idx, seq)
                if domain == 'nb':
                    vhh_q, vnar_q, vhh_seq, vnar_seq = None, None, None, None
                    ag_k = 0
                    for c_i, rname in enumerate(rdict['chain_roles']):
                        seq_obs, _ = observed_chain_seq(rdict, c_i)
                        if rname == 'nanobody_vhh' and seq_obs:
                            vhh_seq = seq_obs
                            vhh_q = len(nb_vhh_seqs)
                            nb_vhh_seqs.append(seq_obs)
                        elif rname == 'nanobody_vnar' and seq_obs:
                            vnar_seq = seq_obs
                            vnar_q = len(nb_vnar_seqs)
                            nb_vnar_seqs.append(seq_obs)
                        elif rname == 'antigen' and seq_obs:
                            bg_q.append((ANTIGEN_ROLE_ID, ag_k, len(bg_single_seqs), seq_obs))
                            bg_single_seqs.append(seq_obs)
                            ag_k += 1
                    row_plans.append({
                        'rendered': rendered_1,
                        'scheme_mask': scheme_mask.numpy(),
                        'vhh_q': vhh_q, 'vhh_seq': vhh_seq,
                        'vnar_q': vnar_q, 'vnar_seq': vnar_seq,
                        'bg_q': bg_q,
                    })
                else:  # domain == 'tcr'
                    trb_seq, tra_seq = None, None
                    mhc_k = 0
                    for c_i, rname in enumerate(rdict['chain_roles']):
                        seq_obs, _ = observed_chain_seq(rdict, c_i)
                        if rname == 'tcr_beta' and seq_obs:
                            trb_seq = seq_obs
                        elif rname == 'tcr_alpha' and seq_obs:
                            tra_seq = seq_obs
                        elif rname == 'mhc' and seq_obs:
                            bg_q.append((MHC_ROLE_ID, mhc_k, len(bg_single_seqs), seq_obs))
                            bg_single_seqs.append(seq_obs)
                            mhc_k += 1
                    tcr_q = None
                    if trb_seq or tra_seq:
                        tcr_q = len(tcr_pairs)
                        tcr_pairs.append((trb_seq, tra_seq))
                    # Extract CDR3 substrings for CDR3-only TCR teachers if in ensemble
                    cdr3_entries = []  # (role_id, pos_indices_np, sub_seq, q_idx)
                    if any(t in loaded_teachers for t in CDR3_ONLY_TCR_TEACHERS):
                        ids_1d = rendered_1['input_ids'][0].numpy()
                        roles_1d = rendered_1['role_ids'][0].numpy()
                        cdrs_1d = rendered_1['cdr_region_ids'][0].numpy()
                        res_1d = (rendered_1['residue_mask'][0] & rendered_1['attention_mask'][0]).numpy()
                        for rid, cseq in ((TCRB_ROLE_ID, trb_seq), (TCRA_ROLE_ID, tra_seq)):
                            if not cseq:
                                continue
                            pos_all = np.flatnonzero(res_1d & (roles_1d == rid))
                            if len(pos_all) != len(cseq):
                                continue
                            pos_c3 = np.flatnonzero(res_1d & (roles_1d == rid) & (cdrs_1d == 3))
                            if len(pos_c3) > 0 and len(pos_c3) <= 60:
                                local_idx = np.searchsorted(pos_all, pos_c3)
                                sub_s = ''.join(cseq[k] for k in local_idx)
                                if is_clean_aa20(sub_s):
                                    cdr3_entries.append((rid, pos_c3, sub_s, len(cdr3_seqs)))
                                    cdr3_seqs.append(sub_s)
                            elif len(cseq) <= 60 and not np.any(cdrs_1d[pos_all] > 0):
                                cdr3_entries.append((rid, pos_all, cseq, len(cdr3_seqs)))
                                cdr3_seqs.append(cseq)
                    row_plans.append({
                        'rendered': rendered_1,
                        'scheme_mask': scheme_mask.numpy(),
                        'tcr_q': tcr_q, 'trb_seq': trb_seq, 'tra_seq': tra_seq,
                        'cdr3_entries': cdr3_entries,
                        'bg_q': bg_q,
                    })

            # Score teacher batches
            bg_scores = (
                loaded_teachers[ensemble.general_teacher].score_single_chains(
                    bg_single_seqs, batch_size=max(8, teacher_batch_size // 2)
                )
                if bg_single_seqs else []
            )

            if domain == 'nb':
                vhh_scores: dict[str, list[np.ndarray | None]] = {}
                vnar_scores: dict[str, list[np.ndarray | None]] = {}
                if nb_vhh_seqs:
                    for t_name in needed:
                        t_obj = loaded_teachers[t_name]
                        if t_name == 'ours_v12_82688':
                            vhh_scores[t_name] = t_obj.score_single_nanobodies(
                                nb_vhh_seqs, role='nanobody_vhh', batch_size=teacher_batch_size
                            )
                        elif t_name in NB_SINGLE_CHAIN_TEACHERS:
                            vhh_scores[t_name] = t_obj.score_single_chains(
                                nb_vhh_seqs, batch_size=min(teacher_batch_size, 32) if t_name in ('sanano', 'evonb_1', 'dplm_650m') else teacher_batch_size
                            )
                        else:
                            # Antibody paired teacher used in heavy-only mode (vh, None)
                            paired = t_obj.score_paired_antibodies(
                                [(s, None) for s in nb_vhh_seqs], batch_size=min(teacher_batch_size, 32) if t_name in ('ophiuchus_ab', 'currab') else teacher_batch_size
                            )
                            vhh_scores[t_name] = [x[0] for x in paired]
                if nb_vnar_seqs:
                    for t_name in needed:
                        if t_name not in vnar_allowed:
                            continue
                        t_obj = loaded_teachers[t_name]
                        if t_name == 'ours_v12_82688':
                            vnar_scores[t_name] = t_obj.score_single_nanobodies(
                                nb_vnar_seqs, role='nanobody_vhh', batch_size=teacher_batch_size
                            )
                        elif t_name in NB_SINGLE_CHAIN_TEACHERS:
                            vnar_scores[t_name] = t_obj.score_single_chains(
                                nb_vnar_seqs, batch_size=min(teacher_batch_size, 32) if t_name in ('sanano', 'evonb_1', 'dplm_650m') else teacher_batch_size
                            )
                        else:
                            paired = t_obj.score_paired_antibodies(
                                [(s, None) for s in nb_vnar_seqs], batch_size=min(teacher_batch_size, 32) if t_name in ('ophiuchus_ab', 'currab') else teacher_batch_size
                            )
                            vnar_scores[t_name] = [x[0] for x in paired]
            else:  # domain == 'tcr'
                tcr_scores: dict[str, list[tuple[np.ndarray | None, np.ndarray | None]]] = {}
                cdr3_only_names = tuple(t for t in needed if t in CDR3_ONLY_TCR_TEACHERS)
                if tcr_pairs:
                    for t_name in needed:
                        if t_name in CDR3_ONLY_TCR_TEACHERS:
                            continue
                        t_obj = loaded_teachers[t_name]
                        if t_name in ('ours_v12_82688', 'tcrlang_paired'):
                            tcr_scores[t_name] = t_obj.score_paired_tcrs(
                                tcr_pairs, batch_size=teacher_batch_size
                            )
                        else:
                            # Single-chain teacher (esmc_600m, esm2_650m, dplm_650m, decodertcr_600m, decodertcr_650m)
                            flat, refs = [], []
                            for qi, (b, a) in enumerate(tcr_pairs):
                                if b:
                                    refs.append((qi, 0)); flat.append(b)
                                if a:
                                    refs.append((qi, 1)); flat.append(a)
                            bs = min(teacher_batch_size, 32) if t_name in ('dplm_650m', 'decodertcr_600m', 'decodertcr_650m') else teacher_batch_size
                            sc = t_obj.score_single_chains(flat, batch_size=bs)
                            out = [[None, None] for _ in range(len(tcr_pairs))]
                            for (qi, side), arr in zip(refs, sc):
                                out[qi][side] = arr
                            tcr_scores[t_name] = [(x[0], x[1]) for x in out]
                cdr3_scores_by_teacher = {
                    t_name: loaded_teachers[t_name].score_single_chains(
                        cdr3_seqs, batch_size=teacher_batch_size * 2
                    )
                    for t_name in cdr3_only_names
                    if cdr3_seqs and t_name in loaded_teachers
                }

            # Assemble per-row fused LLR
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

                # Background Ag / MHC chains
                for bg_rid, phys_k, q_idx, bg_seq in plan['bg_q']:
                    arr = bg_scores[q_idx]
                    if arr is None:
                        continue
                    pos_bg = np.flatnonzero(res_1d & (roles_1d == bg_rid) & (chains_1d == phys_k))
                    if len(pos_bg) != len(bg_seq):
                        continue
                    st = ensemble.teacher_stats[ensemble.general_teacher]
                    row_llr_z[pos_bg] = standardize_chain_llr(arr, bg_seq, st['mu'], st['sigma'])
                    row_has_llr[pos_bg] = True

                if domain == 'nb':
                    for rid, q_idx, seq_str, score_map, allowed in (
                        (VHH_ROLE_ID, plan['vhh_q'], plan['vhh_seq'], vhh_scores, set(needed)),
                        (VNAR_ROLE_ID, plan['vnar_q'], plan['vnar_seq'], vnar_scores, vnar_allowed),
                    ):
                        if q_idx is None or not seq_str:
                            continue
                        pos = np.flatnonzero(res_1d & (roles_1d == rid))
                        if len(pos) != len(seq_str):
                            continue
                        chain_cdrs = cdrs_1d[pos]
                        has_annot = bool(np.any(chain_cdrs > 0))
                        is_fr = (chain_cdrs == 0) if has_annot else np.ones(len(seq_str), dtype=bool)
                        if ensemble.agg_mode == 'min':
                            acc = np.full((len(seq_str), 20), np.inf, dtype=np.float32)
                            cov = np.zeros(len(seq_str), dtype=bool)
                            for t_name in needed:
                                if t_name not in allowed or t_name not in score_map:
                                    continue
                                t_arr = score_map[t_name][q_idx]
                                if t_arr is None:
                                    continue
                                st = ensemble.teacher_stats[t_name]
                                z_t = standardize_chain_llr(t_arr, seq_str, st['mu'], st['sigma'])
                                w_fr = float(ensemble.fr_weights.get(t_name, 0.0))
                                w_cdr = float(ensemble.cdr_weights.get(t_name, 0.0))
                                if rid == VNAR_ROLE_ID and t_name in ('esmc_600m', 'esm2_650m'):
                                    w_cdr = max(w_cdr, w_fr)
                                active = np.where(is_fr, w_fr > 0.0, w_cdr > 0.0)
                                if np.any(active):
                                    acc[active] = np.minimum(acc[active], z_t[active])
                                    cov |= active
                            if np.any(cov):
                                row_llr_z[pos[cov]] = acc[cov]
                                row_has_llr[pos[cov]] = True
                        else:
                            acc = np.zeros((len(seq_str), 20), dtype=np.float32)
                            w_sum = np.zeros((len(seq_str), 1), dtype=np.float32)
                            for t_name in needed:
                                if t_name not in allowed or t_name not in score_map:
                                    continue
                                t_arr = score_map[t_name][q_idx]
                                if t_arr is None:
                                    continue
                                st = ensemble.teacher_stats[t_name]
                                z_t = standardize_chain_llr(t_arr, seq_str, st['mu'], st['sigma'])
                                w_fr = float(ensemble.fr_weights.get(t_name, 0.0))
                                w_cdr = float(ensemble.cdr_weights.get(t_name, 0.0))
                                if rid == VNAR_ROLE_ID and t_name in ('esmc_600m', 'esm2_650m'):
                                    w_cdr = max(w_cdr, w_fr)
                                w_vec = np.where(is_fr, w_fr, w_cdr).astype(np.float32)[:, None]
                                acc += w_vec * z_t
                                w_sum += w_vec
                            cov = w_sum[:, 0] > 1e-6
                            if np.any(cov):
                                acc[cov] /= w_sum[cov]
                                row_llr_z[pos[cov]] = acc[cov]
                                row_has_llr[pos[cov]] = True
                else:  # domain == 'tcr'
                    if ensemble.agg_mode == 'min':
                        acc_row = np.full((L_row, 20), np.inf, dtype=np.float32)
                        cov = np.zeros(L_row, dtype=bool)
                        tcr_q = plan['tcr_q']
                        if tcr_q is not None:
                            for side_i, (rid, seq_str) in enumerate(
                                ((TCRB_ROLE_ID, plan['trb_seq']), (TCRA_ROLE_ID, plan['tra_seq']))
                            ):
                                if not seq_str:
                                    continue
                                pos = np.flatnonzero(res_1d & (roles_1d == rid))
                                if len(pos) != len(seq_str):
                                    continue
                                chain_cdrs = cdrs_1d[pos]
                                has_annot = bool(np.any(chain_cdrs > 0))
                                is_fr = (chain_cdrs == 0) if has_annot else np.zeros(len(seq_str), dtype=bool)
                                for t_name, smap in tcr_scores.items():
                                    t_arr = smap[tcr_q][side_i]
                                    if t_arr is None:
                                        continue
                                    st = ensemble.teacher_stats[t_name]
                                    z_t = standardize_chain_llr(t_arr, seq_str, st['mu'], st['sigma'])
                                    w_fr = float(ensemble.fr_weights.get(t_name, 0.0))
                                    w_cdr = float(ensemble.cdr_weights.get(t_name, 0.0))
                                    active = np.where(is_fr, w_fr > 0.0, w_cdr > 0.0)
                                    if np.any(active):
                                        p_act = pos[active]
                                        acc_row[p_act] = np.minimum(acc_row[p_act], z_t[active])
                                        cov[p_act] = True
                        for t_c3, sc_c3 in cdr3_scores_by_teacher.items():
                            w_c3 = float(ensemble.cdr_weights.get(t_c3, 0.0))
                            if w_c3 > 0.0 and plan['cdr3_entries']:
                                st_c3 = ensemble.teacher_stats[t_c3]
                                for _, pos_c3, sub_s, q_c3 in plan['cdr3_entries']:
                                    arr_c3 = sc_c3[q_c3]
                                    if arr_c3 is None:
                                        continue
                                    z_c3 = standardize_chain_llr(arr_c3, sub_s, st_c3['mu'], st_c3['sigma'])
                                    acc_row[pos_c3] = np.minimum(acc_row[pos_c3], z_c3)
                                    cov[pos_c3] = True
                        if np.any(cov):
                            row_llr_z[cov] = acc_row[cov]
                            row_has_llr[cov] = True
                    else:
                        acc_row = np.zeros((L_row, 20), dtype=np.float32)
                        wsum_row = np.zeros((L_row, 1), dtype=np.float32)
                        tcr_q = plan['tcr_q']
                        if tcr_q is not None:
                            for side_i, (rid, seq_str) in enumerate(
                                ((TCRB_ROLE_ID, plan['trb_seq']), (TCRA_ROLE_ID, plan['tra_seq']))
                            ):
                                if not seq_str:
                                    continue
                                pos = np.flatnonzero(res_1d & (roles_1d == rid))
                                if len(pos) != len(seq_str):
                                    continue
                                chain_cdrs = cdrs_1d[pos]
                                has_annot = bool(np.any(chain_cdrs > 0))
                                is_fr = (chain_cdrs == 0) if has_annot else np.zeros(len(seq_str), dtype=bool)
                                for t_name, smap in tcr_scores.items():
                                    t_arr = smap[tcr_q][side_i]
                                    if t_arr is None:
                                        continue
                                    st = ensemble.teacher_stats[t_name]
                                    z_t = standardize_chain_llr(t_arr, seq_str, st['mu'], st['sigma'])
                                    w_fr = float(ensemble.fr_weights.get(t_name, 0.0))
                                    w_cdr = float(ensemble.cdr_weights.get(t_name, 0.0))
                                    w_vec = np.where(is_fr, w_fr, w_cdr).astype(np.float32)[:, None]
                                    acc_row[pos] += w_vec * z_t
                                    wsum_row[pos] += w_vec
                        # Add CDR3-only teacher contributions (tcr_bert_mlm, roberttcr)
                        for t_c3, sc_c3 in cdr3_scores_by_teacher.items():
                            w_c3 = float(ensemble.cdr_weights.get(t_c3, 0.0))
                            if w_c3 > 0.0 and plan['cdr3_entries']:
                                st_c3 = ensemble.teacher_stats[t_c3]
                                for _, pos_c3, sub_s, q_c3 in plan['cdr3_entries']:
                                    arr_c3 = sc_c3[q_c3]
                                    if arr_c3 is None:
                                        continue
                                    z_c3 = standardize_chain_llr(arr_c3, sub_s, st_c3['mu'], st_c3['sigma'])
                                    acc_row[pos_c3] += w_c3 * z_c3
                                    wsum_row[pos_c3] += w_c3
                        cov = wsum_row[:, 0] > 1e-6
                        if np.any(cov):
                            row_llr_z[cov] = acc_row[cov] / wsum_row[cov]
                            row_has_llr[cov] = True

                final_mask = smask & row_has_llr
                sel_pos = np.flatnonzero(final_mask).astype(np.uint16)
                if len(sel_pos):
                    sel_wt = vocab_to_aa20[ids_1d[sel_pos]]
                    if np.any(sel_wt < 0):
                        raise ValueError('Selected LLR position is not canonical AA20')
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
    receipt = {
        'status': 'complete',
        'domain': domain,
        'shard_path': str(shard_path),
        'shard_sha256': shard_spec['sha256'],
        'records': n_records,
        'supervised_residues': int(cursor_residues),
        'total_supervised_residues': int(cursor_residues),
        'ensemble_sha256': ensemble_hash,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    (tmp_dir / 'shard_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if out_shard_dir.exists():
        shutil.rmtree(out_shard_dir)
    os.replace(tmp_dir, out_shard_dir)
    return receipt


def _unmask_vs_stepwise_rho(unmasked: Sequence[np.ndarray | None], stepwise: Sequence[np.ndarray | None], seqs: Sequence[str]) -> float:
    rhos = []
    for u, s, seq in zip(unmasked, stepwise, seqs):
        if u is None or s is None or not seq:
            continue
        mask = np.ones((len(seq), 20), dtype=bool)
        wt = np.fromiter((AA_TO_IDX[c] for c in seq), dtype=np.int64, count=len(seq))
        mask[np.arange(len(seq)), wt] = False
        r = spearmanr(u[mask], s[mask]).statistic
        if np.isfinite(r):
            rhos.append(float(r))
    return float(np.mean(rhos)) if rhos else 0.0


def run_stage0_screening(domain: str, out_dir: Path, device: str = 'cuda') -> dict:
    """Run Stage-0 Gate-1 (rho_unmask >= 0.75) and (mu, sigma) calibration on V10 valid shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = json.load(V10_INDEX_PATH.open())
    rng = np.random.default_rng(20261125)

    if domain == 'nb':
        valid_vhh = [s for s in idx['shards'] if s['split'] == 'valid' and s['source'] == 'vhh_repertoire'][0]
        rows = [json.loads(line) for line in Path(valid_vhh['path']).open()]
        seqs = [r['chains'][0] for r in rows if is_clean_aa20(r['chains'][0]) and len(r['chains'][0]) <= 180]
        pick = rng.choice(len(seqs), size=min(240, len(seqs)), replace=False)
        calib_seqs = [seqs[i] for i in pick]
        check_seqs = calib_seqs[:48]
        candidates = ['ours_v12_82688', 'nanobert', 'vhhbert', 'ablang2', 'igbert', 'antiberta2', 'esmc_600m', 'esm2_650m']
        report = {'domain': 'nb', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'teachers': {}}
        for name in candidates:
            t = load_domain_teacher(name, device=device, bf16=True)
            if name == 'ours_v12_82688':
                u_cal = t.score_single_nanobodies(calib_seqs, role='nanobody_vhh', stepwise_masking=False)
                s_chk = t.score_single_nanobodies(check_seqs, role='nanobody_vhh', stepwise_masking=True)
            elif name in ('nanobert', 'vhhbert', 'esmc_600m', 'esm2_650m'):
                u_cal = t.score_single_chains(calib_seqs, stepwise_masking=False)
                s_chk = t.score_single_chains(check_seqs, stepwise_masking=True)
            else:
                u_cal = [x[0] for x in t.score_paired_antibodies([(s, None) for s in calib_seqs], stepwise_masking=False)]
                s_chk = [x[0] for x in t.score_paired_antibodies([(s, None) for s in check_seqs], stepwise_masking=True)]
            rho = _unmask_vs_stepwise_rho(u_cal[:len(check_seqs)], s_chk, check_seqs)
            st = non_wt_stats(u_cal, calib_seqs)
            report['teachers'][name] = {
                'rho_unmask_mean': round(rho, 6),
                'gate1_passed': bool(rho >= 0.75),
                'mu': st['mu'],
                'sigma': st['sigma'],
            }
            print(f"[NB] {name:16s} rho={rho:.4f} pass={rho>=0.75} mu={st['mu']:.3f} sig={st['sigma']:.3f}", flush=True)
            del t
            torch.cuda.empty_cache()

        # Build FullPool Nb ensemble spec (all Gate-1 passing teachers)
        target_mu = report['teachers']['ours_v12_82688']['mu']
        target_sigma = report['teachers']['ours_v12_82688']['sigma']
        ext_nb = [k for k in ('nanobert', 'vhhbert', 'ablang2', 'igbert', 'antiberta2') if report['teachers'][k]['gate1_passed']]
        fr_w = {'ours_v12_82688': 0.25, 'esmc_600m': 0.10, 'esm2_650m': 0.05}
        cdr_w = {'ours_v12_82688': 0.25, 'esmc_600m': 0.0, 'esm2_650m': 0.0}
        for k in ext_nb:
            fr_w[k] = round(0.60 / len(ext_nb), 6)
            cdr_w[k] = round(0.75 / len(ext_nb), 6)
        spec = {
            'ab_teachers': ['ours_v12_82688'] + ext_nb + ['esm2_650m'],
            'general_teacher': 'esmc_600m',
            'fr_weights': fr_w,
            'cdr_weights': cdr_w,
            'ag_weights': {'esmc_600m': 1.0},
            'teacher_stats': {k: {'mu': report['teachers'][k]['mu'], 'sigma': report['teachers'][k]['sigma']}
                              for k in set(list(fr_w.keys()) + ['esmc_600m'])},
            'target_mu': target_mu,
            'target_sigma': target_sigma,
            'clip_min': -24.0,
            'clip_max': 6.0,
        }
        (out_dir / 'nb_stage0_report.json').write_text(json.dumps(report, indent=2) + '\n')
        (out_dir / 'ensemble_spec_nb_fullpool.json').write_text(json.dumps(spec, indent=2) + '\n')
        return report

    else:  # domain == 'tcr'
        valid_ots = [s for s in idx['shards'] if s['split'] == 'valid' and s['source'] == 'ots'][0]
        rows = [json.loads(line) for line in Path(valid_ots['path']).open()]
        pairs, cdr3s = [], []
        for r in rows:
            b, a = None, None
            for ci, rn in enumerate(r['chain_roles']):
                s = r['chains'][ci]
                if rn == 'tcr_beta' and is_clean_aa20(s):
                    b = s
                    reg_c = (r.get('regions') or {}).get(str(ci), {})
                    c3 = reg_c.get('CDR3') or reg_c.get('cdr3')
                    if isinstance(c3, list) and len(c3) == 2:
                        c3 = s[int(c3[0]):int(c3[1])]
                    if isinstance(c3, str) and is_clean_aa20(c3) and 5 <= len(c3) <= 43:
                        cdr3s.append(c3)
                elif rn == 'tcr_alpha' and is_clean_aa20(s):
                    a = s
            if b and a:
                pairs.append((b, a))
            if len(pairs) >= 240 and len(cdr3s) >= 240:
                break
        calib_pairs = pairs[:200]
        check_pairs = calib_pairs[:40]
        calib_cdr3 = cdr3s[:200]
        check_cdr3 = calib_cdr3[:64]

        candidates = ['ours_v12_82688', 'tcrlang_paired', 'tcr_bert_mlm', 'esmc_600m', 'esm2_650m']
        report = {'domain': 'tcr', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'teachers': {}}
        for name in candidates:
            t = load_domain_teacher(name, device=device, bf16=True)
            if name in ('ours_v12_82688', 'tcrlang_paired'):
                u_cal = t.score_paired_tcrs(calib_pairs, stepwise_masking=False)
                s_chk = t.score_paired_tcrs(check_pairs, stepwise_masking=True)
                u_flat = [x[0] for x in u_cal] + [x[1] for x in u_cal]
                seq_flat = [p[0] for p in calib_pairs] + [p[1] for p in calib_pairs]
                u_chk_f = [x[0] for x in u_cal[:len(check_pairs)]] + [x[1] for x in u_cal[:len(check_pairs)]]
                s_chk_f = [x[0] for x in s_chk] + [x[1] for x in s_chk]
                seq_chk_f = [p[0] for p in check_pairs] + [p[1] for p in check_pairs]
                rho = _unmask_vs_stepwise_rho(u_chk_f, s_chk_f, seq_chk_f)
                st = non_wt_stats(u_flat, seq_flat)
            elif name == 'tcr_bert_mlm':
                u_cal = t.score_single_chains(calib_cdr3, stepwise_masking=False)
                s_chk = t.score_single_chains(check_cdr3, stepwise_masking=True)
                rho = _unmask_vs_stepwise_rho(u_cal[:len(check_cdr3)], s_chk, check_cdr3)
                st = non_wt_stats(u_cal, calib_cdr3)
            else:
                flat_cal = [p[0] for p in calib_pairs] + [p[1] for p in calib_pairs]
                flat_chk = [p[0] for p in check_pairs] + [p[1] for p in check_pairs]
                u_cal = t.score_single_chains(flat_cal, stepwise_masking=False)
                s_chk = t.score_single_chains(flat_chk, stepwise_masking=True)
                u_chk = u_cal[:len(check_pairs)] + u_cal[len(calib_pairs):len(calib_pairs) + len(check_pairs)]
                rho = _unmask_vs_stepwise_rho(u_chk, s_chk, flat_chk)
                st = non_wt_stats(u_cal, flat_cal)
            report['teachers'][name] = {
                'rho_unmask_mean': round(rho, 6),
                'gate1_passed': bool(rho >= 0.75),
                'mu': st['mu'],
                'sigma': st['sigma'],
            }
            print(f"[TCR] {name:16s} rho={rho:.4f} pass={rho>=0.75} mu={st['mu']:.3f} sig={st['sigma']:.3f}", flush=True)
            del t
            torch.cuda.empty_cache()

        target_mu = report['teachers']['ours_v12_82688']['mu']
        target_sigma = report['teachers']['ours_v12_82688']['sigma']
        ab_list = ['ours_v12_82688', 'esm2_650m']
        fr_w = {'ours_v12_82688': 0.25, 'esmc_600m': 0.10, 'esm2_650m': 0.05}
        cdr_w = {'ours_v12_82688': 0.25, 'esmc_600m': 0.0, 'esm2_650m': 0.0}
        if report['teachers']['tcrlang_paired']['gate1_passed']:
            ab_list.append('tcrlang_paired')
            fr_w['tcrlang_paired'] = 0.60
            cdr_w['tcrlang_paired'] = 0.50 if report['teachers']['tcr_bert_mlm']['gate1_passed'] else 0.75
        else:
            fr_w['ours_v12_82688'] = 0.60
            fr_w['esmc_600m'] = 0.25
            fr_w['esm2_650m'] = 0.15
        if report['teachers']['tcr_bert_mlm']['gate1_passed']:
            ab_list.append('tcr_bert_mlm')
            fr_w['tcr_bert_mlm'] = 0.0
            cdr_w['tcr_bert_mlm'] = 0.25
        spec = {
            'ab_teachers': ab_list,
            'general_teacher': 'esmc_600m',
            'fr_weights': fr_w,
            'cdr_weights': cdr_w,
            'ag_weights': {'esmc_600m': 1.0},
            'teacher_stats': {k: {'mu': report['teachers'][k]['mu'], 'sigma': report['teachers'][k]['sigma']}
                              for k in set(list(fr_w.keys()) + ['esmc_600m'])},
            'target_mu': target_mu,
            'target_sigma': target_sigma,
            'clip_min': -24.0,
            'clip_max': 6.0,
        }
        (out_dir / 'tcr_stage0_report.json').write_text(json.dumps(report, indent=2) + '\n')
        (out_dir / 'ensemble_spec_tcr_fullpool.json').write_text(json.dumps(spec, indent=2) + '\n')
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage0-screen', action='store_true')
    p.add_argument('--domain', choices=['nb', 'tcr'], required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.stage0_screen:
        run_stage0_screening(args.domain, args.out_dir, device=args.device)


if __name__ == '__main__':
    main()
