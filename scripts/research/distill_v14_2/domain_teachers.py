"""Domain-routed MLM & Autoregressive (AR) Teacher Wrappers for V14.2 Multi-Teacher Distillation.

Covers all V11 immune domains without gaps:
  - Ab (`ab_full`):
      MLM: `ophiuchus_ab`, `ablang2`
      AR:  `progen2_oas`, `p_iggen`, `p_iggen_dev`
  - Ab-Ag (`ab_ag`):
      MLM: `ophiuchus_ab`, `ablang2` (receptor VH/VL)
      AR:  `mage_v1` (antigen-conditioned `<Ag>[SEP]<VH>[LC]<VL>`), fallback `progen2_oas` / `p_iggen`
  - TCR full length (`tcr_full`, `tcr_pmhc_full`):
      MLM: `tcrlang_paired`, `esm2_650m`
      AR:  `progen2_base`
  - TCR-beta / short CDR3 (`tcr_short`):
      MLM: `tcr_bert_large_v2`, `bert_tcrb_02`
      AR:  `progen2_base` (and optional `pep2tcr_tcrgen` if validated in M0)
  - TCR-pMHC short CDR3 (`tcr_pmhc_short`):
      MLM: `tcr_bert_large_v2`, `bert_tcrb_02`
      AR:  `pep2tcr_tcrgen` (peptide-conditioned causal decoder for CDR3-beta), `progen2_base` (for CDR3-alpha / fallback)
  - Nb VHH / VNAR / Nb-Ag (`nb_vhh`, `nb_vnar`, `nb_ag`):
      MLM: `evonb_1`, `nanobert_large` (VHH/Nb-Ag); `esm2_650m` (VNAR)
      AR:  `mage_v1` (Nb-Ag `<Ag>[SEP]<VHH>`), `progen2_oas` (VHH), `progen2_base` (VNAR / fallback)

All teachers load 100% offline from local disk (`local_files_only=True`, no remote HF hub calls),
stay strictly frozen (`eval()`, `requires_grad_(False)`), and run in `bf16` on GPU.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import random
import sys
from typing import Sequence

from safetensors.torch import load_file as load_safetensors_file
import torch
import torch.nn.functional as F

from dllm.pipelines.immune_llada.fixed_chain.v14_2_distill import (
    AA_TO_IDX,
    AMINO_ACIDS,
    CleanRepKDTarget,
    RowDomainInfo,
    is_clean_aa20,
)
from scripts.research.ab_vesm_teachers import (
    AbLang2Teacher,
    ESM2_650M_DIR,
    ESM2SingleChainTeacher,
    NativeESMC600MTeacher,
    OPHIUCHUS_AB_CKPT,
    OphiuchusAbTeacher,
    ROOT,
    TEACHER_WEIGHTS_ROOT,
)
from scripts.research.distill_v14_2.crossdlm_target_builder import (
    ARSequenceItem,
    ARSuffixOutput,
    build_crossdlm_marginals,
)
from scripts.research.immune_vesm_domain_teachers import (
    NB_TEACHER_WEIGHTS_ROOT,
    SingleChainHFTeacher,
    TCR_TEACHER_WEIGHTS_ROOT,
    TCRLangPairedTeacher,
    load_domain_teacher,
)

# Verified local paths for all AR & domain teachers
PROGEN2_BASE_DIR = (
    ROOT
    / 'baseline_models/models--hugohrban--progen2-base/snapshots'
    / '71228cbfca5960f9fab5775f378bba3673af9f00'
)
AR_TEACHERS_20261215_ROOT = ROOT / 'model_weights/ar_teachers_20261215'
PROGEN2_OAS_DIR = AR_TEACHERS_20261215_ROOT / 'progen2-oas'
P_IGGEN_DIR = ROOT / 'model_weights/ab_ar_teachers_20261201/p-IgGen'
P_IGGEN_DEV_DIR = AR_TEACHERS_20261215_ROOT / 'p-IgGen-developable'
MAGE_V1_DIR = ROOT / 'model_weights/ab_antigen_official/MAGE_V1/model_epoch4'
PEP2TCR_TCRGEN_DIR = AR_TEACHERS_20261215_ROOT / 'Pep2Tcr-TCRGen'

# Cached offline ProGen classes loaded directly from local modeling_progen.py
_PROGEN_CLASSES_CACHE: tuple | None = None


def _load_offline_progen_classes():
    """Load ProGenConfig and ProGenForCausalLM directly from local files (zero HF hub traffic)."""
    global _PROGEN_CLASSES_CACHE
    if _PROGEN_CLASSES_CACHE is not None:
        return _PROGEN_CLASSES_CACHE
    import types

    src_dir = PROGEN2_BASE_DIR
    if not (src_dir / 'modeling_progen.py').is_file():
        src_dir = PROGEN2_OAS_DIR
    pkg_name = '_offline_progen2_pkg'
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(src_dir)]
        sys.modules[pkg_name] = pkg

    cfg_spec = importlib.util.spec_from_file_location(
        f'{pkg_name}.configuration_progen', str(src_dir / 'configuration_progen.py')
    )
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    sys.modules[f'{pkg_name}.configuration_progen'] = cfg_mod
    cfg_spec.loader.exec_module(cfg_mod)

    mdl_spec = importlib.util.spec_from_file_location(
        f'{pkg_name}.modeling_progen', str(src_dir / 'modeling_progen.py')
    )
    mdl_mod = importlib.util.module_from_spec(mdl_spec)
    sys.modules[f'{pkg_name}.modeling_progen'] = mdl_mod
    mdl_spec.loader.exec_module(mdl_mod)

    _PROGEN_CLASSES_CACHE = (cfg_mod.ProGenConfig, mdl_mod.ProGenForCausalLM)
    return _PROGEN_CLASSES_CACHE


# ---------------------------------------------------------------------------
# 1. Masked MLM Teacher Wrapper (partially masked inputs -> AA20 logits)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MaskedPairItem:
    """One pair (or single chain) with explicit masked 0-based indices for MLM scoring."""

    seq1: str | None
    mask1: list[int]
    seq2: str | None = None
    mask2: list[int] | None = None


class MaskedMLMTeacher:
    """Unified bf16 frozen MLM wrapper scoring exact partially-masked inputs over AA20."""

    def __init__(self, name: str, adapter, device: torch.device, bf16: bool = True):
        self.name = name
        self.adapter = adapter
        self.device = torch.device(device)
        self.bf16 = bf16 and self.device.type == 'cuda'
        self.temperature: float = 1.0
        if hasattr(self.adapter, 'model'):
            self.adapter.model.eval().requires_grad_(False)
            if self.bf16:
                self.adapter.model.to(device=self.device, dtype=torch.bfloat16)
            else:
                self.adapter.model.to(device=self.device)
        if hasattr(self.adapter, 'aa20_ids'):
            self.adapter.aa20_ids = self.adapter.aa20_ids.to(self.device)

    def _autocast(self):
        return torch.autocast('cuda', dtype=torch.bfloat16) if self.bf16 else nullcontext()

    @torch.no_grad()
    def score_masked(
        self,
        items: Sequence[MaskedPairItem],
        *,
        batch_size: int = 32,
    ) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
        """Score partially-masked items -> list of `(logits1 [|M1|, 20], logits2 [|M2|, 20])` in float32."""
        ad = self.adapter
        if isinstance(ad, OphiuchusAbTeacher):
            return self._score_ophiuchus(items, batch_size=batch_size)
        if isinstance(ad, AbLang2Teacher):
            return self._score_ablang2(items, batch_size=batch_size)
        if isinstance(ad, TCRLangPairedTeacher):
            return self._score_tcrlang(items, batch_size=batch_size)
        if isinstance(ad, (SingleChainHFTeacher, ESM2SingleChainTeacher, NativeESMC600MTeacher)):
            return self._score_single_chain_hf(items, batch_size=batch_size)
        raise TypeError(f'Unsupported MLM adapter for {self.name}: {type(ad)}')

    def _score_ophiuchus(self, items: Sequence[MaskedPairItem], *, batch_size: int):
        ad = self.adapter
        results: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * len(items)
        encoded = []
        for idx, it in enumerate(items):
            m1 = it.mask1 or []
            m2 = it.mask2 or []
            if not m1 and not m2:
                continue
            s1 = it.seq1 if (it.seq1 and is_clean_aa20(it.seq1)) else None
            s2 = it.seq2 if (it.seq2 and is_clean_aa20(it.seq2)) else None
            if s1 is None and s2 is None:
                continue
            if (len(s1) if s1 else 0) + (len(s2) if s2 else 0) > ad.max_residues:
                continue
            ids, cids, sl1, sl2 = ad._encode_pair(s1, s2)
            ids = list(ids)
            p1 = [sl1.start + i for i in m1] if (s1 and sl1 and m1) else []
            p2 = [sl2.start + i for i in m2] if (s2 and sl2 and m2) else []
            for p in p1:
                ids[p] = ad.mask_id
            for p in p2:
                ids[p] = ad.mask_id
            encoded.append((idx, ids, cids, p1, p2))

        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start:start + batch_size]
            max_l = max(len(x[1]) for x in chunk)
            inp = torch.full((len(chunk), max_l), ad.pad_id, dtype=torch.long, device=self.device)
            cid_t = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.device)
            for r, (_, ids, cids, _, _) in enumerate(chunk):
                inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                cid_t[r, :len(cids)] = torch.tensor(cids, dtype=torch.long, device=self.device)
            with self._autocast():
                logits = ad.model(inp, cid_t, repr_layers=[])['logits']
            aa_logits = logits.index_select(-1, ad.aa20_ids).float()
            for r, (orig_idx, _, _, p1, p2) in enumerate(chunk):
                l1 = aa_logits[r, p1] if p1 else None
                l2 = aa_logits[r, p2] if p2 else None
                results[orig_idx] = (l1, l2)
        return results

    def _score_ablang2(self, items: Sequence[MaskedPairItem], *, batch_size: int):
        ad = self.adapter
        pad_id = int(ad.tokenizer.pad_token)
        mask_id = int(ad.tokenizer.mask_token)
        results: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * len(items)
        encoded = []
        for idx, it in enumerate(items):
            m1 = it.mask1 or []
            m2 = it.mask2 or []
            if not m1 and not m2:
                continue
            s1 = it.seq1 if (it.seq1 and is_clean_aa20(it.seq1)) else None
            s2 = it.seq2 if (it.seq2 and is_clean_aa20(it.seq2)) else None
            if s1 is None and s2 is None:
                continue
            if (len(s1) if s1 else 0) + (len(s2) if s2 else 0) > ad.max_residues:
                continue
            toks, sl1, sl2 = ad._encode_pair(s1, s2)
            toks = toks.clone()
            p1 = [sl1.start + i for i in m1] if (s1 and sl1 and m1) else []
            p2 = [sl2.start + i for i in m2] if (s2 and sl2 and m2) else []
            for p in p1:
                toks[p] = mask_id
            for p in p2:
                toks[p] = mask_id
            encoded.append((idx, toks, p1, p2))

        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start:start + batch_size]
            padded = torch.nn.utils.rnn.pad_sequence(
                [x[1] for x in chunk], batch_first=True, padding_value=pad_id
            ).to(self.device)
            with self._autocast():
                logits = ad.model(padded)
            aa_logits = logits.index_select(-1, ad.aa20_ids).float()
            for r, (orig_idx, _, p1, p2) in enumerate(chunk):
                l1 = aa_logits[r, p1] if p1 else None
                l2 = aa_logits[r, p2] if p2 else None
                results[orig_idx] = (l1, l2)
        return results

    def _score_tcrlang(self, items: Sequence[MaskedPairItem], *, batch_size: int):
        ad = self.adapter
        results: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * len(items)
        encoded = []
        for idx, it in enumerate(items):
            m1 = it.mask1 or []
            m2 = it.mask2 or []
            if not m1 and not m2:
                continue
            s1 = it.seq1 if (it.seq1 and is_clean_aa20(it.seq1)) else None
            s2 = it.seq2 if (it.seq2 and is_clean_aa20(it.seq2)) else None
            if s1 is None and s2 is None:
                continue
            if (len(s1) if s1 else 0) + (len(s2) if s2 else 0) > ad.max_residues:
                continue
            ids, sl1, sl2 = ad._encode_tcr(s1, s2)
            ids = list(ids)
            p1 = [sl1.start + i for i in m1] if (s1 and sl1 and m1) else []
            p2 = [sl2.start + i for i in m2] if (s2 and sl2 and m2) else []
            for p in p1:
                ids[p] = ad.mask_id
            for p in p2:
                ids[p] = ad.mask_id
            encoded.append((idx, ids, p1, p2))

        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start:start + batch_size]
            max_l = max(len(x[1]) for x in chunk)
            inp = torch.full((len(chunk), max_l), ad.pad_id, dtype=torch.long, device=self.device)
            for r, (_, ids, _, _) in enumerate(chunk):
                inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
            with self._autocast():
                logits = ad.model(inp)
            aa_logits = logits.index_select(-1, ad.aa20_ids).float()
            for r, (orig_idx, _, p1, p2) in enumerate(chunk):
                l1 = aa_logits[r, p1] if p1 else None
                l2 = aa_logits[r, p2] if p2 else None
                results[orig_idx] = (l1, l2)
        return results

    def _score_single_chain_hf(self, items: Sequence[MaskedPairItem], *, batch_size: int):
        ad = self.adapter
        native_esmc = isinstance(ad, NativeESMC600MTeacher)
        pad_id = int(ad.tokenizer.pad_token_id)
        mask_id = int(ad.tokenizer.mask_token_id)
        spaced = bool(getattr(ad, 'spaced', False))
        flat = []
        results: list[list[torch.Tensor | None]] = [[None, None] for _ in range(len(items))]

        for idx, it in enumerate(items):
            for side, (seq, mpos) in enumerate(((it.seq1, it.mask1 or []), (it.seq2, it.mask2 or []))):
                if not seq or not mpos or not is_clean_aa20(seq) or len(seq) > ad.max_residues:
                    continue
                if native_esmc:
                    ids, _ = ad.tokenizer.encode_chain(seq)
                    ids = list(ids)
                else:
                    text = ' '.join(seq) if spaced else seq
                    ids = list(ad.tokenizer.encode(text, add_special_tokens=True))
                if len(ids) != len(seq) + 2:
                    continue
                t_pos = [1 + i for i in mpos]
                for p in t_pos:
                    ids[p] = mask_id
                flat.append((idx, side, ids, t_pos))

        for start in range(0, len(flat), batch_size):
            chunk = flat[start:start + batch_size]
            max_l = max(len(x[2]) for x in chunk)
            inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=self.device)
            attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.device)
            for r, (_, _, ids, _) in enumerate(chunk):
                inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                attn[r, :len(ids)] = 1
            with self._autocast():
                if native_esmc:
                    logits = ad.model(inp, attn.bool())
                else:
                    logits = ad.model(input_ids=inp, attention_mask=attn).logits
            aa_logits = logits.index_select(-1, ad.aa20_ids).float()
            for r, (orig_idx, side, _, t_pos) in enumerate(chunk):
                results[orig_idx][side] = aa_logits[r, t_pos]
        return [(x[0], x[1]) for x in results]

    @property
    def hidden_dim(self) -> int:
        ad = self.adapter
        if isinstance(ad, OphiuchusAbTeacher):
            return int(ad.model.embed_dim)
        if isinstance(ad, NativeESMC600MTeacher):
            return int(ad.model.norm.weight.shape[0])
        if hasattr(ad, 'model') and hasattr(ad.model, 'config') and hasattr(ad.model.config, 'hidden_size'):
            return int(ad.model.config.hidden_size)
        raise AttributeError(f'Cannot determine hidden_dim for MLM teacher {self.name} ({type(ad)})')

    @torch.no_grad()
    def extract_clean_hidden(
        self,
        items: Sequence[tuple[str | None, str | None]],
        *,
        batch_size: int = 16,
    ) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
        """Extract clean (`t=0`, unmasked) per-residue final hidden states `(h1 [L1, D], h2 [L2, D])` in float32."""
        ad = self.adapter
        if isinstance(ad, OphiuchusAbTeacher):
            return self._extract_clean_ophiuchus(items, batch_size=batch_size)
        if isinstance(ad, (SingleChainHFTeacher, ESM2SingleChainTeacher, NativeESMC600MTeacher)):
            return self._extract_clean_single_chain_hf(items, batch_size=batch_size)
        raise TypeError(f'Clean hidden extraction not supported for {self.name}: {type(ad)}')

    def _extract_clean_ophiuchus(
        self,
        items: Sequence[tuple[str | None, str | None]],
        *,
        batch_size: int = 16,
    ) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
        ad = self.adapter
        last_layer = int(ad.model.num_layers)
        results: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * len(items)
        encoded = []
        for idx, (seq1, seq2) in enumerate(items):
            s1 = seq1 if (seq1 and is_clean_aa20(seq1)) else None
            s2 = seq2 if (seq2 and is_clean_aa20(seq2)) else None
            if s1 is None and s2 is None:
                continue
            if (len(s1) if s1 else 0) + (len(s2) if s2 else 0) > ad.max_residues:
                continue
            ids, cids, sl1, sl2 = ad._encode_pair(s1, s2)
            encoded.append((idx, list(ids), list(cids), sl1, sl2))

        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start:start + batch_size]
            max_l = max(len(x[1]) for x in chunk)
            inp = torch.full((len(chunk), max_l), ad.pad_id, dtype=torch.long, device=self.device)
            cid_t = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.device)
            for r, (_, ids, cids, _, _) in enumerate(chunk):
                inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                cid_t[r, :len(cids)] = torch.tensor(cids, dtype=torch.long, device=self.device)
            with self._autocast():
                reps = ad.model(inp, cid_t, repr_layers=[last_layer])['representations'][last_layer]
            reps = reps.float()
            for r, (orig_idx, _, _, sl1, sl2) in enumerate(chunk):
                h1 = reps[r, sl1].detach() if sl1 is not None else None
                h2 = reps[r, sl2].detach() if sl2 is not None else None
                results[orig_idx] = (h1, h2)
        return results

    def _extract_clean_single_chain_hf(
        self,
        items: Sequence[tuple[str | None, str | None]],
        *,
        batch_size: int = 16,
    ) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
        ad = self.adapter
        native_esmc = isinstance(ad, NativeESMC600MTeacher)
        pad_id = int(ad.tokenizer.pad_token_id)
        spaced = bool(getattr(ad, 'spaced', False))
        flat = []
        results: list[list[torch.Tensor | None]] = [[None, None] for _ in range(len(items))]

        for idx, (seq1, seq2) in enumerate(items):
            for side, seq in enumerate((seq1, seq2)):
                if not seq or not is_clean_aa20(seq) or len(seq) > ad.max_residues:
                    continue
                if native_esmc:
                    ids, _ = ad.tokenizer.encode_chain(seq)
                    ids = list(ids)
                else:
                    text = ' '.join(seq) if spaced else seq
                    ids = list(ad.tokenizer.encode(text, add_special_tokens=True))
                if len(ids) != len(seq) + 2:
                    continue
                flat.append((idx, side, ids, len(seq)))

        for start in range(0, len(flat), batch_size):
            chunk = flat[start:start + batch_size]
            max_l = max(len(x[2]) for x in chunk)
            inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=self.device)
            attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.device)
            for r, (_, _, ids, _) in enumerate(chunk):
                inp[r, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                attn[r, :len(ids)] = 1
            with self._autocast():
                if native_esmc:
                    valid = attn.bool()
                    x = ad.model.embed(inp)
                    for blk in ad.model.blocks:
                        x = blk(x, valid)
                    reps = ad.model.norm(x)
                else:
                    out = ad.model(input_ids=inp, attention_mask=attn, output_hidden_states=True)
                    reps = out.hidden_states[-1]
            reps = reps.float()
            for r, (orig_idx, side, _, seq_len) in enumerate(chunk):
                results[orig_idx][side] = reps[r, 1:1 + seq_len].detach()
        return [(x[0], x[1]) for x in results]


# ---------------------------------------------------------------------------
# 2. Autoregressive (AR) Teachers for CrossDLM (1-fwd + 1-input-emb-bwd)
# ---------------------------------------------------------------------------


class ProGen2ARTeacher:
    """Offline ProGen2 / ProGen2-OAS / MAGE_V1 causal AR teacher with exact Taylor suffix grad."""

    def __init__(
        self,
        name: str,
        model_dir: str | Path,
        device: str | torch.device = 'cuda',
        *,
        bf16: bool = True,
        mode: str = 'progen2',  # 'progen2' ('1'+seq+'2') or 'mage' (<|bos|>+ag+[SEP]+vh+[LC]+vl+<|eos|>)
        batch_size: int = 16,
    ):
        from tokenizers import Tokenizer

        self.name = name
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.bf16 = bf16 and self.device.type == 'cuda'
        self.mode = mode
        self.batch_size = batch_size
        self.temperature: float = 1.0

        ProGenConfig, ProGenForCausalLM = _load_offline_progen_classes()
        raw_cfg = json.loads((self.model_dir / 'config.json').read_text())
        raw_cfg.pop('auto_map', None)
        if 'n_embd' in raw_cfg and 'embed_dim' not in raw_cfg:
            raw_cfg['embed_dim'] = raw_cfg['n_embd']
        if 'vocab_size' in raw_cfg and 'vocab_size_emb' not in raw_cfg:
            raw_cfg['vocab_size_emb'] = raw_cfg['vocab_size']
            raw_cfg['vocab_size_lm_head'] = raw_cfg['vocab_size']
        config = ProGenConfig(**raw_cfg)
        model = ProGenForCausalLM(config)

        st_path = self.model_dir / 'model.safetensors'
        bin_path = self.model_dir / 'pytorch_model.bin'
        if st_path.is_file():
            sd = load_safetensors_file(str(st_path))
        elif bin_path.is_file():
            sd = torch.load(str(bin_path), map_location='cpu', weights_only=False)
        else:
            raise FileNotFoundError(f'No weights found in {self.model_dir}')
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # ProGen attention causal bias is non-persistent buffer; verify zero weight keys missing
        real_missing = [k for k in missing if not k.endswith('.attn.bias') and not k.endswith('.attn.masked_bias')]
        real_unexpected = [k for k in unexpected if not k.endswith('.attn.bias') and not k.endswith('.attn.masked_bias')]
        if real_missing:
            raise RuntimeError(f'{name} missing weight keys: {real_missing[:10]}')
        if real_unexpected:
            raise RuntimeError(f'{name} unexpected weight keys: {real_unexpected[:10]}')

        self.dtype = torch.bfloat16 if self.bf16 else torch.float32
        self.model = model.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        # Patch instance ProGenAttention._attn to use O(T) Flash/SDPA instead of O(T^2) fp32 matmul.
        # Valid right-padded causal queries (q < L_b) only attend to keys k <= q < L_b (never right-pad),
        # so `is_causal=True` is exact on all valid positions and cuts activation VRAM by ~40x.
        import types
        for blk in self.model.transformer.h:
            def _sdpa_attn(attn_self, query, key, value, attention_mask=None, head_mask=None):
                if head_mask is not None or query.size(-2) != key.size(-2):
                    return type(attn_self)._attn(attn_self, query, key, value, attention_mask, head_mask)
                out = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=True
                )
                return out, None
            blk.attn._attn = types.MethodType(_sdpa_attn, blk.attn)

        cfg_max_pos = int(getattr(config, 'n_positions', 1024))
        # MAGE_V1 tokenizer truncates at 1024; cap at 1024 for speed and memory safety
        self.max_positions = min(cfg_max_pos, 1024)

        tok = Tokenizer.from_file(str(self.model_dir / 'tokenizer.json'))
        self.vocab = dict(tok.get_vocab())
        self.pad_id = int(self.vocab.get('<|pad|>', 0))
        self.aa_tok_map = {aa: int(self.vocab[aa]) for aa in AMINO_ACIDS}
        self.aa20_ids = torch.tensor(
            [self.aa_tok_map[aa] for aa in AMINO_ACIDS], device=self.device, dtype=torch.long
        )
        if mode == 'mage':
            self.bos_id = int(self.vocab['<|bos|>'])
            self.eos_id = int(self.vocab['<|eos|>'])
            self.sep_id = int(self.vocab['[SEP]'])
            self.lc_id = int(self.vocab['[LC]'])
        else:
            self.bos_id = int(self.vocab['1'])
            self.eos_id = int(self.vocab['2'])
            self.sep_id = None
            self.lc_id = None

    def _encode_item(self, item: ARSequenceItem) -> tuple[list[int], int, list[int], list[int]] | None:
        """Return `(token_ids, target_start_idx, query_token_positions, cur_aa_indices)`."""
        t1 = item.target_seq
        if not t1 or not is_clean_aa20(t1):
            return None
        t2 = item.secondary_seq
        if t2 is not None and not is_clean_aa20(t2):
            return None

        if self.mode == 'mage':
            ag = item.context_prefix or ''
            # Keep clean AA20 characters from antigen; truncate if needed to stay within max_positions
            ag_clean = ''.join(c for c in ag if c in self.aa_tok_map)
            fixed_overhead = 3 + len(t1) + ((1 + len(t2)) if t2 else 0)  # bos, [SEP], eos, ([LC])
            max_ag = self.max_positions - fixed_overhead
            if max_ag < 0:
                return None
            if len(ag_clean) > max_ag:
                ag_clean = ag_clean[:max_ag]
            ids = [self.bos_id] + [self.aa_tok_map[c] for c in ag_clean] + [self.sep_id]
            target_start = len(ids)
            p1_start = len(ids)
            ids.extend(self.aa_tok_map[c] for c in t1)
            q_pos = [p1_start + i for i in item.masked_positions]
            cur_aa = [AA_TO_IDX[t1[i]] for i in item.masked_positions]
            if t2:
                ids.append(self.lc_id)
                p2_start = len(ids)
                ids.extend(self.aa_tok_map[c] for c in t2)
                for i in (item.secondary_masked_positions or []):
                    q_pos.append(p2_start + i)
                    cur_aa.append(AA_TO_IDX[t2[i]])
            ids.append(self.eos_id)
            return ids, target_start, q_pos, cur_aa
        else:
            # Standard ProGen2 / ProGen2-OAS: '1' + target (+ optional secondary) + '2'
            total_len = 2 + len(t1) + (len(t2) if t2 else 0)
            if total_len > self.max_positions:
                return None
            ids = [self.bos_id]
            target_start = len(ids)
            p1_start = len(ids)
            ids.extend(self.aa_tok_map[c] for c in t1)
            q_pos = [p1_start + i for i in item.masked_positions]
            cur_aa = [AA_TO_IDX[t1[i]] for i in item.masked_positions]
            if t2:
                p2_start = len(ids)
                ids.extend(self.aa_tok_map[c] for c in t2)
                for i in (item.secondary_masked_positions or []):
                    q_pos.append(p2_start + i)
                    cur_aa.append(AA_TO_IDX[t2[i]])
            ids.append(self.eos_id)
            return ids, target_start, q_pos, cur_aa

    def _run_chunk(
        self,
        chunk: list[tuple[int, list[int], int, list[int], list[int]]],
        *,
        need_suffix_grad: bool,
    ) -> list[tuple[int, ARSuffixOutput]]:
        bsz = len(chunk)
        max_l = max(len(x[1]) for x in chunk)
        inp = torch.full((bsz, max_l), self.pad_id, dtype=torch.long, device=self.device)
        attn = torch.zeros((bsz, max_l), dtype=torch.long, device=self.device)
        target_mask = torch.zeros((bsz, max_l - 1), dtype=torch.bool, device=self.device)

        for r, (_, ids, tgt_start, _, _) in enumerate(chunk):
            L = len(ids)
            inp[r, :L] = torch.tensor(ids, dtype=torch.long, device=self.device)
            attn[r, :L] = 1
            # logits at q predict ids[q+1]; sum over q+1 in [tgt_start, L-1] => q in [tgt_start-1, L-2]
            target_mask[r, max(0, tgt_start - 1): L - 1] = True

        wte = self.model.transformer.wte
        ctx = torch.enable_grad() if need_suffix_grad else torch.no_grad()
        with ctx:
            emb = wte(inp).detach()
            if need_suffix_grad:
                emb = emb.requires_grad_(True)
            with (torch.autocast('cuda', dtype=torch.bfloat16) if self.bf16 else nullcontext()):
                logits = self.model(inputs_embeds=emb, attention_mask=attn, use_cache=False).logits
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)  # [B, L-1, V]
            next_ids = inp[:, 1:]  # [B, L-1]
            tok_lp = log_probs.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
            seq_logp = (tok_lp * target_mask.float()).sum(dim=-1)  # [B]

            grad_emb = None
            if need_suffix_grad:
                grad_emb = torch.autograd.grad(
                    seq_logp.sum(), emb, create_graph=False, retain_graph=False
                )[0].float()

        aa20_emb = wte.weight.index_select(0, self.aa20_ids).detach().float()  # [20, d]
        out_list: list[tuple[int, ARSuffixOutput]] = []
        for r, (orig_idx, ids, _, q_pos, cur_aa) in enumerate(chunk):
            if not q_pos:
                empty_lp = torch.zeros((0, 20), dtype=torch.float32, device=self.device)
                out_list.append((orig_idx, ARSuffixOutput(
                    seq_logp=seq_logp[r].detach(),
                    causal_aa20_logp=empty_lp,
                    cur_aa20_idx=torch.zeros((0,), dtype=torch.long, device=self.device),
                    suffix_dot=empty_lp,
                )))
                continue
            q_pred = torch.tensor([p - 1 for p in q_pos], dtype=torch.long, device=self.device)
            causal_aa = log_probs[r, q_pred].index_select(-1, self.aa20_ids).detach()  # [M, 20]
            cur_t = torch.tensor(cur_aa, dtype=torch.long, device=self.device)
            if need_suffix_grad and grad_emb is not None:
                q_inp = torch.tensor(q_pos, dtype=torch.long, device=self.device)
                g_i = grad_emb[r, q_inp]  # [M, d]
                e_cur = aa20_emb.index_select(0, cur_t)  # [M, d]
                # g_i^T (e_v - e_cur) = g_i @ aa20_emb^T - (g_i * e_cur).sum(-1, keepdim=True)
                sfx = (g_i @ aa20_emb.t()) - (g_i * e_cur).sum(dim=-1, keepdim=True)
            else:
                sfx = torch.zeros_like(causal_aa)
            out_list.append((orig_idx, ARSuffixOutput(
                seq_logp=seq_logp[r].detach(),
                causal_aa20_logp=causal_aa,
                cur_aa20_idx=cur_t,
                suffix_dot=sfx.detach(),
            )))
        return out_list

    def score_batch_with_suffix_grad(
        self,
        items: Sequence[ARSequenceItem],
        *,
        need_suffix_grad: bool = True,
    ) -> list[ARSuffixOutput | None]:
        results: list[ARSuffixOutput | None] = [None] * len(items)
        encoded = []
        for idx, it in enumerate(items):
            enc = self._encode_item(it)
            if enc is not None:
                encoded.append((idx, *enc))
        # Sort by sequence length to minimize padding waste
        encoded.sort(key=lambda x: len(x[1]))
        for start in range(0, len(encoded), self.batch_size):
            chunk = encoded[start:start + self.batch_size]
            for orig_idx, out in self._run_chunk(chunk, need_suffix_grad=need_suffix_grad):
                results[orig_idx] = out
        return results

    @torch.no_grad()
    def score_exact_sequence_logps(self, items: Sequence[ARSequenceItem]) -> list[float | None]:
        outs = self.score_batch_with_suffix_grad(items, need_suffix_grad=False)
        return [float(o.seq_logp.item()) if o is not None else None for o in outs]


class HFGPTNeoXARTeacher:
    """Offline HF AutoModelForCausalLM AR teacher (p-IgGen, p-IgGen-developable) with Taylor suffix grad."""

    def __init__(
        self,
        name: str,
        model_dir: str | Path,
        device: str | torch.device = 'cuda',
        *,
        bf16: bool = True,
        batch_size: int = 32,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.bf16 = bf16 and self.device.type == 'cuda'
        self.batch_size = batch_size
        self.temperature: float = 1.0

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.dtype = torch.bfloat16 if self.bf16 else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir), local_files_only=True, dtype=self.dtype
        ).to(self.device).eval().requires_grad_(False)
        self.max_positions = int(getattr(self.model.config, 'max_position_embeddings', 400))

        vocab = self.tokenizer.get_vocab()
        self.aa_tok_map = {aa: int(vocab[aa]) for aa in AMINO_ACIDS}
        self.aa20_ids = torch.tensor(
            [self.aa_tok_map[aa] for aa in AMINO_ACIDS], device=self.device, dtype=torch.long
        )
        self.pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0)
        if '1' in vocab and '2' in vocab:
            self.bos_id = int(vocab['1'])
            self.eos_id = int(vocab['2'])
        else:
            self.bos_id = int(self.tokenizer.bos_token_id or 1)
            self.eos_id = int(self.tokenizer.eos_token_id or 2)

    def _encode_item(self, item: ARSequenceItem):
        t1 = item.target_seq
        if not t1 or not is_clean_aa20(t1):
            return None
        t2 = item.secondary_seq
        if t2 is not None and not is_clean_aa20(t2):
            return None
        total_len = 2 + len(t1) + (len(t2) if t2 else 0)
        if total_len > self.max_positions:
            return None
        ids = [self.bos_id]
        target_start = 1
        p1_start = 1
        ids.extend(self.aa_tok_map[c] for c in t1)
        q_pos = [p1_start + i for i in item.masked_positions]
        cur_aa = [AA_TO_IDX[t1[i]] for i in item.masked_positions]
        if t2:
            p2_start = len(ids)
            ids.extend(self.aa_tok_map[c] for c in t2)
            for i in (item.secondary_masked_positions or []):
                q_pos.append(p2_start + i)
                cur_aa.append(AA_TO_IDX[t2[i]])
        ids.append(self.eos_id)
        return ids, target_start, q_pos, cur_aa

    def _run_chunk(self, chunk, *, need_suffix_grad: bool):
        bsz = len(chunk)
        max_l = max(len(x[1]) for x in chunk)
        inp = torch.full((bsz, max_l), self.pad_id, dtype=torch.long, device=self.device)
        attn = torch.zeros((bsz, max_l), dtype=torch.long, device=self.device)
        target_mask = torch.zeros((bsz, max_l - 1), dtype=torch.bool, device=self.device)
        for r, (_, ids, tgt_start, _, _) in enumerate(chunk):
            L = len(ids)
            inp[r, :L] = torch.tensor(ids, dtype=torch.long, device=self.device)
            attn[r, :L] = 1
            target_mask[r, max(0, tgt_start - 1): L - 1] = True

        emb_layer = self.model.get_input_embeddings()
        ctx = torch.enable_grad() if need_suffix_grad else torch.no_grad()
        with ctx:
            emb = emb_layer(inp).detach()
            if need_suffix_grad:
                emb = emb.requires_grad_(True)
            with (torch.autocast('cuda', dtype=torch.bfloat16) if self.bf16 else nullcontext()):
                logits = self.model(inputs_embeds=emb, attention_mask=attn, use_cache=False).logits
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            next_ids = inp[:, 1:]
            tok_lp = log_probs.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
            seq_logp = (tok_lp * target_mask.float()).sum(dim=-1)
            grad_emb = None
            if need_suffix_grad:
                grad_emb = torch.autograd.grad(
                    seq_logp.sum(), emb, create_graph=False, retain_graph=False
                )[0].float()

        aa20_emb = emb_layer.weight.index_select(0, self.aa20_ids).detach().float()
        out_list = []
        for r, (orig_idx, _, _, q_pos, cur_aa) in enumerate(chunk):
            if not q_pos:
                empty_lp = torch.zeros((0, 20), dtype=torch.float32, device=self.device)
                out_list.append((orig_idx, ARSuffixOutput(
                    seq_logp=seq_logp[r].detach(),
                    causal_aa20_logp=empty_lp,
                    cur_aa20_idx=torch.zeros((0,), dtype=torch.long, device=self.device),
                    suffix_dot=empty_lp,
                )))
                continue
            q_pred = torch.tensor([p - 1 for p in q_pos], dtype=torch.long, device=self.device)
            causal_aa = log_probs[r, q_pred].index_select(-1, self.aa20_ids).detach()
            cur_t = torch.tensor(cur_aa, dtype=torch.long, device=self.device)
            if need_suffix_grad and grad_emb is not None:
                q_inp = torch.tensor(q_pos, dtype=torch.long, device=self.device)
                g_i = grad_emb[r, q_inp]
                e_cur = aa20_emb.index_select(0, cur_t)
                sfx = (g_i @ aa20_emb.t()) - (g_i * e_cur).sum(dim=-1, keepdim=True)
            else:
                sfx = torch.zeros_like(causal_aa)
            out_list.append((orig_idx, ARSuffixOutput(
                seq_logp=seq_logp[r].detach(),
                causal_aa20_logp=causal_aa,
                cur_aa20_idx=cur_t,
                suffix_dot=sfx.detach(),
            )))
        return out_list

    def score_batch_with_suffix_grad(
        self, items: Sequence[ARSequenceItem], *, need_suffix_grad: bool = True
    ) -> list[ARSuffixOutput | None]:
        results: list[ARSuffixOutput | None] = [None] * len(items)
        encoded = []
        for idx, it in enumerate(items):
            enc = self._encode_item(it)
            if enc is not None:
                encoded.append((idx, *enc))
        encoded.sort(key=lambda x: len(x[1]))
        for start in range(0, len(encoded), self.batch_size):
            chunk = encoded[start:start + self.batch_size]
            for orig_idx, out in self._run_chunk(chunk, need_suffix_grad=need_suffix_grad):
                results[orig_idx] = out
        return results

    @torch.no_grad()
    def score_exact_sequence_logps(self, items: Sequence[ARSequenceItem]) -> list[float | None]:
        outs = self.score_batch_with_suffix_grad(items, need_suffix_grad=False)
        return [float(o.seq_logp.item()) if o is not None else None for o in outs]


class Pep2TcrARTeacher:
    """Peptide-conditioned EncoderDecoder causal AR teacher (`keiwoo/Pep2Tcr-TCRGen`) for TCR-pMHC CDR3-beta."""

    def __init__(
        self,
        name: str = 'pep2tcr_tcrgen',
        model_dir: str | Path = PEP2TCR_TCRGEN_DIR,
        device: str | torch.device = 'cuda',
        *,
        bf16: bool = True,
        batch_size: int = 32,
    ):
        from transformers import AutoTokenizer, EncoderDecoderModel

        self.name = name
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.bf16 = bf16 and self.device.type == 'cuda'
        self.batch_size = batch_size
        self.temperature: float = 1.0

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir), local_files_only=True, do_lower_case=False
        )
        self.dtype = torch.bfloat16 if self.bf16 else torch.float32
        self.model = EncoderDecoderModel.from_pretrained(
            str(self.model_dir), local_files_only=True, dtype=self.dtype
        ).to(self.device).eval().requires_grad_(False)

        vocab = self.tokenizer.get_vocab()
        self.aa_tok_map = {aa: int(vocab[aa]) for aa in AMINO_ACIDS}
        self.aa20_ids = torch.tensor(
            [self.aa_tok_map[aa] for aa in AMINO_ACIDS], device=self.device, dtype=torch.long
        )
        self.pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0)
        self.cls_id = int(self.tokenizer.cls_token_id if self.tokenizer.cls_token_id is not None else 2)
        self.sep_id = int(self.tokenizer.sep_token_id if self.tokenizer.sep_token_id is not None else 3)
        self.dec_start_id = int(getattr(self.model.config, 'decoder_start_token_id', self.cls_id))
        gen_eos = getattr(getattr(self.model, 'generation_config', None), 'eos_token_id', None)
        self.dec_eos_id = int(gen_eos if gen_eos is not None else self.sep_id)
        # RoBERTa offsets position_ids by pad_token_id + 1 (max_pos=64 -> safe max ~58)
        self.max_enc_len = int(getattr(self.model.config.encoder, 'max_position_embeddings', 64)) - 6
        self.max_dec_len = int(getattr(self.model.config.decoder, 'max_position_embeddings', 64)) - 6

    def _encode_item(self, item: ARSequenceItem):
        pep = item.context_prefix or ''
        tcr = item.target_seq
        if not tcr or not is_clean_aa20(tcr) or len(tcr) > self.max_dec_len:
            return None
        pep_clean = ''.join(c for c in pep if c in self.aa_tok_map)[:self.max_enc_len]
        enc_ids = [self.cls_id] + [self.aa_tok_map[c] for c in pep_clean] + [self.sep_id]
        dec_ids = [self.dec_start_id] + [self.aa_tok_map[c] for c in tcr] + [self.dec_eos_id]
        q_pos = [1 + i for i in item.masked_positions]
        cur_aa = [AA_TO_IDX[tcr[i]] for i in item.masked_positions]
        return enc_ids, dec_ids, q_pos, cur_aa

    def _run_chunk(self, chunk, *, need_suffix_grad: bool):
        from transformers.modeling_outputs import BaseModelOutput

        bsz = len(chunk)
        max_e = max(len(x[1]) for x in chunk)
        max_d = max(len(x[2]) for x in chunk)
        enc_inp = torch.full((bsz, max_e), self.pad_id, dtype=torch.long, device=self.device)
        enc_attn = torch.zeros((bsz, max_e), dtype=torch.long, device=self.device)
        dec_inp = torch.full((bsz, max_d), self.pad_id, dtype=torch.long, device=self.device)
        dec_attn = torch.zeros((bsz, max_d), dtype=torch.long, device=self.device)
        target_mask = torch.zeros((bsz, max_d - 1), dtype=torch.bool, device=self.device)

        for r, (_, e_ids, d_ids, _, _) in enumerate(chunk):
            enc_inp[r, :len(e_ids)] = torch.tensor(e_ids, dtype=torch.long, device=self.device)
            enc_attn[r, :len(e_ids)] = 1
            dec_inp[r, :len(d_ids)] = torch.tensor(d_ids, dtype=torch.long, device=self.device)
            dec_attn[r, :len(d_ids)] = 1
            target_mask[r, :len(d_ids) - 1] = True

        # Encoder runs strictly under no_grad (conditioning peptide is fixed)
        with torch.no_grad():
            with (torch.autocast('cuda', dtype=torch.bfloat16) if self.bf16 else nullcontext()):
                enc_out = self.model.encoder(input_ids=enc_inp, attention_mask=enc_attn, return_dict=True)
            enc_hidden = enc_out.last_hidden_state.detach()

        dec_emb_layer = self.model.decoder.get_input_embeddings()
        ctx = torch.enable_grad() if need_suffix_grad else torch.no_grad()
        with ctx:
            dec_emb = dec_emb_layer(dec_inp).detach()
            if need_suffix_grad:
                dec_emb = dec_emb.requires_grad_(True)
            with (torch.autocast('cuda', dtype=torch.bfloat16) if self.bf16 else nullcontext()):
                out = self.model(
                    encoder_outputs=BaseModelOutput(last_hidden_state=enc_hidden),
                    attention_mask=enc_attn,
                    decoder_inputs_embeds=dec_emb,
                    decoder_attention_mask=dec_attn,
                    use_cache=False,
                    return_dict=True,
                )
                logits = out.logits
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            next_ids = dec_inp[:, 1:]
            tok_lp = log_probs.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
            seq_logp = (tok_lp * target_mask.float()).sum(dim=-1)
            grad_emb = None
            if need_suffix_grad:
                grad_emb = torch.autograd.grad(
                    seq_logp.sum(), dec_emb, create_graph=False, retain_graph=False
                )[0].float()

        aa20_emb = dec_emb_layer.weight.index_select(0, self.aa20_ids).detach().float()
        out_list = []
        for r, (orig_idx, _, _, q_pos, cur_aa) in enumerate(chunk):
            if not q_pos:
                empty_lp = torch.zeros((0, 20), dtype=torch.float32, device=self.device)
                out_list.append((orig_idx, ARSuffixOutput(
                    seq_logp=seq_logp[r].detach(),
                    causal_aa20_logp=empty_lp,
                    cur_aa20_idx=torch.zeros((0,), dtype=torch.long, device=self.device),
                    suffix_dot=empty_lp,
                )))
                continue
            q_pred = torch.tensor([p - 1 for p in q_pos], dtype=torch.long, device=self.device)
            causal_aa = log_probs[r, q_pred].index_select(-1, self.aa20_ids).detach()
            cur_t = torch.tensor(cur_aa, dtype=torch.long, device=self.device)
            if need_suffix_grad and grad_emb is not None:
                q_inp = torch.tensor(q_pos, dtype=torch.long, device=self.device)
                g_i = grad_emb[r, q_inp]
                e_cur = aa20_emb.index_select(0, cur_t)
                sfx = (g_i @ aa20_emb.t()) - (g_i * e_cur).sum(dim=-1, keepdim=True)
            else:
                sfx = torch.zeros_like(causal_aa)
            out_list.append((orig_idx, ARSuffixOutput(
                seq_logp=seq_logp[r].detach(),
                causal_aa20_logp=causal_aa,
                cur_aa20_idx=cur_t,
                suffix_dot=sfx.detach(),
            )))
        return out_list

    def score_batch_with_suffix_grad(
        self, items: Sequence[ARSequenceItem], *, need_suffix_grad: bool = True
    ) -> list[ARSuffixOutput | None]:
        results: list[ARSuffixOutput | None] = [None] * len(items)
        encoded = []
        for idx, it in enumerate(items):
            enc = self._encode_item(it)
            if enc is not None:
                encoded.append((idx, *enc))
        encoded.sort(key=lambda x: len(x[2]))
        for start in range(0, len(encoded), self.batch_size):
            chunk = encoded[start:start + self.batch_size]
            for orig_idx, out in self._run_chunk(chunk, need_suffix_grad=need_suffix_grad):
                results[orig_idx] = out
        return results

    @torch.no_grad()
    def score_exact_sequence_logps(self, items: Sequence[ARSequenceItem]) -> list[float | None]:
        outs = self.score_batch_with_suffix_grad(items, need_suffix_grad=False)
        return [float(o.seq_logp.item()) if o is not None else None for o in outs]


# ---------------------------------------------------------------------------
# 3. Teacher Factory & Multi-Domain Distillation Router
# ---------------------------------------------------------------------------


def load_mlm_teacher(name: str, device: torch.device, bf16: bool = True) -> MaskedMLMTeacher:
    if name == 'ophiuchus_ab':
        ad = OphiuchusAbTeacher(OPHIUCHUS_AB_CKPT, device=device, bf16=bf16)
    elif name == 'ablang2':
        ad = AbLang2Teacher(TEACHER_WEIGHTS_ROOT / 'ablang2_pkg', device=device, bf16=bf16)
    elif name == 'tcrlang_paired':
        ad = TCRLangPairedTeacher(
            TCR_TEACHER_WEIGHTS_ROOT / 'tcrlang-hf',
            TEACHER_WEIGHTS_ROOT / 'ablang2_pkg',
            device=device,
            bf16=bf16,
        )
    elif name == 'decodertcr_600m':
        ad = load_domain_teacher('decodertcr_600m', device=device, bf16=bf16)
    elif name == 'decodertcr_650m':
        ad = load_domain_teacher('decodertcr_650m', device=device, bf16=bf16)
    elif name == 'sccvc':
        ad = SingleChainHFTeacher(
            TCR_TEACHER_WEIGHTS_ROOT / 'scCVC',
            'sccvc',
            spaced=True,
            max_residues=60,
            device=device,
            bf16=bf16,
        )
    elif name == 'tcr_bert_mlm':
        ad = SingleChainHFTeacher(
            TCR_TEACHER_WEIGHTS_ROOT / 'tcr-bert-mlm-only',
            'tcr_bert_mlm',
            spaced=True,
            max_residues=43,
            device=device,
            bf16=bf16,
        )
    elif name == 'bert_tcrb_02':
        ad = SingleChainHFTeacher(
            TCR_TEACHER_WEIGHTS_ROOT / 'BERT_TCRB_standard_0.2',
            'bert_tcrb_02',
            spaced=True,
            max_residues=60,
            device=device,
            bf16=bf16,
        )
    elif name == 'evonb_1':
        ad = SingleChainHFTeacher(
            NB_TEACHER_WEIGHTS_ROOT / 'EvoNB_1',
            'evonb_1',
            spaced=False,
            device=device,
            bf16=bf16,
        )
    elif name == 'nanobert_large':
        ad = SingleChainHFTeacher(
            NB_TEACHER_WEIGHTS_ROOT / 'nanoBERT_large',
            'nanobert_large',
            spaced=False,
            device=device,
            bf16=bf16,
        )
    elif name == 'esm2_650m':
        ad = ESM2SingleChainTeacher(ESM2_650M_DIR, device=device, bf16=bf16)
    else:
        raise ValueError(f'Unknown MLM teacher name: {name}')
    return MaskedMLMTeacher(name, ad, device=device, bf16=bf16)


def load_ar_teacher(name: str, device: torch.device, bf16: bool = True):
    if name == 'progen2_base':
        return ProGen2ARTeacher(name, PROGEN2_BASE_DIR, device=device, bf16=bf16, mode='progen2', batch_size=8)
    if name == 'progen2_oas':
        return ProGen2ARTeacher(name, PROGEN2_OAS_DIR, device=device, bf16=bf16, mode='progen2', batch_size=8)
    if name == 'mage_v1':
        return ProGen2ARTeacher(name, MAGE_V1_DIR, device=device, bf16=bf16, mode='mage', batch_size=4)
    if name == 'p_iggen':
        return HFGPTNeoXARTeacher(name, P_IGGEN_DIR, device=device, bf16=bf16, batch_size=32)
    if name == 'p_iggen_dev':
        return HFGPTNeoXARTeacher(name, P_IGGEN_DEV_DIR, device=device, bf16=bf16, batch_size=32)
    if name == 'pep2tcr_tcrgen':
        return Pep2TcrARTeacher(name, PEP2TCR_TCRGEN_DIR, device=device, bf16=bf16, batch_size=32)
    raise ValueError(f'Unknown AR teacher name: {name}')


DEFAULT_MLM_POOL = {
    'ab_full': ('ophiuchus_ab', 'ablang2'),
    'ab_ag': ('ophiuchus_ab', 'ablang2'),
    'tcr_full': ('decodertcr_600m', 'decodertcr_650m'),
    'tcr_pmhc_full': ('decodertcr_600m', 'decodertcr_650m'),
    'tcr_short': ('sccvc', 'tcr_bert_mlm', 'bert_tcrb_02'),
    'tcr_pmhc_short': ('sccvc', 'tcr_bert_mlm', 'bert_tcrb_02'),
    'nb_vhh': ('evonb_1', 'nanobert_large'),
    'nb_ag': ('evonb_1', 'nanobert_large'),
    'nb_vnar': ('esm2_650m',),
}

DEFAULT_AR_POOL = {
    'ab_full': ('progen2_oas', 'p_iggen', 'p_iggen_dev'),
    'ab_ag': ('mage_v1', 'progen2_oas'),
    'tcr_full': ('progen2_base',),
    'tcr_pmhc_full': ('progen2_base',),
    'tcr_short': ('pep2tcr_tcrgen', 'progen2_base'),
    'tcr_pmhc_short': ('pep2tcr_tcrgen', 'progen2_base'),
    'nb_vhh': ('progen2_oas', 'progen2_base'),
    'nb_ag': ('progen2_oas', 'progen2_base'),
    'nb_vnar': ('progen2_base',),
}

# M4 refined pools: boost Ophiuchus-Ab (Titer 0.359) & p-IgGen-dev (clinical developability),
# and inject ESM2-650M physical stability prior directly into Nanobody VHH/Nb-Ag.
M4_MLM_POOL = {
    'ab_full': ('ophiuchus_ab', 'ophiuchus_ab', 'ablang2'),
    'ab_ag': ('ophiuchus_ab', 'ophiuchus_ab', 'ablang2'),
    'tcr_full': ('decodertcr_600m', 'decodertcr_650m'),
    'tcr_pmhc_full': ('decodertcr_600m', 'decodertcr_650m'),
    'tcr_short': ('sccvc', 'tcr_bert_mlm', 'bert_tcrb_02'),
    'tcr_pmhc_short': ('sccvc', 'tcr_bert_mlm', 'bert_tcrb_02'),
    'nb_vhh': ('esm2_650m', 'evonb_1', 'nanobert_large'),
    'nb_ag': ('esm2_650m', 'evonb_1', 'nanobert_large'),
    'nb_vnar': ('esm2_650m',),
}

M4_AR_POOL = {
    'ab_full': ('p_iggen_dev', 'p_iggen_dev', 'p_iggen', 'progen2_oas'),
    'ab_ag': ('mage_v1', 'p_iggen_dev', 'progen2_oas'),
    'tcr_full': ('progen2_base',),
    'tcr_pmhc_full': ('progen2_base',),
    'tcr_short': ('pep2tcr_tcrgen', 'progen2_base'),
    'tcr_pmhc_short': ('pep2tcr_tcrgen', 'progen2_base'),
    'nb_vhh': ('progen2_oas', 'progen2_base'),
    'nb_ag': ('progen2_oas', 'progen2_base'),
    'nb_vnar': ('progen2_base',),
}

# M4 Clean-View AM-RADIO RepKD pool (reuses already-loaded frozen MLM teachers, 0 extra weights):
#   - Ab / Ab-Ag: Ophiuchus-Ab (paired cross-chain 1280-d; Titer 0.359, GDPa1 0.470, Spec 0.678)
#   - Nb VHH / Nb-Ag: ESM2-650M (60%, folding/thermostability) + EvoNB_1 (40%, VHH manifold)
#   - Nb VNAR: ESM2-650M
#   - TCR full: DecoderTCR-600M (50%) + ESM2-650M (50%)
#   - TCR-beta short: TCR-BERT-MLM (50%) + scCVC (50%)
DEFAULT_REPKD_POOL = {
    'ab_full': ('ophiuchus_ab',),
    'ab_ag': ('ophiuchus_ab',),
    'nb_vhh': ('esm2_650m', 'esm2_650m', 'esm2_650m', 'evonb_1', 'evonb_1'),
    'nb_ag': ('esm2_650m', 'esm2_650m', 'esm2_650m', 'evonb_1', 'evonb_1'),
    'nb_vnar': ('esm2_650m',),
    'tcr_full': ('decodertcr_600m', 'esm2_650m'),
    'tcr_pmhc_full': ('decodertcr_600m', 'esm2_650m'),
    'tcr_short': ('tcr_bert_mlm', 'sccvc'),
    'tcr_pmhc_short': ('tcr_bert_mlm', 'sccvc'),
}

# M4.3 Elite Orthogonal Procrustes RepKD pool (zero weak-teacher pollution):
#   - Ab / Ab-Ag: 100% Ophiuchus-Ab (1280-d exact O(1280) Procrustes)
#   - Nb VHH / Nb-Ag / VNAR: 100% ESM2-650M (1280-d exact O(1280), drops weak evonb_1)
#   - TCR full: ESM2-650M (1280-d) + DecoderTCR-600M (1152-d semi-orthogonal)
#   - TCR short / pMHC short: NO RepKD (protects D-5000's superior raw ln_f on t1-cdr3ab)
M4_3_REPKD_POOL = {
    'ab_full': ('ophiuchus_ab',),
    'ab_ag': ('ophiuchus_ab',),
    'nb_vhh': ('esm2_650m',),
    'nb_ag': ('esm2_650m',),
    'nb_vnar': ('esm2_650m',),
    'tcr_full': ('esm2_650m', 'decodertcr_600m'),
    'tcr_pmhc_full': ('esm2_650m', 'decodertcr_600m'),
}


class DomainTeacherRouter:
    """Routes each batch row to its domain-matched MLM, CrossDLM AR, and Clean-View RepKD teachers.

    Uses stochastic random-teacher sampling within each domain's teacher pool per batch
    for maximum throughput while preserving full ensemble diversity across training steps.
    """

    def __init__(
        self,
        mlm_teachers: dict[str, MaskedMLMTeacher],
        ar_teachers: dict[str, object],
        *,
        temperatures: dict[str, float] | None = None,
        mlm_pool: dict[str, tuple[str, ...]] | None = None,
        ar_pool: dict[str, tuple[str, ...]] | None = None,
        repkd_pool: dict[str, tuple[str, ...]] | None = None,
        seed: int = 20261215,
    ):
        self.mlm_teachers = mlm_teachers
        self.ar_teachers = ar_teachers
        self.temperatures = dict(temperatures or {})
        self.mlm_pool = mlm_pool or DEFAULT_MLM_POOL
        self.ar_pool = ar_pool or DEFAULT_AR_POOL
        self.repkd_pool = repkd_pool or DEFAULT_REPKD_POOL
        self._rng = random.Random(seed)
        # Apply calibrated temperatures directly onto loaded wrappers
        for tname, tau in self.temperatures.items():
            if tname in self.mlm_teachers:
                self.mlm_teachers[tname].temperature = float(tau)
            if tname in self.ar_teachers:
                self.ar_teachers[tname].temperature = float(tau)

    @classmethod
    def from_names(
        cls,
        mlm_names: Sequence[str],
        ar_names: Sequence[str],
        device: torch.device,
        *,
        bf16: bool = True,
        calibration_path: str | Path | None = None,
        pool_preset: str = 'e4',
        seed: int = 20261215,
    ) -> 'DomainTeacherRouter':
        temps = {}
        if calibration_path and Path(calibration_path).is_file():
            cal = json.loads(Path(calibration_path).read_text())
            temps = {k: float(v['temperature']) for k, v in cal.get('teachers', {}).items() if 'temperature' in v}
        mlm = {n: load_mlm_teacher(n, device=device, bf16=bf16) for n in mlm_names}
        ar = {n: load_ar_teacher(n, device=device, bf16=bf16) for n in ar_names}
        if pool_preset == 'm4_3':
            mlm_pool, ar_pool, repkd_pool = M4_MLM_POOL, M4_AR_POOL, M4_3_REPKD_POOL
        elif pool_preset == 'm4':
            mlm_pool, ar_pool, repkd_pool = M4_MLM_POOL, M4_AR_POOL, DEFAULT_REPKD_POOL
        else:
            mlm_pool, ar_pool, repkd_pool = DEFAULT_MLM_POOL, DEFAULT_AR_POOL, DEFAULT_REPKD_POOL
        return cls(mlm, ar, temperatures=temps, mlm_pool=mlm_pool, ar_pool=ar_pool, repkd_pool=repkd_pool, seed=seed)

    def repkd_teacher_dims(self, allowed_names: Sequence[str] | None = None) -> dict[str, int]:
        """Return `{teacher_name: hidden_dim}` for all loaded RepKD-capable MLM teachers."""
        pool_names = set()
        for vals in self.repkd_pool.values():
            pool_names.update(vals)
        if allowed_names is not None:
            pool_names &= set(allowed_names)
        dims = {}
        for name in sorted(pool_names):
            if name in self.mlm_teachers:
                dims[name] = self.mlm_teachers[name].hidden_dim
        return dims

    def _pick_teacher(self, domain: str, pool_map: dict[str, tuple[str, ...]], loaded: dict[str, object]) -> str | None:
        cands = [n for n in pool_map.get(domain, ()) if n in loaded]
        if not cands:
            return None
        return self._rng.choice(cands)

    @staticmethod
    def _chain_masked_local_indices(span, kd_mask_row: torch.Tensor) -> tuple[list[int], list[int]]:
        """Return `(local_0based_indices, global_token_positions)` where `kd_mask_row` is True."""
        local_idx, global_pos = [], []
        for li, gp in enumerate(span.token_positions):
            if bool(kd_mask_row[gp].item()):
                local_idx.append(li)
                global_pos.append(gp)
        return local_idx, global_pos

    @torch.no_grad()
    def compute_mlm_targets(
        self,
        row_infos: Sequence[RowDomainInfo],
        kd_mask: torch.Tensor,
        row_active_mask: torch.Tensor,
        *,
        kd_temp: float = 1.5,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        """Compute MLM teacher AA20 target probabilities `[B, T, 20]` and valid mask `[B, T]`."""
        bsz, seq_len = kd_mask.shape
        target_probs = torch.zeros((bsz, seq_len, 20), dtype=torch.float32, device=device)
        valid_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        domain_sites: dict[str, int] = {}

        if not self.mlm_teachers:
            return target_probs, valid_mask, domain_sites

        kd_cpu = kd_mask.detach().cpu()
        active_cpu = row_active_mask.detach().cpu()

        # Group jobs by chosen MLM teacher name
        # job tuple: (row_idx, domain, MaskedPairItem, gpos1, gpos2)
        jobs_by_teacher: dict[str, list[tuple[int, str, MaskedPairItem, list[int], list[int]]]] = {}
        for info in row_infos:
            r = info.row_idx
            if not info.eligible or not bool(active_cpu[r].item()):
                continue
            tname = self._pick_teacher(info.domain, self.mlm_pool, self.mlm_teachers)
            if tname is None:
                continue

            if info.domain in ('ab_full', 'ab_ag'):
                sp1 = info.first_chain('antibody_heavy')
                sp2 = info.first_chain('antibody_light')
            elif info.domain in ('tcr_full', 'tcr_pmhc_full', 'tcr_short', 'tcr_pmhc_short'):
                sp1 = info.first_chain('tcr_beta')
                sp2 = info.first_chain('tcr_alpha')
            elif info.domain in ('nb_vhh', 'nb_ag', 'nb_vnar'):
                sp1 = info.first_chain('nanobody_vhh') or info.first_chain('nanobody_vnar')
                sp2 = None
            else:
                continue

            m1, gp1 = self._chain_masked_local_indices(sp1, kd_cpu[r]) if sp1 else ([], [])
            m2, gp2 = self._chain_masked_local_indices(sp2, kd_cpu[r]) if sp2 else ([], [])
            if not m1 and not m2:
                continue

            # Check length limit for short-window teachers (fallback to esm2_650m if needed)
            ad_max = getattr(self.mlm_teachers[tname].adapter, 'max_residues', 1024)
            s1_len = len(sp1.sequence) if sp1 else 0
            s2_len = len(sp2.sequence) if sp2 else 0
            if (s1_len > ad_max or s2_len > ad_max) and 'esm2_650m' in self.mlm_teachers:
                tname = 'esm2_650m'

            item = MaskedPairItem(
                seq1=sp1.sequence if sp1 else None,
                mask1=m1,
                seq2=sp2.sequence if sp2 else None,
                mask2=m2,
            )
            jobs_by_teacher.setdefault(tname, []).append((r, info.domain, item, gp1, gp2))

        for tname, jobs in jobs_by_teacher.items():
            teacher = self.mlm_teachers[tname]
            tau = float(teacher.temperature) * float(kd_temp)
            scored = teacher.score_masked([j[2] for j in jobs])
            for (r, dom, _, gp1, gp2), (l1, l2) in zip(jobs, scored):
                if l1 is not None and len(gp1) == l1.shape[0]:
                    p1 = F.softmax(l1.to(device) / tau, dim=-1)
                    gp1_t = torch.tensor(gp1, dtype=torch.long, device=device)
                    target_probs[r, gp1_t] = p1
                    valid_mask[r, gp1_t] = True
                    domain_sites[dom] = domain_sites.get(dom, 0) + len(gp1)
                if l2 is not None and len(gp2) == l2.shape[0]:
                    p2 = F.softmax(l2.to(device) / tau, dim=-1)
                    gp2_t = torch.tensor(gp2, dtype=torch.long, device=device)
                    target_probs[r, gp2_t] = p2
                    valid_mask[r, gp2_t] = True
                    domain_sites[dom] = domain_sites.get(dom, 0) + len(gp2)

        return target_probs, valid_mask, domain_sites

    def compute_ar_crossdlm_targets(
        self,
        row_infos: Sequence[RowDomainInfo],
        kd_mask: torch.Tensor,
        row_active_mask: torch.Tensor,
        student_aa20_probs: torch.Tensor,
        *,
        k: int = 4,
        beta: float = 0.5,
        gamma_sfx: float = 1.0,
        kd_temp: float = 1.5,
        proposal_temp: float = 1.0,
        ar_mode: str = 'crossdlm',
        generator: torch.Generator | None = None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Compute CrossDLM AR teacher target marginals `[B, T, 20]`, valid mask `[B, T]`, and IS diagnostics."""
        bsz, seq_len = kd_mask.shape
        target_probs = torch.zeros((bsz, seq_len, 20), dtype=torch.float32, device=device)
        valid_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        diag: dict = {
            'domain_sites': {},
            'ess_values': [],
            'max_alpha_values': [],
            'unique_fracs': [],
        }

        if not self.ar_teachers or ar_mode == 'none':
            return target_probs, valid_mask, diag

        kd_cpu = kd_mask.detach().cpu()
        active_cpu = row_active_mask.detach().cpu()
        stu_p_cpu = student_aa20_probs.detach().float().cpu()

        # job tuple: (row_idx, domain, ARSequenceItem, global_positions_flat, stu_probs [M, 20])
        jobs_by_teacher: dict[str, list[tuple[int, str, ARSequenceItem, list[int], torch.Tensor]]] = {}

        for info in row_infos:
            r = info.row_idx
            if not info.eligible or not bool(active_cpu[r].item()):
                continue
            dom = info.domain
            ag_span = info.first_chain('antigen')
            pep_span = info.first_chain('peptide')

            if dom in ('ab_full', 'ab_ag'):
                sp_h = info.first_chain('antibody_heavy')
                sp_l = info.first_chain('antibody_light')
                mh, gph = self._chain_masked_local_indices(sp_h, kd_cpu[r]) if sp_h else ([], [])
                ml, gpl = self._chain_masked_local_indices(sp_l, kd_cpu[r]) if sp_l else ([], [])
                if not mh and not ml:
                    continue

                # Pick AR teacher: prefer MAGE_V1 when antigen is present (Ab-Ag)
                if dom == 'ab_ag' and ag_span is not None and 'mage_v1' in self.ar_teachers and sp_h is not None:
                    tname = 'mage_v1'
                    gpos = gph + gpl
                    item = ARSequenceItem(
                        target_seq=sp_h.sequence,
                        masked_positions=mh,
                        context_prefix=ag_span.sequence,
                        secondary_seq=sp_l.sequence if sp_l else None,
                        secondary_masked_positions=ml if sp_l else None,
                        domain=dom,
                    )
                    jobs_by_teacher.setdefault(tname, []).append((r, dom, item, gpos, stu_p_cpu[r, gpos]))
                else:
                    tname = self._pick_teacher('ab_full', self.ar_pool, self.ar_teachers)
                    if tname is None:
                        continue
                    if tname in ('p_iggen', 'p_iggen_dev') and sp_h is not None:
                        gpos = gph + gpl
                        item = ARSequenceItem(
                            target_seq=sp_h.sequence,
                            masked_positions=mh,
                            secondary_seq=sp_l.sequence if sp_l else None,
                            secondary_masked_positions=ml if sp_l else None,
                            domain=dom,
                        )
                        jobs_by_teacher.setdefault(tname, []).append((r, dom, item, gpos, stu_p_cpu[r, gpos]))
                    else:
                        # Single-chain ProGen2-OAS / ProGen2-base scores VH and VL independently (matches pretraining)
                        for sp, ml_i, gp_i in ((sp_h, mh, gph), (sp_l, ml, gpl)):
                            if sp is not None and ml_i:
                                item = ARSequenceItem(target_seq=sp.sequence, masked_positions=ml_i, domain=dom)
                                jobs_by_teacher.setdefault(tname, []).append((r, dom, item, gp_i, stu_p_cpu[r, gp_i]))

            elif dom in ('nb_vhh', 'nb_ag', 'nb_vnar'):
                sp_nb = info.first_chain('nanobody_vhh') or info.first_chain('nanobody_vnar')
                if sp_nb is None:
                    continue
                m_nb, gp_nb = self._chain_masked_local_indices(sp_nb, kd_cpu[r])
                if not m_nb:
                    continue
                tname = self._pick_teacher(dom, self.ar_pool, self.ar_teachers)
                if tname is None:
                    continue
                item = ARSequenceItem(target_seq=sp_nb.sequence, masked_positions=m_nb, domain=dom)
                jobs_by_teacher.setdefault(tname, []).append((r, dom, item, gp_nb, stu_p_cpu[r, gp_nb]))

            elif dom in ('tcr_pmhc_short', 'tcr_short', 'tcr_full', 'tcr_pmhc_full'):
                sp_b = info.first_chain('tcr_beta')
                sp_a = info.first_chain('tcr_alpha')
                mb, gpb = self._chain_masked_local_indices(sp_b, kd_cpu[r]) if sp_b else ([], [])
                ma, gpa = self._chain_masked_local_indices(sp_a, kd_cpu[r]) if sp_a else ([], [])

                if sp_b is not None and mb:
                    if (
                        dom in ('tcr_pmhc_short', 'tcr_short')
                        and 'pep2tcr_tcrgen' in self.ar_teachers
                        and len(sp_b.sequence) <= 55
                    ):
                        tname_b = 'pep2tcr_tcrgen'
                        item_b = ARSequenceItem(
                            target_seq=sp_b.sequence,
                            masked_positions=mb,
                            context_prefix=pep_span.sequence if pep_span is not None else '',
                            domain=dom,
                        )
                    else:
                        tname_b = 'progen2_base' if 'progen2_base' in self.ar_teachers else self._pick_teacher(dom, self.ar_pool, self.ar_teachers)
                        item_b = ARSequenceItem(target_seq=sp_b.sequence, masked_positions=mb, domain=dom)
                    if tname_b is not None:
                        jobs_by_teacher.setdefault(tname_b, []).append((r, dom, item_b, gpb, stu_p_cpu[r, gpb]))

                if sp_a is not None and ma:
                    tname_a = 'progen2_base' if 'progen2_base' in self.ar_teachers else self._pick_teacher(dom, self.ar_pool, self.ar_teachers)
                    if tname_a is not None:
                        item_a = ARSequenceItem(target_seq=sp_a.sequence, masked_positions=ma, domain=dom)
                        jobs_by_teacher.setdefault(tname_a, []).append((r, dom, item_a, gpa, stu_p_cpu[r, gpa]))

        for tname, jobs in jobs_by_teacher.items():
            teacher = self.ar_teachers[tname]
            tau = float(getattr(teacher, 'temperature', 1.0)) * float(kd_temp)
            res_list = build_crossdlm_marginals(
                ar_teacher=teacher,
                items=[j[2] for j in jobs],
                student_aa20_probs=[j[4] for j in jobs],
                k=k,
                beta=beta,
                gamma_sfx=gamma_sfx,
                teacher_temp=tau,
                proposal_temp=proposal_temp,
                ar_mode=ar_mode,
                generator=generator,
            )
            for (r, dom, _, gpos, _), res in zip(jobs, res_list):
                if res is None or res.probs_aa20.shape[0] != len(gpos):
                    continue
                gp_t = torch.tensor(gpos, dtype=torch.long, device=device)
                target_probs[r, gp_t] = res.probs_aa20.to(device)
                valid_mask[r, gp_t] = True
                diag['domain_sites'][dom] = diag['domain_sites'].get(dom, 0) + len(gpos)
                diag['ess_values'].append(res.ess_per_pos.detach().cpu())
                diag['max_alpha_values'].append(res.max_alpha_per_pos.detach().cpu())
                diag['unique_fracs'].append(res.unique_completion_frac)

        return target_probs, valid_mask, diag

    @torch.no_grad()
    def compute_clean_repkd_targets(
        self,
        row_infos: Sequence[RowDomainInfo],
        *,
        allowed_teachers: Sequence[str] | None = None,
        batch_size: int = 16,
    ) -> list[CleanRepKDTarget]:
        """Extract clean (`t=0`) domain-routed teacher residue hidden states for AM-RADIO RepKD.

        Picks ONE domain-consistent teacher per domain per clean batch so all rows of the
        same domain share the same teacher space, enabling rich Relational Gram Matrix matching!
        """
        loaded_pool = {
            k: v for k, v in self.mlm_teachers.items()
            if (allowed_teachers is None or k in allowed_teachers)
        }
        # Pick ONE teacher per domain for this clean batch so Relational Gram Matrix gets max group size!
        domain_choice: dict[str, str] = {}
        for info in row_infos:
            if not info.eligible or info.domain in domain_choice:
                continue
            tname = self._pick_teacher(info.domain, self.repkd_pool, loaded_pool)
            if tname is not None:
                domain_choice[info.domain] = tname

        jobs_by_teacher: dict[str, list[tuple[int, str, tuple[str | None, str | None], list[int], list[int]]]] = {}
        for info in row_infos:
            if not info.eligible:
                continue
            dom = info.domain
            tname = domain_choice.get(dom)
            if tname is None:
                continue
            if dom in ('ab_full', 'ab_ag'):
                sp1 = info.first_chain('antibody_heavy')
                sp2 = info.first_chain('antibody_light')
            elif dom in ('nb_vhh', 'nb_ag', 'nb_vnar'):
                sp1 = info.first_chain('nanobody_vhh') or info.first_chain('nanobody_vnar')
                sp2 = None
            elif dom in ('tcr_full', 'tcr_pmhc_full', 'tcr_short', 'tcr_pmhc_short'):
                sp1 = info.first_chain('tcr_beta')
                sp2 = info.first_chain('tcr_alpha')
            else:
                continue
            s1 = sp1.sequence if (sp1 is not None and sp1.is_eligible) else None
            s2 = sp2.sequence if (sp2 is not None and sp2.is_eligible) else None
            p1 = list(sp1.token_positions) if s1 else []
            p2 = list(sp2.token_positions) if s2 else []
            if not s1 and not s2:
                continue
            ad_max = getattr(loaded_pool[tname].adapter, 'max_residues', 1024)
            s1_len = len(s1) if s1 else 0
            s2_len = len(s2) if s2 else 0
            if (s1_len > ad_max or s2_len > ad_max) and 'esm2_650m' in loaded_pool:
                tname = 'esm2_650m'
            jobs_by_teacher.setdefault(tname, []).append((info.row_idx, dom, (s1, s2), p1, p2))

        targets: list[CleanRepKDTarget] = []
        for tname, jobs in jobs_by_teacher.items():
            teacher = loaded_pool[tname]
            extracted = teacher.extract_clean_hidden([j[2] for j in jobs], batch_size=batch_size)
            for (row_idx, dom, _, p1, p2), (h1, h2) in zip(jobs, extracted):
                chains: list[tuple[list[int], torch.Tensor]] = []
                if h1 is not None and p1 and h1.shape[0] == len(p1):
                    chains.append((p1, h1))
                if h2 is not None and p2 and h2.shape[0] == len(p2):
                    chains.append((p2, h2))
                if chains:
                    targets.append(CleanRepKDTarget(
                        row_idx=row_idx,
                        domain=dom,
                        teacher_name=tname,
                        chains=chains,
                    ))
        return targets
