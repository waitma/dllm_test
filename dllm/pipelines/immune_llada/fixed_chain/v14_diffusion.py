"""V14 CADD Diffusion: V13 ESMC-untied backbone + compact <cdr3> TCR fragment layout.

Activate pllm, then run:
  USE_TF=0 python -B -m pytest /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v14_diffusion.py -q

Key changes over V12/V13 (preserving V12 and V13 files 100% untouched):
1. Adds a single special token `<cdr3>` (id=50, vocab_size=51) via V14Tokenizer.
2. Replaces 247-289 unsupervised `<mask>` synthetic templates on TCR CDR3 fragment
   records (44.8% of V10) with compact `<tcr> <cdr3> [beta|<null>] <sep> [alpha|<null>]`
   padded with real `<pad>` (`attention_mask=0`).
3. Full-length Ab, Nb (VHH/VNAR), and full-length TCR (`ots`) retain the exact fixed-chain
   canvas for unknown-length generation with `<eos>` and CDR1/2/3 span inpainting.
4. Direct from-scratch CADD continuous-discrete diffusion with focal loss on the V13
   ESMC-untied backbone (bias-free final LayerNorm + 4-layer untied lm_head).
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from ..data.grammar import GrammarTokenizer
from ..data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from .model import FixedChainConfig, FixedChainModel
from .v10_airgen_qk_swiglu_bias import INPUT_FEATURES, ROLE_TYPE_TOKENS
from .v12_diffusion import (
    CHAIN_TASKS,
    SCOPES,
    DiffusionRecipe,
    choose_targets,
    corrupt,
    focal_token_loss,
    sample,
)
from .v13_airgen import (
    V13Collator,
    V13ESMCOutputBackbone,
    V13Model,
    model_dimensions,
)

MODEL_VERSION = 'V14'
ARCHITECTURE = 'airgen_mint_v14_diffusion'
SCHEMA = 'immune.fixed_chain.v14_cadd_cdr3.v1'
OBJECTIVE = 'v14_shared_time_target_scope_cadd_focal_compact_cdr3'
CDR3_TOKEN = '<cdr3>'
CDR3_FRAGMENT_MAX_LEN = 35

OPTIONS = dict(
    V13Model.architecture_options,
    architecture=ARCHITECTURE,
    model_version=MODEL_VERSION,
    vocabulary_extension='append_<cdr3>_id50_vocab51',
    tcr_fragment_layout='compact_<tcr>_<cdr3>_[beta|<null>]_<sep>_[alpha|<null>]_real_pad_attn0',
    diffusion_input='masked_target_continuous_add_detached',
)


class V14Tokenizer(GrammarTokenizer):
    """GrammarTokenizer extended with a single `<cdr3>` marker at id 50 (vocab_size=51)."""

    def __init__(self):
        super().__init__()
        self._v14_extra_id = super().vocab_size
        self.token_to_id = dict(self.token_to_id)
        self.token_to_id[CDR3_TOKEN] = self._v14_extra_id
        self.id_to_token = dict(self.id_to_token)
        self.id_to_token[self._v14_extra_id] = CDR3_TOKEN

    @property
    def vocab_size(self) -> int:
        return self._v14_extra_id + 1

    def special_id(self, token: str) -> int:
        if token == CDR3_TOKEN:
            return self._v14_extra_id
        return super().special_id(token)

    def token(self, index: int) -> str:
        if int(index) == self._v14_extra_id:
            return CDR3_TOKEN
        return super().token(int(index))


def parameter_count(config: FixedChainConfig) -> int:
    """Exact V14 parameter count with V14Tokenizer (vocab_size=51) and ESMC untied head."""
    from .v12_airgen import parameter_count as _v12_parameter_count
    v14_vocab = V14Tokenizer().vocab_size
    v12_vocab = GrammarTokenizer().vocab_size
    # V13 adds (v12_vocab - 1) * d_model for untied lm_head; V14 adds 1 row to wte + 1 row+bias to lm_head
    v13_params = _v12_parameter_count(config) + (v12_vocab - 1) * config.d_model
    extra_vocab = v14_vocab - v12_vocab
    return v13_params + extra_vocab * (2 * config.d_model + 1)


def _observed_sequence(chain: BioSeqChain) -> tuple[str, int]:
    """Return (observed_non_synthetic_aa, synthetic_count)."""
    syn = chain.metadata.get('synthetic_residue_mask')
    if not syn:
        return chain.sequence, 0
    if len(syn) != len(chain.sequence):
        raise ValueError('Invalid synthetic_residue_mask length')
    obs = ''.join(aa for aa, flag in zip(chain.sequence, syn) if not flag)
    return obs, int(sum(1 for flag in syn if flag))


def is_tcr_cdr3_fragment(record: BioSeqRecord) -> bool:
    """Detect TCR CDR3 fragment records that otherwise get 247-289 synthetic/slot <mask> tokens."""
    tcr_chains = [c for c in record.chains if c.role in ('tcr_beta', 'tcr_alpha')]
    if not tcr_chains:
        return False
    obs_lens = []
    has_synthetic = False
    for c in tcr_chains:
        obs, syn_cnt = _observed_sequence(c)
        if syn_cnt > 0:
            has_synthetic = True
        if obs:
            obs_lens.append(len(obs))
    if not obs_lens:
        return False
    if has_synthetic:
        return True
    return all(length <= CDR3_FRAGMENT_MAX_LEN for length in obs_lens)


class V14Collator(V13Collator):
    """V13Collator with V14Tokenizer (<cdr3>) and compact real-pad layout for TCR CDR3 fragments."""

    def __init__(self, config=None):
        super().__init__(config)
        self.tokenizer = V14Tokenizer()
        self.base.tokenizer = self.tokenizer

    def _compact_tcr_cdr3_row(self, record: BioSeqRecord) -> dict:
        tok = self.tokenizer
        tcr_by_role = {}
        for c in record.chains:
            if c.role in ('tcr_beta', 'tcr_alpha'):
                obs, _ = _observed_sequence(c)
                if obs:
                    tcr_by_role[c.role] = obs
        # Render context prefix via legacy renderer with a minimal dummy receptor
        dummy_role = 'tcr_beta' if 'tcr_beta' in tcr_by_role else 'tcr_alpha'
        context_chains = [c for c in record.chains if c.role not in ('tcr_beta', 'tcr_alpha')]
        safe = replace(record, chains=[*context_chains, BioSeqChain('A', dummy_role)])
        rendered = self.base._legacy([safe])
        start = int((rendered['input_ids'][0] == tok.special_id('<prots>')).nonzero()[-1])
        row = {k: v[0, :start].long().tolist() for k, v in rendered.items()}
        uid = max(row['chain_ids'], default=-1) + 1
        nonbinding = record.labels.get('relation') == 'nonbinding'

        # Preserve explicit relation mask on context relation token (<binding>/<nonbinding>)
        bind_ids = {tok.special_id('<binding>'), tok.special_id('<nonbinding>')}
        rel_mask = [int(t in bind_ids) for t in row['input_ids']]
        # Clear labels on context except explicit relation token
        for idx, is_rel in enumerate(rel_mask):
            row['labels'][idx] = row['input_ids'][idx] if is_rel else -100
            row['eligible_mask'][idx] = int(is_rel)

        def add(token, *, chain=-1, pos=0, role=0, slot=False, label=-100,
                residue=False, terminal=False, cdr_id=0):
            values = dict(
                input_ids=token,
                labels=label,
                attention_mask=1,
                role_ids=role,
                scope_ids=0,
                chain_ids=chain,
                position_ids=pos,
                target_slot_mask=slot,
                eligible_mask=(label != -100) and (not nonbinding),
                residue_mask=residue,
                terminal_mask=terminal,
            )
            for k in row:
                row[k].append(int(values[k]))
            rel_mask.append(0)
            cdr_ids.append(int(cdr_id))

        cdr_ids = [0] * len(row['input_ids'])
        add(tok.special_id('<prots>'))
        tcr_marker_pos = len(row['input_ids'])
        add(tok.special_id('<tcr>'))
        add(tok.special_id(CDR3_TOKEN))

        targets = self.target_roles & {'tcr_beta', 'tcr_alpha'}
        for slot_idx, role in enumerate(('tcr_beta', 'tcr_alpha')):
            if slot_idx:
                add(tok.chain_separator_id())
            seq = tcr_by_role.get(role)
            if not seq:
                add(tok.special_id('<null>'))
                continue
            slot = (self.mode != 'representation') and (role in targets)
            encoded = tok.encode_residues(seq)
            cap = self.config.first_chain_capacity if role == 'tcr_beta' else self.config.second_chain_capacity
            if len(encoded) + 1 > cap:
                raise ValueError('chain_capacity_overflow:' + role)
            chain_id = uid + slot_idx
            role_id = CHAIN_ROLE_TO_ID[role]
            for j, tid in enumerate(encoded):
                lbl = tid if (self.mode == 'train' and slot and not nonbinding) else -100
                add(tid, chain=chain_id, pos=j + 1, role=role_id, slot=slot,
                    label=lbl, residue=True, terminal=False, cdr_id=3)
            eos_lbl = tok.eos_token_id if (self.mode == 'train' and slot and not nonbinding) else -100
            add(tok.eos_token_id, chain=chain_id, pos=len(encoded) + 1, role=role_id, slot=slot,
                label=eos_lbl, residue=False, terminal=True, cdr_id=0)

        add(tok.special_id('<protd>'))
        if len(row['input_ids']) > self.config.max_length:
            raise ValueError('sequence_budget_overflow')

        row['cdr_region_ids'] = cdr_ids
        row['type_token_indices'] = [
            tcr_marker_pos if (ch >= 0 and role in ROLE_TYPE_TOKENS) else -1
            for role, ch in zip(row['role_ids'], row['chain_ids'])
        ]
        return row

    def row(self, item):
        record = BioSeqRecord.from_prepared_dict(item) if isinstance(item, dict) else item
        if self.mode != 'generation' and is_tcr_cdr3_fragment(record):
            return self._compact_tcr_cdr3_row(record)
        return super().row(record)


class V14DiffusionModel(V13Model):
    """V13 ESMC-untied MINT backbone + V14Tokenizer (vocab=51) + CADD focal diffusion."""

    architecture = ARCHITECTURE
    schema = SCHEMA
    objective = OBJECTIVE
    architecture_options = OPTIONS
    backbone_class = V13ESMCOutputBackbone

    def __init__(self, config: FixedChainConfig, recipe: DiffusionRecipe | None = None):
        super().__init__(config)
        self.tokenizer = V14Tokenizer()
        self.diffusion_recipe = recipe or DiffusionRecipe()
        self.recipe = self.diffusion_recipe.to_dict()
        self.backbone = self.backbone_class(config, self.tokenizer.vocab_size, self.tokenizer.pad_token_id)
        # Extend allowed_target mask to vocab_size=51 (<cdr3> at id 50 is a structural condition, never predicted)
        allowed = torch.zeros(self.tokenizer.vocab_size, dtype=torch.bool)
        allowed[:len(self.allowed_target)] = self.allowed_target
        self.register_buffer('allowed_target', allowed, persistent=False)

    @classmethod
    def from_pretrained(cls, directory):
        from safetensors.torch import load_file
        directory = Path(directory)
        settings = json.loads((directory / 'research_config.json').read_text())
        if (settings.get('schema') != SCHEMA or settings.get('variant') != OBJECTIVE
                or settings.get('options') != cls.architecture_options
                or settings['base'] != json.loads((directory / 'immune_config.json').read_text())):
            raise ValueError('Not a matching V14 diffusion checkpoint')
        model = cls(FixedChainConfig(**settings['base']), DiffusionRecipe(**settings['recipe']))
        if json.loads((directory / 'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('V14 diffusion vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model

    def save_research_config(self, directory):
        settings = dict(
            schema=SCHEMA,
            variant=OBJECTIVE,
            options=self.architecture_options,
            base=asdict(self.config),
            recipe=self.diffusion_recipe.to_dict(),
        )
        (Path(directory) / 'research_config.json').write_text(json.dumps(settings, indent=2) + '\n')

    def denoise_continuous(self, features, continuous_state, continuous_mask):
        ids = features['input_ids']
        if continuous_state.shape != (*ids.shape, self.config.d_model) or continuous_mask.shape != ids.shape:
            raise ValueError('Continuous input shape differs')
        valid_mask = ids.eq(self.tokenizer.mask_token_id) & features['attention_mask'] & features['target_slot_mask']
        if (continuous_mask & ~valid_mask).any():
            raise ValueError('Continuous signal may only enter MASK target slots')
        self._validate_target_features(features['role_ids'], features['chain_ids'], features['position_ids'], features['target_slot_mask'])
        self._validate_type_features(features['type_token_indices'], features['attention_mask'], features['role_ids'], features['chain_ids'])
        hidden = self.backbone.transformer.wte(ids) + self.role_embeddings(features['role_ids'])
        hidden = hidden + continuous_state.to(hidden.dtype) * continuous_mask.unsqueeze(-1)
        return self._denoise_embedded(
            hidden, features['attention_mask'], features['chain_ids'],
            features['position_ids'], features['type_token_indices'], features['role_ids'],
        )[0]

    def training_continuous_state(self, batch):
        with torch.no_grad():
            clean = self.backbone.transformer.wte(batch['clean_input_ids'])
            noise = torch.stack([
                torch.randn(
                    clean.shape[1:], device=clean.device, dtype=clean.dtype,
                    generator=torch.Generator(device=clean.device).manual_seed(int(seed)),
                )
                for seed in batch['continuous_seed'].flatten()
            ])
            t = batch['diffusion_time'].to(clean.dtype).unsqueeze(-1)
            state = (1 - t) * clean + t * self.diffusion_recipe.noise_scale * noise
            return state * batch['continuous_keep'].unsqueeze(-1)

    def forward(self, **batch):
        if (batch['continuous_mask'] & ~batch['target_scope']).any():
            raise ValueError('Continuous input exceeds the selected generation region')
        state = self.training_continuous_state(batch)
        logits = self.denoise_continuous(self.feature_args(batch), state, batch['continuous_mask'])
        return dict(
            focal_token_loss(logits, batch['labels'], batch['loss_weights'], self.diffusion_recipe.focal_gamma),
            logits=logits,
        )


def generation_batch(config: FixedChainConfig, records, target_roles):
    """Build full capacity canvases for V14 diffusion generation without exposing target lengths."""
    roles = set(target_roles)
    supported = {'antibody_heavy', 'antibody_light', 'tcr_beta', 'tcr_alpha',
                 'nanobody_vhh', 'nanobody_vnar'}
    if not roles or not roles <= supported:
        raise ValueError('Unsupported generation roles')
    collator = V14Collator(config)
    collator.mode = 'generation'
    collator.target_roles = {'antibody_heavy' if role.startswith('nanobody_') else role for role in roles}
    return collator(records)
