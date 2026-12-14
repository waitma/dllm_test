"""V14 BERT: V13 ESMC-untied MINT backbone + V14Tokenizer (<cdr3>, vocab=51) + compact <cdr3> layout.

Preserves V12, V13, and V14 Diffusion files 100% untouched.
Key features:
  1. Same V13ESMCOutputBackbone + V14Tokenizer (vocab=51, <cdr3> at id=50) as V14DiffusionModel.
  2. Compact real-pad `<tcr> <cdr3> [beta|<null>] <sep> [alpha|<null>]` layout for TCR CDR3 fragments;
     fixed-chain 167/135 canvas for full-length Ab, Nb (VHH/VNAR), and full-length TCR (`ots`).
  3. V12/V13 BERT MLM + CDR span mask/mutation (70% MLM / 15% span_mask / 15% span_mutation) +
     explicit relation supervision, with `<cdr3>` strictly preserved as a structural condition
     (never masked, never predicted, never sampled as a random grammar replacement).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .full_token_mlm import excluded_ids as _base_excluded_ids
from .model import FixedChainConfig, RESIDUES
from .region_mlm import AMINO_ACIDS, MODE_NAMES, SPAN_POLICY
from .v13_airgen import (
    MODEL_SIZES,
    OPTIONS as V13_OPTIONS,
    RECIPE as V13_RECIPE,
    V13ESMCOutputBackbone,
    V13Model,
    model_dimensions,
)
from .v14_diffusion import (
    CDR3_TOKEN,
    V14Collator,
    V14Tokenizer,
    parameter_count,
)

MODEL_VERSION = 'V14'
ARCHITECTURE = 'airgen_mint_v14_bert'
SCHEMA = 'immune.fixed_chain.v14_bert.v1'
OBJECTIVE = 'binding_mlm_nonbinding_relation_only_vhh_label_independent_compact_cdr3'

OPTIONS = dict(
    V13_OPTIONS,
    architecture=ARCHITECTURE,
    model_version=MODEL_VERSION,
    vocabulary_extension='append_<cdr3>_id50_vocab51',
    tcr_fragment_layout='compact_<tcr>_<cdr3>_[beta|<null>]_<sep>_[alpha|<null>]_real_pad_attn0',
)
RECIPE = deepcopy(V13_RECIPE)
RECIPE['supervision'] = OBJECTIVE
RECIPE['excluded_targets'] = list(RECIPE['excluded_targets']) + [CDR3_TOKEN]


def excluded_ids(tokenizer) -> tuple[int, ...]:
    base = list(_base_excluded_ids(tokenizer))
    if hasattr(tokenizer, 'special_id'):
        try:
            base.append(tokenizer.special_id(CDR3_TOKEN))
        except KeyError:
            pass
    return tuple(base)


class V14BERTCollator(V14Collator):
    """V14Collator with <cdr3> strictly excluded from eligible_mask, labels, and grammar_mask."""

    def __call__(self, records):
        batch = super().__call__(records)
        cdr3_id = self.tokenizer.special_id(CDR3_TOKEN)
        is_cdr3 = batch['input_ids'].eq(cdr3_id)
        if is_cdr3.any():
            batch['eligible_mask'] = batch['eligible_mask'] & ~is_cdr3
            batch['labels'] = batch['labels'].masked_fill(is_cdr3, -100)
            if 'grammar_mask' in batch:
                batch['grammar_mask'] = batch['grammar_mask'] & ~is_cdr3
        return batch


def _v14_mlm_corrupt(batch, tokenizer, generator):
    """Label-independent 15% 80/10/10 MLM excluding <prots>/<protd>/<pad>/<mask>/<cdr3>."""
    clean = batch['input_ids']
    forbidden = set(excluded_ids(tokenizer))
    eligible = batch['attention_mask'].clone()
    for tid in forbidden:
        eligible &= clean.ne(tid)
    relation = batch['explicit_relation_mask']
    mlm_eligible = eligible & ~relation

    selected = (torch.rand(clean.shape, generator=generator, device=clean.device) < 0.15) & mlm_eligible
    draw = torch.rand(clean.shape, generator=generator, device=clean.device)
    masked = selected & (draw < 0.8)
    replaced = selected & (draw >= 0.8) & (draw < 0.9)
    unchanged = selected & (draw >= 0.9)

    noised = clean.clone()
    noised[masked] = tokenizer.mask_token_id
    aa_ids = tokenizer.encode_residues(RESIDUES)
    aa_set = set(aa_ids)
    grammar_ids = [i for i in range(tokenizer.vocab_size) if i not in aa_set | forbidden]
    for pool, positions in ((aa_ids, replaced & batch['residue_mask']),
                            (grammar_ids, replaced & ~batch['residue_mask'])):
        if not positions.any():
            continue
        legal = torch.tensor(pool, device=clean.device)
        lookup = torch.full((tokenizer.vocab_size,), -1, device=clean.device, dtype=torch.long)
        lookup[legal] = torch.arange(len(legal), device=clean.device)
        original = lookup[clean[positions]]
        if original.lt(0).any():
            raise ValueError('Token outside random-replacement family')
        values = torch.randint(len(pool) - 1, (int(positions.sum()),), generator=generator, device=clean.device)
        values += values.ge(original).long()
        noised[positions] = legal[values]

    labels = clean.masked_fill(~(selected & batch['eligible_mask']), -100)
    noise_kind = torch.zeros_like(clean)
    noise_kind[masked] = 1
    noise_kind[replaced] = 2
    noise_kind[unchanged] = 3

    # Explicit binding/nonbinding relation tokens are always masked and supervised
    noised[relation] = tokenizer.mask_token_id
    labels[relation] = clean[relation]
    noise_kind[relation] = 1

    result = dict(batch)
    result['input_ids'] = noised
    result['labels'] = labels
    result['noise_kind'] = noise_kind
    return result


def corrupt(batch, tokenizer, generator, *, mode=None):
    """70% V14 MLM + 15% whole-CDR span_mask + 15% whole-CDR span_mutation; <cdr3> never corrupted."""
    if mode is not None and mode not in MODE_NAMES:
        raise ValueError('Unknown region corruption mode: ' + str(mode))
    result = _v14_mlm_corrupt(batch, tokenizer, generator)
    clean = batch['input_ids']
    regions = batch.get('cdr_region_ids', torch.zeros_like(clean))
    result['corruption_mode'] = torch.zeros_like(clean)
    result['span_mask'] = torch.zeros_like(clean, dtype=torch.bool)
    legal = torch.tensor(tokenizer.encode_residues(AMINO_ACIDS.replace('C', '')), device=clean.device)
    lookup = torch.full((tokenizer.vocab_size,), -1, device=clean.device, dtype=torch.long)
    lookup[legal] = torch.arange(len(legal), device=clean.device)

    for row in range(clean.shape[0]):
        candidates = regions[row].gt(0) & batch['attention_mask'][row] & batch['residue_mask'][row]
        chains = batch['chain_ids'][row, candidates].unique(sorted=True)
        if not len(chains) or mode == 'mlm':
            continue
        if mode is None:
            draw = torch.rand((), generator=generator, device=clean.device).item()
            probs = SPAN_POLICY['mode_probabilities']
            chosen = (0 if draw < probs['mlm'] else
                      1 if draw < probs['mlm'] + probs['span_mask'] else 2)
        else:
            chosen = MODE_NAMES.index(mode)
        if chosen == 0:
            continue
        chain = chains[torch.randint(len(chains), (), generator=generator, device=clean.device)]
        chain_mask = candidates & batch['chain_ids'][row].eq(chain)
        available = regions[row, chain_mask].unique(sorted=True)
        region = available[torch.randint(len(available), (), generator=generator, device=clean.device)]
        selected = chain_mask & regions[row].eq(region)
        result['input_ids'][row] = clean[row]
        result['labels'][row].fill_(-100)
        result['noise_kind'][row].zero_()
        result['span_mask'][row] = selected
        result['corruption_mode'][row, batch['attention_mask'][row]] = chosen
        if chosen == 1:
            result['input_ids'][row, selected] = tokenizer.mask_token_id
        else:
            original = lookup[clean[row, selected]]
            replacement = torch.empty_like(original)
            for is_c in (False, True):
                mask = original.lt(0) if is_c else original.ge(0)
                values = torch.randint(len(legal) - (not is_c), (int(mask.sum()),),
                                       generator=generator, device=clean.device)
                if not is_c:
                    values += values.ge(original[mask]).long()
                replacement[mask] = legal[values]
            result['input_ids'][row, selected] = replacement
        result['noise_kind'][row, selected] = chosen
        targets = selected & batch['eligible_mask'][row]
        result['labels'][row, targets] = clean[row, targets]
        relation = batch['explicit_relation_mask'][row]
        result['input_ids'][row, relation] = tokenizer.mask_token_id
        result['labels'][row, relation] = clean[row, relation]
        result['noise_kind'][row, relation] = 1
    return result


class V14BERTModel(V13Model):
    """V13 ESMC-untied MINT backbone + V14Tokenizer (<cdr3>, vocab=51) for BERT MLM pretraining."""

    architecture = ARCHITECTURE
    schema = SCHEMA
    objective = OBJECTIVE
    architecture_options = OPTIONS
    backbone_class = V13ESMCOutputBackbone
    recipe = RECIPE

    def __init__(self, config: FixedChainConfig):
        super().__init__(config)
        self.tokenizer = V14Tokenizer()
        self.backbone = self.backbone_class(config, self.tokenizer.vocab_size, self.tokenizer.pad_token_id)
        allowed = torch.zeros(self.tokenizer.vocab_size, dtype=torch.bool)
        allowed[:len(self.allowed_target)] = self.allowed_target
        self.register_buffer('allowed_target', allowed, persistent=False)

    def save_research_config(self, directory):
        settings = dict(
            schema=SCHEMA,
            variant=OBJECTIVE,
            options=self.architecture_options,
            base=asdict(self.config),
            recipe=self.recipe,
        )
        (Path(directory) / 'research_config.json').write_text(json.dumps(settings, indent=2) + '\n')

    @classmethod
    def from_pretrained(cls, directory):
        from safetensors.torch import load_file
        directory = Path(directory)
        settings = json.loads((directory / 'research_config.json').read_text())
        if (settings.get('schema') != SCHEMA or settings.get('variant') != OBJECTIVE
                or settings.get('options') != cls.architecture_options
                or settings['base'] != json.loads((directory / 'immune_config.json').read_text())):
            raise ValueError('Not a matching V14 BERT checkpoint')
        model = cls(FixedChainConfig(**settings['base']))
        if json.loads((directory / 'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('V14 BERT vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model


def components(family_spec=None):
    if family_spec is not None:
        raise ValueError('V14 BERT has no family prediction')
    return V14BERTCollator, V14BERTModel, corrupt, RECIPE
