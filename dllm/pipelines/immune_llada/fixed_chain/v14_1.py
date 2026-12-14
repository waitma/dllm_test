"""V14.1 immune models: anti-collapse, zero-mask-sink BERT & Diffusion on V14Tokenizer (vocab=51).

Preserves all frozen V10, V12, V13, and V14 code and checkpoints 100% untouched.

Key P0 fixes agreed across architecture audit + zero-shot counterfactuals + Codex peer review:
  1. Remove per-block `type_feature_gate` broadcast (`add_type_features` -> no-op, parameter deleted):
     prevents rank-1 shared `<ab>` residual injection from collapsing VL into VH across layers.
     Domain identity remains explicitly available via `role_embeddings` and visible `<ab>/<nb>/<tcr>` tokens.
  2. Eliminate attended unsupervised trailing `<mask>` sinks on full-length chains:
     - `V141BERTCollator`: ALL post-`<eos>` trailing slots use real `<pad>` with `attention_mask=0`
       (extending V14's compact `<cdr3>` real-pad contract to every chain in BERT / representation mode).
     - `V141DiffusionCollator` + `corrupt_views_v141` + `sample_v141`: ALL post-`<eos>` trailing slots
       on observed full-length chains are filled with `<eos>` (never `<mask>`) and supervised to predict
       `<eos>` with capped total suffix loss weight (~2.0 tokens/row), matching Ophiuchus-Ab's clean
       variable-length convention with zero train/generation state mismatch and zero `<mask>` attention sink.
  3. Keep V13 ESMC-style `ln_f` & untied `lm_head` untouched (per Codex review: disabling affine LN would
     pin gamma=1.0 > current rms=0.91; removing `<mask>` sinks + `type_feature_gate` already cuts variance 33-69%).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch

from .model import CHAIN_ROLE_TO_ID, FixedChainConfig
from .v10_airgen_qk_swiglu_bias import AirGenQKSwiGLUBiasBlock
from .v12_diffusion import (
    DiffusionRecipe,
    INPUT_FEATURES,
    corrupt as _v12_corrupt,
    focal_token_loss,
)
from .v13_airgen import V13ESMCOutputBackbone
from .v14_bert import (
    OPTIONS as V14_BERT_OPTIONS,
    RECIPE as V14_BERT_RECIPE,
    V14BERTCollator,
    V14BERTModel,
    corrupt as v141_bert_corrupt,
)
from .v14_diffusion import (
    CDR3_TOKEN,
    OPTIONS as V14_DIFF_OPTIONS,
    V14Collator,
    V14DiffusionModel,
    V14Tokenizer,
    parameter_count as _v14_parameter_count,
)

MODEL_VERSION = 'V14.1'

BERT_ARCHITECTURE = 'airgen_mint_v14_1_bert'
BERT_SCHEMA = 'immune.fixed_chain.v14_1_bert.v1'
BERT_OBJECTIVE = 'binding_mlm_nonbinding_relation_only_v14_1_realpad_notypegate'
BERT_OPTIONS = dict(
    V14_BERT_OPTIONS,
    architecture=BERT_ARCHITECTURE,
    model_version=MODEL_VERSION,
    type_feature_gate='removed',
    full_chain_trailing_padding='real_<pad>_attention_mask_0',
)
BERT_RECIPE = deepcopy(V14_BERT_RECIPE)
BERT_RECIPE['supervision'] = BERT_OBJECTIVE

DIFF_ARCHITECTURE = 'airgen_mint_v14_1_diffusion'
DIFF_SCHEMA = 'immune.fixed_chain.v14_1_cadd_cdr3.v1'
DIFF_OBJECTIVE = 'cadd_v14_1_focal_all_eos_tail_notypegate'
DIFF_OPTIONS = dict(
    V14_DIFF_OPTIONS,
    architecture=DIFF_ARCHITECTURE,
    model_version=MODEL_VERSION,
    type_feature_gate='removed',
    full_chain_trailing_padding='supervised_repeated_<eos>_capped_weight',
)


class V141Block(AirGenQKSwiGLUBiasBlock):
    """AirGenQKSwiGLUBiasBlock with per-layer `type_feature_gate` broadcast removed."""

    def __init__(self, config: FixedChainConfig):
        super().__init__(config)
        # Remove unused rank-1 <ab>/<tcr> broadcast gate cleanly so DDP has zero unused params
        del self.type_feature_gate

    def add_type_features(self, hidden, type_token_indices):
        return hidden


class V141Backbone(V13ESMCOutputBackbone):
    """V13 ESMC-untied MINT backbone using V141Block (no type_feature_gate)."""

    block_class = V141Block


def parameter_count(config: FixedChainConfig) -> int:
    """Exact V14.1 parameter count = V14 parameter count minus `n_layers` removed scalar gates."""
    return _v14_parameter_count(config) - int(config.n_layers)


def _find_post_eos_trailing_mask(batch: dict) -> torch.Tensor:
    """Return boolean mask [B, L] of receptor chain slots strictly after an observed chain's `<eos>`."""
    ids = batch['input_ids']
    attn = batch['attention_mask'].bool()
    chain_ids = batch['chain_ids']
    pos_ids = batch['position_ids']
    terminal = batch['terminal_mask'].bool()
    bsz, seqlen = ids.shape
    trailing = torch.zeros((bsz, seqlen), dtype=torch.bool, device=ids.device)
    for row in range(bsz):
        term_positions = (terminal[row] & attn[row] & chain_ids[row].ge(0)).nonzero(as_tuple=False).flatten()
        if not len(term_positions):
            continue
        for tpos in term_positions.tolist():
            cid = int(chain_ids[row, tpos].item())
            eos_pos = int(pos_ids[row, tpos].item())
            same_chain = attn[row] & chain_ids[row].eq(cid) & pos_ids[row].gt(eos_pos)
            trailing[row] |= same_chain
    return trailing


class V141BERTCollator(V14BERTCollator):
    """V14BERTCollator with ALL post-`<eos>` trailing slots converted to real `<pad>` (`attention_mask=0`)."""

    def __call__(self, records):
        batch = super().__call__(records)
        trailing = _find_post_eos_trailing_mask(batch)
        if trailing.any():
            pad_id = self.tokenizer.pad_token_id
            batch['input_ids'] = batch['input_ids'].masked_fill(trailing, pad_id)
            batch['attention_mask'] = batch['attention_mask'] & ~trailing
            batch['labels'] = batch['labels'].masked_fill(trailing, -100)
            batch['eligible_mask'] = batch['eligible_mask'] & ~trailing
            batch['target_slot_mask'] = batch['target_slot_mask'] & ~trailing
            if 'type_token_indices' in batch:
                batch['type_token_indices'] = batch['type_token_indices'].masked_fill(trailing, -1)
            if 'grammar_mask' in batch:
                batch['grammar_mask'] = batch['grammar_mask'] & ~trailing
            if 'receptor_residue_mask' in batch:
                batch['receptor_residue_mask'] = batch['receptor_residue_mask'] & ~trailing
        return batch


class V141DiffusionCollator(V14Collator):
    """V14Collator with Ophiuchus-style `<eos>` trailing fill & supervision on observed full-length chains.

    - Observed full-length chains: post-`<eos>` slots hold `eos_token_id` (zero `<mask>` tokens in clean forward!).
      In `train` mode on eligible target chains, these trailing `<eos>` slots are marked `terminal_mask=True`,
      `trailing_eos_mask=True`, `eligible_mask=True`, `labels=eos_token_id`, so full-chain diffusion supervises
      the entire `[1..cap]` canvas (`[1..L]` AA, `[L+1..cap]` `<eos>`).
    - Compact `<cdr3>` TCR fragments: already have zero post-`<eos>` slots (`trailing_eos_mask=False`).
    - Generation mode (`mode='generation'`): hidden target chains have NO `<eos>` yet, so their `[1..cap]`
      slots stay `<mask>` (`attention_mask=1`); observed conditioning chains get clean `<eos>` trailing fill.
    """

    def __call__(self, records):
        batch = super().__call__(records)
        trailing = _find_post_eos_trailing_mask(batch)
        batch['trailing_eos_mask'] = trailing
        if trailing.any():
            eos_id = self.tokenizer.eos_token_id
            batch['input_ids'] = batch['input_ids'].masked_fill(trailing, eos_id)
            batch['terminal_mask'] = batch['terminal_mask'] | trailing
            if self.mode == 'train':
                # Supervise trailing <eos> on the exact same eligible chains whose primary <eos> is supervised
                bsz = batch['input_ids'].shape[0]
                sup_tail = torch.zeros_like(trailing)
                for row in range(bsz):
                    for cid in batch['chain_ids'][row, trailing[row]].unique().tolist():
                        in_chain = batch['chain_ids'][row].eq(cid)
                        # Check if primary <eos> (non-trailing terminal) in this chain is eligible
                        primary_elig = (
                            in_chain & batch['terminal_mask'][row] & ~trailing[row] & batch['eligible_mask'][row]
                        ).any()
                        if primary_elig:
                            sup_tail[row] |= in_chain & trailing[row]
                if sup_tail.any():
                    batch['labels'] = batch['labels'].masked_fill(sup_tail, eos_id)
                    batch['eligible_mask'] = batch['eligible_mask'] | sup_tail
        return batch


def corrupt_views_v141(
    batch: dict,
    tokenizer,
    generator: torch.Generator,
    recipe: DiffusionRecipe,
    *,
    scope: str | None = None,
    chain_task: str | None = None,
    time: float | None = None,
    trailing_eos_total_weight: float = 2.0,
) -> dict:
    """V12/V14 complementary CADD corruption with capped total loss weight on trailing repeated `<eos>`.

    Ensures every trailing `<eos>` slot is supervised (eliminating attention sinks and teaching exact
    variable-length endpoints) without letting ~47 trailing `<eos>` slots dilute AA gradients,
    while preserving exact per-view unit sequence normalization independent of chain length.
    """
    views = _v12_corrupt(batch, tokenizer, generator, recipe, scope=scope, chain_task=chain_task, time=time)
    trailing = views.get('trailing_eos_mask')
    if trailing is not None and trailing.any():
        weights = views['loss_weights'].clone()
        relation = views['explicit_relation_mask'].bool()
        target = views['target_scope'].bool()
        elig = views['eligible_mask'].bool()
        sup_seq = views['labels'].ne(-100) & ~relation
        seq_pop = target & elig
        orig_len = seq_pop.sum(1).float().clamp_min(1.0)
        n_main = (seq_pop & ~trailing).sum(1).float()
        n_tail = (seq_pop & trailing).sum(1).float()
        cap = float(trailing_eos_total_weight)
        eff_len = (n_main + n_tail.clamp_max(cap)).clamp_min(1.0)
        for row in range(weights.shape[0]):
            if n_tail[row] <= 0:
                continue
            renorm = float(orig_len[row] / eff_len[row])
            tail_scale = min(1.0, cap / float(n_tail[row]))
            main_pos = sup_seq[row] & ~trailing[row]
            tail_pos = sup_seq[row] & trailing[row]
            if main_pos.any():
                weights[row, main_pos] *= renorm
            if tail_pos.any():
                weights[row, tail_pos] *= renorm * tail_scale
        views['loss_weights'] = weights
    return views


def bert_components(family_spec=None):
    if family_spec is not None:
        raise ValueError('V14.1 BERT has no family prediction')
    return V141BERTCollator, V141BERTModel, v141_bert_corrupt, BERT_RECIPE


class V141BERTModel(V14BERTModel):
    """V14.1 BERT: V141Backbone (no type_feature_gate) + V14Tokenizer (vocab=51) + real-pad collator."""

    architecture = BERT_ARCHITECTURE
    schema = BERT_SCHEMA
    objective = BERT_OBJECTIVE
    architecture_options = BERT_OPTIONS
    backbone_class = V141Backbone
    recipe = BERT_RECIPE

    @staticmethod
    def _validate_type_features(indices, attention_mask, role_ids, chain_ids):
        # type_feature_gate removed in V14.1; type_token_indices is kept only for interface parity
        return

    def save_research_config(self, directory):
        settings = dict(
            schema=BERT_SCHEMA,
            variant=BERT_OBJECTIVE,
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
        if (settings.get('schema') != BERT_SCHEMA or settings.get('variant') != BERT_OBJECTIVE
                or settings.get('options') != cls.architecture_options
                or settings['base'] != json.loads((directory / 'immune_config.json').read_text())):
            raise ValueError('Not a matching V14.1 BERT checkpoint')
        model = cls(FixedChainConfig(**settings['base']))
        if json.loads((directory / 'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('V14.1 BERT vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model


class V141DiffusionModel(V14DiffusionModel):
    """V14.1 Diffusion: V141Backbone (no type_feature_gate) + V14Tokenizer (vocab=51) + all-<eos> trailing fill."""

    architecture = DIFF_ARCHITECTURE
    schema = DIFF_SCHEMA
    objective = DIFF_OBJECTIVE
    architecture_options = DIFF_OPTIONS
    backbone_class = V141Backbone

    @staticmethod
    def _validate_type_features(indices, attention_mask, role_ids, chain_ids):
        return

    def save_research_config(self, directory):
        settings = dict(
            schema=DIFF_SCHEMA,
            variant=DIFF_OBJECTIVE,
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
        if (settings.get('schema') != DIFF_SCHEMA or settings.get('variant') != DIFF_OBJECTIVE
                or settings.get('options') != cls.architecture_options
                or settings['base'] != json.loads((directory / 'immune_config.json').read_text())):
            raise ValueError('Not a matching V14.1 Diffusion checkpoint')
        model = cls(FixedChainConfig(**settings['base']), DiffusionRecipe(**settings['recipe']))
        if json.loads((directory / 'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('V14.1 Diffusion vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model


def generation_batch_v141(config: FixedChainConfig, records, target_roles):
    """Build V14.1 generation canvases: conditioning chains have clean `<eos>` trailing fill; targets are `<mask>`."""
    supported = {'antibody_heavy', 'antibody_light', 'tcr_beta', 'tcr_alpha', 'nanobody_vhh', 'nanobody_vnar'}
    if not target_roles or not set(target_roles) <= supported:
        raise ValueError('Unsupported generation roles')
    collator = V141DiffusionCollator(config)
    collator.mode = 'generation'
    collator.target_roles = {'antibody_heavy' if r.startswith('nanobody_') else r for r in target_roles}
    return collator(records)


@torch.no_grad()
def sample_v141(
    model: V141DiffusionModel,
    batch: dict,
    target_scope: torch.Tensor,
    *,
    steps: int = 64,
    seed: int = 42,
    temperature: float = 1.0,
    estimator: str = 'weighted',
    algorithm: str = 'entropy',
    allow_eos: bool = False,
) -> dict:
    """V14.1 CADD sampler: trailing slots after a generated `<eos>` are finalized to `<eos>` (never `<mask>`)."""
    if steps < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Invalid sampling steps/temperature')
    if estimator not in ('weighted', 'argmax') or algorithm not in ('origin', 'entropy'):
        raise ValueError('Unknown sampler')
    features = {name: batch[name].clone() for name in INPUT_FEATURES}
    ids = features['input_ids']
    scope = target_scope.to(device=ids.device, dtype=torch.bool)
    if scope.shape != ids.shape or (scope & ~(features['attention_mask'] & features['target_slot_mask'])).any():
        raise ValueError('Target scope must sit inside attended target slots')
    if not scope.any(1).all():
        raise ValueError('Each generation record needs target positions')
    ids[scope] = model.tokenizer.mask_token_id
    if 'explicit_relation_mask' in batch:
        ids[batch['explicit_relation_mask']] = model.tokenizer.mask_token_id
    condition = ids.clone()
    active = scope.clone()
    generator = torch.Generator(device=ids.device).manual_seed(seed)
    embedding = model.backbone.transformer.wte
    state = torch.randn((*ids.shape, model.config.d_model), device=ids.device,
                        dtype=embedding.weight.dtype, generator=generator) * model.diffusion_recipe.noise_scale
    allowed = torch.zeros(model.tokenizer.vocab_size, device=ids.device, dtype=torch.bool)
    allowed[model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')] = True
    allowed[model.tokenizer.eos_token_id] = allow_eos
    original_training = model.training
    model.eval()
    try:
        for index in range(steps):
            t, s = 1 - index / steps, 1 - (index + 1) / steps
            masked = active & ids.eq(model.tokenizer.mask_token_id)
            if not masked.any():
                break
            logits = model.denoise_continuous(features, state, masked).float().masked_fill(~allowed, float('-inf'))
            probabilities = logits.softmax(-1)
            categorical = (logits / temperature).softmax(-1)
            predictions = torch.multinomial(
                categorical.reshape(-1, categorical.shape[-1]), 1, generator=generator
            ).reshape(ids.shape)
            if algorithm == 'origin':
                transfer = masked & (torch.rand(ids.shape, device=ids.device, generator=generator) < 1 - s / t)
            else:
                confidence = (categorical * categorical.clamp_min(1e-30).log()).sum(-1)
                transfer = torch.zeros_like(masked)
                for row in range(len(ids)):
                    remaining = masked[row].nonzero().flatten()
                    desired = math.ceil(int(active[row].sum()) * s)
                    count = max(0, len(remaining) - desired)
                    if count:
                        chosen = confidence[row, remaining].topk(count).indices
                        transfer[row, remaining[chosen]] = True
            ids[transfer] = predictions[transfer]
            if allow_eos:
                for row in range(len(ids)):
                    for chain in features['chain_ids'][row, scope[row]].unique():
                        positions = scope[row] & features['chain_ids'][row].eq(chain)
                        eos = positions & ids[row].eq(model.tokenizer.eos_token_id)
                        if eos.any():
                            end = features['position_ids'][row, eos].min()
                            tail = positions & features['position_ids'][row].gt(end)
                            # V14.1: finalize post-<eos> tail to <eos> (matches training, zero <mask> sink!)
                            ids[row, tail] = model.tokenizer.eos_token_id
                            active[row, tail] = False
            estimate = (
                embedding(logits.argmax(-1)) if estimator == 'argmax'
                else probabilities.to(embedding.weight.dtype) @ embedding.weight
            )
            noise = torch.randn(state.shape, device=state.device, dtype=state.dtype, generator=generator)
            state = (1 - s) * estimate + s * model.diffusion_recipe.noise_scale * noise
        if (active & ids.eq(model.tokenizer.mask_token_id)).any():
            raise RuntimeError('Sampler left unresolved active targets')
        if not torch.equal(ids[~scope], condition[~scope]):
            raise RuntimeError('Sampler modified a fixed condition')
        return dict(input_ids=ids, target_scope=scope, active_scope=active)
    finally:
        model.train(original_training)
