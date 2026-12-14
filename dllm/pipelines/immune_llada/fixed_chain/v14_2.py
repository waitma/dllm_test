"""V14.2 immune models: V14.1 zero-mask-sink tail + restored V14 `type_feature_gate` & LR + joint target diffusion.

Activate pllm, then run unit tests:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B -m pytest \
    /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v14_2.py -q

Preserves all frozen V10, V12, V13, V14, and V14.1 source files and checkpoints 100% untouched.

Changes relative to V14.1:
  1. Restore per-block `type_feature_gate` broadcast (`V13ESMCOutputBackbone` / `AirGenQKSwiGLUBiasBlock`)
     and strict `_validate_type_features`, so `<ab>` / `<nb>` / `<tcr>` dynamic marker signals are
     transmitted into attended receptor chain slots in every layer (matching V10/V12/V13/V14 exact
     parameter counts: 77,541,354 for 77M and 304,796,943 for 300M).
  2. Restore V14 learning-rate defaults in the V14.2 DDP trainers (`train_v14_2_bert_ddp.py`:
     peak_lr=1e-4, warmup_steps=15000, max_steps=300000, beta2=0.999, cosine->0;
     `train_v14_2_diffusion_ddp.py`: peak_lr=3e-4, warmup_steps=5000, max_steps=150000, beta2=0.98, cosine->5%).
  3. Include non-receptor target chains (`antigen`, `peptide`, `mhc`) in V14.2 Diffusion:
     - During `chain` / `joint` diffusion, receptor chains AND observed target-context chains
       (`antigen`, `peptide`, `mhc`) co-diffuse at a shared noise time (target chains keep their
       observed lengths without fixed canvases or `<eos>`).
     - During `first_to_second`, `second_to_first`, `single`, `cdr_single`, and `cdr_multi` tasks,
       target-context chains stay clean as conditioning context.
     - Selection remains strictly label-independent; nonbinding records still receive relation-only loss.
  4. Retain V14.1 zero-mask-sink trailing slot handling (`V142BERTCollator` real `<pad>` with
     `attention_mask=0` & `type_token_indices=-1`; `V142DiffusionCollator` + `corrupt_views_v142` +
     `sample_v142` supervised repeated `<eos>` tail with capped suffix weight) and V11/V14.1 domain weights.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch

from ..data.records import CHAIN_ROLE_TO_ID
from .model import FixedChainConfig
from .v12_diffusion import (
    CHAIN_TASKS,
    DiffusionRecipe,
    INPUT_FEATURES,
    SCOPES,
    _draw,
)
from .v13_airgen import V13ESMCOutputBackbone
from .v14_1 import (
    V141BERTCollator as V142BERTCollator,
    V141BERTModel,
    V141DiffusionCollator as V142DiffusionCollator,
    V141DiffusionModel,
    v141_bert_corrupt as v142_bert_corrupt,
)
from .v14_bert import (
    OPTIONS as V14_BERT_OPTIONS,
    RECIPE as V14_BERT_RECIPE,
    V14BERTModel,
)
from .v14_diffusion import (
    CDR3_TOKEN,
    OPTIONS as V14_DIFF_OPTIONS,
    V14DiffusionModel,
    V14Tokenizer,
    parameter_count as _v14_parameter_count,
)

MODEL_VERSION = 'V14.2'

DIFFUSION_TARGET_CONTEXT_ROLES = ('antigen', 'peptide', 'mhc')
DIFFUSION_TARGET_CONTEXT_ROLE_IDS = tuple(
    CHAIN_ROLE_TO_ID[role] for role in DIFFUSION_TARGET_CONTEXT_ROLES
)

BERT_ARCHITECTURE = 'airgen_mint_v14_2_bert'
BERT_SCHEMA = 'immune.fixed_chain.v14_2_bert.v1'
BERT_OBJECTIVE = 'binding_mlm_nonbinding_relation_only_v14_2_realpad_typegate'
BERT_OPTIONS = dict(
    V14_BERT_OPTIONS,
    architecture=BERT_ARCHITECTURE,
    model_version=MODEL_VERSION,
    type_feature_gate='restored_per_layer_zero_init',
    full_chain_trailing_padding='real_<pad>_attention_mask_0',
)
BERT_RECIPE = deepcopy(V14_BERT_RECIPE)
BERT_RECIPE['supervision'] = BERT_OBJECTIVE

DIFF_ARCHITECTURE = 'airgen_mint_v14_2_diffusion'
DIFF_SCHEMA = 'immune.fixed_chain.v14_2_cadd_cdr3.v1'
DIFF_OBJECTIVE = 'cadd_v14_2_focal_all_eos_tail_typegate_joint_target'
DIFF_OPTIONS = dict(
    V14_DIFF_OPTIONS,
    architecture=DIFF_ARCHITECTURE,
    model_version=MODEL_VERSION,
    type_feature_gate='restored_per_layer_zero_init',
    full_chain_trailing_padding='supervised_repeated_<eos>_capped_weight',
    target_context_diffusion='joint_task_co_diffusion_antigen_peptide_mhc_observed_length',
)


def parameter_count(config: FixedChainConfig) -> int:
    """Exact V14.2 parameter count = V14 parameter count (includes `n_layers` restored `type_feature_gate` scalars)."""
    return _v14_parameter_count(config)


def context_target_mask(features: dict) -> torch.Tensor:
    """Return attended chain positions for non-receptor target chains (`antigen`, `peptide`, `mhc`)."""
    role_ids = features['role_ids']
    context = torch.zeros_like(features['attention_mask'], dtype=torch.bool)
    for rid in DIFFUSION_TARGET_CONTEXT_ROLE_IDS:
        context |= role_ids.eq(rid)
    return context & features['attention_mask'].bool() & features['chain_ids'].ge(0)


def diffusion_slot_mask(features: dict) -> torch.Tensor:
    """Return attended positions eligible for diffusion masking and CADD continuous noise."""
    return (
        (features['attention_mask'].bool() & features['target_slot_mask'].bool())
        | context_target_mask(features)
    )


def choose_targets_v142(batch: dict, generator: torch.Generator, recipe: DiffusionRecipe, *,
                        scope: str | None = None, chain_task: str | None = None):
    """Select diffusion targets before sampling noise time; `joint` co-diffuses receptor + target context.

    - `scope='chain'` & `chain_task='joint'`: co-diffuses observed receptor slots AND observed
      target-context chains (`antigen`, `peptide`, `mhc`) at one shared noise time.
    - `first_to_second`, `second_to_first`, `single`, `cdr_single`, and `cdr_multi`: diffuses only
      the selected receptor chain/CDR positions while keeping `antigen`/`peptide`/`mhc` clean.
    - Input target selection is strictly label-independent; `eligible_mask` separately gates loss so
      explicit nonbinding records supervise only the masked relation token.
    """
    if scope is not None and scope not in SCOPES:
        raise ValueError('Unknown target scope')
    if chain_task is not None and chain_task not in CHAIN_TASKS:
        raise ValueError('Unknown chain task')
    observed_receptor = (batch['residue_mask'] | batch['terminal_mask'])
    observed_receptor &= batch['target_slot_mask'] & batch['attention_mask']
    observed_context = context_target_mask(batch) & batch['residue_mask'].bool()
    target = torch.zeros_like(observed_receptor)
    hidden_condition = torch.zeros_like(observed_receptor)
    scopes = torch.zeros((len(observed_receptor), 1), dtype=torch.long)
    tasks = torch.zeros_like(scopes)
    first_roles = (CHAIN_ROLE_TO_ID['antibody_heavy'], CHAIN_ROLE_TO_ID['tcr_beta'])
    first = batch['role_ids'].eq(first_roles[0]) | batch['role_ids'].eq(first_roles[1])
    for row in range(len(observed_receptor)):
        if not observed_receptor[row].any():
            raise ValueError('Record has no observed receptor target')
        groups = []
        for chain in batch['chain_ids'][row, observed_receptor[row]].unique().tolist():
            for cdr in (1, 2, 3):
                positions = (observed_receptor[row] & batch['residue_mask'][row]
                             & batch['chain_ids'][row].eq(chain)
                             & batch['cdr_region_ids'][row].eq(cdr))
                if positions.any():
                    groups.append(positions)
        chosen_scope = SCOPES.index(scope) if scope else _draw(recipe.scope_probabilities, generator)
        if len(groups) < (2 if chosen_scope == 2 else 1):
            if scope and chosen_scope:
                raise ValueError('Requested CDR scope lacks complete observed annotations')
            chosen_scope = 0
        scopes[row] = chosen_scope
        if chosen_scope:
            count = 1 if chosen_scope == 1 else int(torch.randint(2, len(groups) + 1, (), generator=generator))
            for idx in torch.randperm(len(groups), generator=generator)[:count].tolist():
                target[row] |= groups[idx]
            continue
        parts = (observed_receptor[row] & first[row], observed_receptor[row] & ~first[row])
        task = CHAIN_TASKS.index(chain_task) if chain_task else _draw(recipe.chain_probabilities, generator)
        if not all(part.any() for part in parts):
            task = 0  # Naturally single-chain receptor uses joint (co-diffusing target context when present).
        tasks[row] = task
        if task == 0:
            target[row] = observed_receptor[row] | observed_context[row]
        else:
            selected = 1 if task == 1 else 0
            if task == 3:
                selected = int(torch.randint(2, (), generator=generator))
                other = first[row] if selected else ~first[row]
                hidden_condition[row] = other & batch['target_slot_mask'][row]
            target[row] = parts[selected]
    return target, hidden_condition, scopes, tasks


def corrupt_views_v142(
    batch: dict,
    tokenizer,
    generator: torch.Generator,
    recipe: DiffusionRecipe | None = None,
    *,
    scope: str | None = None,
    chain_task: str | None = None,
    time: float | None = None,
    trailing_eos_total_weight: float = 2.0,
) -> dict:
    """V14.2 complementary CADD corruption: joint receptor+target-context diffusion + capped trailing `<eos>` weight."""
    recipe = recipe or DiffusionRecipe()
    clean = batch['input_ids']
    if clean.device.type != 'cpu':
        raise ValueError('Corruption uses a checkpointed CPU generator')
    target, hidden, scopes, tasks = choose_targets_v142(
        batch, generator, recipe, scope=scope, chain_task=chain_task,
    )
    times = recipe.time_epsilon + (1 - recipe.time_epsilon) * torch.rand((len(clean), 1), generator=generator)
    full = scopes.ne(0) & (torch.rand(times.shape, generator=generator) < recipe.cdr_full_mask_probability)
    times[full] = 1.
    if time is not None:
        if not math.isfinite(time) or not 0 <= time <= 1:
            raise ValueError('Invalid explicit noise time')
        times.fill_(time)
        full = scopes.ne(0) & times.eq(1)
    draws = torch.rand(clean.shape, generator=generator) < times
    relation = batch['explicit_relation_mask']
    sequence_population = target & batch['eligible_mask']
    length = sequence_population.sum(1, keepdim=True).clamp_min(1)
    relation_count = relation.sum(1, keepdim=True).clamp_min(1)
    views_list = []
    for view in range(2 if recipe.complementary else 1):
        endpoints = times.eq(0) | times.eq(1)
        view_times = torch.where(endpoints, times, 1 - times) if view else times
        chosen = torch.where(endpoints, draws, ~draws) if view else draws
        masked = target & chosen
        supervised = masked & batch['eligible_mask']
        labels = clean.masked_fill(~(supervised | relation), -100)
        weights = supervised.float() / (view_times + recipe.reciprocal_offset) / length
        weights += recipe.relation_weight * relation.float() / relation_count
        views_list.append(dict(
            batch,
            input_ids=clean.masked_fill(masked | hidden | relation, tokenizer.mask_token_id),
            clean_input_ids=clean,
            labels=labels,
            loss_weights=weights,
            target_scope=target,
            continuous_mask=masked,
            hidden_condition=hidden,
            diffusion_time=view_times,
            mask_scope=scopes,
            chain_task=tasks,
            cdr_full_mask=full,
            continuous_keep=torch.rand(times.shape, generator=generator).ge(recipe.continuous_dropout),
            continuous_seed=torch.randint(0, 2**31 - 1, times.shape, generator=generator),
        ))
    views = {key: torch.cat([v[key] for v in views_list], 0) for key in views_list[0]}

    trailing = views.get('trailing_eos_mask')
    if trailing is not None and trailing.any():
        weights = views['loss_weights'].clone()
        relation_v = views['explicit_relation_mask'].bool()
        target_v = views['target_scope'].bool()
        elig_v = views['eligible_mask'].bool()
        sup_seq = views['labels'].ne(-100) & ~relation_v
        seq_pop = target_v & elig_v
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
        raise ValueError('V14.2 BERT has no family prediction')
    return V142BERTCollator, V142BERTModel, v142_bert_corrupt, BERT_RECIPE


class V142BERTModel(V141BERTModel):
    """V14.2 BERT: V13ESMCOutputBackbone (with `type_feature_gate`) + V14Tokenizer (vocab=51) + real-pad collator."""

    architecture = BERT_ARCHITECTURE
    schema = BERT_SCHEMA
    objective = BERT_OBJECTIVE
    architecture_options = BERT_OPTIONS
    backbone_class = V13ESMCOutputBackbone
    recipe = BERT_RECIPE

    @staticmethod
    def _validate_type_features(indices, attention_mask, role_ids, chain_ids):
        return V14BERTModel._validate_type_features(indices, attention_mask, role_ids, chain_ids)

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
            raise ValueError('Not a matching V14.2 BERT checkpoint')
        model = cls(FixedChainConfig(**settings['base']))
        if json.loads((directory / 'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('V14.2 BERT vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model


class V142DiffusionModel(V141DiffusionModel):
    """V14.2 Diffusion: V13ESMCOutputBackbone (with `type_feature_gate`) + joint target-context CADD + all-<eos> tail."""

    architecture = DIFF_ARCHITECTURE
    schema = DIFF_SCHEMA
    objective = DIFF_OBJECTIVE
    architecture_options = DIFF_OPTIONS
    backbone_class = V13ESMCOutputBackbone

    @staticmethod
    def _validate_type_features(indices, attention_mask, role_ids, chain_ids):
        return V14DiffusionModel._validate_type_features(indices, attention_mask, role_ids, chain_ids)

    def denoise_continuous(self, features, continuous_state, continuous_mask):
        ids = features['input_ids']
        if continuous_state.shape != (*ids.shape, self.config.d_model) or continuous_mask.shape != ids.shape:
            raise ValueError('Continuous input shape differs')
        valid_mask = ids.eq(self.tokenizer.mask_token_id) & diffusion_slot_mask(features)
        if (continuous_mask & ~valid_mask).any():
            raise ValueError('Continuous signal may only enter MASK receptor or target-context slots')
        self._validate_target_features(
            features['role_ids'], features['chain_ids'], features['position_ids'], features['target_slot_mask'],
        )
        self._validate_type_features(
            features['type_token_indices'], features['attention_mask'], features['role_ids'], features['chain_ids'],
        )
        hidden = self.backbone.transformer.wte(ids) + self.role_embeddings(features['role_ids'])
        hidden = hidden + continuous_state.to(hidden.dtype) * continuous_mask.unsqueeze(-1)
        return self._denoise_embedded(
            hidden, features['attention_mask'], features['chain_ids'],
            features['position_ids'], features['type_token_indices'], features['role_ids'],
        )[0]

    def save_research_config(self, directory):
        settings = dict(
            schema=self.schema,
            variant=self.objective,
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
        if cls is V142DiffusionModel and settings.get('schema') == V142FixedContextDiffusionModel.schema:
            cls = V142FixedContextDiffusionModel
        if (settings.get('schema') != cls.schema or settings.get('variant') != cls.objective
                or settings.get('options') != cls.architecture_options
                or settings['base'] != json.loads((directory / 'immune_config.json').read_text())):
            raise ValueError('Not a matching V14.2 Diffusion checkpoint')
        model = cls(FixedChainConfig(**settings['base']), DiffusionRecipe(**settings['recipe']))
        if json.loads((directory / 'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('V14.2 Diffusion vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model


class V142FixedContextDiffusionModel(V142DiffusionModel):
    """V14.2 weights with V12 receptor-only corruption and clean conditioning chains."""

    schema = 'immune.fixed_chain.v14_2_cadd_fixed_context.v1'
    objective = 'cadd_v14_2_focal_all_eos_tail_typegate_fixed_context'
    architecture_options = dict(DIFF_OPTIONS, target_context_diffusion='fixed_condition')
    denoise_continuous = V14DiffusionModel.denoise_continuous


def generation_batch_v142(config: FixedChainConfig, records, target_roles):
    """Build V14.2 generation canvases supporting receptor roles and/or target-context roles (`antigen`/`peptide`/`mhc`).

    - Receptor target roles get unknown-length full-capacity `<mask>` canvases (`target_slot_mask=True`).
    - Conditioning receptor chains get clean `<eos>` trailing fill.
    - Target-context roles (`antigen`, `peptide`, `mhc`) keep their observed lengths and have their
      residues masked with `<mask>`. `batch['generation_scope']` marks the full set of target slots.
    """
    receptor_supported = {'antibody_heavy', 'antibody_light', 'tcr_beta', 'tcr_alpha', 'nanobody_vhh', 'nanobody_vnar'}
    context_supported = set(DIFFUSION_TARGET_CONTEXT_ROLES)
    roles = set(target_roles)
    if not roles or not roles <= (receptor_supported | context_supported):
        raise ValueError('Unsupported generation roles')
    rec_roles = roles & receptor_supported
    ctx_roles = roles & context_supported
    collator = V142DiffusionCollator(config)
    if rec_roles:
        collator.mode = 'generation'
        collator.target_roles = {'antibody_heavy' if r.startswith('nanobody_') else r for r in rec_roles}
    else:
        collator.mode = 'representation'
        collator.target_roles = set()
    batch = collator(records)
    if not rec_roles:
        batch['labels'] = torch.full_like(batch['labels'], -100)
    receptor_scope = batch['target_slot_mask'].bool() & batch['attention_mask'].bool()
    if ctx_roles:
        ctx_mask = torch.zeros_like(batch['attention_mask'], dtype=torch.bool)
        for role in ctx_roles:
            ctx_mask |= batch['role_ids'].eq(CHAIN_ROLE_TO_ID[role])
        ctx_mask &= batch['attention_mask'].bool() & batch['chain_ids'].ge(0) & batch['residue_mask'].bool()
        batch['input_ids'] = batch['input_ids'].masked_fill(ctx_mask, collator.tokenizer.mask_token_id)
        batch['labels'] = batch['labels'].masked_fill(ctx_mask, -100)
        batch['generation_scope'] = receptor_scope | ctx_mask
    else:
        batch['generation_scope'] = receptor_scope
    return batch


@torch.no_grad()
def sample_v142(
    model: V142DiffusionModel,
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
    """V14.2 CADD sampler supporting receptor slots AND observed-length target-context chains (`antigen`/`peptide`/`mhc`).

    - Receptor fixed-capacity slots (`target_slot_mask=True`): allow `<eos>` when `allow_eos=True` and
      finalize post-`<eos>` slots to `<eos>` (zero `<mask>` sink).
    - Target-context chains (`antigen`/`peptide`/`mhc`, `target_slot_mask=False`): fixed observed-length
      sampling over the 20 standard amino acids (`<eos>` is always disallowed on context chains).
    """
    if steps < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Invalid sampling steps/temperature')
    if estimator not in ('weighted', 'argmax') or algorithm not in ('origin', 'entropy'):
        raise ValueError('Unknown sampler')
    features = {name: batch[name].clone() for name in INPUT_FEATURES}
    ids = features['input_ids']
    scope = target_scope.to(device=ids.device, dtype=torch.bool)
    if scope.shape != ids.shape or (scope & ~diffusion_slot_mask(features)).any():
        raise ValueError('Target scope must sit inside attended receptor or target-context slots')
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
    aa_allowed = torch.zeros(model.tokenizer.vocab_size, device=ids.device, dtype=torch.bool)
    aa_allowed[model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')] = True
    eos_allowed = aa_allowed.clone()
    eos_allowed[model.tokenizer.eos_token_id] = bool(allow_eos)
    can_eos = features['target_slot_mask'].bool() if allow_eos else torch.zeros_like(scope)
    pos_allowed = torch.where(
        can_eos.unsqueeze(-1),
        eos_allowed.view(1, 1, -1),
        aa_allowed.view(1, 1, -1),
    )
    original_training = model.training
    model.eval()
    try:
        for index in range(steps):
            t, s = 1 - index / steps, 1 - (index + 1) / steps
            masked = active & ids.eq(model.tokenizer.mask_token_id)
            if not masked.any():
                break
            logits = model.denoise_continuous(features, state, masked).float().masked_fill(~pos_allowed, float('-inf'))
            probabilities = logits.softmax(-1)
            categorical = (logits / temperature).softmax(-1)
            predictions = torch.multinomial(
                categorical.reshape(-1, categorical.shape[-1]), 1, generator=generator,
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
                receptor_scope = scope & features['target_slot_mask'].bool()
                for row in range(len(ids)):
                    for chain in features['chain_ids'][row, receptor_scope[row]].unique():
                        positions = receptor_scope[row] & features['chain_ids'][row].eq(chain)
                        eos = positions & ids[row].eq(model.tokenizer.eos_token_id)
                        if eos.any():
                            end = features['position_ids'][row, eos].min()
                            tail = positions & features['position_ids'][row].gt(end)
                            # Finalize post-<eos> receptor tail to <eos> (matches training, zero <mask> sink)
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


__all__ = [
    'BERT_ARCHITECTURE',
    'BERT_OBJECTIVE',
    'BERT_OPTIONS',
    'BERT_RECIPE',
    'BERT_SCHEMA',
    'CDR3_TOKEN',
    'DIFFUSION_TARGET_CONTEXT_ROLES',
    'DIFFUSION_TARGET_CONTEXT_ROLE_IDS',
    'DIFF_ARCHITECTURE',
    'DIFF_OBJECTIVE',
    'DIFF_OPTIONS',
    'DIFF_SCHEMA',
    'MODEL_VERSION',
    'V142BERTCollator',
    'V142BERTModel',
    'V142DiffusionCollator',
    'V142DiffusionModel',
    'V14Tokenizer',
    'bert_components',
    'choose_targets_v142',
    'context_target_mask',
    'corrupt_views_v142',
    'diffusion_slot_mask',
    'generation_batch_v142',
    'parameter_count',
    'sample_v142',
    'v142_bert_corrupt',
]
