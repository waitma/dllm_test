"""V14.3 immune diffusion: unified all-token CADD noising (no region/chain-task split; all special & target tokens diffused).

Activate pllm, then run unit tests:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B -m pytest \
    /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v14_3.py -q

Preserves all frozen V10, V12, V13, V14, V14.1, and V14.2 source files and checkpoints 100% untouched.

Changes relative to V14.2 Diffusion:
  1. Unified all-token diffusion scope (`all_token_diffusion_mask` + `corrupt_views_v143`):
     - Removes all region/CDR (`cdr_single`, `cdr_multi`, `cdr_full_mask_probability`) and chain-task
       (`first_to_second`, `second_to_first`, `single`, `hidden_condition`) branching.
     - Every attended non-`<pad>`, non-`<mask>`, non-explicit-relation token in the sequence enters
       shared-time CADD diffusion together: receptor amino acids, receptor `<eos>` (primary + trailing),
       target-context amino acids (`antigen`, `peptide`, `mhc`), and ALL grammar/special tokens
       (`<prots>`, `<protd>`, `<ab>`, `<nb>`, `<tcr>`, `<pep>`, `<null>`, `.`, `<unknown>`, `<cdr3>`).
     - Explicit relation tokens (`<binding>`, `<nonbinding>`) remain 100% discrete-masked with zero
       continuous noise (`relation_weight=0.10`) so binding labels never leak into `z_t` or sequence context.
     - Input corruption stays strictly label-independent; explicit `nonbinding` records still supervise
       only the masked relation token via `eligible_mask`.
  2. Expanded `allowed_target` and `denoise_continuous` in `V143DiffusionModel`:
     - `allowed_target` allows all vocabulary tokens except `<pad>` and `<mask>`, giving finite logits
       and CE gradients for `<prots>`, `<protd>`, `<cdr3>`, and all other special tokens when masked.
     - `denoise_continuous` allows CADD continuous states on any attended `<mask>` position.
  3. Retains exact V14.2 backbone (`V13ESMCOutputBackbone` with per-layer `type_feature_gate`),
     parameter counts (77,541,354 for 77M; 304,796,943 for 300M), complementary two-view corruption,
     and capped trailing `<eos>` suffix weight (`trailing_eos_total_weight=2.0`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch

from .model import FixedChainConfig
from .v12_diffusion import INPUT_FEATURES, focal_token_loss
from .v13_airgen import V13ESMCOutputBackbone
from .v14_2 import (
    DIFFUSION_TARGET_CONTEXT_ROLE_IDS,
    DIFFUSION_TARGET_CONTEXT_ROLES,
    DIFF_OPTIONS as V142_DIFF_OPTIONS,
    V142DiffusionCollator,
    V142DiffusionModel,
    context_target_mask,
    diffusion_slot_mask,
    generation_batch_v142 as generation_batch_v143,
    parameter_count,
    sample_v142 as sample_v143,
)
from .v14_diffusion import CDR3_TOKEN, V14DiffusionModel, V14Tokenizer

MODEL_VERSION = 'V14.3'

DIFF_ARCHITECTURE = 'airgen_mint_v14_3_diffusion'
DIFF_SCHEMA = 'immune.fixed_chain.v14_3_cadd_all_token.v1'
DIFF_OBJECTIVE = 'cadd_v14_3_focal_all_eos_tail_typegate_uniform_all_token'
DIFF_OPTIONS = dict(
    V142_DIFF_OPTIONS,
    architecture=DIFF_ARCHITECTURE,
    model_version=MODEL_VERSION,
    noising_scope='uniform_all_attended_tokens_no_region_no_chain_task',
    special_token_diffusion='all_attended_special_tokens_incl_prots_protd_cdr3_ab_nb_tcr_pep_null_sep_unknown',
    target_context_diffusion='always_co_diffused_with_all_tokens',
    allowed_target='all_vocab_except_pad_and_mask',
    explicit_relation='always_masked_zero_continuous_noise',
)


@dataclass(frozen=True)
class V143DiffusionRecipe:
    """Unified all-token CADD diffusion recipe (no scope/chain-task branching)."""

    time_epsilon: float = 0.001
    complementary: bool = True
    continuous_dropout: float = 0.10
    noise_scale: float = 1.0
    focal_gamma: float = 1.0
    reciprocal_offset: float = 0.05
    relation_weight: float = 0.10
    trailing_eos_total_weight: float = 2.0

    def __post_init__(self):
        if not 0 < self.time_epsilon < 0.5:
            raise ValueError('Invalid time interval')
        if not 0 <= self.continuous_dropout <= 1:
            raise ValueError('Invalid continuous_dropout probability')
        for name in ('noise_scale', 'reciprocal_offset', 'relation_weight', 'trailing_eos_total_weight'):
            val = getattr(self, name)
            if not math.isfinite(val) or val <= 0:
                raise ValueError('Invalid positive coefficient: ' + name)
        if not math.isfinite(self.focal_gamma) or self.focal_gamma < 0:
            raise ValueError('Invalid focal gamma')
        if type(self.complementary) is not bool:
            raise ValueError('complementary must be boolean')

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))


class V143DiffusionCollator(V142DiffusionCollator):
    """V142DiffusionCollator with all attended non-pad/non-mask tokens eligible for all-token diffusion.

    - Non-`nonbinding` records: every attended token (`attention_mask=True`, not `<pad>`, not `<mask>`)
      is marked `eligible_mask=True` and supervised in `labels` — including receptor AA, receptor
      primary/trailing `<eos>`, target-context AA (`antigen`, `peptide`, `mhc`), and ALL grammar/special
      tokens (`<prots>`, `<protd>`, `<ab>`, `<nb>`, `<tcr>`, `<pep>`, `<null>`, `.`, `<unknown>`, `<cdr3>`).
    - Explicit `nonbinding` records: only `explicit_relation_mask` (`<nonbinding>`) stays `eligible_mask=True`
      so nonbinding sequences never receive positive generative loss while input corruption remains
      strictly label-independent.
    """

    def __call__(self, records):
        batch = super().__call__(records)
        ids = batch['input_ids']
        attn = batch['attention_mask'].bool()
        explicit_rel = batch['explicit_relation_mask'].bool()
        nonbinding_row = ids.eq(self.tokenizer.special_id('<nonbinding>')).any(1, keepdim=True)
        valid_token = (
            attn
            & ids.ne(self.tokenizer.pad_token_id)
            & ids.ne(self.tokenizer.mask_token_id)
        )
        if self.mode == 'train':
            eligible = torch.where(nonbinding_row, explicit_rel & attn, valid_token)
            batch['eligible_mask'] = eligible
            batch['labels'] = ids.masked_fill(~eligible, -100)
        return batch


def all_token_diffusion_mask(batch: dict, tokenizer) -> torch.Tensor:
    """Return label-independent mask of all attended non-relation tokens entering unified V14.3 diffusion."""
    ids = batch['input_ids']
    attn = batch['attention_mask'].bool()
    relation = batch['explicit_relation_mask'].bool()
    return (
        attn
        & ~relation
        & ids.ne(tokenizer.pad_token_id)
        & ids.ne(tokenizer.mask_token_id)
    )


def corrupt_views_v143(
    batch: dict,
    tokenizer,
    generator: torch.Generator,
    recipe: V143DiffusionRecipe | None = None,
    *,
    time: float | None = None,
    trailing_eos_total_weight: float | None = None,
) -> dict:
    """V14.3 unified all-token complementary CADD corruption.

    No region/CDR selection and no chain-task selection: every attended non-relation token
    (receptor AA, receptor `<eos>` incl. trailing, target-context AA, and ALL special tokens)
    co-diffuses at one shared noise time `t` per record. Explicit relation tokens (`<binding>`,
    `<nonbinding>`) remain 100% discrete-masked with zero continuous noise.
    """
    recipe = recipe or V143DiffusionRecipe()
    clean = batch['input_ids']
    if clean.device.type != 'cpu':
        raise ValueError('Corruption uses a checkpointed CPU generator')

    target = all_token_diffusion_mask(batch, tokenizer)
    if not target.any(1).all():
        raise ValueError('Record has no attended tokens eligible for V14.3 diffusion')

    hidden = torch.zeros_like(target)
    scopes = torch.zeros((len(clean), 1), dtype=torch.long)
    tasks = torch.zeros_like(scopes)
    full = torch.zeros((len(clean), 1), dtype=torch.bool)

    times = recipe.time_epsilon + (1.0 - recipe.time_epsilon) * torch.rand((len(clean), 1), generator=generator)
    if time is not None:
        if not math.isfinite(time) or not 0.0 <= time <= 1.0:
            raise ValueError('Invalid explicit noise time')
        times.fill_(time)

    draws = torch.rand(clean.shape, generator=generator) < times
    relation = batch['explicit_relation_mask'].bool()
    sequence_population = target & batch['eligible_mask'].bool()
    length = sequence_population.sum(1, keepdim=True).clamp_min(1)
    relation_count = relation.sum(1, keepdim=True).clamp_min(1)

    views_list = []
    for view in range(2 if recipe.complementary else 1):
        endpoints = times.eq(0) | times.eq(1)
        view_times = torch.where(endpoints, times, 1.0 - times) if view else times
        chosen = torch.where(endpoints, draws, ~draws) if view else draws
        masked = target & chosen
        supervised = masked & batch['eligible_mask'].bool()
        labels = clean.masked_fill(~(supervised | relation), -100)
        weights = supervised.float() / (view_times + recipe.reciprocal_offset) / length
        weights += recipe.relation_weight * relation.float() / relation_count
        views_list.append(dict(
            batch,
            input_ids=clean.masked_fill(masked | relation, tokenizer.mask_token_id),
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

    cap = float(recipe.trailing_eos_total_weight if trailing_eos_total_weight is None else trailing_eos_total_weight)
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


class V143DiffusionModel(V142DiffusionModel):
    """V14.3 Diffusion: V13ESMCOutputBackbone (with `type_feature_gate`) + unified all-token CADD diffusion."""

    architecture = DIFF_ARCHITECTURE
    schema = DIFF_SCHEMA
    objective = DIFF_OBJECTIVE
    architecture_options = DIFF_OPTIONS
    backbone_class = V13ESMCOutputBackbone

    def __init__(self, config: FixedChainConfig, recipe: V143DiffusionRecipe | None = None):
        v143_recipe = recipe or V143DiffusionRecipe()
        super().__init__(config)
        self.diffusion_recipe = v143_recipe
        self.recipe = v143_recipe.to_dict()
        # Allow predicting every token in vocab=51 except <pad> and <mask> so all special tokens
        # (<prots>, <protd>, <cdr3>, <ab>, <nb>, <tcr>, <pep>, <null>, '.', <unknown>, etc.)
        # receive finite logits and valid CE gradients when diffused.
        allowed = torch.ones(self.tokenizer.vocab_size, dtype=torch.bool)
        allowed[self.tokenizer.pad_token_id] = False
        allowed[self.tokenizer.mask_token_id] = False
        self.register_buffer('allowed_target', allowed, persistent=False)

    @staticmethod
    def _validate_type_features(indices, attention_mask, role_ids, chain_ids):
        return V14DiffusionModel._validate_type_features(indices, attention_mask, role_ids, chain_ids)

    def denoise_continuous(self, features, continuous_state, continuous_mask):
        ids = features['input_ids']
        if continuous_state.shape != (*ids.shape, self.config.d_model) or continuous_mask.shape != ids.shape:
            raise ValueError('Continuous input shape differs')
        valid_mask = ids.eq(self.tokenizer.mask_token_id) & features['attention_mask'].bool()
        if (continuous_mask & ~valid_mask).any():
            raise ValueError('Continuous signal may only enter attended MASK slots')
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
    def from_parent(cls, directory, recipe: V143DiffusionRecipe | None = None):
        """Warm-start V14.3 Diffusion weights from a compatible V14.2 BERT/Diffusion or V14.3 checkpoint."""
        from safetensors.torch import load_file
        directory = Path(directory)
        base = json.loads((directory / 'immune_config.json').read_text())
        model = cls(FixedChainConfig(**base), recipe or V143DiffusionRecipe())
        if json.loads((directory / 'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('Parent checkpoint vocabulary differs from V14.3')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model

    @classmethod
    def from_pretrained(cls, directory):
        from safetensors.torch import load_file
        directory = Path(directory)
        settings = json.loads((directory / 'research_config.json').read_text())
        if (settings.get('schema') != cls.schema or settings.get('variant') != cls.objective
                or settings.get('options') != cls.architecture_options
                or settings['base'] != json.loads((directory / 'immune_config.json').read_text())):
            raise ValueError('Not a matching V14.3 Diffusion checkpoint')
        model = cls(FixedChainConfig(**settings['base']), V143DiffusionRecipe(**settings['recipe']))
        if json.loads((directory / 'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('V14.3 Diffusion vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model


def group_indices_by_length(
    lengths: list[int],
    *,
    views_per_record: int = 2,
    max_tokens_per_microbatch: int = 32768,
    max_views_per_microbatch: int = 128,
    max_len_ratio: float = 1.25,
    max_len_gap: int = 48,
) -> list[tuple[list[int], int]]:
    """Sort record indices by sequence length and partition into tight dynamic-padding micro-batches.

    Every record appears in exactly one group; each group obeys:
      - `len(group) * views_per_record * max_len <= max_tokens_per_microbatch` (except singletons),
      - `len(group) * views_per_record <= max_views_per_microbatch` (except singletons),
      - `max_len <= max(min_len + max_len_gap, int(min_len * max_len_ratio))` so short clusters
        (e.g. CDR3 L~35, VHH L=194, full Ab/TCR L=349) never pad up to long complex tails (L=500..1200+).
    """
    if not lengths:
        raise ValueError('Empty lengths list')
    if views_per_record <= 0 or max_tokens_per_microbatch <= 0 or max_views_per_microbatch <= 0:
        raise ValueError('Microbatch budgets must be positive')
    if max_len_ratio < 1.0 or max_len_gap < 0:
        raise ValueError('Invalid length grouping thresholds')

    order = sorted(range(len(lengths)), key=lambda i: (int(lengths[i]), i))
    groups: list[tuple[list[int], int]] = []
    cur: list[int] = []
    cur_min = 0
    cur_max = 0
    for idx in order:
        seq_len = int(lengths[idx])
        if seq_len <= 0:
            raise ValueError(f'Non-positive effective length {seq_len} at index {idx}')
        new_max = max(cur_max, seq_len)
        new_views = (len(cur) + 1) * views_per_record
        gap_limit = max(cur_min + max_len_gap, int(cur_min * max_len_ratio))
        if cur and (
            new_views * new_max > max_tokens_per_microbatch
            or new_views > max_views_per_microbatch
            or new_max > gap_limit
        ):
            groups.append((cur, cur_max))
            cur = [idx]
            cur_min = seq_len
            cur_max = seq_len
        else:
            if not cur:
                cur_min = seq_len
            cur.append(idx)
            cur_max = new_max
    if cur:
        groups.append((cur, cur_max))
    return groups


def split_batch_into_dynamic_microbatches(
    batch: dict[str, torch.Tensor],
    *,
    views_per_record: int = 2,
    max_tokens_per_microbatch: int = 32768,
    max_views_per_microbatch: int = 128,
    max_len_ratio: float = 1.25,
    max_len_gap: int = 48,
    pad_to_multiple_of: int = 8,
) -> list[dict[str, torch.Tensor]]:
    """Split a collated V14.3 batch into length-clustered, dynamically trimmed micro-batches.

    Mathematically lossless: every attended token (`attention_mask=True`) is preserved intact because
    each micro-batch trims only trailing `<pad>` columns strictly beyond the rightmost attended
    position in that micro-batch (optionally rounded up to `pad_to_multiple_of` within the original
    padded width).
    """
    attn = batch['attention_mask'].bool()
    bsz, full_seq_len = attn.shape
    if bsz == 0:
        raise ValueError('Empty batch')
    # Rightmost attended index + 1 per row (lossless even if internal <pad> ever existed)
    pos = torch.arange(1, full_seq_len + 1, dtype=torch.long, device=attn.device).unsqueeze(0)
    eff_lens = (attn.long() * pos).amax(dim=1).tolist()
    groups = group_indices_by_length(
        eff_lens,
        views_per_record=views_per_record,
        max_tokens_per_microbatch=max_tokens_per_microbatch,
        max_views_per_microbatch=max_views_per_microbatch,
        max_len_ratio=max_len_ratio,
        max_len_gap=max_len_gap,
    )
    microbatches: list[dict[str, torch.Tensor]] = []
    for idxs, max_len in groups:
        if pad_to_multiple_of > 1:
            trim_len = min(full_seq_len, ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of)
        else:
            trim_len = min(full_seq_len, max_len)
        idx_t = torch.tensor(idxs, dtype=torch.long, device=attn.device)
        mb = {}
        for k, v in batch.items():
            t = v.index_select(0, idx_t)
            if t.ndim >= 2 and t.shape[1] == full_seq_len:
                t = t[:, :trim_len]
            mb[k] = t.contiguous()
        microbatches.append(mb)
    return microbatches


class DynamicV143MicrobatchCollator:
    """DataLoader collate_fn returning a list of length-clustered, dynamically trimmed V14.3 micro-batches."""

    def __init__(
        self,
        collator: V143DiffusionCollator,
        *,
        views_per_record: int = 2,
        max_tokens_per_microbatch: int = 32768,
        max_views_per_microbatch: int = 128,
        max_len_ratio: float = 1.25,
        max_len_gap: int = 48,
        pad_to_multiple_of: int = 8,
    ):
        self.collator = collator
        self.views_per_record = int(views_per_record)
        self.max_tokens_per_microbatch = int(max_tokens_per_microbatch)
        self.max_views_per_microbatch = int(max_views_per_microbatch)
        self.max_len_ratio = float(max_len_ratio)
        self.max_len_gap = int(max_len_gap)
        self.pad_to_multiple_of = int(pad_to_multiple_of)

    def __call__(self, records) -> list[dict[str, torch.Tensor]]:
        batch = self.collator(records)
        return split_batch_into_dynamic_microbatches(
            batch,
            views_per_record=self.views_per_record,
            max_tokens_per_microbatch=self.max_tokens_per_microbatch,
            max_views_per_microbatch=self.max_views_per_microbatch,
            max_len_ratio=self.max_len_ratio,
            max_len_gap=self.max_len_gap,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )


__all__ = [
    'CDR3_TOKEN',
    'DIFFUSION_TARGET_CONTEXT_ROLES',
    'DIFFUSION_TARGET_CONTEXT_ROLE_IDS',
    'DIFF_ARCHITECTURE',
    'DIFF_OBJECTIVE',
    'DIFF_OPTIONS',
    'DIFF_SCHEMA',
    'DynamicV143MicrobatchCollator',
    'INPUT_FEATURES',
    'MODEL_VERSION',
    'V143DiffusionCollator',
    'V143DiffusionModel',
    'V143DiffusionRecipe',
    'V14Tokenizer',
    'all_token_diffusion_mask',
    'context_target_mask',
    'corrupt_views_v143',
    'diffusion_slot_mask',
    'focal_token_loss',
    'generation_batch_v143',
    'group_indices_by_length',
    'parameter_count',
    'sample_v143',
    'split_batch_into_dynamic_microbatches',
]
