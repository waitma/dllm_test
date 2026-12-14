"""V12 diffusion: choose targets, share one time, add CADD, predict with focal loss.

Activate pllm, then run:
  USE_TF=0 python -B -m pytest /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v12_diffusion.py -q
Training entry: scripts/research/run_v12_diffusion.sh. The BERT backbone and all
parameter names are preserved; this stage has its own checkpoint contract.
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from ..data.records import CHAIN_ROLE_TO_ID
from .model import FixedChainConfig
from .v12_airgen import INPUT_FEATURES, OPTIONS, V12Collator, V12Model

SCHEMA = 'immune.fixed_chain.v12_cadd_focal.v1'
OBJECTIVE = 'v12_shared_time_target_scope_cadd_focal'
SCOPES = ('chain', 'cdr_single', 'cdr_multi')
CHAIN_TASKS = ('joint', 'first_to_second', 'second_to_first', 'single')


@dataclass(frozen=True)
class DiffusionRecipe:
    """Probabilities are conditional on eligible tasks; empty CDR sets use chain."""

    scope_probabilities: tuple = (.50, .25, .25)
    chain_probabilities: tuple = (.60, .15, .15, .10)
    time_epsilon: float = .001
    cdr_full_mask_probability: float = .25
    complementary: bool = True
    continuous_dropout: float = .10
    noise_scale: float = 1.
    focal_gamma: float = 1.
    reciprocal_offset: float = .05
    relation_weight: float = .10

    def __post_init__(self):
        for name, size in (('scope_probabilities', 3), ('chain_probabilities', 4)):
            values = getattr(self, name)
            if (len(values) != size or any(not math.isfinite(x) or x < 0 for x in values)
                    or not math.isclose(sum(values), 1.)):
                raise ValueError('Invalid task probabilities: ' + name)
        if not 0 < self.time_epsilon < .5:
            raise ValueError('Invalid time interval')
        for name in ('continuous_dropout', 'cdr_full_mask_probability'):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError('Invalid probability: ' + name)
        for name in ('noise_scale', 'reciprocal_offset', 'relation_weight'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError('Invalid positive coefficient: ' + name)
        if not math.isfinite(self.focal_gamma) or self.focal_gamma < 0:
            raise ValueError('Invalid focal gamma')
        if type(self.complementary) is not bool:
            raise ValueError('complementary must be boolean')

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))


def _draw(probabilities, generator):
    return int(torch.multinomial(torch.tensor(probabilities), 1, generator=generator))


def choose_targets(batch, generator, recipe, *, scope=None, chain_task=None):
    """Select complete target chains/CDR regions before sampling any noise time.

    Physical chain IDs disambiguate H/L and alpha/beta CDRs. Input selection is
    label independent; the collator's eligibility mask separately excludes
    sequence loss on explicit nonbinding records.
    """
    if scope is not None and scope not in SCOPES:
        raise ValueError('Unknown target scope')
    if chain_task is not None and chain_task not in CHAIN_TASKS:
        raise ValueError('Unknown chain task')
    observed = (batch['residue_mask'] | batch['terminal_mask'])
    observed &= batch['target_slot_mask'] & batch['attention_mask']
    target = torch.zeros_like(observed)
    hidden_condition = torch.zeros_like(observed)
    scopes = torch.zeros((len(observed), 1), dtype=torch.long)
    tasks = torch.zeros_like(scopes)
    first_roles = (CHAIN_ROLE_TO_ID['antibody_heavy'], CHAIN_ROLE_TO_ID['tcr_beta'])
    first = batch['role_ids'].eq(first_roles[0]) | batch['role_ids'].eq(first_roles[1])
    for row in range(len(observed)):
        if not observed[row].any():
            raise ValueError('Record has no observed receptor target')
        groups = []
        for chain in batch['chain_ids'][row, observed[row]].unique().tolist():
            for cdr in (1, 2, 3):
                positions = (observed[row] & batch['residue_mask'][row]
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
            count = 1 if chosen_scope == 1 else int(torch.randint(2, len(groups)+1, (), generator=generator))
            for idx in torch.randperm(len(groups), generator=generator)[:count].tolist():
                target[row] |= groups[idx]
            continue
        parts = (observed[row] & first[row], observed[row] & ~first[row])
        task = CHAIN_TASKS.index(chain_task) if chain_task else _draw(recipe.chain_probabilities, generator)
        if not all(part.any() for part in parts):
            task = 0  # A naturally single-chain record uses its actual chain.
        tasks[row] = task
        if task == 0:
            target[row] = observed[row]
        else:
            selected = 1 if task == 1 else 0
            if task == 3:
                selected = int(torch.randint(2, (), generator=generator))
                other = first[row] if selected else ~first[row]
                hidden_condition[row] = other & batch['target_slot_mask'][row]
            target[row] = parts[selected]
    return target, hidden_condition, scopes, tasks


def corrupt(batch, tokenizer, generator, recipe=None, *, scope=None, chain_task=None,
            time=None):
    """Make CPU views; continuous vectors are built on the model device later.

    One time per record/view is shared by all selected positions. Per-record
    continuous seeds make the objective invariant to microbatch partitioning.
    """
    recipe = recipe or DiffusionRecipe()
    clean = batch['input_ids']
    if clean.device.type != 'cpu':
        raise ValueError('Corruption uses a checkpointed CPU generator')
    target, hidden, scopes, tasks = choose_targets(batch, generator, recipe,
                                                   scope=scope, chain_task=chain_task)
    times = recipe.time_epsilon + (1-recipe.time_epsilon)*torch.rand((len(clean), 1), generator=generator)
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
    views = []
    for view in range(2 if recipe.complementary else 1):
        endpoints = times.eq(0) | times.eq(1)
        view_times = torch.where(endpoints, times, 1-times) if view else times
        chosen = torch.where(endpoints, draws, ~draws) if view else draws
        masked = target & chosen
        supervised = masked & batch['eligible_mask']
        labels = clean.masked_fill(~(supervised | relation), -100)
        weights = supervised.float() / (view_times + recipe.reciprocal_offset) / length
        weights += recipe.relation_weight * relation.float() / relation_count
        views.append(dict(batch, input_ids=clean.masked_fill(masked | hidden | relation, tokenizer.mask_token_id),
            clean_input_ids=clean, labels=labels, loss_weights=weights,
            target_scope=target, continuous_mask=masked, hidden_condition=hidden,
            diffusion_time=view_times, mask_scope=scopes, chain_task=tasks, cdr_full_mask=full,
            continuous_keep=torch.rand(times.shape, generator=generator).ge(recipe.continuous_dropout),
            continuous_seed=torch.randint(0, 2**31-1, times.shape, generator=generator)))
    return {key: torch.cat([view[key] for view in views], 0) for key in views[0]}


def focal_token_loss(logits, labels, weights, gamma):
    """Return sums; ignore labels before CE and retain the focal factor's gradient.

    No smoothing term is evaluated: V12 masks forbidden vocabulary with -inf.
    The caller averages record/view-normalized weights over the global batch.
    """
    if labels.shape != logits.shape[:-1] or weights.shape != labels.shape:
        raise ValueError('Loss shapes differ')
    if not math.isfinite(gamma) or gamma < 0 or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Invalid focal weights')
    selected = labels.ne(-100)
    zero = logits[..., 0].nan_to_num(neginf=0., posinf=0.).sum() * 0
    if not selected.any():
        return dict(loss_sum=zero, ce_sum=zero.detach(), tokens=selected.sum(),
                    correct=selected.sum(), view_loss_sums=zero.expand(len(labels)))
    ce = F.cross_entropy(logits[selected].float(), labels[selected], reduction='none')
    factor = (-torch.expm1(-ce)).pow(gamma) if gamma else torch.ones_like(ce)
    weighted = ce * factor * weights[selected]
    per_view = weighted.new_zeros(len(labels)).scatter_add(0, selected.nonzero(as_tuple=True)[0], weighted)
    return dict(loss_sum=weighted.sum(), ce_sum=ce.detach().sum(), tokens=selected.sum(),
                correct=logits[selected].argmax(-1).eq(labels[selected]).sum(), view_loss_sums=per_view)


class V12DiffusionModel(V12Model):
    """Original V12 parameters with a CADD input and a full-target focal objective."""

    schema = SCHEMA
    objective = OBJECTIVE
    architecture_options = dict(OPTIONS, diffusion_input='masked_target_continuous_add_detached')

    def __init__(self, config, recipe=None):
        super().__init__(config)
        self.diffusion_recipe = recipe or DiffusionRecipe()
        self.recipe = self.diffusion_recipe.to_dict()

    @classmethod
    def from_parent(cls, directory, recipe=None):
        parent = V12Model.from_pretrained(directory)
        model = cls(parent.config, recipe)
        model.load_state_dict(parent.state_dict(), strict=True)
        return model

    @classmethod
    def from_pretrained(cls, directory):
        from safetensors.torch import load_file
        directory = Path(directory)
        settings = json.loads((directory/'research_config.json').read_text())
        if (settings.get('schema') != SCHEMA or settings.get('variant') != OBJECTIVE
                or settings.get('options') != cls.architecture_options
                or settings['base'] != json.loads((directory/'immune_config.json').read_text())):
            raise ValueError('Not a matching V12 diffusion checkpoint')
        model = cls(FixedChainConfig(**settings['base']), DiffusionRecipe(**settings['recipe']))
        if json.loads((directory/'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('Diffusion vocabulary differs')
        model.load_state_dict(load_file(str(directory/'model.safetensors')), strict=True)
        return model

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
        return self._denoise_embedded(hidden, features['attention_mask'], features['chain_ids'],
                                     features['position_ids'], features['type_token_indices'], features['role_ids'])[0]

    def training_continuous_state(self, batch):
        with torch.no_grad():
            clean = self.backbone.transformer.wte(batch['clean_input_ids'])
            noise = torch.stack([torch.randn(clean.shape[1:], device=clean.device, dtype=clean.dtype,
                generator=torch.Generator(device=clean.device).manual_seed(int(seed)))
                for seed in batch['continuous_seed'].flatten()])
            time = batch['diffusion_time'].to(clean.dtype).unsqueeze(-1)
            state = (1-time)*clean + time*self.diffusion_recipe.noise_scale*noise
            return state * batch['continuous_keep'].unsqueeze(-1)

    def forward(self, **batch):
        if (batch['continuous_mask'] & ~batch['target_scope']).any():
            raise ValueError('Continuous input exceeds the selected generation region')
        state = self.training_continuous_state(batch)
        logits = self.denoise_continuous(self.feature_args(batch), state, batch['continuous_mask'])
        return dict(focal_token_loss(logits, batch['labels'], batch['loss_weights'], self.diffusion_recipe.focal_gamma), logits=logits)


def generation_batch(config, records, target_roles):
    """Build full capacity canvases from BioSeqRecords without target lengths.

    Targets can contain placeholder sequences; fixed chains must be observed.
    The legacy reader maps VHH/VNAR privately onto its first (H) slot.
    """
    roles = set(target_roles)
    supported = {'antibody_heavy', 'antibody_light', 'tcr_beta', 'tcr_alpha',
                 'nanobody_vhh', 'nanobody_vnar'}
    if not roles or not roles <= supported:
        raise ValueError('Unsupported generation roles')
    collator = V12Collator(config)
    collator.mode = 'generation'
    collator.target_roles = {'antibody_heavy' if role.startswith('nanobody_') else role for role in roles}
    return collator(records)


@torch.no_grad()
def sample(model, batch, target_scope, *, steps=64, seed=42, temperature=1.,
           estimator='weighted', algorithm='entropy', allow_eos=False):
    """Generate explicit target positions while keeping every condition unchanged.

    For full-chain generation use generation_batch(...) and its target
    slots; for fixed-length CDR recovery pass explicit residue positions.
    Trailing slots after a generated EOS are restored to MASK, matching V12's
    unused canvas. No reference target tokens/lengths enter continuous updates.
    """
    if steps < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Invalid sampling steps/temperature')
    if estimator not in ('weighted', 'argmax') or algorithm not in ('origin', 'entropy'):
        raise ValueError('Unknown sampler')
    features = {name: batch[name].clone() for name in INPUT_FEATURES}
    ids = features['input_ids']
    scope = target_scope.bool()
    if scope.shape != ids.shape or (scope & ~(features['target_slot_mask'] & features['attention_mask'])).any():
        raise ValueError('Generation scope must be within attended target slots')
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
            t, s = 1-index/steps, 1-(index+1)/steps
            masked = active & ids.eq(model.tokenizer.mask_token_id)
            if not masked.any():
                break
            logits = model.denoise_continuous(features, state, masked).float().masked_fill(~allowed, float('-inf'))
            probabilities = logits.softmax(-1)
            categorical = (logits/temperature).softmax(-1)
            predictions = torch.multinomial(categorical.reshape(-1, categorical.shape[-1]), 1,
                                           generator=generator).view_as(ids)
            if algorithm == 'origin':
                transfer = masked & (torch.rand(ids.shape, device=ids.device, generator=generator) < 1-s/t)
            else:
                confidence = (categorical * categorical.clamp_min(1e-30).log()).sum(-1)
                transfer = torch.zeros_like(masked)
                for row in range(len(ids)):
                    remaining = masked[row].nonzero().flatten()
                    desired = math.ceil(int(active[row].sum()) * s)
                    count = max(0, len(remaining)-desired)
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
                            ids[row, tail] = model.tokenizer.mask_token_id
                            active[row, tail] = False
            estimate = embedding(logits.argmax(-1)) if estimator == 'argmax' else probabilities.to(embedding.weight.dtype) @ embedding.weight
            noise = torch.randn(state.shape, device=state.device, dtype=state.dtype, generator=generator)
            state = (1-s)*estimate + s*model.diffusion_recipe.noise_scale*noise
        if (active & ids.eq(model.tokenizer.mask_token_id)).any():
            raise RuntimeError('Sampler left unresolved active targets')
        if not torch.equal(ids[~scope], condition[~scope]):
            raise RuntimeError('Sampler modified a fixed condition')
        return dict(input_ids=ids, target_scope=scope, active_scope=active)
    finally:
        model.train(original_training)
