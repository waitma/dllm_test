"""V12 BERT VESM co-distillation model, two-branch loss, and Complex Scheme A mask.

Activate pllm, then run unit tests:
  USE_TF=0 /project_c20250601/251105016/conda/envs/pllm/bin/python -B -m pytest \
    /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v12_vesm_ab.py -q

Preserves 100% of V12Model ('airgen_mint_v12') architecture, vocabulary, and
parameter names (77,476,073 parameters for '77m') while isolating distilled
checkpoints under schema 'immune.fixed_chain.v12_vesm_distill.v1'.
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from ..data.records import CHAIN_ROLE_TO_ID
from .mlm import selected_loss
from .model import FixedChainConfig
from .region_mlm import AMINO_ACIDS, corrupt as v12_corrupt
from .v12_airgen import INPUT_FEATURES, OPTIONS, SCHEMA as V12_PARENT_SCHEMA, V12Collator, V12Model

SCHEMA = 'immune.fixed_chain.v12_vesm_distill.v1'
OBJECTIVE = 'v12_vesm_codistill_region_mlm_clean_llr'
ACCEPTABLE_PARENT_SCHEMAS = (V12_PARENT_SCHEMA, SCHEMA)
AB_RECEPTOR_ROLE_IDS = (
    CHAIN_ROLE_TO_ID['antibody_heavy'],
    CHAIN_ROLE_TO_ID['antibody_light'],
)
ANTIGEN_ROLE_ID = CHAIN_ROLE_TO_ID['antigen']


@dataclass(frozen=True)
class VESMRecipe:
    """Two-stage curriculum and VESM LLR alignment hyperparameters."""

    domain: str = 'antibody'
    phase1_fraction: float = 0.75
    lambda_v12_phase1: float = 1.0
    lambda_llr_phase1: float = 0.5
    lambda_v12_phase2: float = 0.25
    lambda_llr_phase2: float = 1.0
    lr_phase1: float = 5e-5
    lr_phase2: float = 1e-5
    huber_delta: float = 1.0
    mu_base: float = 0.0
    mu_target: float = 0.0
    sig: float = 1.0
    llr_clip_min: float = -24.0
    llr_clip_max: float = 6.0
    complex_policy: str = 'scheme_a_skip_nonbinding_mask_binding_cdr'

    def __post_init__(self):
        if self.domain not in ('antibody', 'nanobody', 'tcr', 'unified'):
            raise ValueError('Unsupported VESM domain: ' + str(self.domain))
        if not 0.0 < self.phase1_fraction <= 1.0:
            raise ValueError('phase1_fraction must be in (0, 1]')
        for name in ('lambda_v12_phase1', 'lambda_llr_phase1',
                     'lambda_v12_phase2', 'lambda_llr_phase2'):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError('Invalid non-negative loss weight: ' + name)
        for name in ('lr_phase1', 'lr_phase2', 'huber_delta', 'sig'):
            val = getattr(self, name)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError('Invalid positive scalar: ' + name)
        for name in ('mu_base', 'mu_target', 'llr_clip_min', 'llr_clip_max'):
            if not math.isfinite(getattr(self, name)):
                raise ValueError('Invalid finite scalar: ' + name)
        if self.llr_clip_min >= self.llr_clip_max:
            raise ValueError('llr_clip_min must be strictly less than llr_clip_max')

    def phase_weights(self, step: int, max_steps: int) -> tuple[float, float]:
        """Return (lambda_v12, lambda_llr) for 0-indexed optimizer step."""
        phase1_steps = int(round(self.phase1_fraction * max_steps))
        if step < phase1_steps:
            return self.lambda_v12_phase1, self.lambda_llr_phase1
        return self.lambda_v12_phase2, self.lambda_llr_phase2

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))


def compute_complex_scheme_a_mask(raw_batch: dict, tokenizer) -> torch.Tensor:
    """ Enforce Plan Section 3.2 Scheme A residue eligibility on pre-corruption batch.

    1. Explicit `<nonbinding>` rows: entire row is False (skip LLR completely).
    2. Complex rows containing `antigen` (explicit `<binding>` or unlabelled complex):
       - `antigen` observed residues -> True
       - `antibody_heavy`/`antibody_light` FR1-FR4 (`cdr_region_ids == 0`) on chains
         that carry valid IMGT CDR annotations (`(cdr_region_ids > 0).any()`) -> True
       - `antibody_heavy`/`antibody_light` CDR1-CDR3 (`cdr_region_ids > 0`) or
         unannotated complex receptor chains -> False (protect cross-chain recognition).
    3. Pure receptor rows without antigen (`oas` VH+VL / VH / VL):
       - All observed receptor residues -> True.
    """
    ids = raw_batch['input_ids']
    attn = raw_batch['attention_mask'].bool()
    res = raw_batch['residue_mask'].bool()
    roles = raw_batch['role_ids']
    chains = raw_batch['chain_ids']
    cdrs = raw_batch.get('cdr_region_ids', torch.zeros_like(ids))

    aa_ids = torch.tensor(tokenizer.encode_residues(AMINO_ACIDS), device=ids.device, dtype=torch.long)
    is_aa20 = torch.isin(ids, aa_ids) & res & attn

    nonbinding_id = tokenizer.special_id('<nonbinding>')
    is_nonbinding = ids.eq(nonbinding_id).any(dim=1)
    mhc_role_id = CHAIN_ROLE_TO_ID['mhc']
    pep_role_id = CHAIN_ROLE_TO_ID['peptide']
    receptor_role_ids = (
        CHAIN_ROLE_TO_ID['antibody_heavy'],
        CHAIN_ROLE_TO_ID['antibody_light'],
        CHAIN_ROLE_TO_ID['nanobody_vhh'],
        CHAIN_ROLE_TO_ID['tcr_alpha'],
        CHAIN_ROLE_TO_ID['tcr_beta'],
    )
    has_target = (roles.eq(ANTIGEN_ROLE_ID) | roles.eq(mhc_role_id) | roles.eq(pep_role_id)).any(dim=1)

    out = torch.zeros_like(is_aa20)
    is_rec_role = torch.zeros_like(is_aa20)
    for rid in receptor_role_ids:
        is_rec_role |= roles.eq(rid)
    is_target_sup_role = roles.eq(ANTIGEN_ROLE_ID) | roles.eq(mhc_role_id)

    for row in range(ids.shape[0]):
        if is_nonbinding[row]:
            continue
        if not has_target[row]:
            out[row] = is_aa20[row] & is_rec_role[row]
            continue
        # Complex with antigen/pMHC: keep antigen/MHC residues (skip short peptide) + annotated FR1-FR4 only.
        out[row] = is_aa20[row] & is_target_sup_role[row]
        rec_positions = is_aa20[row] & is_rec_role[row]
        for cid in chains[row, rec_positions].unique().tolist():
            if cid < 0:
                continue
            chain_pos = rec_positions & chains[row].eq(cid)
            has_cdr_annotation = (cdrs[row, chain_pos] > 0).any()
            if has_cdr_annotation:
                out[row] |= chain_pos & cdrs[row].eq(0)
    return out


def prepare_vesm_batch(raw_batch: dict, tokenizer, generator: torch.Generator, *,
                       teacher_llr: torch.Tensor | None = None,
                       teacher_llr_mask: torch.Tensor | None = None,
                       mode: str | None = None) -> dict:
    """Build two-branch training batch from clean V12Collator output on CPU.

    - Preserves `clean_input_ids` with explicit relation tokens masked (`<mask>`)
      so clean LLR forward never leaks `<binding>` / `<nonbinding>` ground truth.
    - Runs native `region_mlm.corrupt` for the V12 anchor branch (`input_ids`, `labels`).
    - Combines Complex Scheme A mask with `teacher_llr_mask` into `llr_valid_mask`.
    """
    if raw_batch['input_ids'].device.type != 'cpu':
        raise ValueError('Corruption uses a checkpointed CPU generator')
    raw_ids = raw_batch['input_ids']
    relation = raw_batch['explicit_relation_mask'].bool()
    clean_masked_rel = raw_ids.masked_fill(relation, tokenizer.mask_token_id)
    scheme_a_mask = compute_complex_scheme_a_mask(raw_batch, tokenizer)

    noisy = v12_corrupt(raw_batch, tokenizer, generator, mode=mode)
    if teacher_llr_mask is not None:
        valid_mask = scheme_a_mask & teacher_llr_mask.bool()
    else:
        valid_mask = scheme_a_mask

    aa_ids = tokenizer.encode_residues(AMINO_ACIDS)
    lookup = torch.full((tokenizer.vocab_size,), -1, dtype=torch.long)
    lookup[torch.tensor(aa_ids, dtype=torch.long)] = torch.arange(len(AMINO_ACIDS), dtype=torch.long)
    wt_aa20 = lookup[clean_masked_rel]
    valid_mask = valid_mask & wt_aa20.ge(0)

    if teacher_llr is None:
        teacher_llr = torch.zeros((*raw_ids.shape, len(AMINO_ACIDS)), dtype=torch.float16)
    elif teacher_llr.shape != (*raw_ids.shape, len(AMINO_ACIDS)):
        raise ValueError(f'teacher_llr shape {tuple(teacher_llr.shape)} != {(*raw_ids.shape, len(AMINO_ACIDS))}')

    noisy['clean_input_ids'] = clean_masked_rel
    noisy['clean_wt_aa20'] = wt_aa20
    noisy['llr_valid_mask'] = valid_mask
    noisy['teacher_llr'] = teacher_llr
    return noisy


def compute_aa20_llrs(logits: torch.Tensor, clean_input_ids: torch.Tensor,
                      aa20_token_ids: torch.Tensor, vocab_to_aa20: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract canonical 20-AA logits in FP32 and compute VESM unmasked LLRs.

    Matches `ESMCoDistiller.get_llrs` from `ntranoslab/vesm`:
      LLR_{b,i,a} = log_softmax(s_{b,i})_a - log_softmax(s_{b,i})_{wt}
    Returns `(student_llr [B, L, 20] float32, is_aa20 [B, L] bool)`.
    """
    aa_logits = logits.index_select(-1, aa20_token_ids).float()
    log_probs = F.log_softmax(aa_logits, dim=-1)
    aa_idx = vocab_to_aa20[clean_input_ids]
    is_aa20 = aa_idx.ge(0)
    safe_wt = aa_idx.clamp_min(0)
    wt_log_prob = log_probs.gather(-1, safe_wt.unsqueeze(-1))
    llrs = log_probs - wt_log_prob
    return llrs, is_aa20


def vesm_llr_huber_loss(student_llr: torch.Tensor, teacher_llr: torch.Tensor,
                        wt_aa20: torch.Tensor, llr_valid_mask: torch.Tensor,
                        recipe: VESMRecipe) -> dict:
    """Compute non-WT 19-channel VESM shifted/scaled Huber loss sum in FP32."""
    if student_llr.shape != teacher_llr.shape or student_llr.shape[-1] != 20:
        raise ValueError('LLR tensors must have matching [B, L, 20] shape')
    valid_pos = llr_valid_mask.bool() & wt_aa20.ge(0)
    safe_wt = wt_aa20.clamp_min(0)
    non_wt = ~F.one_hot(safe_wt, num_classes=20).bool()
    entry_mask = valid_pos.unsqueeze(-1) & non_wt

    if not entry_mask.any():
        zero = student_llr[..., 0].nan_to_num(neginf=0.0, posinf=0.0).sum() * 0.0
        return dict(
            llr_loss_sum=zero,
            llr_mse_sum=zero.detach(),
            llr_entries=entry_mask.sum(),
            llr_residues=valid_pos.sum(),
        )

    shifted_stu = (student_llr.float() - recipe.mu_base) / recipe.sig
    shifted_tea = (teacher_llr.float() - recipe.mu_target) / recipe.sig
    diff = shifted_stu - shifted_tea
    sel_diff = diff[entry_mask]
    huber = F.huber_loss(sel_diff, torch.zeros_like(sel_diff),
                         reduction='sum', delta=recipe.huber_delta)
    mse = sel_diff.detach().square().sum()
    return dict(
        llr_loss_sum=huber,
        llr_mse_sum=mse,
        llr_entries=entry_mask.sum(),
        llr_residues=valid_pos.sum(),
    )


class V12VESMModel(V12Model):
    """V12Model trained with two-branch VESM LLR co-distillation + native region_mlm."""

    schema = SCHEMA
    objective = OBJECTIVE
    architecture_options = OPTIONS

    def __init__(self, config: FixedChainConfig, vesm_recipe: VESMRecipe | None = None):
        super().__init__(config)
        self.vesm_recipe = vesm_recipe or VESMRecipe()
        self.recipe = self.vesm_recipe.to_dict()
        aa_ids = torch.tensor(self.tokenizer.encode_residues(AMINO_ACIDS), dtype=torch.long)
        lookup = torch.full((self.tokenizer.vocab_size,), -1, dtype=torch.long)
        lookup[aa_ids] = torch.arange(len(AMINO_ACIDS), dtype=torch.long)
        self.register_buffer('aa20_token_ids', aa_ids, persistent=False)
        self.register_buffer('vocab_to_aa20', lookup, persistent=False)

    @classmethod
    def from_parent(cls, directory, vesm_recipe: VESMRecipe | None = None):
        """Initialize from V12 BERT checkpoint-82688 or a prior Round-1 V12VESMModel."""
        from safetensors.torch import load_file
        directory = Path(directory)
        settings = json.loads((directory / 'research_config.json').read_text())
        if settings.get('schema') not in ACCEPTABLE_PARENT_SCHEMAS:
            raise ValueError('Unsupported parent checkpoint schema: ' + str(settings.get('schema')))
        if settings.get('options') != OPTIONS:
            raise ValueError('Parent V12 architecture options differ')
        base = json.loads((directory / 'immune_config.json').read_text())
        if settings.get('base') != base:
            raise ValueError('Parent immune_config.json disagrees with research_config.json')
        model = cls(FixedChainConfig(**base), vesm_recipe=vesm_recipe)
        if json.loads((directory / 'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('Parent V12 vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model

    @classmethod
    def from_pretrained(cls, directory):
        from safetensors.torch import load_file
        directory = Path(directory)
        settings = json.loads((directory / 'research_config.json').read_text())
        if (settings.get('schema') != SCHEMA
                or settings.get('variant') != OBJECTIVE
                or settings.get('options') != cls.architecture_options
                or settings.get('base') != json.loads((directory / 'immune_config.json').read_text())):
            raise ValueError('Not a matching V12 VESM checkpoint')
        model = cls(FixedChainConfig(**settings['base']), VESMRecipe(**settings['recipe']))
        if json.loads((directory / 'vocabulary.json').read_text()) != [
                model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)]:
            raise ValueError('V12 VESM vocabulary differs')
        model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
        return model

    def clean_aa20_llrs(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run unmasked clean forward (with explicit relations masked) and return AA20 LLRs."""
        clean_ids = batch['clean_input_ids']
        if 'explicit_relation_mask' in batch:
            rel = batch['explicit_relation_mask'].bool()
            if clean_ids[rel].ne(self.tokenizer.mask_token_id).any():
                raise ValueError('Explicit relation tokens must be MASK in clean LLR branch')
        clean_features = {name: (clean_ids if name == 'input_ids' else batch[name])
                          for name in INPUT_FEATURES}
        logits_clean, _ = self.denoise(**clean_features)
        llrs, is_aa20 = compute_aa20_llrs(
            logits_clean, clean_ids, self.aa20_token_ids, self.vocab_to_aa20)
        return llrs, logits_clean, is_aa20

    def forward(self, **batch):
        # Branch 1: Native V12 noisy anchor (70% MLM + 15% CDR mask + 15% CDR mut + relation CE)
        logits_noisy, _ = self.denoise(**self.feature_args(batch))
        v12_loss_sum = selected_loss(logits_noisy, batch['labels'])
        selected = batch['labels'].ne(-100)
        v12_correct = (logits_noisy[selected].argmax(-1).eq(batch['labels'][selected]).sum()
                       if selected.any() else selected.sum())

        # Branch 2: Unmasked clean AA20 LLR distillation
        student_llr, logits_clean, is_aa20 = self.clean_aa20_llrs(batch)
        wt_aa20 = batch.get('clean_wt_aa20')
        if wt_aa20 is None:
            wt_aa20 = self.vocab_to_aa20[batch['clean_input_ids']]
        llr_stats = vesm_llr_huber_loss(
            student_llr, batch['teacher_llr'], wt_aa20,
            batch['llr_valid_mask'] & is_aa20, self.vesm_recipe,
        )
        return dict(
            v12_loss_sum=v12_loss_sum,
            v12_tokens=selected.sum(),
            v12_correct=v12_correct,
            logits=logits_noisy,
            logits_clean=logits_clean,
            student_llr=student_llr,
            **llr_stats,
        )


def load_v12_diffusion_from_any_parent(directory, diffusion_recipe=None):
    """Instantiate V12DiffusionModel from either V12Model or V12VESMModel checkpoint."""
    from .v12_diffusion import V12DiffusionModel
    directory = Path(directory)
    settings = json.loads((directory / 'research_config.json').read_text())
    schema = settings.get('schema')
    if schema == V12_PARENT_SCHEMA:
        return V12DiffusionModel.from_parent(directory, diffusion_recipe)
    if schema == SCHEMA:
        parent = V12VESMModel.from_pretrained(directory)
        model = V12DiffusionModel(parent.config, diffusion_recipe)
        model.load_state_dict(parent.state_dict(), strict=True)
        return model
    raise ValueError('Unsupported diffusion parent schema: ' + str(schema))
