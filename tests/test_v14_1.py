"""Unit and falsification tests for V14.1 (BERT & Diffusion).

Covers:
  1. Exact parameter count & complete deletion of `type_feature_gate`.
  2. Codex Falsification Test 1: BERT suffix `<pad>` (`attention_mask=0`) invariance (`max_diff == 0`).
  3. Codex Falsification Test 2: Diffusion unknown-length generation zero-leakage (two different gold
     VL lengths produce identical inputs, masks, and logits).
  4. Diffusion all-`<eos>` trailing fill, capped trailing `<eos>` loss weight (`2.0`), and exact
     per-view unit normalization.
  5. `sample_v141(..., allow_eos=True)` post-`<eos>` tail finalization to `<eos>` (zero `<mask>` sink).
  6. Save/reload roundtrip and eval/objective dispatcher integration.
"""
from __future__ import annotations

from pathlib import Path
import tempfile

import torch

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v10_airgen_qk_swiglu_bias import swiglu_hidden_size
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import DiffusionRecipe
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import (
    BERT_ARCHITECTURE,
    BERT_OBJECTIVE,
    V141BERTCollator,
    V141BERTModel,
    V141DiffusionCollator,
    V141DiffusionModel,
    corrupt_views_v141,
    generation_batch_v141,
    parameter_count,
    sample_v141,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_diffusion import parameter_count as v14_parameter_count
from downstream.v13_v14_eval import V141BERTBackbone, V141DiffusionBackbone, backbone_cls_for, load_any
from scripts.research.bert_mlm_data import V141_DOMAIN_WEIGHTS
from scripts.research.bert_mlm_objectives import for_model
from scripts.research.v13_zeroshot_eval import _make_collator_for_model


def _tiny_cfg() -> FixedChainConfig:
    return FixedChainConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        mlp_hidden_size=swiglu_hidden_size(64),
        first_chain_capacity=64,
        second_chain_capacity=56,
        full_capacity=64 + 56 + 2,
    )


def _ab_record(vh_len: int = 32, vl_len: int = 24) -> BioSeqRecord:
    vh = ('EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYY' * 2)[:vh_len]
    vl = ('DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPS' * 2)[:vl_len]
    return BioSeqRecord(
        [BioSeqChain(vh, 'antibody_heavy'), BioSeqChain(vl, 'antibody_light')],
        task_type='antibody',
        source='oas',
    )


def _tcr_cdr3_record() -> BioSeqRecord:
    return BioSeqRecord(
        [BioSeqChain('CASSLGQAYEQYF', 'tcr_beta')],
        task_type='tcr',
        source='tcr_repertoire',
    )


def test_v14_1_param_count_and_no_type_feature_gate():
    cfg = _tiny_cfg()
    bert = V141BERTModel(cfg)
    diff = V141DiffusionModel(cfg, DiffusionRecipe())

    expected = parameter_count(cfg)
    assert expected == v14_parameter_count(cfg) - cfg.n_layers
    assert sum(p.numel() for p in bert.parameters()) == expected
    assert sum(p.numel() for p in diff.parameters()) == expected

    for model in (bert, diff):
        names = [n for n, _ in model.named_parameters()]
        assert not any('type_feature_gate' in n for n in names)
        for blk in model.backbone.transformer.blocks:
            assert not hasattr(blk, 'type_feature_gate')

    assert abs(sum(V141_DOMAIN_WEIGHTS.values()) - 1.0) < 1e-9
    assert V141_DOMAIN_WEIGHTS['complex'] <= 0.02
    assert V141_DOMAIN_WEIGHTS['nb_vnar'] <= 0.003


def test_v14_1_bert_falsification_suffix_pad_invariance():
    """Codex Falsification Test 1: post-<eos> real <pad> (attention_mask=0) has exact zero effect."""
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = V141BERTModel(cfg).eval()
    collator = V141BERTCollator(cfg)
    batch = collator([_ab_record(30, 22), _tcr_cdr3_record()])

    mask_id = model.tokenizer.mask_token_id
    pad_id = model.tokenizer.pad_token_id
    attn = batch['attention_mask'].bool()

    # Zero attended <mask> tokens in clean V14.1 BERT batch
    assert not (batch['input_ids'].eq(mask_id) & attn).any()
    # Every unattended slot on full-length Ab holds real <pad> and is excluded from labels/eligible
    unattended_ab = ~attn[0]
    assert unattended_ab.any()
    assert (batch['input_ids'][0, unattended_ab] == pad_id).all()
    assert (batch['labels'][0, unattended_ab] == -100).all()
    assert not batch['eligible_mask'][0, unattended_ab].any()

    # Perturb EVERY unattended slot with arbitrary valid tokens (including <mask> and random AAs)
    perturbed = {k: v.clone() for k, v in batch.items()}
    rand_toks = torch.randint(4, 24, size=batch['input_ids'].shape)
    perturbed['input_ids'] = torch.where(attn, batch['input_ids'], rand_toks)

    with torch.no_grad():
        logits_a, hidden_a = model.denoise(**model.feature_args(batch), output_hidden_states=True)
        logits_b, hidden_b = model.denoise(**model.feature_args(perturbed), output_hidden_states=True)

    diff_hidden = (hidden_a[attn] - hidden_b[attn]).abs().max().item()
    assert diff_hidden == 0.0, f'Expected exact 0 hidden diff, got {diff_hidden}'
    assert torch.equal(logits_a[attn], logits_b[attn]), 'Expected bit-for-bit identical logits on attended slots'


def test_v14_1_diffusion_falsification_unknown_length_zero_leakage():
    """Codex Falsification Test 2: hidden target chain reveals zero information about gold length."""
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    model = V141DiffusionModel(cfg, DiffusionRecipe()).eval()

    r_short = _ab_record(vh_len=34, vl_len=18)
    r_long = _ab_record(vh_len=34, vl_len=44)

    gb_short = generation_batch_v141(cfg, [r_short], target_roles={'antibody_light'})
    gb_long = generation_batch_v141(cfg, [r_long], target_roles={'antibody_light'})

    for key in ('input_ids', 'attention_mask', 'chain_ids', 'position_ids', 'role_ids', 'target_slot_mask'):
        assert torch.equal(gb_short[key], gb_long[key]), f'Length leakage detected in {key}'

    # Conditioning VH chain must have ZERO <mask> tokens (all trailing slots are <eos>)
    vh_slots = gb_short['attention_mask'].bool() & ~gb_short['target_slot_mask'].bool()
    assert not gb_short['input_ids'][vh_slots].eq(model.tokenizer.mask_token_id).any()
    assert gb_short['trailing_eos_mask'].any()
    assert (gb_short['input_ids'][gb_short['trailing_eos_mask']] == model.tokenizer.eos_token_id).all()

    with torch.no_grad():
        logits_s, _ = model.denoise(**model.feature_args(gb_short))
        logits_l, _ = model.denoise(**model.feature_args(gb_long))
    assert torch.equal(logits_s, logits_l)


def test_v14_1_diffusion_all_eos_tail_supervision_and_capped_weight():
    cfg = _tiny_cfg()
    recipe = DiffusionRecipe()
    collator = V141DiffusionCollator(cfg)
    batch = collator([_ab_record(30, 22), _tcr_cdr3_record()])

    tok = collator.tokenizer
    attn = batch['attention_mask'].bool()
    # Zero <mask> tokens anywhere in clean training input
    assert not (batch['input_ids'].eq(tok.mask_token_id) & attn).any()

    # Row 0 (Ab): trailing slots hold <eos> and are supervised
    trail0 = batch['trailing_eos_mask'][0]
    assert int(trail0.sum()) == (cfg.first_chain_capacity - 31) + (cfg.second_chain_capacity - 23)
    assert (batch['input_ids'][0, trail0] == tok.eos_token_id).all()
    assert (batch['labels'][0, trail0] == tok.eos_token_id).all()
    assert batch['eligible_mask'][0, trail0].all()

    # Row 1 (compact <cdr3>): zero trailing <eos> slots
    assert not batch['trailing_eos_mask'][1].any()

    # Corrupt full-chain at t=1.0 and verify exact unit sequence weight & capped trailing <eos> weight
    gen = torch.Generator().manual_seed(123)
    views = corrupt_views_v141(batch, tok, gen, recipe, scope='chain', chain_task='joint', time=1.0,
                               trailing_eos_total_weight=2.0)
    expected_total = 1.0 / (1.0 + recipe.reciprocal_offset)
    # Row 0 (first view) is full Ab joint target
    w0 = views['loss_weights'][0]
    trail_v0 = views['trailing_eos_mask'][0]
    sup_v0 = views['labels'][0].ne(-100) & ~views['explicit_relation_mask'][0].bool()
    total_w = float(w0[sup_v0].sum().item())
    tail_w = float(w0[sup_v0 & trail_v0].sum().item())
    main_count = int((sup_v0 & ~trail_v0).sum().item())
    assert abs(total_w - expected_total) < 1e-5, f'Expected total weight {expected_total}, got {total_w}'
    expected_tail = expected_total * (2.0 / (main_count + 2.0))
    assert abs(tail_w - expected_tail) < 1e-5, f'Expected tail weight {expected_tail}, got {tail_w}'


def test_v14_1_diffusion_sampler_finalizes_tail_to_eos():
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = V141DiffusionModel(cfg, DiffusionRecipe()).eval()
    # Bias lm_head toward <eos> so <eos> is guaranteed to appear during sampling
    with torch.no_grad():
        model.backbone.lm_head[-1].bias.zero_()
        model.backbone.lm_head[-1].bias[model.tokenizer.eos_token_id] = 6.0

    gb = generation_batch_v141(cfg, [_ab_record(32, 24)], target_roles={'antibody_light'})
    scope = gb['target_slot_mask'] & gb['attention_mask']
    out = sample_v141(model, gb, scope, steps=4, seed=42, allow_eos=True)
    pred_scope = out['input_ids'][0, scope[0]]
    # Zero <mask> left in target scope
    assert not pred_scope.eq(model.tokenizer.mask_token_id).any()
    # At least one <eos> sampled and EVERY subsequent position is <eos>
    eos_idx = (pred_scope == model.tokenizer.eos_token_id).nonzero(as_tuple=False).flatten()
    assert len(eos_idx) > 0
    first_eos = int(eos_idx[0].item())
    assert (pred_scope[first_eos:] == model.tokenizer.eos_token_id).all()


def test_v14_1_save_reload_and_dispatcher_roundtrip():
    cfg = _tiny_cfg()
    bert = V141BERTModel(cfg).eval()
    diff = V141DiffusionModel(cfg, DiffusionRecipe()).eval()

    assert bert.variant == BERT_ARCHITECTURE
    assert bert.objective == BERT_OBJECTIVE
    coll_cls, mod_cls, _, _ = for_model(bert)
    assert coll_cls is V141BERTCollator and mod_cls is V141BERTModel
    assert isinstance(_make_collator_for_model(bert), V141BERTCollator)
    assert isinstance(_make_collator_for_model(diff), V141DiffusionCollator)
    assert backbone_cls_for({'architecture_version': 'V14_1_BERT'}) is V141BERTBackbone
    assert backbone_cls_for({'architecture_version': 'V14_1_DIFF'}) is V141DiffusionBackbone

    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / 'checkpoint-1'
        ddir = Path(td) / 'checkpoint-2'
        bert.save_pretrained(bdir)
        diff.save_pretrained(ddir)
        (bdir / 'state.json').write_text('{"step": 1}\n')
        (ddir / 'state.json').write_text('{"step": 2}\n')

        bert2, id_b = load_any(bdir, device='cpu')
        diff2, id_d = load_any(ddir, device='cpu')
        assert id_b['architecture_version'] == 'V14_1_BERT' and isinstance(bert2, V141BERTModel)
        assert id_d['architecture_version'] == 'V14_1_DIFF' and isinstance(diff2, V141DiffusionModel)
        assert backbone_cls_for(id_b) is V141BERTBackbone
        assert backbone_cls_for(id_d) is V141DiffusionBackbone

        for (k1, v1), (k2, v2) in zip(bert.state_dict().items(), bert2.state_dict().items()):
            assert k1 == k2 and torch.equal(v1, v2)
        for (k1, v1), (k2, v2) in zip(diff.state_dict().items(), diff2.state_dict().items()):
            assert k1 == k2 and torch.equal(v1, v2)
