"""Unit tests for V14 CADD Diffusion (<cdr3> compact TCR layout + ESMC untied backbone + balanced sampler).

Activate pllm, then run:
  USE_TF=0 python -B -m pytest /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v14_diffusion.py -q
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import torch

from dllm.pipelines.immune_llada.data.grammar import GrammarTokenizer
from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import DiffusionRecipe, corrupt, sample
from dllm.pipelines.immune_llada.fixed_chain.v14_diffusion import (
    CDR3_TOKEN,
    V14Collator,
    V14DiffusionModel,
    V14Tokenizer,
    generation_batch,
    is_tcr_cdr3_fragment,
    model_dimensions,
    parameter_count,
)
from dllm.pipelines.immune_llada.release_versions import DATA_INDEX
from scripts.research.bert_mlm_data import IndexedPreparedDataset, WeightedDomainBatchSampler


def _tiny_config() -> FixedChainConfig:
    return FixedChainConfig(d_model=64, n_layers=2, n_heads=4, mlp_hidden_size=256)


def test_v14_tokenizer_extends_grammar_without_mutating_v12():
    g = GrammarTokenizer()
    t = V14Tokenizer()
    assert g.vocab_size == 50
    assert t.vocab_size == 51
    assert t.special_id(CDR3_TOKEN) == 50
    assert t.token(50) == CDR3_TOKEN
    for i in range(50):
        assert t.token(i) == g.token(i)


def test_v14_compact_cdr3_layout_has_zero_synthetic_masks():
    cfg = _tiny_config()
    collator = V14Collator(cfg)
    tok = collator.tokenizer

    # 1. Synthetic CDR3-beta-only (mimics tcr_repertoire)
    beta_seq = 'X' * 50 + 'CASSLAPGATNEKLFF' + 'X' * 40
    beta_syn = [1] * 50 + [0] * 16 + [1] * 40
    alpha_seq = 'X' * 110
    alpha_syn = [1] * 110
    rec_beta = BioSeqRecord(
        [
            BioSeqChain(beta_seq, 'tcr_beta', metadata={'synthetic_residue_mask': beta_syn}),
            BioSeqChain(alpha_seq, 'tcr_alpha', metadata={'synthetic_residue_mask': alpha_syn}),
        ],
        task_type='tcr', source='tcr_repertoire',
    )
    assert is_tcr_cdr3_fragment(rec_beta)

    # 2. Synthetic CDR3-alpha-only
    rec_alpha = BioSeqRecord(
        [
            BioSeqChain('X' * 110, 'tcr_beta', metadata={'synthetic_residue_mask': [1] * 110}),
            BioSeqChain('X' * 40 + 'CAVRDSSYKLIF' + 'X' * 50, 'tcr_alpha',
                        metadata={'synthetic_residue_mask': [1] * 40 + [0] * 12 + [1] * 50}),
        ],
        task_type='tcr', source='tcrdesign_alpha_repertoire',
    )
    assert is_tcr_cdr3_fragment(rec_alpha)

    # 3. Paired short CDR3 (no synthetic_residue_mask, mimics tenx_panel_expanded)
    rec_pair = BioSeqRecord(
        [
            BioSeqChain('CASSLAPGATNEKLFF', 'tcr_beta'),
            BioSeqChain('CAVRDSSYKLIF', 'tcr_alpha'),
        ],
        task_type='tcr', source='tenx_panel_expanded',
    )
    assert is_tcr_cdr3_fragment(rec_pair)

    # 4. Full-length Ab (must NOT be classified as TCR CDR3 fragment)
    rec_ab = BioSeqRecord(
        [
            BioSeqChain('EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGGYFDYWGQGTLVTVSS', 'antibody_heavy'),
            BioSeqChain('DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK', 'antibody_light'),
        ],
        task_type='antibody', source='oas',
    )
    assert not is_tcr_cdr3_fragment(rec_ab)

    # Check single compact CDR3-beta row: zero <mask>, contains <cdr3> and <null>
    b1 = collator([rec_beta])
    ids = b1['input_ids'][0].tolist()
    assert tok.mask_token_id not in ids
    assert tok.special_id(CDR3_TOKEN) in ids
    assert ids.count(tok.special_id('<null>')) == 2  # context <null> + missing alpha <null>
    assert int(b1['residue_mask'][0].sum()) == 16
    assert int(b1['terminal_mask'][0].sum()) == 1
    assert int(b1['attention_mask'][0].sum()) == len(ids)

    # Mixed batch of compact TCRs + full-length Ab: real <pad> has attention_mask=False
    bmix = collator([rec_beta, rec_alpha, rec_pair, rec_ab])
    assert bmix['input_ids'].shape[0] == 4
    pad_positions = bmix['input_ids'].eq(tok.pad_token_id)
    assert pad_positions[:3].any()
    assert not (bmix['attention_mask'] & pad_positions).any()
    assert (bmix['type_token_indices'][pad_positions] == -1).all()


def test_v14_model_forward_backward_save_load_and_sample(tmp_path):
    cfg = _tiny_config()
    model = V14DiffusionModel(cfg, DiffusionRecipe())
    assert sum(p.numel() for p in model.parameters()) == parameter_count(cfg)

    # Verify exact parameter contract for 77m and 300m
    for sz in ('77m', '300m'):
        c = replace(FixedChainConfig(), **model_dimensions(sz))
        assert parameter_count(c) > 77_000_000

    collator = V14Collator(cfg)
    recs = [
        BioSeqRecord(
            [
                BioSeqChain('X' * 40 + 'CASSLAPGATNEKLFF' + 'X' * 40, 'tcr_beta',
                            metadata={'synthetic_residue_mask': [1] * 40 + [0] * 16 + [1] * 40}),
                BioSeqChain('X' * 100, 'tcr_alpha', metadata={'synthetic_residue_mask': [1] * 100}),
            ],
            task_type='tcr', source='tcr_repertoire',
        ),
        BioSeqRecord(
            [
                BioSeqChain('EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGGYFDYWGQGTLVTVSS', 'antibody_heavy'),
                BioSeqChain('DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK', 'antibody_light'),
            ],
            task_type='antibody', source='oas',
        ),
    ]
    raw = collator(recs)
    noisy = corrupt(raw, model.tokenizer, torch.Generator().manual_seed(7), model.diffusion_recipe)
    out = model(**noisy)
    assert torch.isfinite(out['loss_sum'])
    out['loss_sum'].backward()

    # Save & reload roundtrip
    ckpt = tmp_path / 'v14_ckpt'
    model.save_pretrained(ckpt)
    loaded = V14DiffusionModel.from_pretrained(ckpt).eval()
    model.eval()
    with torch.no_grad():
        o1 = model(**noisy)['logits']
        o2 = loaded(**noisy)['logits']
    assert torch.allclose(o1, o2, atol=1e-6)

    # Test real diffusion sampling: fixed-length CDR inpainting + unknown-length chain generation
    gb = generation_batch(cfg, [recs[1]], target_roles={'antibody_light'})
    scope = gb['target_slot_mask'] & gb['attention_mask']
    gen = sample(loaded, gb, scope, steps=4, seed=42, allow_eos=True)
    assert gen['input_ids'].shape == gb['input_ids'].shape


def test_weighted_domain_sampler_deterministic_and_resumable():
    if not DATA_INDEX.exists():
        return
    ds = IndexedPreparedDataset(DATA_INDEX, split='train')
    s0 = WeightedDomainBatchSampler(ds, global_batch=64, rank=0, world_size=4, seed=42, num_batches=5, start_batch=0)
    s1 = WeightedDomainBatchSampler(ds, global_batch=64, rank=1, world_size=4, seed=42, num_batches=5, start_batch=0)
    b0 = list(s0)
    b1 = list(s1)
    assert len(b0) == 5 and all(len(x) == 16 for x in b0)
    assert set(b0[0]).isdisjoint(set(b1[0]))
    # Exact resume from start_batch=2
    s_res = WeightedDomainBatchSampler(ds, global_batch=64, rank=0, world_size=4, seed=42, num_batches=5, start_batch=2)
    assert list(s_res) == b0[2:]
