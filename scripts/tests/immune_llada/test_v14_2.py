"""Unit tests for V14.2 BERT & Diffusion (restored V14 type_feature_gate + V14 LR + V14.1 zero-mask-sink).

Activate pllm, then run:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B -m pytest \
    /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v14_2.py -q
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import DiffusionRecipe
from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import model_dimensions
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import (
    V141BERTModel,
    V141DiffusionModel,
    parameter_count as v141_parameter_count,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_2 import (
    BERT_ARCHITECTURE,
    BERT_SCHEMA,
    DIFF_ARCHITECTURE,
    DIFF_SCHEMA,
    V142BERTCollator,
    V142BERTModel,
    V142DiffusionCollator,
    V142DiffusionModel,
    context_target_mask,
    corrupt_views_v142,
    diffusion_slot_mask,
    generation_batch_v142,
    parameter_count,
    sample_v142,
    v142_bert_corrupt,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_diffusion import parameter_count as v14_parameter_count
from downstream import v13_v14_eval as eval_adapter
from scripts.research.bert_mlm_objectives import for_model
from scripts.research.train_v14_2_bert_ddp import build_arg_parser as build_bert_parser
from scripts.research.train_v14_2_diffusion_ddp import build_arg_parser as build_diff_parser
from scripts.research.v13_zeroshot_eval import _make_collator_for_model
from scripts.research.v14_diffusion_gen_eval import _dispatch_v14_family


def _tiny_config() -> FixedChainConfig:
    return FixedChainConfig(d_model=64, n_layers=2, n_heads=4, mlp_hidden_size=256)


def _sample_records() -> list[BioSeqRecord]:
    return [
        BioSeqRecord(
            [
                BioSeqChain('QVQLVQSGAEVKKPGASVKV', 'antibody_heavy'),
                BioSeqChain('DIQMTQSPSSLSASVGDR', 'antibody_light'),
            ],
            task_type='antibody',
            source='test_ab',
        ),
        BioSeqRecord(
            [BioSeqChain('QVQLVESGGGLVQAGGSLRL', 'nanobody_vhh')],
            task_type='nanobody',
            source='test_nb',
        ),
        BioSeqRecord(
            [
                BioSeqChain('CASSLGQAYEQYF', 'tcr_beta'),
                BioSeqChain('CAVRDNSGNTPLVF', 'tcr_alpha'),
            ],
            task_type='tcr',
            source='test_tcr_cdr3',
        ),
        BioSeqRecord(
            [
                BioSeqChain('QVQLVQSGAEVKKPGASV', 'antibody_heavy'),
                BioSeqChain('DIQMTQSPSSLSASVG', 'antibody_light'),
                BioSeqChain('NITNLCPFGEVFNA', 'antigen'),
            ],
            task_type='antibody_antigen',
            labels={'relation': 'binding'},
            metadata={'relation_supervised': True},
            source='test_complex_bind',
        ),
        BioSeqRecord(
            [
                BioSeqChain('QVQLVQSGAEVKKPGASV', 'antibody_heavy'),
                BioSeqChain('DIQMTQSPSSLSASVG', 'antibody_light'),
                BioSeqChain('NITNLCPFGEVFNA', 'antigen'),
            ],
            task_type='antibody_antigen',
            labels={'relation': 'nonbinding'},
            metadata={'relation_supervised': True},
            source='test_complex_nonbind',
        ),
        BioSeqRecord(
            [
                BioSeqChain('QVQLVESGGGLVQAGGSLRL', 'nanobody_vhh'),
                BioSeqChain('NITNLCPFGEVFNA', 'antigen'),
            ],
            task_type='nanobody_antigen',
            labels={'relation': 'binding'},
            metadata={'relation_supervised': True},
            source='test_nb_ag_bind',
        ),
    ]


def test_exact_parameter_counts_and_type_feature_gates():
    base_cfg = FixedChainConfig()
    cfg77 = replace(base_cfg, **model_dimensions('77m'))
    cfg300 = replace(base_cfg, **model_dimensions('300m'))
    assert parameter_count(cfg77) == v14_parameter_count(cfg77) == 77_541_354
    assert parameter_count(cfg300) == v14_parameter_count(cfg300) == 304_796_943
    assert parameter_count(cfg77) == v141_parameter_count(cfg77) + cfg77.n_layers
    assert parameter_count(cfg300) == v141_parameter_count(cfg300) + cfg300.n_layers

    cfg = _tiny_config()
    bert = V142BERTModel(cfg)
    diff = V142DiffusionModel(cfg, DiffusionRecipe())
    assert sum(p.numel() for p in bert.parameters()) == parameter_count(cfg)
    assert sum(p.numel() for p in diff.parameters()) == parameter_count(cfg)
    for m in (bert, diff):
        gates = [blk.type_feature_gate for blk in m.backbone.transformer.blocks]
        assert len(gates) == cfg.n_layers
        assert all(float(g.item()) == 0.0 for g in gates)


def test_type_feature_signal_transmitted_and_gets_gradients():
    torch.manual_seed(7)
    cfg = _tiny_config()
    recs = _sample_records()[:2]  # Ab (<ab>) + Nb (<nb>)

    # BERT: backward gives non-zero gradient to type_feature_gate and non-zero gate alters receptor hidden states
    bert = V142BERTModel(cfg)
    coll_b = V142BERTCollator(cfg)
    raw_b = coll_b(recs)
    # Zero-mask-sink check: no <mask> in clean forward, post-<eos> is real <pad> (attn=0, type_token_indices=-1)
    assert not raw_b['input_ids'].eq(bert.tokenizer.mask_token_id).any()
    assert not (raw_b['type_token_indices'].ge(0) & ~raw_b['attention_mask']).any()

    noisy_b = v142_bert_corrupt(raw_b, bert.tokenizer, torch.Generator().manual_seed(11))
    out_b = bert(**noisy_b)
    out_b['loss_sum'].backward()
    assert any(
        blk.type_feature_gate.grad is not None and float(blk.type_feature_gate.grad.abs().item()) > 0.0
        for blk in bert.backbone.transformer.blocks
    )

    # Counterfactual check: enabling type_feature_gate changes receptor outputs (proving <ab>/<nb> broadcast works)
    bert.eval()
    with torch.no_grad():
        _, h_zero = bert.denoise(
            raw_b['input_ids'], raw_b['attention_mask'], raw_b['role_ids'],
            raw_b['chain_ids'], raw_b['position_ids'], raw_b['target_slot_mask'],
            raw_b['type_token_indices'], output_hidden_states=True,
        )
        for blk in bert.backbone.transformer.blocks:
            blk.type_feature_gate.fill_(0.5)
        _, h_active = bert.denoise(
            raw_b['input_ids'], raw_b['attention_mask'], raw_b['role_ids'],
            raw_b['chain_ids'], raw_b['position_ids'], raw_b['target_slot_mask'],
            raw_b['type_token_indices'], output_hidden_states=True,
        )
    receptor_mask = raw_b['attention_mask'].bool() & raw_b['chain_ids'].ge(0)
    # Verify BOTH <ab> (row 0) and <nb> (row 1) receptor chains receive the type_feature_gate signal
    assert float((h_active[0, receptor_mask[0]] - h_zero[0, receptor_mask[0]]).abs().max().item()) > 1e-3
    assert float((h_active[1, receptor_mask[1]] - h_zero[1, receptor_mask[1]]).abs().max().item()) > 1e-3

    # Diffusion: backward gives non-zero gradient to type_feature_gate
    diff = V142DiffusionModel(cfg, DiffusionRecipe())
    coll_d = V142DiffusionCollator(cfg)
    raw_d = coll_d(recs)
    assert not raw_d['input_ids'].eq(diff.tokenizer.mask_token_id).any()
    views = corrupt_views_v142(raw_d, diff.tokenizer, torch.Generator().manual_seed(13), diff.diffusion_recipe)
    out_d = diff(**views)
    out_d['loss_sum'].backward()
    assert any(
        blk.type_feature_gate.grad is not None and float(blk.type_feature_gate.grad.abs().item()) > 0.0
        for blk in diff.backbone.transformer.blocks
    )


def test_strict_type_feature_validation_all_domains_and_rejection():
    cfg = _tiny_config()
    recs = _sample_records()

    bert = V142BERTModel(cfg).eval()
    batch_b = V142BERTCollator(cfg)(recs)
    with torch.no_grad():
        noisy_b = v142_bert_corrupt(batch_b, bert.tokenizer, torch.Generator().manual_seed(19))
        res_b = bert(**noisy_b)
        assert torch.isfinite(res_b['loss_sum'])

    # Tampered type_token_indices must be rejected (unlike V14.1 which bypassed validation)
    bad = dict(noisy_b)
    bad['type_token_indices'] = torch.full_like(noisy_b['type_token_indices'], -1)
    with pytest.raises(ValueError, match='type_token_indices'):
        bert(**bad)

    diff = V142DiffusionModel(cfg, DiffusionRecipe()).eval()
    batch_d = V142DiffusionCollator(cfg)(recs)
    with torch.no_grad():
        views = corrupt_views_v142(batch_d, diff.tokenizer, torch.Generator().manual_seed(23), diff.diffusion_recipe)
        res_d = diff(**views)
        assert torch.isfinite(res_d['loss_sum'])

    bad_d = dict(views)
    bad_d['type_token_indices'] = torch.full_like(views['type_token_indices'], -1)
    with pytest.raises(ValueError, match='type_token_indices'):
        diff(**bad_d)


def test_v142_diffusion_sampling_and_dispatch():
    cfg = _tiny_config()
    diff = V142DiffusionModel(cfg, DiffusionRecipe()).eval()
    coll_cls, gen_fn, samp_fn = _dispatch_v14_family(diff)
    assert coll_cls is V142DiffusionCollator
    assert gen_fn is generation_batch_v142
    assert samp_fn is sample_v142

    rec = _sample_records()[0]
    batch = generation_batch_v142(cfg, [rec], target_roles={'antibody_light'})
    target_scope = batch['attention_mask'].bool() & batch['target_slot_mask'].bool() & batch['chain_ids'].eq(1)
    out = sample_v142(diff, batch, target_scope, steps=4, seed=42, allow_eos=True)
    ids = out['input_ids']
    # No unresolved <mask> left in target_scope
    assert not ids[target_scope].eq(diff.tokenizer.mask_token_id).any()


def test_checkpoint_roundtrip_schema_isolation_and_eval_adapters(tmp_path: Path):
    cfg = _tiny_config()
    bert = V142BERTModel(cfg).eval()
    diff = V142DiffusionModel(cfg, DiffusionRecipe()).eval()

    # bert_mlm_objectives + v13_zeroshot_eval dispatch
    c_cls, m_cls, _, _ = for_model(bert)
    assert c_cls is V142BERTCollator and m_cls is V142BERTModel
    assert isinstance(_make_collator_for_model(bert), V142BERTCollator)
    assert isinstance(_make_collator_for_model(diff), V142DiffusionCollator)

    b_dir = tmp_path / 'bert_v142'
    d_dir = tmp_path / 'diff_v142'
    bert.save_pretrained(b_dir)
    diff.save_pretrained(d_dir)
    (b_dir / 'state.json').write_text(json.dumps(dict(step=100)))
    (d_dir / 'state.json').write_text(json.dumps(dict(step=200)))

    # Strict round-trip
    bert2 = V142BERTModel.from_pretrained(b_dir)
    diff2 = V142DiffusionModel.from_pretrained(d_dir)
    assert bert2.schema == BERT_SCHEMA and bert2.architecture == BERT_ARCHITECTURE
    assert diff2.schema == DIFF_SCHEMA and diff2.architecture == DIFF_ARCHITECTURE

    # Cross-version schema isolation: V14.1 must reject V14.2 checkpoints
    with pytest.raises(ValueError):
        V141BERTModel.from_pretrained(b_dir)
    with pytest.raises(ValueError):
        V141DiffusionModel.from_pretrained(d_dir)

    # Downstream eval adapter loads & pools both V14.2 models cleanly
    recs = _sample_records()[:2]
    for ckpt, expected_ver in ((b_dir, 'V14_2_BERT'), (d_dir, 'V14_2_DIFF')):
        loaded, ident = eval_adapter.load_any(ckpt, device='cpu')
        assert ident['architecture_version'] == expected_ver
        bb = eval_adapter.backbone_for(loaded, ident, batch_size=2)
        vecs = bb.vectors(recs)
        assert vecs.shape == (2, cfg.d_model)
        assert torch.isfinite(torch.from_numpy(vecs)).all()


def test_trainer_lr_defaults_match_v14():
    b_args = build_bert_parser().parse_args(['--output', '/tmp/v142_bert_test'])
    assert b_args.peak_lr == pytest.approx(1e-4)
    assert b_args.warmup_steps == 15000
    assert b_args.max_steps == 300000
    assert b_args.beta2 == pytest.approx(0.999)
    assert b_args.min_lr_ratio == pytest.approx(0.0)
    assert b_args.lr_schedule == 'cosine'
    assert b_args.weight_decay == pytest.approx(0.01)

    d_args = build_diff_parser().parse_args(['--output', '/tmp/v142_diff_test'])
    assert d_args.peak_lr == pytest.approx(3e-4)
    assert d_args.warmup_steps == 5000
    assert d_args.max_steps == 150000
    assert d_args.beta2 == pytest.approx(0.98)
    assert d_args.min_lr_ratio == pytest.approx(0.05)
    assert d_args.trailing_eos_weight == pytest.approx(2.0)


def _annotated_ab_ag_record(relation: str = 'binding', multi_antigen: bool = False) -> BioSeqRecord:
    vh_regions = dict(
        FR1='QVQL', CDR1='VQSG', FR2='AEVK', CDR2='KPGA', FR3='SVKV', CDR3='CARDY', FR4='WGQG',
    )
    vl_regions = dict(
        FR1='DIQM', CDR1='TQSP', FR2='SSLS', CDR2='ASVG', FR3='DRVT', CDR3='CQQSY', FR4='FGQG',
    )
    chains = [
        BioSeqChain(''.join(vh_regions.values()), 'antibody_heavy', regions=vh_regions),
        BioSeqChain(''.join(vl_regions.values()), 'antibody_light', regions=vl_regions),
        BioSeqChain('NITNLCPFGEVFNATRFASV', 'antigen'),
    ]
    if multi_antigen:
        chains.append(BioSeqChain('MKLPVRSTGHYW', 'antigen'))
    return BioSeqRecord(
        chains,
        task_type='antibody_antigen',
        labels={'relation': relation},
        metadata={'relation_supervised': True},
        source=f'test_ab_ag_{relation}_{multi_antigen}',
    )


def _tcr_pmhc_record(relation: str = 'binding') -> BioSeqRecord:
    return BioSeqRecord(
        [
            BioSeqChain('MAVMAPRTLVLLLSGALALTQTWAGSHSMRYF', 'mhc'),
            BioSeqChain('IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHP', 'mhc'),
            BioSeqChain('NLVPMVATV', 'peptide'),
            BioSeqChain('E' * 40, 'tcr_beta'),
            BioSeqChain('A' * 38, 'tcr_alpha'),
        ],
        task_type='tcr_pmhc',
        labels={'relation': relation},
        metadata={'relation_supervised': True},
        source=f'test_tcr_pmhc_{relation}',
    )


def test_joint_target_context_co_diffusion_and_conditional_tasks():
    torch.manual_seed(31)
    cfg = _tiny_config()
    diff = V142DiffusionModel(cfg, DiffusionRecipe())
    coll = V142DiffusionCollator(cfg)

    ab_ag = _annotated_ab_ag_record('binding', multi_antigen=False)
    ab_2ag = _annotated_ab_ag_record('binding', multi_antigen=True)
    nb_ag = _sample_records()[5]
    tcr_pmhc = _tcr_pmhc_record('binding')
    tcr_ep = BioSeqRecord(
        [
            BioSeqChain('GILGFVFTL', 'peptide'),
            BioSeqChain('CASSIRSSYEQYF', 'tcr_beta'),
            BioSeqChain('CAGAGSQGNLIF', 'tcr_alpha'),
        ],
        task_type='tcr_epitope',
        labels={'relation': 'binding'},
        metadata={'relation_supervised': True},
        source='test_tcr_ep',
    )

    raw = coll([ab_ag, ab_2ag, nb_ag, tcr_pmhc, tcr_ep])
    ctx_raw = context_target_mask(raw)
    assert ctx_raw.any(1).all()
    # Multi-antigen row (1) must have 2 distinct antigen chain_ids; tcr_pmhc row (3) has 2 MHC + 1 peptide chains
    assert len(raw['chain_ids'][1, ctx_raw[1]].unique()) == 2
    assert len(raw['chain_ids'][3, ctx_raw[3]].unique()) == 3

    # 1. Joint chain diffusion: BOTH receptor and antigen/peptide/mhc participate in target_scope, masking, and loss
    views = corrupt_views_v142(
        raw, diff.tokenizer, torch.Generator().manual_seed(101), diff.diffusion_recipe,
        scope='chain', chain_task='joint', time=0.5,
    )
    ctx_v = context_target_mask(views)
    rec_v = views['attention_mask'].bool() & views['target_slot_mask'].bool()
    assert (ctx_v & ~views['target_scope']).sum().item() == 0
    assert (rec_v & ~views['target_scope']).sum().item() == 0
    # Grammar tokens (chain_ids < 0) are never placed in target_scope
    assert not (views['target_scope'] & views['chain_ids'].lt(0)).any()

    # Complementary views cover every single context residue across view 0 and view 1
    n_rec = raw['input_ids'].shape[0]
    for i in range(n_rec):
        cov = views['continuous_mask'][i] | views['continuous_mask'][i + n_rec]
        assert torch.equal(cov & ctx_v[i], ctx_v[i])
        # Binding records supervise masked context tokens with positive loss weights
        sup_ctx = (views['labels'][i].ne(-100) & ctx_v[i]) | (views['labels'][i + n_rec].ne(-100) & ctx_v[i])
        assert torch.equal(sup_ctx, ctx_v[i])
        assert (views['loss_weights'][i][views['labels'][i].ne(-100) & ctx_v[i]] > 0).all()

    out = diff(**views)
    assert torch.isfinite(out['loss_sum'])
    out['loss_sum'].backward()
    assert any(
        blk.type_feature_gate.grad is not None and float(blk.type_feature_gate.grad.abs().item()) > 0.0
        for blk in diff.backbone.transformer.blocks
    )

    # 2. Non-joint tasks (first_to_second, second_to_first, single, cdr_single, cdr_multi) keep target context 100% clean
    raw_paired = coll([ab_ag, tcr_pmhc])
    for sc, ct in (
        ('chain', 'first_to_second'),
        ('chain', 'second_to_first'),
        ('chain', 'single'),
        ('cdr_single', None),
        ('cdr_multi', None),
    ):
        if sc != 'chain':
            raw_use = coll([ab_ag])  # has full CDR1/2/3 annotations
        else:
            raw_use = raw_paired
        v = corrupt_views_v142(
            raw_use, diff.tokenizer, torch.Generator().manual_seed(202), diff.diffusion_recipe,
            scope=sc, chain_task=ct, time=0.5,
        )
        ctx = context_target_mask(v)
        assert ctx.any()
        assert not (v['target_scope'] & ctx).any()
        assert not (v['continuous_mask'] & ctx).any()
        assert torch.equal(v['input_ids'][ctx], v['clean_input_ids'][ctx])
        assert (v['labels'][ctx] == -100).all()
        assert (v['loss_weights'][ctx] == 0).all()


def test_nonbinding_complex_label_independent_joint_masking_and_relation_only_loss():
    cfg = _tiny_config()
    diff = V142DiffusionModel(cfg, DiffusionRecipe())
    coll = V142DiffusionCollator(cfg)

    bind_ab = _annotated_ab_ag_record('binding')
    nonbind_ab = _annotated_ab_ag_record('nonbinding')
    bind_tcr = _tcr_pmhc_record('binding')
    nonbind_tcr = _tcr_pmhc_record('nonbinding')

    v_bind = corrupt_views_v142(
        coll([bind_ab, bind_tcr]), diff.tokenizer, torch.Generator().manual_seed(303), diff.diffusion_recipe,
        scope='chain', chain_task='joint', time=0.5,
    )
    v_nonbind = corrupt_views_v142(
        coll([nonbind_ab, nonbind_tcr]), diff.tokenizer, torch.Generator().manual_seed(303), diff.diffusion_recipe,
        scope='chain', chain_task='joint', time=0.5,
    )

    # Input corruption is strictly label-independent (including antigen, peptide, mhc, and receptor)
    assert torch.equal(v_bind['target_scope'], v_nonbind['target_scope'])
    assert torch.equal(v_bind['continuous_mask'], v_nonbind['continuous_mask'])
    assert torch.equal(v_bind['input_ids'], v_nonbind['input_ids'])

    # Nonbinding supervises ONLY explicit relation tokens (zero loss on receptor and target-context residues)
    rel = v_nonbind['explicit_relation_mask'].bool()
    assert rel.any(1).all()
    assert torch.equal(v_nonbind['labels'].ne(-100), rel)
    assert (v_nonbind['loss_weights'][~rel] == 0).all()
    assert (v_nonbind['loss_weights'][rel] > 0).all()

    out = diff(**v_nonbind)
    assert torch.isfinite(out['loss_sum'])
    out['loss_sum'].backward()


def test_denoise_continuous_guard_and_target_context_sampling():
    cfg = _tiny_config()
    diff = V142DiffusionModel(cfg, DiffusionRecipe()).eval()
    coll = V142DiffusionCollator(cfg)
    ab_ag = _annotated_ab_ag_record('binding')
    tcr_pmhc = _tcr_pmhc_record('binding')

    # Guard: continuous signal on masked grammar token (<binding>) or unmasked antigen must be rejected
    raw = coll([ab_ag])
    views = corrupt_views_v142(
        raw, diff.tokenizer, torch.Generator().manual_seed(404), diff.diffusion_recipe,
        scope='chain', chain_task='joint', time=0.5,
    )
    feats = diff.feature_args(views)
    state = torch.zeros((*feats['input_ids'].shape, cfg.d_model))
    bad_rel_mask = views['explicit_relation_mask'].bool()
    assert feats['input_ids'][bad_rel_mask].eq(diff.tokenizer.mask_token_id).all()
    with pytest.raises(ValueError, match='MASK receptor or target-context'):
        diff.denoise_continuous(feats, state, bad_rel_mask)

    # 1. Sample antigen only (receptor stays clean and untouched; antigen never emits <eos> even if allow_eos=True)
    ag_batch = generation_batch_v142(cfg, [ab_ag], target_roles={'antigen'})
    ag_scope = ag_batch['generation_scope']
    assert torch.equal(ag_scope, context_target_mask(ag_batch))
    assert not ag_batch['target_slot_mask'].any()
    ag_out = sample_v142(diff, ag_batch, ag_scope, steps=4, seed=42, allow_eos=True)
    ag_ids = ag_out['input_ids']
    aa_ids = set(diff.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'))
    assert all(int(t) in aa_ids for t in ag_ids[ag_scope].tolist())
    assert not ag_ids[ag_scope].eq(diff.tokenizer.eos_token_id).any()
    assert not ag_ids[ag_scope].eq(diff.tokenizer.mask_token_id).any()

    # 2. Sample receptor + antigen jointly with allow_eos=True
    joint_batch = generation_batch_v142(cfg, [ab_ag], target_roles={'antibody_heavy', 'antibody_light', 'antigen'})
    joint_scope = joint_batch['generation_scope']
    assert torch.equal(joint_scope, diffusion_slot_mask(joint_batch))
    joint_out = sample_v142(diff, joint_batch, joint_scope, steps=4, seed=43, allow_eos=True)
    j_ids = joint_out['input_ids']
    assert not j_ids[joint_scope].eq(diff.tokenizer.mask_token_id).any()
    # Antigen portion of joint sampling must contain only 20 standard AAs (never <eos>)
    ag_part = context_target_mask(joint_batch)
    assert all(int(t) in aa_ids for t in j_ids[ag_part].tolist())

    # 3. Sample peptide + mhc on TCR-pMHC
    pmhc_batch = generation_batch_v142(cfg, [tcr_pmhc], target_roles={'peptide', 'mhc'})
    pmhc_scope = pmhc_batch['generation_scope']
    assert torch.equal(pmhc_scope, context_target_mask(pmhc_batch))
    pmhc_out = sample_v142(diff, pmhc_batch, pmhc_scope, steps=4, seed=44, allow_eos=True)
    assert all(int(t) in aa_ids for t in pmhc_out['input_ids'][pmhc_scope].tolist())
