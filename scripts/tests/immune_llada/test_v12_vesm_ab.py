"""Unit tests for V12 VESM co-distillation model, loss, and Complex Scheme A.

Activate pllm, then run:
  USE_TF=0 /project_c20250601/251105016/conda/envs/pllm/bin/python -B -m pytest \
    /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v12_vesm_ab.py -q
"""
from pathlib import Path
import pytest
import torch

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator, V12Model, model_dimensions
from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import (
    AMINO_ACIDS,
    SCHEMA,
    V12VESMModel,
    VESMRecipe,
    compute_complex_scheme_a_mask,
    load_v12_diffusion_from_any_parent,
    prepare_vesm_batch,
)

PARENT_82688 = Path(
    '/project_c20250601/251105016/project/dllm_test/output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'
)


def _tiny_config():
    return FixedChainConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        mlp_hidden_size=256,
        max_length=256,
        first_chain_capacity=64,
        second_chain_capacity=64,
        full_capacity=130,
    )


def _annotated_ab_chain(role: str):
    parts = dict(
        FR1='EVQLVESGG',
        CDR1='GFTFSSYA',
        FR2='MSWVRQAP',
        CDR2='ISGSGGST',
        FR3='YYADSVKGRF',
        CDR3='AKSYGAFDY',
        FR4='WGQGTLV',
    )
    return BioSeqChain(''.join(parts.values()), role, regions=parts)


def test_complex_scheme_a_mask_rules():
    cfg = _tiny_config()
    collator = V12Collator(cfg)

    oas_rec = BioSeqRecord(
        [_annotated_ab_chain('antibody_heavy'), _annotated_ab_chain('antibody_light')],
        task_type='antibody',
        source='oas',
    )
    bind_rec = BioSeqRecord(
        [
            BioSeqChain('ACDEFGHIKLMNPQ', 'antigen'),
            _annotated_ab_chain('antibody_heavy'),
            _annotated_ab_chain('antibody_light'),
        ],
        task_type='antibody_antigen',
        source='asd_antibody',
        labels={'relation': 'binding'},
    )
    nonbind_rec = BioSeqRecord(
        [
            BioSeqChain('ACDEFGHIKLMNPQ', 'antigen'),
            _annotated_ab_chain('antibody_heavy'),
        ],
        task_type='antibody_antigen',
        source='inferred_antigen_antibody',
        labels={'relation': 'nonbinding'},
    )
    unannot_bind_rec = BioSeqRecord(
        [
            BioSeqChain('ACDEFGHIKLMNPQ', 'antigen'),
            BioSeqChain('EVQLVESGGGFTFSSYAMSWVRQAP', 'antibody_heavy'),
        ],
        task_type='antibody_antigen',
        source='asd_antibody',
        labels={'relation': 'binding'},
    )

    raw = collator([oas_rec, bind_rec, nonbind_rec, unannot_bind_rec])
    mask = compute_complex_scheme_a_mask(raw, collator.tokenizer)

    # Row 0 (OAS paired): all observed H + L residues are eligible (56 + 56 = 112)
    assert int(mask[0].sum()) == 2 * len(_annotated_ab_chain('antibody_heavy').sequence)

    # Row 1 (binding complex): Ag (14) + FR1-4 on H (34) + FR1-4 on L (34) = 82; CDRs excluded!
    ag_mask = raw['role_ids'][1].eq(CHAIN_ROLE_TO_ID['antigen']) & raw['residue_mask'][1]
    cdr_mask = raw['cdr_region_ids'][1].gt(0)
    fr_mask = (
        (raw['role_ids'][1].eq(CHAIN_ROLE_TO_ID['antibody_heavy'])
         | raw['role_ids'][1].eq(CHAIN_ROLE_TO_ID['antibody_light']))
        & raw['residue_mask'][1]
        & raw['cdr_region_ids'][1].eq(0)
    )
    assert mask[1, ag_mask].all()
    assert not mask[1, cdr_mask].any()
    assert mask[1, fr_mask].all()
    assert int(mask[1].sum()) == 14 + 34 + 34

    # Row 2 (nonbinding): completely skipped
    assert int(mask[2].sum()) == 0

    # Row 3 (binding complex with unannotated VH): Ag kept (14), unannotated VH skipped (0)
    assert int(mask[3].sum()) == 14


def test_clean_relation_masking_and_wt_zero_llr():
    cfg = _tiny_config()
    model = V12VESMModel(cfg)
    collator = V12Collator(cfg)
    bind_rec = BioSeqRecord(
        [BioSeqChain('ACDEFGHIK', 'antigen'), _annotated_ab_chain('antibody_heavy')],
        task_type='antibody_antigen',
        source='asd_antibody',
        labels={'relation': 'binding'},
    )
    nonbind_rec = BioSeqRecord(
        [BioSeqChain('ACDEFGHIK', 'antigen'), _annotated_ab_chain('antibody_heavy')],
        task_type='antibody_antigen',
        source='asd_antibody',
        labels={'relation': 'nonbinding'},
    )
    raw = collator([bind_rec, nonbind_rec])
    L = raw['input_ids'].shape[1]
    fake_teacher = torch.randn((2, L, 20), dtype=torch.float32)
    batch = prepare_vesm_batch(raw, model.tokenizer, torch.Generator().manual_seed(7), teacher_llr=fake_teacher)

    # Explicit relation positions MUST be masked in clean_input_ids
    rel = batch['explicit_relation_mask']
    assert int(rel.sum()) == 2
    assert batch['clean_input_ids'][rel].eq(model.tokenizer.mask_token_id).all()

    out = model(**batch)
    stu_llr = out['student_llr']
    wt = batch['clean_wt_aa20']
    valid = batch['llr_valid_mask']
    wt_vals = stu_llr[valid].gather(-1, wt[valid].unsqueeze(-1)).detach()
    assert float(wt_vals.abs().max()) < 1e-5
    assert int(out['llr_entries']) == 19 * int(out['llr_residues'])

    # Tampering clean_input_ids to leak <binding> must raise ValueError
    leaked = dict(batch, clean_input_ids=raw['input_ids'].clone())
    with pytest.raises(ValueError, match='Explicit relation tokens must be MASK'):
        model(**leaked)


def test_nonbinding_only_microbatch_and_microbatch_invariance():
    cfg = _tiny_config()
    collator = V12Collator(cfg)
    records = [
        BioSeqRecord(
            [_annotated_ab_chain('antibody_heavy'), _annotated_ab_chain('antibody_light')],
            task_type='antibody',
            source='oas',
        ),
        BioSeqRecord(
            [BioSeqChain('ACDEFGHIKLMN', 'antigen'), _annotated_ab_chain('antibody_heavy')],
            task_type='antibody_antigen',
            source='inferred_antigen_antibody',
            labels={'relation': 'nonbinding'},
        ),
        BioSeqRecord(
            [BioSeqChain('MNPQRSTVWYAC', 'antigen'), _annotated_ab_chain('antibody_heavy')],
            task_type='antibody_antigen',
            source='asd_antibody',
            labels={'relation': 'binding'},
        ),
        BioSeqRecord(
            [BioSeqChain('FGHIKLMNPQRS', 'antigen'), _annotated_ab_chain('antibody_heavy')],
            task_type='antibody_antigen',
            source='inferred_antigen_antibody',
            labels={'relation': 'nonbinding'},
        ),
    ]
    raw = collator(records)
    g_tea = torch.Generator().manual_seed(99)
    teacher_llr = torch.randn((*raw['input_ids'].shape, len(AMINO_ACIDS)), generator=g_tea)
    batch = prepare_vesm_batch(raw, collator.tokenizer, torch.Generator().manual_seed(123), teacher_llr=teacher_llr)

    m_full = V12VESMModel(cfg)
    m_micro = V12VESMModel(cfg)
    m_micro.load_state_dict(m_full.state_dict(), strict=True)
    m_full.eval()
    m_micro.eval()

    denom_v12 = batch['labels'].ne(-100).sum().clamp_min(1)
    denom_llr = (19 * batch['llr_valid_mask'].sum()).clamp_min(1)

    res_full = m_full(**batch)
    loss_full = 1.0 * (res_full['v12_loss_sum'] / denom_v12) + 0.5 * (res_full['llr_loss_sum'] / denom_llr)
    loss_full.backward()

    for idx in range(0, 4, 1):
        part = {k: v[idx:idx + 1] for k, v in batch.items()}
        res_part = m_micro(**part)
        loss_part = 1.0 * (res_part['v12_loss_sum'] / denom_v12) + 0.5 * (res_part['llr_loss_sum'] / denom_llr)
        loss_part.backward()

    max_grad_diff = max(
        float((p1.grad - p2.grad).abs().max())
        for (_, p1), (_, p2) in zip(m_full.named_parameters(), m_micro.named_parameters())
    )
    assert max_grad_diff < 1e-5


def test_save_load_and_diffusion_parent_handoff(tmp_path):
    cfg = _tiny_config()
    base = V12Model(cfg)
    parent_dir = tmp_path / 'v12_parent'
    parent_dir.mkdir()
    base.save_pretrained(parent_dir)

    vesm = V12VESMModel.from_parent(parent_dir, VESMRecipe(lambda_llr_phase1=0.5))
    assert set(vesm.state_dict().keys()) == set(base.state_dict().keys())
    vesm_dir = tmp_path / 'v12_vesm_ckpt'
    vesm_dir.mkdir()
    vesm.save_pretrained(vesm_dir)

    reloaded = V12VESMModel.from_pretrained(vesm_dir)
    assert reloaded.schema == SCHEMA
    for k, v in vesm.state_dict().items():
        assert torch.equal(v, reloaded.state_dict()[k])

    diff_model = load_v12_diffusion_from_any_parent(vesm_dir)
    for k, v in vesm.state_dict().items():
        assert torch.equal(v, diff_model.state_dict()[k])


@pytest.mark.skipif(not PARENT_82688.exists(), reason='checkpoint-82688 not mounted')
def test_real_parent_82688_exact_parameter_contract():
    vesm = V12VESMModel.from_parent(PARENT_82688)
    assert sum(p.numel() for p in vesm.parameters()) == 77476073
    assert model_dimensions('77m') == dict(
        d_model=vesm.config.d_model,
        n_layers=vesm.config.n_layers,
        n_heads=vesm.config.n_heads,
        mlp_hidden_size=vesm.config.mlp_hidden_size,
    )


def test_jagged_memmap_llr_cache_roundtrip(tmp_path):
    import json
    import numpy as np
    from scripts.research.ab_vesm_teachers import (
        AntibodyVESMCollator,
        AntibodyVESMDataset,
        TeacherAdapter,
        TeacherEnsembleSpec,
        export_shard_llr_cache,
        logits_to_aa20_llr,
        materialize_training_batch,
        shard_cache_name,
    )
    from scripts.research.bert_mlm_data import sha

    class DummyTeacher(TeacherAdapter):
        def __init__(self, name: str, seed: int):
            super().__init__(device='cpu', bf16=False)
            self.name = name
            self.seed = seed

        def score_paired_antibodies(self, pairs, *, stepwise_masking=False, batch_size=32):
            out = []
            for i, (vh, vl) in enumerate(pairs):
                g = torch.Generator().manual_seed(self.seed + i)
                lh = logits_to_aa20_llr(torch.randn((len(vh), 20), generator=g), vh) if vh else None
                ll = logits_to_aa20_llr(torch.randn((len(vl), 20), generator=g), vl) if vl else None
                out.append((lh, ll))
            return out

        def score_single_chains(self, chains, *, stepwise_masking=False, batch_size=32):
            out = []
            for i, seq in enumerate(chains):
                g = torch.Generator().manual_seed(self.seed + 1000 + i)
                out.append(logits_to_aa20_llr(torch.randn((len(seq), 20), generator=g), seq))
            return out

    cfg = _tiny_config()
    h_chain = _annotated_ab_chain('antibody_heavy')
    l_chain = _annotated_ab_chain('antibody_light')
    rows = [
        BioSeqRecord(
            [h_chain, l_chain],
            task_type='antibody',
            source='oas',
        ).to_dict(),
        BioSeqRecord(
            [BioSeqChain('ACDEFGHIKLMN', 'antigen'), h_chain],
            task_type='antibody_antigen',
            source='asd_antibody',
            labels={'relation': 'binding'},
        ).to_dict(),
        BioSeqRecord(
            [BioSeqChain('ACDEFGHIKLMN', 'antigen'), h_chain],
            task_type='antibody_antigen',
            source='inferred_antigen_antibody',
            labels={'relation': 'nonbinding'},
        ).to_dict(),
    ]
    shard_file = tmp_path / 'oas_000.jsonl'
    offsets = []
    pos = 0
    with shard_file.open('wb') as f:
        for r in rows:
            b = (json.dumps(r) + '\n').encode()
            offsets.append(pos)
            f.write(b)
            pos += len(b)
    idx_file = tmp_path / 'train_oas_000.npy'
    np.save(idx_file, np.asarray(offsets, dtype=np.uint64))
    shard_spec = dict(
        path=str(shard_file),
        resolved_path=str(shard_file.resolve()),
        source='oas',
        split='train',
        sha256=sha(shard_file),
        index=str(idx_file),
        index_sha256=sha(idx_file),
        records=len(rows),
    )
    index_json = tmp_path / 'index.json'
    index_json.write_text(json.dumps({
        'data_dir': str(tmp_path),
        'shards': [shard_spec],
        'files': {},
        'records': {'train': 3, 'valid': 0},
    }))

    ensemble = TeacherEnsembleSpec(
        ab_teachers=('ours_v12_82688', 'igbert'),
        general_teacher='esmc_600m',
        fr_weights={'ours_v12_82688': 0.25, 'igbert': 0.60, 'esmc_600m': 0.15},
        cdr_weights={'ours_v12_82688': 0.25, 'igbert': 0.75, 'esmc_600m': 0.0},
        ag_weights={'esmc_600m': 1.0},
        teacher_stats={
            'ours_v12_82688': {'mu': -2.5, 'sigma': 1.8},
            'igbert': {'mu': -3.1, 'sigma': 2.2},
            'esmc_600m': {'mu': -2.8, 'sigma': 2.0},
        },
        target_mu=-2.5,
        target_sigma=1.8,
    )
    teachers = {
        'ours_v12_82688': DummyTeacher('ours_v12_82688', 11),
        'igbert': DummyTeacher('igbert', 22),
        'esmc_600m': DummyTeacher('esmc_600m', 33),
    }
    cache_root = tmp_path / 'llr_cache'
    rec = export_shard_llr_cache(
        shard_spec, cache_root / shard_cache_name(shard_spec), cfg, ensemble, teachers
    )
    # Row 0: 59 + 59 = 118; Row 1 (binding): 12 Ag + 34 FR = 46; Row 2 (nonbinding): 0 -> 164
    assert rec['supervised_residues'] == 118 + 46 + 0

    ds = AntibodyVESMDataset(index_json, cache_root, split='train')
    col = AntibodyVESMCollator(cfg)
    collated = col([ds[0], ds[1], ds[2]])
    batch = materialize_training_batch(collated, col.tokenizer, torch.Generator().manual_seed(5))
    assert int(batch['llr_valid_mask'][0].sum()) == 118
    assert int(batch['llr_valid_mask'][1].sum()) == 46
    assert int(batch['llr_valid_mask'][2].sum()) == 0
    model = V12VESMModel(cfg)
    out = model(**batch)
    assert torch.isfinite(out['llr_loss_sum']) and torch.isfinite(out['v12_loss_sum'])

