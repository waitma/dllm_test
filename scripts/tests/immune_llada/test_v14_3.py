"""Unit tests for V14.3 unified all-token CADD Diffusion (no region/chain-task split; all special & target tokens diffused).

Activate pllm, then run:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B -m pytest \
    /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v14_3.py -q
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import DiffusionRecipe
from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import model_dimensions
from dllm.pipelines.immune_llada.fixed_chain.v14_2 import (
    V142BERTModel,
    V142DiffusionModel,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_3 import (
    DIFF_ARCHITECTURE,
    DIFF_SCHEMA,
    DynamicV143MicrobatchCollator,
    V143DiffusionCollator,
    V143DiffusionModel,
    V143DiffusionRecipe,
    all_token_diffusion_mask,
    context_target_mask,
    corrupt_views_v143,
    generation_batch_v143,
    group_indices_by_length,
    parameter_count,
    sample_v143,
    split_batch_into_dynamic_microbatches,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_diffusion import parameter_count as v14_parameter_count
from downstream import v13_v14_eval as eval_adapter
from scripts.research.bert_mlm_data import WeightedDomainBatchSampler
from scripts.research.train_v14_3_diffusion_ddp import build_arg_parser as build_v143_parser
from scripts.research.v13_zeroshot_eval import _make_collator_for_model
from scripts.research.v14_diffusion_gen_eval import _dispatch_v14_family


def _tiny_config() -> FixedChainConfig:
    return FixedChainConfig(d_model=64, n_layers=2, n_heads=4, mlp_hidden_size=256)


def _sample_records() -> list[BioSeqRecord]:
    vh_regions = dict(
        FR1='QVQL', CDR1='VQSG', FR2='AEVK', CDR2='KPGA', FR3='SVKV', CDR3='CARDY', FR4='WGQG',
    )
    vl_regions = dict(
        FR1='DIQM', CDR1='TQSP', FR2='SSLS', CDR2='ASVG', FR3='DRVT', CDR3='CQQSY', FR4='FGQG',
    )
    return [
        BioSeqRecord(
            [
                BioSeqChain(''.join(vh_regions.values()), 'antibody_heavy', regions=vh_regions),
                BioSeqChain(''.join(vl_regions.values()), 'antibody_light', regions=vl_regions),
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
                BioSeqChain(''.join(vh_regions.values()), 'antibody_heavy', regions=vh_regions),
                BioSeqChain(''.join(vl_regions.values()), 'antibody_light', regions=vl_regions),
                BioSeqChain('NITNLCPFGEVFNATRFASV', 'antigen'),
            ],
            task_type='antibody_antigen',
            labels={'relation': 'binding'},
            metadata={'relation_supervised': True},
            source='test_ab_ag_bind',
        ),
        BioSeqRecord(
            [
                BioSeqChain(''.join(vh_regions.values()), 'antibody_heavy', regions=vh_regions),
                BioSeqChain(''.join(vl_regions.values()), 'antibody_light', regions=vl_regions),
                BioSeqChain('NITNLCPFGEVFNATRFASV', 'antigen'),
            ],
            task_type='antibody_antigen',
            labels={'relation': 'nonbinding'},
            metadata={'relation_supervised': True},
            source='test_ab_ag_nonbind',
        ),
        BioSeqRecord(
            [
                BioSeqChain('MAVMAPRTLVLLLSGALALTQTWAGSHSMRYF', 'mhc'),
                BioSeqChain('NLVPMVATV', 'peptide'),
                BioSeqChain('CASSIRSSYEQYF', 'tcr_beta'),
                BioSeqChain('CAGAGSQGNLIF', 'tcr_alpha'),
            ],
            task_type='tcr_pmhc',
            labels={'relation': 'binding'},
            metadata={'relation_supervised': True},
            source='test_tcr_pmhc_bind',
        ),
    ]


def _tok_id(tok, name: str) -> int:
    if name == '.':
        return tok.chain_separator_id()
    if name == '<eos>':
        return tok.eos_token_id
    return tok.special_id(name)


def test_exact_parameter_counts_and_allowed_target():
    base_cfg = FixedChainConfig()
    cfg77 = replace(base_cfg, **model_dimensions('77m'))
    cfg300 = replace(base_cfg, **model_dimensions('300m'))
    assert parameter_count(cfg77) == v14_parameter_count(cfg77) == 77_541_354
    assert parameter_count(cfg300) == v14_parameter_count(cfg300) == 304_796_943

    cfg = _tiny_config()
    model = V143DiffusionModel(cfg, V143DiffusionRecipe())
    assert sum(p.numel() for p in model.parameters()) == parameter_count(cfg)

    tok = model.tokenizer
    assert int(model.allowed_target.sum()) == tok.vocab_size - 2
    assert not bool(model.allowed_target[tok.pad_token_id])
    assert not bool(model.allowed_target[tok.mask_token_id])
    for sp in ('<prots>', '<protd>', '<ab>', '<nb>', '<tcr>', '<pep>', '<null>', '.', '<unknown>', '<cdr3>', '<eos>', '<binding>', '<nonbinding>'):
        assert bool(model.allowed_target[_tok_id(tok, sp)]), f'{sp} must be allowed in V14.3'


def test_uniform_all_token_noising_includes_special_and_target_tokens_no_region_split():
    cfg = _tiny_config()
    model = V143DiffusionModel(cfg, V143DiffusionRecipe())
    coll = V143DiffusionCollator(cfg)
    tok = model.tokenizer
    recs = _sample_records()
    raw = coll(recs)

    target = all_token_diffusion_mask(raw, tok)
    attn = raw['attention_mask'].bool()
    rel = raw['explicit_relation_mask'].bool()

    # Every single attended non-relation token enters noise (no region / chain-task exclusion)
    assert torch.equal(target, attn & ~rel)

    # Specifically verify all special tokens, receptor AA, receptor <eos> (incl. trailing), and target-context AA are in target
    ctx = context_target_mask(raw) & raw['residue_mask'].bool()
    assert ctx.any()
    assert (ctx & ~target).sum().item() == 0

    special_names = ('<prots>', '<protd>', '<ab>', '<nb>', '<tcr>', '<pep>', '<null>', '.', '<unknown>', '<cdr3>')
    for sp in special_names:
        tid = _tok_id(tok, sp)
        pos = raw['input_ids'].eq(tid) & attn
        assert pos.any(), f'Expected test records to contain {sp}'
        assert (pos & ~target).sum().item() == 0, f'{sp} must be in V14.3 diffusion target'

    # At time=1.0: 100% of attended non-relation tokens are masked AND receive continuous noise;
    # explicit relation tokens are masked with ZERO continuous noise.
    views_t1 = corrupt_views_v143(raw, tok, torch.Generator().manual_seed(11), model.diffusion_recipe, time=1.0)
    assert not views_t1['hidden_condition'].any()
    assert (views_t1['mask_scope'] == 0).all()
    assert (views_t1['chain_task'] == 0).all()
    assert not views_t1['cdr_full_mask'].any()

    v_attn = views_t1['attention_mask'].bool()
    v_rel = views_t1['explicit_relation_mask'].bool()
    v_target = views_t1['target_scope'].bool()
    assert torch.equal(views_t1['continuous_mask'], v_target)
    assert not (views_t1['continuous_mask'] & v_rel).any()
    assert views_t1['input_ids'][v_attn].eq(tok.mask_token_id).all()

    # Non-nonbinding rows supervise EVERY attended token (incl. <prots>, <protd>, <cdr3>, target AA, receptor AA/EOS)
    # Explicit nonbinding row (index 4 and its complementary copy index 4 + len(recs)) supervises ONLY <nonbinding>
    n = len(recs)
    for row_idx in range(2 * n):
        orig_idx = row_idx % n
        row_labels = views_t1['labels'][row_idx]
        if orig_idx == 4:
            # nonbinding: relation-only loss, label-independent corruption
            assert torch.equal(row_labels.ne(-100), v_rel[row_idx])
            assert torch.equal(v_target[row_idx], v_target[row_idx - 1])  # same layout as binding Ab-Ag
        else:
            assert torch.equal(row_labels.ne(-100), v_attn[row_idx])


def test_complementary_two_views_and_finite_backward_gradients():
    torch.manual_seed(17)
    cfg = _tiny_config()
    model = V143DiffusionModel(cfg, V143DiffusionRecipe())
    coll = V143DiffusionCollator(cfg)
    recs = _sample_records()
    raw = coll(recs)

    views = corrupt_views_v143(raw, model.tokenizer, torch.Generator().manual_seed(23), model.diffusion_recipe)
    n = len(recs)
    assert views['input_ids'].shape[0] == 2 * n

    # Complementary views cover 100% of target positions with disjoint masks (for interior t)
    m0 = views['continuous_mask'][:n]
    m1 = views['continuous_mask'][n:]
    t_mask = views['target_scope'][:n]
    assert torch.equal(m0 | m1, t_mask)
    assert not (m0 & m1).any()

    # Forward + backward produces strictly finite loss and non-zero gradients across backbone, type_feature_gate, and special-token lm_head rows
    out = model(**views)
    assert torch.isfinite(out['loss_sum'])
    assert torch.isfinite(out['ce_sum'])
    assert int(out['tokens']) > 0
    out['loss_sum'].backward()

    assert any(
        blk.type_feature_gate.grad is not None and float(blk.type_feature_gate.grad.abs().item()) > 0.0
        for blk in model.backbone.transformer.blocks
    )
    lm_weight_grad = model.backbone.lm_head[-1].weight.grad
    assert lm_weight_grad is not None and torch.isfinite(lm_weight_grad).all()
    for sp in ('<prots>', '<protd>', '<ab>', '<nb>', '<tcr>', '<cdr3>', '.'):
        tid = _tok_id(model.tokenizer, sp)
        assert float(lm_weight_grad[tid].abs().sum().item()) > 0.0, f'Expected non-zero lm_head grad for {sp}'


def test_trailing_eos_weight_cap_preserved():
    cfg = _tiny_config()
    recipe = V143DiffusionRecipe(trailing_eos_total_weight=2.0, complementary=False)
    coll = V143DiffusionCollator(cfg)
    ab = _sample_records()[0]
    raw = coll([ab])
    views = corrupt_views_v143(raw, coll.tokenizer, torch.Generator().manual_seed(31), recipe, time=1.0)

    trailing = views['trailing_eos_mask'][0]
    sup = views['labels'][0].ne(-100) & ~views['explicit_relation_mask'][0]
    main_pos = sup & ~trailing
    tail_pos = sup & trailing
    assert int(tail_pos.sum()) > 10
    w_main = float(views['loss_weights'][0, main_pos].sum().item())
    w_tail = float(views['loss_weights'][0, tail_pos].sum().item())
    # At t=1.0, sum of all sequence token weights equals 1 / (1.0 + reciprocal_offset)
    expected_total = 1.0 / (1.0 + recipe.reciprocal_offset)
    assert (w_main + w_tail) == pytest.approx(expected_total, rel=1e-5)
    # Tail share equals 2.0 / (n_main + 2.0)
    n_main = float(main_pos.sum().item())
    assert w_tail / (w_main + w_tail) == pytest.approx(2.0 / (n_main + 2.0), rel=1e-5)


def test_checkpoint_roundtrip_parent_transfer_isolation_and_eval_adapters(tmp_path: Path):
    cfg = _tiny_config()
    v143 = V143DiffusionModel(cfg, V143DiffusionRecipe()).eval()
    v142_diff = V142DiffusionModel(cfg, DiffusionRecipe()).eval()
    v142_bert = V142BERTModel(cfg).eval()

    d143 = tmp_path / 'diff_v143'
    d142 = tmp_path / 'diff_v142'
    b142 = tmp_path / 'bert_v142'
    v143.save_pretrained(d143)
    v142_diff.save_pretrained(d142)
    v142_bert.save_pretrained(b142)
    (d143 / 'state.json').write_text(json.dumps(dict(step=300)))

    # Strict round-trip
    loaded = V143DiffusionModel.from_pretrained(d143)
    assert loaded.schema == DIFF_SCHEMA and loaded.architecture == DIFF_ARCHITECTURE

    # Cross-version schema isolation
    with pytest.raises(ValueError):
        V142DiffusionModel.from_pretrained(d143)
    with pytest.raises(ValueError):
        V143DiffusionModel.from_pretrained(d142)

    # Warm-start from V14.2 BERT and V14.2 Diffusion checkpoints via from_parent
    from_b = V143DiffusionModel.from_parent(b142)
    from_d = V143DiffusionModel.from_parent(d142)
    assert torch.equal(from_b.backbone.transformer.wte.weight, v142_bert.backbone.transformer.wte.weight)
    assert torch.equal(from_d.backbone.transformer.wte.weight, v142_diff.backbone.transformer.wte.weight)

    # Eval dispatchers
    assert isinstance(_make_collator_for_model(v143), V143DiffusionCollator)
    coll_cls, gen_fn, samp_fn = _dispatch_v14_family(v143)
    assert coll_cls is V143DiffusionCollator
    assert gen_fn is generation_batch_v143
    assert samp_fn is sample_v143

    # Downstream clean representation adapter
    m, ident = eval_adapter.load_any(d143, device='cpu')
    assert ident['architecture_version'] == 'V14_3_DIFF'
    bb = eval_adapter.backbone_for(m, ident, batch_size=2)
    vecs = bb.vectors(_sample_records()[:2])
    assert vecs.shape == (2, cfg.d_model)
    assert torch.isfinite(torch.from_numpy(vecs)).all()


def test_v143_generation_sampling_receptor_and_antigen():
    cfg = _tiny_config()
    model = V143DiffusionModel(cfg, V143DiffusionRecipe()).eval()
    ab_ag = _sample_records()[3]

    # Receptor chain pairing generation
    batch_rec = generation_batch_v143(cfg, [ab_ag], target_roles={'antibody_light'})
    out_rec = sample_v143(model, batch_rec, batch_rec['generation_scope'], steps=4, seed=42, allow_eos=True)
    assert not out_rec['input_ids'][batch_rec['generation_scope']].eq(model.tokenizer.mask_token_id).any()

    # Joint receptor + antigen generation
    batch_joint = generation_batch_v143(cfg, [ab_ag], target_roles={'antibody_heavy', 'antigen'})
    out_joint = sample_v143(model, batch_joint, batch_joint['generation_scope'], steps=4, seed=43, allow_eos=True)
    assert not out_joint['input_ids'][batch_joint['generation_scope']].eq(model.tokenizer.mask_token_id).any()


def test_v143_trainer_arg_defaults():
    args = build_v143_parser().parse_args(['--output', '/tmp/v143_diff_test'])
    assert args.peak_lr == pytest.approx(3e-4)
    assert args.warmup_steps == 5000
    assert args.max_steps == 150000
    assert args.beta2 == pytest.approx(0.98)
    assert args.min_lr_ratio == pytest.approx(0.05)
    assert args.trailing_eos_weight == pytest.approx(2.0)
    assert args.init_from is None
    assert args.stratified_ranks is True
    assert args.dynamic_microbatch is True
    assert args.max_tokens_per_microbatch == 32768


def test_dynamic_microbatch_length_separation_and_lossless_trimming():
    cfg = _tiny_config()
    coll = V143DiffusionCollator(cfg)
    recs = _sample_records()
    # Add an extra long complex record to maximize length spread (CDR3 ~25 vs complex ~200+)
    long_ag = BioSeqRecord(
        [
            BioSeqChain('A' * 180, 'antigen'),
            BioSeqChain('EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRY', 'antibody_heavy'),
            BioSeqChain('DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPS', 'antibody_light'),
        ],
        task_type='antibody_antigen',
        source='test_complex_long',
        labels={'relation': 'binding'},
        metadata={'relation_supervised': True},
    )
    all_recs = recs + [long_ag]
    full = coll(all_recs)
    dyn_coll = DynamicV143MicrobatchCollator(
        coll,
        views_per_record=2,
        max_tokens_per_microbatch=16384,
        max_views_per_microbatch=64,
        max_len_ratio=1.25,
        max_len_gap=48,
        pad_to_multiple_of=8,
    )
    mbs = dyn_coll(all_recs)

    # Every record accounted for and zero attended tokens lost
    assert len(mbs) >= 2
    assert sum(int(mb['input_ids'].shape[0]) for mb in mbs) == len(all_recs)
    assert sum(int(mb['attention_mask'].sum().item()) for mb in mbs) == int(full['attention_mask'].sum().item())
    # Shortest micro-batch (CDR3 fragment) must be dramatically shorter than full padded length
    assert min(int(mb['input_ids'].shape[1]) for mb in mbs) < int(full['input_ids'].shape[1]) // 2
    # Strictly fewer padded tokens overall
    full_pad_tokens = int(full['input_ids'].numel())
    dyn_pad_tokens = sum(int(mb['input_ids'].numel()) for mb in mbs)
    assert dyn_pad_tokens < full_pad_tokens

    # Also verify singleton exceeding token budget never drops a record
    groups = group_indices_by_length([20, 25, 1200], views_per_record=2, max_tokens_per_microbatch=1000)
    flat = sorted(i for grp, _ in groups for i in grp)
    assert flat == [0, 1, 2]
    assert groups[-1] == ([2], 1200)


def test_dynamic_microbatch_exact_gradient_equivalence():
    torch.manual_seed(123)
    cfg = _tiny_config()
    recipe = V143DiffusionRecipe()
    model = V143DiffusionModel(cfg, recipe).train()
    coll = V143DiffusionCollator(cfg)
    recs = _sample_records()
    full_raw = coll(recs)

    # Build one shared corrupted view set on full batch
    noisy_full = corrupt_views_v143(full_raw, coll.tokenizer, torch.Generator().manual_seed(77), recipe)
    n_views = noisy_full['input_ids'].shape[0]
    full_seq_len = noisy_full['input_ids'].shape[1]

    # Reference: single full-padded forward + backward
    model.zero_grad(set_to_none=True)
    out_ref = model(**noisy_full)
    (out_ref['loss_sum'] / n_views).backward()
    ref_loss = float(out_ref['loss_sum'].item())
    ref_ce = float(out_ref['ce_sum'].item())
    ref_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}

    # Dynamic: split the EXACT same corrupted views into length-clustered trimmed micro-batches
    attn = noisy_full['attention_mask'].bool()
    pos = torch.arange(1, full_seq_len + 1, dtype=torch.long).unsqueeze(0)
    eff_lens = (attn.long() * pos).amax(dim=1).tolist()
    groups = group_indices_by_length(
        eff_lens, views_per_record=1, max_tokens_per_microbatch=4096, max_len_ratio=1.25, max_len_gap=32,
    )
    assert len(groups) >= 2

    model.zero_grad(set_to_none=True)
    dyn_loss, dyn_ce = 0.0, 0.0
    for idxs, max_len in groups:
        trim_len = min(full_seq_len, ((max_len + 7) // 8) * 8)
        idx_t = torch.tensor(idxs, dtype=torch.long)
        mb = {}
        for k, v in noisy_full.items():
            t = v.index_select(0, idx_t)
            if t.ndim >= 2 and t.shape[1] == full_seq_len:
                t = t[:, :trim_len]
            mb[k] = t.contiguous()
        out_mb = model(**mb)
        (out_mb['loss_sum'] / n_views).backward()
        dyn_loss += float(out_mb['loss_sum'].item())
        dyn_ce += float(out_mb['ce_sum'].item())

    assert dyn_loss == pytest.approx(ref_loss, rel=1e-4, abs=1e-5)
    assert dyn_ce == pytest.approx(ref_ce, rel=1e-4, abs=1e-5)
    for name, ref_g in ref_grads.items():
        got_g = model.get_parameter(name).grad
        assert got_g is not None, f'Missing grad for {name}'
        assert torch.allclose(got_g, ref_g, rtol=1e-4, atol=1e-5), f'Grad mismatch on {name}'


def test_weighted_domain_sampler_stratified_ranks_invariants():
    class _FakeDataset:
        def __init__(self):
            # 6 domains mimicking V11 proportions
            specs = [
                ('oas_paired', 2000),
                ('ots', 2000),
                ('indie_vhh', 1500),
                ('tcrdb', 1500),
                ('sabdab', 500),
                ('vnar', 200),
            ]
            self._shards = []
            self._cumulative_counts = []
            total = 0
            for src, n in specs:
                total += n
                self._shards.append((None, None, src))
                self._cumulative_counts.append(total)

    ds = _FakeDataset()
    world = 16
    gb = 1024
    weights = {'ab_full': 0.30, 'tcr_full': 0.32, 'nb_vhh': 0.20, 'tcr_short': 0.15, 'complex': 0.028, 'nb_vnar': 0.002}

    # Build index -> bucket lookup
    ref_sampler = WeightedDomainBatchSampler(
        ds, gb, rank=0, world_size=world, seed=42, num_batches=4, domain_weights=weights, stratified_ranks=False,
    )
    idx_to_bucket = {}
    for b, arr in ref_sampler.bucket_indices.items():
        for i in arr.tolist():
            idx_to_bucket[i] = b

    # Compare stratified vs non-stratified across all 16 ranks for 4 steps
    unstrat = [
        list(WeightedDomainBatchSampler(
            ds, gb, rank=r, world_size=world, seed=42, num_batches=4, domain_weights=weights, stratified_ranks=False,
        ))
        for r in range(world)
    ]
    strat = [
        list(WeightedDomainBatchSampler(
            ds, gb, rank=r, world_size=world, seed=42, num_batches=4, domain_weights=weights, stratified_ranks=True,
        ))
        for r in range(world)
    ]

    for step in range(4):
        global_unstrat = sorted(i for r in range(world) for i in unstrat[r][step])
        global_strat = sorted(i for r in range(world) for i in strat[r][step])
        # Exact same global batch multiset (zero distribution bias!)
        assert global_strat == global_unstrat
        assert len(global_strat) == gb
        # Every rank gets exact gb // world records AND per-bucket diff <= 1
        per_rank_bucket_counts = {b: [] for b in ref_sampler.bucket_names}
        for r in range(world):
            assert len(strat[r][step]) == gb // world
            counts_r = {b: 0 for b in ref_sampler.bucket_names}
            for i in strat[r][step]:
                counts_r[idx_to_bucket[i]] += 1
            for b in ref_sampler.bucket_names:
                per_rank_bucket_counts[b].append(counts_r[b])
        for b, cnts in per_rank_bucket_counts.items():
            assert max(cnts) - min(cnts) <= 1, f'Bucket {b} imbalanced across ranks: {cnts}'

    # Exact step-resumability with start_batch=2
    resumed = list(WeightedDomainBatchSampler(
        ds, gb, rank=5, world_size=world, seed=42, num_batches=4, start_batch=2,
        domain_weights=weights, stratified_ranks=True,
    ))
    assert resumed == strat[5][2:]
