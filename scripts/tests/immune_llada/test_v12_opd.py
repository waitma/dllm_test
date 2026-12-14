"""Unit tests for Multi-Teacher Diffusion OPD v1 core math, rollout, AR KV-cache, and V12OPDModel.

Activate pllm, then run:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B -m pytest \
    /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v12_opd.py -q
"""
from pathlib import Path
import pytest
import torch
from torch.nn import functional as F

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator, V12Model
from dllm.pipelines.immune_llada.fixed_chain.v12_opd import (
    OPDRecipe,
    SCHEMA,
    V12OPDModel,
    calibrate_teacher_probs,
    compute_opd_divergence,
    compute_teacher_weights,
    fit_teacher_temperature,
    fuse_teacher_distributions,
    paradigm_mask_prior,
    prepare_opd_real_anchor_batch,
    student_diffusion_rollout,
)
from scripts.research.ab_opd_v1_demo import (
    compute_group_normalized_advantages,
    run_smoke_demo,
    score_ar_exact_bidirectional_marginal,
)

PARENT_82688 = Path(
    '/project_c20250601/251105016/project/dllm_test/output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'
)


def _tiny_config() -> FixedChainConfig:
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


def _annotated_ab_chain(role: str) -> BioSeqChain:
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


def test_poe_reverse_kl_and_moe_forward_kl_exact_duality():
    """Verify exact gradient duality:
      sum_m w_m KL(p || q_m) == KL(p || q_PoE)  (up to theta-independent log Z)
      sum_m w_m KL(q_m || p) == KL(q_MoE || p)  (up to theta-independent const)
    """
    torch.manual_seed(0)
    M, N = 4, 12
    q_stack = F.softmax(torch.randn(M, N, 20), dim=-1)
    weights = F.softmax(torch.randn(M, N), dim=0)

    # 1. Reverse-KL <-> PoE gradient identity
    z1 = torch.randn(N, 20, requires_grad=True)
    z2 = z1.detach().clone().requires_grad_(True)
    log_p1 = F.log_softmax(z1, dim=-1)
    p1 = log_p1.exp()
    loss_sum_rkl = sum(
        (weights[m] * (p1 * (log_p1 - q_stack[m].clamp_min(1e-7).log())).sum(dim=-1)).sum()
        for m in range(M)
    )
    loss_sum_rkl.backward()

    q_poe = fuse_teacher_distributions(q_stack, weights, mode='poe')['q_fuse']
    loss_poe = compute_opd_divergence(z2, q_poe, loss_type='reverse_kl', temperature=1.0)['loss_sum']
    loss_poe.backward()
    assert float((z1.grad - z2.grad).abs().max()) < 1e-5

    # 2. Forward-KL <-> MoE gradient identity
    z3 = torch.randn(N, 20, requires_grad=True)
    z4 = z3.detach().clone().requires_grad_(True)
    log_p3 = F.log_softmax(z3, dim=-1)
    loss_sum_fkl = sum(
        (weights[m] * (q_stack[m] * (q_stack[m].clamp_min(1e-7).log() - log_p3)).sum(dim=-1)).sum()
        for m in range(M)
    )
    loss_sum_fkl.backward()

    q_moe = fuse_teacher_distributions(q_stack, weights, mode='moe')['q_fuse']
    loss_moe = compute_opd_divergence(z4, q_moe, loss_type='forward_kl', temperature=1.0)['loss_sum']
    loss_moe.backward()
    assert float((z3.grad - z4.grad).abs().max()) < 1e-5


def test_temperature_calibration_recovers_scale_and_reduces_nll():
    torch.manual_seed(123)
    true_logits = torch.randn(512, 20)
    targets = torch.multinomial(F.softmax(true_logits, dim=-1), 1).squeeze(-1)

    # Artificially overconfident teacher (logits scaled by 4.0)
    overconf_logits = true_logits * 4.0
    nll_before = float(F.cross_entropy(overconf_logits, targets).item())
    tau = fit_teacher_temperature(overconf_logits, targets)
    nll_after = float(F.cross_entropy(overconf_logits / tau, targets).item())

    assert 3.2 < tau < 4.8
    assert nll_after < nll_before - 0.5


def test_outlier_suppression_high_mask_gating_and_adaptive_poe_moe():
    # 3 agreeing teachers peaked at AA 0 vs 1 outlier peaked at AA 19
    agree = F.softmax(torch.tensor([5.0] + [0.0] * 19), dim=-1)
    outlier = F.softmax(torch.tensor([0.0] * 19 + [6.0]), dim=-1)
    probs_stack = torch.stack([agree, agree, agree, outlier], dim=0).unsqueeze(1)  # [4, 1, 20]
    priors = torch.ones((4, 1))
    w = compute_teacher_weights(probs_stack, priors, beta_entropy=0.2, gamma_outlier=1.5)
    # Outlier gets strongly suppressed relative to agreeing teachers
    assert float(w[3, 0]) < 0.05
    assert float(w[0, 0]) > 0.30

    # High-mask state A shuts down AR and strongly decays MLM, while Diffusion stays 1.0
    r_high = torch.tensor([0.55])
    assert float(paradigm_mask_prior('diffusion', r_high, state_kind='state_a')) == 1.0
    assert float(paradigm_mask_prior('ar', r_high, state_kind='state_a')) == 0.0
    assert float(paradigm_mask_prior('mlm', r_high, state_kind='state_a')) == 0.0

    # Disagreement-aware fusion: identical teachers -> lambda_moe=0 (PoE); orthogonal -> lambda_moe=1 (MoE)
    p_agree = torch.stack([agree, agree], dim=0).unsqueeze(1)
    w_eq = torch.full((2, 1), 0.5)
    f_agree = fuse_teacher_distributions(p_agree, w_eq, mode='adaptive_poe_moe', js_threshold=0.15)
    assert float(f_agree['lambda_moe'][0]) < 1e-4

    p_disagree = torch.stack([agree, outlier], dim=0).unsqueeze(1)
    f_dis = fuse_teacher_distributions(p_disagree, w_eq, mode='adaptive_poe_moe', js_threshold=0.15)
    assert float(f_dis['lambda_moe'][0]) > 0.99
    # Under MoE, both mode 0 and mode 19 retain strong probability mass
    assert float(f_dis['q_fuse'][0, 0]) > 0.4 and float(f_dis['q_fuse'][0, 19]) > 0.4


def test_skew_reverse_kl_stationary_at_target_and_bounded():
    torch.manual_seed(7)
    q = F.softmax(torch.randn(10, 20), dim=-1)
    # Stationary zero gradient when student matches target exactly
    z_opt = q.log().detach().clone().requires_grad_(True)
    out = compute_opd_divergence(z_opt, q, loss_type='skew_reverse_kl', temperature=1.5, skew_alpha=0.15)
    assert float(out['loss_sum'].item()) < 1e-5
    out['loss_sum'].backward()
    assert float(z_opt.grad.abs().max().item()) < 1e-5

    # Even with exact zero target probability, skew-reverse KL stays finite
    q_sparse = torch.zeros(4, 20)
    q_sparse[:, 0] = 1.0
    z_s = torch.randn(4, 20, requires_grad=True)
    out_sp = compute_opd_divergence(z_s, q_sparse, loss_type='skew_reverse_kl', temperature=1.5, skew_alpha=0.15)
    assert torch.isfinite(out_sp['loss_sum'])
    out_sp['loss_sum'].backward()
    assert torch.isfinite(z_s.grad).all()

    # Z-score KL baseline also works cleanly
    z_s2 = torch.randn(4, 20, requires_grad=True)
    out_z = compute_opd_divergence(z_s2, q[:4], loss_type='zscore_kl', temperature=1.5)
    out_z['loss_sum'].backward()
    assert torch.isfinite(z_s2.grad).all()


def test_ar_kv_cache_exact_bidirectional_marginal_matches_bruteforce():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(11)
    cfg = GPT2Config(vocab_size=32, n_positions=64, n_embd=32, n_layer=2, n_head=4, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    lm = GPT2LMHeadModel(cfg).eval()

    aa20_ids = torch.arange(4, 24, dtype=torch.long)
    full_ids = torch.tensor([1, 5, 8, 12, 19, 6, 15, 22, 9, 2], dtype=torch.long)
    positions = [2, 5, 8]

    s_kv = score_ar_exact_bidirectional_marginal(lm, full_ids, positions, aa20_ids, use_kv_cache=True)
    s_bf = score_ar_exact_bidirectional_marginal(lm, full_ids, positions, aa20_ids, use_kv_cache=False)

    # Log-scores differ only by the constant prefix log-prob; normalized posteriors must match exactly!
    p_kv = F.softmax(s_kv, dim=-1)
    p_bf = F.softmax(s_bf, dim=-1)
    assert float((p_kv - p_bf).abs().max().item()) < 1e-5


def test_group_normalized_advantages_scale_invariant():
    torch.manual_seed(3)
    s1 = torch.randn(4, 6)
    s2 = s1 * 100.0 - 500.0  # drastically shifted and rescaled teacher
    adv1 = compute_group_normalized_advantages({'t1': s1})
    adv2 = compute_group_normalized_advantages({'t2': s2})
    assert float((adv1 - adv2).abs().max().item()) < 1e-5


def test_rollout_save_load_and_v12_opd_model(tmp_path):
    cfg = _tiny_config()
    base = V12Model(cfg)
    parent_dir = tmp_path / 'v12_parent'
    parent_dir.mkdir()
    base.save_pretrained(parent_dir)

    opd = V12OPDModel.from_parent(parent_dir, OPDRecipe(rollout_steps=3))
    assert set(opd.state_dict().keys()) == set(base.state_dict().keys())

    collator = V12Collator(cfg)
    records = [
        BioSeqRecord([_annotated_ab_chain('antibody_heavy'), _annotated_ab_chain('antibody_light')], 'antibody', 'oas'),
        BioSeqRecord(
            [BioSeqChain('ACDEFGHIKLMN', 'antigen'), _annotated_ab_chain('antibody_heavy')],
            'antibody_antigen',
            'asd_antibody',
            labels={'relation': 'binding'},
        ),
    ]
    raw = collator(records)
    ro = student_diffusion_rollout(opd, raw, recipe=opd.opd_recipe, generator=torch.Generator().manual_seed(5))
    # Explicit relation token must stay masked in both State A and State B
    rel = raw['explicit_relation_mask'].bool()
    assert ro['state_a_input_ids'][rel].eq(opd.tokenizer.mask_token_id).all()
    assert ro['state_b_input_ids'][rel].eq(opd.tokenizer.mask_token_id).all()
    assert int(ro['state_a_opd_mask'].sum()) > 0
    assert int(ro['state_b_opd_mask'].sum()) > 0

    # Save & reload contract
    ckpt_dir = tmp_path / 'v12_opd_ckpt'
    ckpt_dir.mkdir()
    opd.save_pretrained(ckpt_dir)
    reloaded = V12OPDModel.from_pretrained(ckpt_dir)
    assert reloaded.schema == SCHEMA
    for k, v in opd.state_dict().items():
        assert torch.equal(v, reloaded.state_dict()[k])


def test_smoke_demo_cpu():
    res = run_smoke_demo('cpu')
    assert res['status'] == 'passed'
    assert res['total_loss'] > 0.0
    assert res['grad_norm'] > 0.0


@pytest.mark.skipif(not PARENT_82688.exists(), reason='checkpoint-82688 not mounted')
def test_real_parent_82688_exact_parameter_contract():
    opd = V12OPDModel.from_parent(PARENT_82688)
    assert sum(p.numel() for p in opd.parameters()) == 77476073


def test_wt_anchored_llr_loss_exact_zero_and_gradient():
    from dllm.pipelines.immune_llada.fixed_chain.v12_opd import compute_wt_anchored_llr_loss

    torch.manual_seed(7)
    raw_logits = torch.randn(12, 20)
    q_t = torch.softmax(raw_logits, dim=-1)
    wt = torch.randint(0, 20, (12,))

    # Exact match -> loss == 0
    out_eq = compute_wt_anchored_llr_loss(raw_logits.clone().requires_grad_(True), q_t, wt)
    assert float(out_eq['loss_sum'].item()) < 1e-6

    # Perturb only a rare mutant AA while keeping WT dominant -> strong LLR gradient!
    z_bad = raw_logits.clone().detach().requires_grad_(True)
    with torch.no_grad():
        for i in range(12):
            mut = (int(wt[i]) + 1) % 20
            z_bad[i, mut] += 3.0
    out_bad = compute_wt_anchored_llr_loss(z_bad, q_t, wt)
    loss = out_bad['loss_sum'] / out_bad['weight_sum']
    assert float(loss.item()) > 0.05
    loss.backward()
    assert z_bad.grad is not None and float(z_bad.grad.abs().max().item()) > 1e-3


def test_smart_mask_rollout_and_step_with_llr():
    from dllm.pipelines.immune_llada.fixed_chain.v12_opd import (
        compute_student_opd_step,
        prepare_opd_real_anchor_batch,
    )

    cfg = _tiny_config()
    recipe = OPDRecipe(smart_mask=True, span_mask_prob=1.0, lambda_llr=0.5, llr_huber_delta=1.0)
    opd = V12OPDModel(cfg, opd_recipe=recipe)
    collator = V12Collator(cfg)
    records = [
        BioSeqRecord(
            [_annotated_ab_chain('antibody_heavy'), _annotated_ab_chain('antibody_light')],
            'antibody',
            'oas',
        ),
        BioSeqRecord(
            [BioSeqChain('ACDEFGHIKLMN', 'antigen'), _annotated_ab_chain('antibody_heavy')],
            'antibody_antigen',
            'asd_antibody',
            labels={'relation': 'binding'},
        ),
    ]
    raw = collator(records)
    ro = student_diffusion_rollout(opd, raw, recipe=recipe, generator=torch.Generator().manual_seed(11))
    rel = raw['explicit_relation_mask'].bool()
    assert ro['state_b_input_ids'][rel].eq(opd.tokenizer.mask_token_id).all()
    assert int(ro['state_b_opd_mask'].sum()) > 0

    mlm_batch = prepare_opd_real_anchor_batch(raw, opd.tokenizer, torch.Generator().manual_seed(13))
    q_dummy = torch.softmax(torch.randn(*ro['state_b_input_ids'].shape, 20), dim=-1)
    out = compute_student_opd_step(
        opd,
        recipe,
        mlm_batch=mlm_batch,
        opd_input_ids=ro['state_b_input_ids'],
        opd_mask=ro['state_b_opd_mask'],
        teacher_probs=q_dummy,
        cdr_region_ids=raw.get('cdr_region_ids'),
        wt_input_ids=raw['input_ids'],
    )
    assert float(out['llr_loss'].item()) > 0.0
    out['loss'].backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in opd.parameters())


def test_model_ema_warmup_update():
    from scripts.research.train_ab_opd_simple_v1 import ModelEMA

    m = torch.nn.Linear(4, 4, bias=False)
    torch.nn.init.ones_(m.weight)
    ema = ModelEMA(m, decay=0.995)
    with torch.no_grad():
        m.weight.fill_(2.0)
    ema.update(m, step=1)
    # d = min(0.995, 2/11) = 2/11 -> ema = 1*(2/11) + 2*(9/11) = 20/11
    assert abs(float(ema.model.weight[0, 0].item()) - (20.0 / 11.0)) < 1e-5


def test_parent_kl_anchor_zero_at_init_and_positive_after_drift():
    import copy
    from dllm.pipelines.immune_llada.fixed_chain.v12_opd import (
        compute_student_opd_step,
        prepare_opd_real_anchor_batch,
    )

    cfg = _tiny_config()
    recipe = OPDRecipe(lambda_llr=0.0, lambda_parent_kl=0.5, rollout_temp=0.55, mask_ratio_min=0.10, mask_ratio_max=0.30)
    student = V12OPDModel(cfg, opd_recipe=recipe).eval()
    parent_ref = copy.deepcopy(student).eval().requires_grad_(False)
    collator = V12Collator(cfg)
    raw = collator([
        BioSeqRecord(
            [_annotated_ab_chain('antibody_heavy'), _annotated_ab_chain('antibody_light')],
            'antibody',
            'oas',
        )
    ])
    ro = student_diffusion_rollout(student, raw, recipe=recipe, generator=torch.Generator().manual_seed(21))
    mlm_batch = prepare_opd_real_anchor_batch(raw, student.tokenizer, torch.Generator().manual_seed(23))
    q_dummy = torch.softmax(torch.randn(*ro['state_b_input_ids'].shape, 20), dim=-1)

    # Identical weights -> parent_kl_loss == 0 and llr_loss == 0 (strictly finite)
    out0 = compute_student_opd_step(
        student,
        recipe,
        mlm_batch=mlm_batch,
        opd_input_ids=ro['state_b_input_ids'],
        opd_mask=ro['state_b_opd_mask'],
        teacher_probs=q_dummy,
        parent_model=parent_ref,
    )
    assert torch.isfinite(out0['loss'])
    assert float(out0['llr_loss'].item()) == 0.0
    assert float(out0['parent_kl_loss'].item()) < 1e-6

    # Perturb student weights -> parent_kl_loss > 0 and produces finite gradients
    with torch.no_grad():
        for p in student.parameters():
            p.add_(0.05 * torch.randn_like(p))
    out1 = compute_student_opd_step(
        student,
        recipe,
        mlm_batch=mlm_batch,
        opd_input_ids=ro['state_b_input_ids'],
        opd_mask=ro['state_b_opd_mask'],
        teacher_probs=q_dummy,
        parent_model=parent_ref,
    )
    assert torch.isfinite(out1['loss'])
    assert float(out1['parent_kl_loss'].item()) > 1e-4
    out1['loss'].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0 for p in student.parameters())


def test_v12_cadd_and_multi_family_opd_step_and_native_reload(tmp_path):
    import copy
    from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import swiglu_hidden_size
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import V12DiffusionModel, sample as v12_sample
    from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import V13Model
    from dllm.pipelines.immune_llada.fixed_chain.v14_1 import V141DiffusionModel
    from dllm.pipelines.immune_llada.fixed_chain.v12_opd import compute_student_opd_step
    from scripts.research.train_ab_opd_simple_v1 import load_student_and_data_tools

    cfg = FixedChainConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        mlp_hidden_size=swiglu_hidden_size(64),
        max_length=256,
        first_chain_capacity=64,
        second_chain_capacity=64,
        full_capacity=130,
    )
    rec = OPDRecipe(
        loss_type='forward_kl',
        lambda_parent_kl=0.25,
        cadd_continuous_prob=1.0,
        rollout_temp=0.55,
        mask_ratio_min=0.10,
        mask_ratio_max=0.30,
    )
    ab_rec = BioSeqRecord(
        [_annotated_ab_chain('antibody_heavy'), _annotated_ab_chain('antibody_light')],
        'antibody',
        'oas',
    )

    for cls, exp_tag in (
        (V12DiffusionModel, 'v12_cadd_diff'),
        (V13Model, 'v13_bert'),
        (V141DiffusionModel, 'v14_1_diff'),
    ):
        pdir = tmp_path / f'parent_{exp_tag}'
        cls(cfg).save_pretrained(pdir)
        student, collator, corrupt_fn, fam = load_student_and_data_tools(pdir, rec, torch.device('cpu'))
        assert fam == exp_tag
        parent_ref = copy.deepcopy(student).eval().requires_grad_(False)
        raw = collator([ab_rec])
        ro = student_diffusion_rollout(student, raw, recipe=rec, generator=torch.Generator().manual_seed(31))
        mlm_batch = corrupt_fn(raw, student.tokenizer, torch.Generator().manual_seed(37))
        if exp_tag == 'v14_1_diff':
            trailing = raw['trailing_eos_mask']
            assert mlm_batch['input_ids'][trailing].eq(student.tokenizer.eos_token_id).all()
            assert mlm_batch['labels'][trailing].eq(-100).all()
        q_dummy = torch.softmax(torch.randn(*ro['state_a_input_ids'].shape, 20), dim=-1)
        out = compute_student_opd_step(
            student,
            rec,
            mlm_batch=mlm_batch,
            opd_input_ids=ro['state_a_input_ids'],
            opd_mask=ro['state_a_opd_mask'],
            teacher_probs=q_dummy,
            cdr_region_ids=raw.get('cdr_region_ids'),
            wt_input_ids=raw['input_ids'],
            parent_model=parent_ref,
            cadd_ref_input_ids=ro['completed_input_ids'],
            cadd_generator=torch.Generator().manual_seed(41),
        )
        assert torch.isfinite(out['loss'])
        out['loss'].backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in student.parameters())

        out_ckpt = tmp_path / f'saved_{exp_tag}'
        student.save_pretrained(out_ckpt)
        reloaded = cls.from_pretrained(out_ckpt)
        assert reloaded.schema == cls.schema

        if cls is V12DiffusionModel:
            cdr3_scope = raw['cdr_region_ids'].eq(3) & raw['residue_mask'].bool()
            sampled = v12_sample(reloaded, raw, cdr3_scope, steps=4, seed=7, temperature=0.5, allow_eos=False)
            assert sampled['input_ids'].shape == raw['input_ids'].shape
            assert not sampled['input_ids'][cdr3_scope].eq(reloaded.tokenizer.mask_token_id).any()
