"""In pllm run python -m pytest scripts/tests/immune_llada/test_bert_onestep_opd.py."""
from types import SimpleNamespace

import torch

from scripts.research.train_ab_opd_simple_v1 import CurrAbLikeTeacher, MaskedAntibodyTeacher
from scripts.research.train_bert_onestep_opd import evaluate, route_targets, visible_correct_mask
from scripts.research.opd_complement import complementary_targets
from scripts.research.opd_edit_gate import edit_log_odds, edit_posterior, replacement_kl
from scripts.research.eval_full_ab_opd import edit_average_precision
from scripts.research.train_full_ab_opd import site_weights, step_loss


def test_split_edit_mass_and_replacement_gradients():
    from torch.nn import functional as F
    z = torch.tensor([[1., 2., 3.], [0., -1., 1.]], requires_grad=True)
    observed = torch.tensor([[True, False, False], [False, True, False]])
    errors = torch.tensor([0., 1.])
    truth = torch.tensor([0, 2])
    odds = edit_log_odds(z, observed)
    hard = F.cross_entropy(z, truth, reduction='sum')
    replace = F.cross_entropy(z[1:, [0, 2]], torch.tensor([1]))
    torch.testing.assert_close(hard, F.binary_cross_entropy_with_logits(odds, errors, reduction='sum') + replace)
    desired = torch.tensor([.1, .4])
    mixed = hard + .5 * ((errors - desired) * odds).sum()
    torch.testing.assert_close(mixed, F.binary_cross_entropy_with_logits(odds, (desired+errors)/2, reduction='sum') + replace)
    kd = replacement_kl(z, torch.tensor([[.3, .2, .5], [.2, .8, 0.]]), observed.long().argmax(1))
    kd.backward()
    assert torch.isfinite(z.grad).all() and not z.grad[observed].any() and z.grad[~observed].abs().sum() > 0
    assert replacement_kl(z[:0], z[:0].detach(), truth[:0]).item() == 0


def test_edit_average_precision_groups_ties():
    import numpy as np
    y=np.array([True,False,True,False])
    q=np.array([.9,.9,.5,.1])
    assert np.isclose(edit_average_precision(y,q),(.5 + 2/3)/2)
    assert edit_average_precision(~np.ones(4,dtype=bool),q) is None


def test_edit_posterior_model_order_and_missing_features():
    probs=torch.tensor([[[.3,.2,.5],[.1,.8,.1]],[[.6,.3,.1],[.4,.3,.3]]],requires_grad=True)
    valid=torch.tensor([[True,True],[False,True]])
    observed=torch.tensor([[True,False,False],[False,True,False]])
    params=torch.tensor([.1,.2,.3,.4,.5,.6,-1.])
    got=edit_posterior(probs,valid,observed,params)
    copy=torch.tensor([.3,.8,.3])
    alt=torch.tensor([.5,.1,.4])
    first=.1*copy[:2].logit()+.2*(alt[:2]/copy[:2]).log()+.3-1
    first[1]+=.4*copy[2].logit()+.5*(alt[2]/copy[2]).log()+.6
    torch.testing.assert_close(got,first.sigmoid())
    assert not got.requires_grad


def test_retention_trains_the_visible_correct_residue_even_without_errors():
    aa = torch.tensor([1, 2])
    clean = torch.tensor([[1, 2, 0, 2, 1]])
    state = dict(input_ids=clean.clone(), residue_mask=torch.tensor([[1, 1, 0, 1, 1]]),
                 eligible_mask=torch.tensor([[1, 0, 1, 1, 1]]), attention_mask=torch.tensor([[1, 1, 1, 0, 1]]))
    state['input_ids'][0, 4] = 2
    keep = visible_correct_mask(state, clean, aa)
    assert keep.tolist() == [[True, False, False, False, False]]
    z = torch.zeros(1, 5, 3, requires_grad=True)
    empty = torch.zeros_like(clean, dtype=torch.bool)
    loss, metrics = step_loss(lambda _: (z, None), None, [], (state, clean, empty, empty), aa, (0., 0., 0., 1.))
    loss.backward()
    assert metrics[12] > 0 and z.grad[0, 0, 1] < 0
    assert not z.grad[0, 1:].any()


def test_visible_and_masked_loss_budgets_use_global_site_counts():
    wm, we, wk = site_weights(8, 2, 16)
    assert wm*8 == .5
    assert we == wk
    assert we*2 + wk*16 == .5
    assert site_weights(0, 0, 8)[2]*8 == 1.


def test_validation_detects_overediting_even_if_every_mask_and_error_is_correct():
    model = torch.nn.Module()
    model.register_parameter('bias', torch.nn.Parameter(torch.zeros(1)))
    model.tokenizer = SimpleNamespace(encode_residues=lambda _: list(range(1, 21)))
    model.feature_args = lambda state: {}
    logits = torch.nn.functional.one_hot(torch.tensor([[1, 2, 4]]), num_classes=21).float()
    model.denoise = lambda: (logits, None)
    clean = torch.tensor([[1, 2, 3]])
    state = dict(input_ids=torch.tensor([[0, 3, 3]]))
    state.update({k: torch.ones_like(clean) for k in ('eligible_mask', 'residue_mask', 'attention_mask')})
    fixed = [(state, clean, torch.tensor([[True, False, False]]), torch.tensor([[False, True, False]]))]
    scores = evaluate(model, fixed, include_visible=True)
    assert scores['mask']['accuracy'] == scores['error']['accuracy'] == 1.
    assert scores['visible_correct']['sites'] == 1 and scores['visible_correct']['accuracy'] == 0.


def test_native_teacher_can_read_a_visible_error_and_keep_legacy_masking():
    # Capture actual model input. Query positions 0 and 2, with only position 0 masked.
    adapter = object.__new__(CurrAbLikeTeacher)
    adapter.tokenizer = SimpleNamespace(pad_token_id=25, mask_token_id=24)
    adapter.aa20_ids = torch.arange(20)
    adapter.max_residues = 32
    adapter._encode_pair = lambda h, l: ([21, 3, 4, 7, 22], slice(1, 4), None)
    seen = []

    def forward(input_ids, attention_mask):
        seen.append(input_ids.clone())
        return SimpleNamespace(logits=torch.nn.functional.one_hot(input_ids, num_classes=26).float())

    adapter.model = forward
    teacher = MaskedAntibodyTeacher('currab', adapter, 'mlm', torch.device('cpu'), bf16=False)
    items = [('EFH', [0, 2], None, [])]
    read, _ = teacher.score_masked_pairs(items, mask_indices=[([0], [])])[0]
    assert seen[-1].tolist() == [[21, 24, 4, 7, 22]]
    assert read.shape == (2, 20) and int(read[1].argmax()) == 7
    teacher.score_masked_pairs(items)
    assert seen[-1].tolist() == [[21, 24, 4, 24, 22]]


def test_route_ties_copying_missing_and_uninformative_teachers():
    z = torch.zeros(2, 6, 20)
    z[:, :, 0] = 2
    z[0, 1:3, 1] = 3
    z[1, 2, 1] = 4
    z[:, 4] = 0  # Uniform should abstain with midrank 10.5.
    z[:, 5, 1] = 3  # Both teachers rank the reference below the student.
    prob = z.softmax(-1)
    valid = torch.ones((2, 6), dtype=torch.bool)
    valid[:, 3] = False
    y = torch.zeros(6, dtype=torch.long)
    visible = torch.tensor([-1, 1, 1, -1, -1, -1])
    student = torch.zeros(6, 20)
    student[5, 0] = 1
    target, covered, weights, _ = route_targets(prob, valid, y, student, visible, 'best-rank')
    assert covered.tolist() == [True, True, False, False, False, False]
    assert weights[:, 0].tolist() == [0.5, 0.5]
    assert torch.equal(target[1], prob[1, 1])
    assert (target[~covered] == 0).all()
    mean, covered, _, _ = route_targets(prob, valid, y, student, visible, 'mean')
    assert torch.equal(mean[1], prob[:, 1].mean(0))
    assert not covered[3]


def test_one_policy_forward_keeps_masks_and_samples_visible_errors():
    from scripts.research.train_bert_onestep_opd import H_ROLE, one_step_state

    clean = torch.tensor([[1, 1, 1, 1, 21]])
    raw = dict(input_ids=clean, role_ids=torch.full_like(clean, H_ROLE),
               chain_ids=torch.zeros_like(clean), attention_mask=torch.ones_like(clean, dtype=torch.bool),
               eligible_mask=torch.tensor([[True, True, True, True, False]]),
               residue_mask=torch.tensor([[True, True, True, True, False]]),
               explicit_relation_mask=torch.tensor([[False, False, False, False, True]]))
    calls = []
    model = torch.nn.Module()
    model.tokenizer = SimpleNamespace(mask_token_id=24, special_id=lambda name: 22,
                                      encode_residues=lambda seq: list(range(20)))
    model.feature_args = lambda b: {'input_ids': b['input_ids']}

    def denoise(input_ids):
        calls.append(input_ids.clone())
        # The current policy always proposes AA index 7.
        z = torch.full((*input_ids.shape, 25), -1000.0)
        z[..., 7] = 0
        return z, None

    model.denoise = denoise
    state, original, mask, wrong = one_step_state(
        model, raw, torch.arange(20), torch.Generator().manual_seed(3), 1.0, 0.5)
    assert len(calls) == 1 and calls[0].eq(24).all() and model.training
    assert int(mask.sum()) == int(wrong.sum()) == 2 and not (mask & wrong).any()
    assert state['input_ids'][mask].eq(24).all() and state['input_ids'][wrong].eq(7).all()
    assert state['input_ids'][0, -1] == 24 and not (mask | wrong)[0, -1]
    assert torch.equal(original, clean)


def test_paired_embedding_alignment_uses_matching_rows_and_only_student_gradients():
    from scripts.research.train_bert_onestep_opd import embedding_alignment

    generator = torch.Generator().manual_seed(29)
    student = torch.randn(6, 8, generator=generator, requires_grad=True)
    rows = [5, 0, 3, 2]
    teacher = {i: (3 * student[i].detach() + 2).requires_grad_() for i in rows}
    assert embedding_alignment(student, teacher).abs() < 1e-6
    mismatch = {i: teacher[j] for i, j in zip(rows, rows[1:] + rows[:1])}
    loss = embedding_alignment(student, mismatch)
    assert loss > 1e-3
    loss.backward()
    assert student.grad[rows].abs().sum() > 0
    assert not student.grad[[1, 4]].any()
    assert all(v.grad is None for v in teacher.values())


def test_one_weight_solve_and_sequence_weighting():
    from scripts.research.fit_bert_onestep_opd_projection import collect_observations, projection_update

    rng = torch.Generator().manual_seed(12)
    x = torch.randn(3, 8, 4, generator=rng, dtype=torch.float64)
    w = torch.randn(6, 4, generator=rng, dtype=torch.float64)
    valid = torch.arange(8)[None] < torch.tensor([[3], [7], [5]])
    y = x @ w.T
    a, b = collect_observations(x, y, valid, 4.0)
    assert torch.allclose(a @ w.T, b, atol=1e-7)
    gram = a.T @ a
    before = gram.clone()
    delta, ridge = projection_update(gram, a.T @ b, 1e-8, 0.75)
    assert torch.equal(before, gram) and ridge > 0
    assert torch.allclose(delta, w * 0.75, atol=1e-6)


def test_external_logit_loss_balances_masks_errors_and_preserves_ce_on_abstention():
    from scripts.research.fit_bert_onestep_opd_projection import external_correction_loss

    z = torch.randn(5, 22, generator=torch.Generator().manual_seed(4), requires_grad=True)
    labels = torch.tensor([4, 1, 2, 3, 0])
    mask = torch.tensor([True, True, True, True, False])
    ce = torch.nn.functional.cross_entropy(z, labels, reduction='none')
    expected = ce[mask].mean() + ce[~mask].mean()
    assert torch.allclose(external_correction_loss(z, labels, mask), expected)
    target = torch.zeros(5, 20)
    target[0, 4] = 1
    covered = torch.tensor([True, False, False, False, False])
    with_kd = external_correction_loss(z, labels, mask, z[:, :20], target, covered)
    kd = -z[0, :20].log_softmax(0)[4] / 4
    assert torch.allclose(with_kd, expected + kd, atol=1e-4)
    assert torch.isfinite(torch.autograd.grad(with_kd, z)[0]).all()


def test_concurrent_head_fit_moves_selected_distributions_and_anchors_unqueried_rows():
    from scripts.research.fit_bert_onestep_opd_projection import head_observations

    x = torch.eye(5).unsqueeze(0)
    mask = torch.tensor([[True, True, False, False, False]])
    error = torch.tensor([[False, False, True, False, False]])
    residues = torch.ones_like(mask)
    logits = torch.zeros(3, 20)
    truth = torch.tensor([2, 3, 4])
    q = torch.zeros_like(logits)
    q[0, 0] = 1
    covered = torch.tensor([True, False, False])
    gram, cross = head_observations(x, logits, truth, mask, error, residues, q, covered)
    assert torch.allclose(gram, torch.diag(torch.tensor([0.5, 0.5, 1., 0.5, 0.5])))
    assert torch.allclose(cross.sum(-1), torch.zeros(5), atol=5e-6)
    assert cross[0, 0] == cross[0, 2] and cross[0, 0] > cross[0, 1]
    assert cross[1].argmax() == 3 and cross[2].argmax() == 4
    assert not cross[3:].any()


def test_conditional_routing_removes_known_wrong_identity_and_compares_the_same_eligible_pool():
    from scripts.research.fit_bert_onestep_opd_projection import conditional_targets

    # Teacher 0 copies class 0 but concentrates its remaining mass on the reference.
    q = torch.zeros(3, 3, 20)
    q[0, :, :3] = torch.tensor([.9, .09, .01])
    q[1, :, :3] = torch.tensor([.2, .6, .2])
    q[2, :, 0] = 1
    valid = torch.ones(3, 3, dtype=torch.bool)
    valid[:, 2] = False
    z = torch.zeros(3, 20)
    z[:, :3] = torch.tensor([5., 3., 2.])
    truth = torch.ones(3, dtype=torch.long)
    observed = torch.tensor([0, -1, 0])
    routed, use, w, _, _, avail = conditional_targets(q, valid, truth, z, observed, True)
    mean, mean_use, wm, *_ = conditional_targets(q, valid, truth, z, observed, False)
    assert torch.equal(use, mean_use) and use.tolist() == [True, True, False]
    assert not avail[2, 0] and not routed[0, 0] and not mean[0, 0]
    assert torch.allclose(routed[0, 1], torch.tensor(.9))
    assert w[:, 0].tolist() == [1., 0., 0.] and w[:, 1].tolist() == [0., 1., 0.]
    assert wm[:, 0].tolist() == [.5, .5, 0.] and torch.allclose(mean[0, 1], torch.tensor(.825))


def test_single_chain_esmc_preserves_visible_errors_and_native_token_order():
    from scripts.research.ab_vesm_teachers import NativeESMC600MTeacher

    adapter = object.__new__(NativeESMC600MTeacher)
    adapter.tokenizer = SimpleNamespace(
        pad_token_id=25, mask_token_id=24,
        encode_chain=lambda seq: ([21, *['ACDE'.index(c) for c in seq], 22], None),
    )
    adapter.aa20_ids = torch.arange(19, -1, -1)
    seen = []

    def read_logits(ids, valid):
        seen.append((ids.clone(), valid.clone()))
        return torch.nn.functional.one_hot(ids, num_classes=26).float()

    adapter.model = read_logits
    teacher = MaskedAntibodyTeacher('esmc_600m', adapter, 'mlm', torch.device('cpu'), bf16=False)
    heavy, light = teacher.score_masked_pairs(
        [('ACDE', [0, 2], 'ED', [0, 1])], mask_indices=[([0], [1])]
    )[0]
    ids, valid = seen[0]
    assert len(seen) == 1 and valid.dtype == torch.bool
    assert ids.tolist() == [[21, 24, 1, 2, 3, 22], [21, 3, 24, 22, 25, 25]]
    assert torch.equal(valid, ids.ne(25))
    assert heavy.shape == light.shape == (2, 20)
    assert not heavy[0].any() and heavy[1].argmax() == 17
    assert light[0].argmax() == 16 and not light[1].any()
def test_helper_suppresses_its_specific_distractor_and_control_has_identical_truth():
    probs=torch.zeros(2,1,20)
    probs[0,0,:4]=torch.tensor([.60,.30,.09,.01])
    probs[1,0,:4]=torch.tensor([.45,.02,.42,.11])
    valid=torch.ones(2,1,dtype=torch.bool)
    y=torch.tensor([0])
    scores=torch.zeros(1,20)
    scores[0,1:4]=torch.tensor([2.,1.,.5])
    mixed,matched,ok,weight,_=complementary_targets(probs,valid,y,scores,torch.tensor([19]))
    assert ok.all() and weight[:,0].tolist()==[1.,0.]
    assert torch.allclose(mixed[0,:4],torch.tensor([.75,.15,.09,.01]))
    assert torch.equal(mixed[:,0],matched[:,0]) and mixed[0,19]==matched[0,19]==0
    assert torch.allclose(matched.sum(1), torch.ones(1))
    assert torch.allclose(matched[0,1]/matched[0,2],probs[0,0,1]/probs[0,0,2])
    valid[1]=False
    unmixed,control,_,_,_=complementary_targets(probs,valid,y,scores,torch.tensor([-1]))
    assert torch.allclose(unmixed,probs[0]) and torch.allclose(control,probs[0])


def test_complement_abstains_on_flat_or_missing_teacher_scores():
    q=torch.ones(3,2,20)/20
    valid=torch.ones(3,2,dtype=torch.bool)
    valid[:,1]=False
    mixed,matched,covered,_,_=complementary_targets(q,valid,torch.tensor([1,7]),torch.zeros(2,20),torch.tensor([-1,2]))
    assert not covered.any()
    assert not mixed.any() and not matched.any()
