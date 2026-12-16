"""Unit tests for V14.2 Noise- & Domain-Aware Multi-Teacher CrossDLM Distillation.

Run:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B -m pytest \
    /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v14_2_distill.py -q
"""
from __future__ import annotations

from pathlib import Path
import tempfile

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v14_2 import (
    V142DiffusionCollator,
    V142DiffusionModel,
    V142FixedContextDiffusionModel,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_2_distill import (
    AA_TO_IDX,
    AMINO_ACIDS,
    CleanRepKDTarget,
    RepKDProjectorBank,
    V142DistillRecipe,
    aa20_forward_kl_loss,
    build_absorbing_kd_view,
    build_clean_repkd_view,
    clean_repkd_loss,
    extract_row_chains,
    gate_ar,
    gate_mlm,
    ln_f_isotropy_loss,
    ln_f_norm_anchor_loss,
    ln_f_seq_isotropy_loss,
    self_anchor_kl_loss,
    student_aa20_token_ids,
)
from scripts.research.distill_v14_2.crossdlm_target_builder import (
    ARSequenceItem,
    ARSuffixOutput,
    build_crossdlm_marginals,
    exact_20aa_replacement_scores,
    taylor_gibbs_from_suffix_output,
)


def _tiny_cfg() -> FixedChainConfig:
    return FixedChainConfig(d_model=64, n_layers=2, n_heads=4, mlp_hidden_size=256)


class _TinyCausalARTeacher:
    """Differentiable tiny causal Transformer AR teacher for exact/Taylor/IS math tests."""

    def __init__(self, d_model: int = 16, seed: int = 13):
        torch.manual_seed(seed)
        self.name = 'tiny_ar'
        self.device = torch.device('cpu')
        self.temperature = 1.0
        # vocab: 0=pad, 1=bos, 2=eos, 3..22=AMINO_ACIDS
        self.bos_id = 1
        self.eos_id = 2
        self.aa_tok_map = {aa: 3 + i for i, aa in enumerate(AMINO_ACIDS)}
        self.aa20_ids = torch.arange(3, 23, dtype=torch.long)
        self.wte = nn.Embedding(23, d_model)
        self.rnn = nn.GRU(d_model, d_model, batch_first=True)
        self.head = nn.Linear(d_model, 23)
        for m in (self.wte, self.rnn, self.head):
            m.eval().requires_grad_(False)

    def _encode(self, item: ARSequenceItem):
        ids = [self.bos_id] + [self.aa_tok_map[c] for c in item.target_seq]
        q_pos = [1 + i for i in item.masked_positions]
        cur_aa = [AA_TO_IDX[item.target_seq[i]] for i in item.masked_positions]
        if item.secondary_seq:
            s2_start = len(ids)
            ids.extend(self.aa_tok_map[c] for c in item.secondary_seq)
            for i in (item.secondary_masked_positions or []):
                q_pos.append(s2_start + i)
                cur_aa.append(AA_TO_IDX[item.secondary_seq[i]])
        ids.append(self.eos_id)
        return ids, q_pos, cur_aa

    def score_batch_with_suffix_grad(self, items, *, need_suffix_grad: bool = True):
        outs = []
        aa20_emb = self.wte.weight.index_select(0, self.aa20_ids).detach().float()
        for it in items:
            ids, q_pos, cur_aa = self._encode(it)
            inp = torch.tensor([ids], dtype=torch.long)
            ctx = torch.enable_grad() if need_suffix_grad else torch.no_grad()
            with ctx:
                emb = self.wte(inp).detach()
                if need_suffix_grad:
                    emb = emb.requires_grad_(True)
                h, _ = self.rnn(emb)
                logits = self.head(h)
                lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
                tok_lp = lp.gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1)
                seq_logp = tok_lp.sum()
                grad_emb = None
                if need_suffix_grad:
                    grad_emb = torch.autograd.grad(seq_logp, emb, create_graph=False)[0].float()
            q_pred = torch.tensor([p - 1 for p in q_pos], dtype=torch.long)
            causal_aa = lp[0, q_pred].index_select(-1, self.aa20_ids).detach()
            cur_t = torch.tensor(cur_aa, dtype=torch.long)
            if need_suffix_grad and grad_emb is not None and q_pos:
                q_inp = torch.tensor(q_pos, dtype=torch.long)
                g_i = grad_emb[0, q_inp]
                e_cur = aa20_emb.index_select(0, cur_t)
                sfx = (g_i @ aa20_emb.t()) - (g_i * e_cur).sum(-1, keepdim=True)
            else:
                sfx = torch.zeros_like(causal_aa)
            outs.append(ARSuffixOutput(
                seq_logp=seq_logp.detach(),
                causal_aa20_logp=causal_aa,
                cur_aa20_idx=cur_t,
                suffix_dot=sfx.detach(),
            ))
        return outs

    @torch.no_grad()
    def score_exact_sequence_logps(self, items):
        return [float(o.seq_logp.item()) for o in self.score_batch_with_suffix_grad(items, need_suffix_grad=False)]


def _make_sample_records():
    ab_rec = BioSeqRecord(
        [BioSeqChain('QVQLVQSGAEVKKPGASVKVSCKAS', 'antibody_heavy'),
         BioSeqChain('DIVMTQSPDSLAVSLGERATINCKS', 'antibody_light')],
        task_type='antibody', source='oas',
    )
    ab_ag_rec = BioSeqRecord(
        [BioSeqChain('RVQPTESIVRFPNITNLCPFGEVFN', 'antigen'),
         BioSeqChain('QVQLQQSGPELVKPGASVKMSCKAS', 'antibody_heavy'),
         BioSeqChain('DIVMSQSPSSLAVSVGEKVTMSCKS', 'antibody_light')],
        task_type='antibody_antigen', source='v11_ab_ag_complex',
        labels={'relation': 'binding'}, metadata={'relation_supervised': True},
    )
    ab_ag_neg = BioSeqRecord(
        [BioSeqChain('MVESYKKIGSCNQKLKLV', 'antigen'),
         BioSeqChain('EVQLVESGGGLVQPGGSL', 'antibody_heavy')],
        task_type='antibody_antigen', source='inferred_antigen_antibody',
        labels={'relation': 'nonbinding'}, metadata={'relation_supervised': True},
    )
    tcr_full_rec = BioSeqRecord(
        [BioSeqChain('EADIYQTPRYLVIGTGKKITLECSQTMGHDKMYWYQQDPGMELHLIHYSYGVNSTEKGDL', 'tcr_beta'),
         BioSeqChain('QQQVKQSPQSLIVQKGGISIINCAYENTAFDYFPWYQQFPGKGPALLIAIRPDVSEKKEG', 'tcr_alpha')],
        task_type='tcr', source='ots',
    )
    tcr_beta_short = BioSeqRecord(
        [BioSeqChain('CASSLGTGGTDTQYF', 'tcr_beta')],
        task_type='tcr', source='tcrdesign_beta_repertoire_clustered',
    )
    tcr_pmhc_short = BioSeqRecord(
        [BioSeqChain('GILGFVFTL', 'peptide'),
         BioSeqChain('CASSIRSSYEQYF', 'tcr_beta')],
        task_type='tcr_pmhc', source='tcr_papers',
        labels={'relation': 'binding'}, metadata={'relation_supervised': True},
    )
    nb_vhh_rec = BioSeqRecord(
        [BioSeqChain('QVQLQESGGGLVQAGGSLRLSCAAS', 'nanobody_vhh')],
        task_type='nanobody', source='vhh_repertoire',
    )
    nb_vnar_rec = BioSeqRecord(
        [BioSeqChain('GQTPKTIIRGATVSLKCTVT', 'nanobody_vhh')],
        task_type='nanobody', source='vnar_repertoire',
    )
    return [ab_rec, ab_ag_rec, ab_ag_neg, tcr_full_rec, tcr_beta_short, tcr_pmhc_short, nb_vhh_rec, nb_vnar_rec]


def test_1_aa20_alignment_exact():
    cfg = _tiny_cfg()
    model = V142FixedContextDiffusionModel(cfg)
    aa20_ids = student_aa20_token_ids(model.tokenizer)
    assert len(aa20_ids) == 20
    # Student tokenizer uses ESM order (L,A,G,V...), NOT alphabetical; verify exact remap!
    assert [model.tokenizer.token(i) for i in aa20_ids] == list(AMINO_ACIDS)
    assert aa20_ids != sorted(aa20_ids)


def test_2_absorbing_kd_view_excludes_eos_antigen_and_nonbinding():
    cfg = _tiny_cfg()
    collator = V142DiffusionCollator(cfg)
    recs = _make_sample_records()
    raw = collator(recs)
    view = build_absorbing_kd_view(raw, collator.tokenizer, torch.Generator().manual_seed(42), V142DistillRecipe())

    assert not view['continuous_mask'].any(), 'Absorbing KD view must inject zero continuous noise'
    kd_mask = view['kd_mask']
    assert not (kd_mask & raw['terminal_mask'].bool()).any(), '<eos> slots must never enter kd_mask'
    assert not (kd_mask & raw['trailing_eos_mask'].bool()).any(), 'trailing <eos> must never enter kd_mask'
    assert not (kd_mask & ~raw['target_slot_mask'].bool()).any(), 'antigen/peptide/mhc must never enter kd_mask'
    assert not (kd_mask & ~raw['eligible_mask'].bool()).any(), 'nonbinding records must never enter kd_mask'
    # Row 2 is explicit nonbinding -> zero kd_mask sites
    assert not kd_mask[2].any()
    # Antigen tokens on Ab-Ag row 1 remain untouched
    ctx_mask = raw['residue_mask'].bool() & ~raw['target_slot_mask'].bool()
    assert (view['input_ids'][ctx_mask] == raw['input_ids'][ctx_mask]).all()
    # Every masked KD site actually became mask_token_id
    assert (view['input_ids'][kd_mask] == collator.tokenizer.mask_token_id).all()


def test_3_domain_routing_all_v11_domains():
    cfg = _tiny_cfg()
    collator = V142DiffusionCollator(cfg)
    recs = _make_sample_records()
    raw = collator(recs)
    infos = extract_row_chains(raw, collator.tokenizer, sources=[r.source for r in recs])
    domains = [x.domain for x in infos]
    assert domains == [
        'ab_full',
        'ab_ag',
        'ab_ag',
        'tcr_full',
        'tcr_short',
        'tcr_pmhc_short',
        'nb_vhh',
        'nb_vnar',
    ]
    assert infos[1].eligible is True
    assert infos[2].eligible is False  # nonbinding


def test_4_noise_regime_gating_boundaries():
    recipe = V142DistillRecipe()
    ratios = torch.tensor([0.10, 0.20, 0.40, 0.60, 0.75])
    gm = gate_mlm(ratios, recipe)
    ga = gate_ar(ratios, recipe)
    assert torch.allclose(gm, torch.tensor([1.0, 1.0, 0.6, 0.2, 0.0]), atol=1e-5)
    assert torch.allclose(ga, torch.tensor([0.0, 0.0, 1.0, 1.0, 0.15]), atol=1e-5)


def test_5_exact_20aa_replacement_matches_bruteforce():
    teacher = _TinyCausalARTeacher()
    item = ARSequenceItem(target_seq='CASSLGTQYF', masked_positions=[2, 6])
    delta_ex, G_ex, log_B = exact_20aa_replacement_scores(teacher, item, temp=1.0)
    assert delta_ex.shape == (2, 20)
    # At wild-type amino acid, Delta_exact must be 0 identically
    assert abs(delta_ex[0, AA_TO_IDX['S']].item()) < 1e-5
    assert abs(delta_ex[1, AA_TO_IDX['T']].item()) < 1e-5
    # Verify brute-force against a specific mutation pos=2 -> 'W'
    base_lp = teacher.score_exact_sequence_logps([item])[0]
    mut_lp = teacher.score_exact_sequence_logps([ARSequenceItem(target_seq='CAWSLGTQYF', masked_positions=[2])])[0]
    assert abs(delta_ex[0, AA_TO_IDX['W']].item() - (mut_lp - base_lp)) < 1e-5
    assert torch.allclose(G_ex.sum(-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(log_B, torch.logsumexp(delta_ex, dim=-1), atol=1e-5)


def test_6_taylor_suffix_grad_matches_finite_difference():
    teacher = _TinyCausalARTeacher()
    item = ARSequenceItem(target_seq='CASSLGTQYF', masked_positions=[1, 4, 8])
    out = teacher.score_batch_with_suffix_grad([item], need_suffix_grad=True)[0]
    # Verify suffix_dot is identically 0 at the current token and matches finite diff of suffix logp
    for j, pos in enumerate(item.masked_positions):
        cur = AA_TO_IDX[item.target_seq[pos]]
        assert abs(out.suffix_dot[j, cur].item()) < 1e-5

    # Finite-difference check on input embedding at position 1 (token index 2)
    ids, _, _ = teacher._encode(item)
    inp = torch.tensor([ids], dtype=torch.long)
    emb = teacher.wte(inp).detach()
    aa20_emb = teacher.wte.weight.index_select(0, teacher.aa20_ids).detach()
    eps = 1e-3
    target_v = AA_TO_IDX['W']
    cur_v = AA_TO_IDX[item.target_seq[1]]
    direction = aa20_emb[target_v] - aa20_emb[cur_v]

    def _seq_lp(e_tensor):
        with torch.no_grad():
            h, _ = teacher.rnn(e_tensor)
            lp = F.log_softmax(teacher.head(h)[:, :-1, :].float(), dim=-1)
            return float(lp.gather(-1, inp[:, 1:].unsqueeze(-1)).sum().item())

    e_plus = emb.clone()
    e_plus[0, 2] += eps * direction
    e_minus = emb.clone()
    e_minus[0, 2] -= eps * direction
    fd_deriv = (_seq_lp(e_plus) - _seq_lp(e_minus)) / (2.0 * eps)
    assert abs(out.suffix_dot[0, target_v].item() - fd_deriv) < 2e-3


def test_7_crossdlm_logspace_is_weights_and_ess():
    teacher = _TinyCausalARTeacher()
    item = ARSequenceItem(target_seq='CASSLGTQYF', masked_positions=[2, 5, 7])
    stu_p = torch.full((3, 20), 1.0 / 20.0)
    res = build_crossdlm_marginals(
        teacher, [item], [stu_p], k=4, beta=0.5, gamma_sfx=1.0,
        teacher_temp=1.0, generator=torch.Generator().manual_seed(7),
    )[0]
    assert res is not None
    assert res.probs_aa20.shape == (3, 20)
    assert not res.probs_aa20.requires_grad
    assert torch.allclose(res.probs_aa20.sum(-1), torch.ones(3), atol=1e-5)
    assert (res.probs_aa20 >= 0).all()
    assert (res.ess_per_pos >= 1.0 - 1e-5).all() and (res.ess_per_pos <= 4.0 + 1e-5).all()
    # Zero teacher grads
    for m in (teacher.wte, teacher.rnn, teacher.head):
        for p in m.parameters():
            assert p.grad is None


def test_8_student_updates_and_anchor_stays_frozen():
    cfg = _tiny_cfg()
    student = V142FixedContextDiffusionModel(cfg)
    anchor = V142FixedContextDiffusionModel(cfg)
    anchor.load_state_dict(student.state_dict())
    anchor.eval().requires_grad_(False)
    collator = V142DiffusionCollator(cfg)
    raw = collator(_make_sample_records()[:4])
    view = build_absorbing_kd_view(raw, collator.tokenizer, torch.Generator().manual_seed(9), V142DistillRecipe())
    aa20_ids = torch.tensor(student_aa20_token_ids(student.tokenizer), dtype=torch.long)

    before_w = student.backbone.lm_head[-1].weight.detach().clone()
    logits, hidden = student.denoise(**student.feature_args(view), output_hidden_states=True)
    with torch.no_grad():
        anc_logits, _ = anchor.denoise(**anchor.feature_args(view), output_hidden_states=False)

    # Uniform target probs for synthetic KD step
    tgt_p = torch.full((*logits.shape[:2], 20), 1.0 / 20.0)
    l_kd, n_kd = aa20_forward_kl_loss(logits, tgt_p, view['kd_mask'], aa20_ids, temp=1.5)
    l_anc, _ = self_anchor_kl_loss(logits, anc_logits, view['kd_mask'], aa20_ids)
    l_iso = ln_f_isotropy_loss(hidden, view['residue_mask'].bool() & view['attention_mask'].bool(), tau=0.82)
    assert n_kd > 0
    assert l_anc.item() < 1e-5  # identical weights initially
    assert l_iso.item() >= 0.0

    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    (l_kd + 0.2 * l_anc + 0.05 * l_iso).backward()
    opt.step()

    assert not torch.allclose(student.backbone.lm_head[-1].weight, before_w)
    assert all(p.grad is None for p in anchor.parameters())


def test_9_zero_active_sites_keeps_ddp_graph_connected():
    cfg = _tiny_cfg()
    student = V142FixedContextDiffusionModel(cfg)
    collator = V142DiffusionCollator(cfg)
    raw = collator([_make_sample_records()[2]])  # nonbinding -> 0 kd sites
    view = build_absorbing_kd_view(raw, collator.tokenizer, torch.Generator().manual_seed(11), V142DistillRecipe())
    aa20_ids = torch.tensor(student_aa20_token_ids(student.tokenizer), dtype=torch.long)
    logits, _ = student.denoise(**student.feature_args(view), output_hidden_states=False)
    loss, n_sites = aa20_forward_kl_loss(logits, torch.zeros((*logits.shape[:2], 20)), view['kd_mask'], aa20_ids)
    assert n_sites == 0
    assert torch.isfinite(loss) and loss.item() == 0.0, f'Zero-site loss must be finite 0.0, got {loss.item()}'
    assert loss.requires_grad
    loss.backward()
    for p in student.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_10_checkpoint_save_and_reload_zero_teacher_dependency():
    cfg = _tiny_cfg()
    model = V142FixedContextDiffusionModel(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / 'checkpoint-10'
        model.save_pretrained(ckpt)
        reloaded = V142DiffusionModel.from_pretrained(ckpt)
        assert isinstance(reloaded, V142FixedContextDiffusionModel)
        for k, v in model.state_dict().items():
            assert torch.equal(v, reloaded.state_dict()[k])


def test_11_clean_repkd_view_zero_residue_mask_and_hides_relation():
    cfg = _tiny_cfg()
    collator = V142DiffusionCollator(cfg)
    raw = collator(_make_sample_records())
    clean = build_clean_repkd_view(raw, collator.tokenizer)
    assert not clean['continuous_mask'].any()
    res_m = raw['residue_mask'].bool() & raw['attention_mask'].bool()
    assert torch.equal(clean['input_ids'][res_m], raw['input_ids'][res_m])
    rel_m = raw['explicit_relation_mask'].bool()
    assert rel_m.any()
    assert (clean['input_ids'][rel_m] == collator.tokenizer.mask_token_id).all()


def test_12_repkd_projector_bank_and_clean_repkd_loss_ddp_zero_touch():
    torch.manual_seed(17)
    cfg = _tiny_cfg()
    student = V142FixedContextDiffusionModel(cfg)
    collator = V142DiffusionCollator(cfg)
    recs = _make_sample_records()
    raw = collator(recs)
    infos = extract_row_chains(raw, collator.tokenizer, sources=[r.source for r in recs])
    clean = build_clean_repkd_view(raw, collator.tokenizer)
    logits, hidden = student.denoise(**student.feature_args(clean), output_hidden_states=True)

    bank = RepKDProjectorBank(cfg.d_model, {'ophiuchus_ab': 96, 'esm2_650m': 80, 'unused_teacher': 48})
    targets = []
    # 2 antibody rows routed to ophiuchus_ab -> Gram matrix active (N=2)
    for r in (0, 1):
        sp_h = infos[r].first_chain('antibody_heavy')
        sp_l = infos[r].first_chain('antibody_light')
        targets.append(CleanRepKDTarget(
            row_idx=r, domain=infos[r].domain, teacher_name='ophiuchus_ab',
            chains=[
                (sp_h.token_positions, torch.randn(len(sp_h.token_positions), 96)),
                (sp_l.token_positions, torch.randn(len(sp_l.token_positions), 96)),
            ],
        ))
    # 2 nanobody rows routed to esm2_650m -> Gram matrix active (N=2)
    for r in (6, 7):
        sp_n = infos[r].first_chain('nanobody_vhh') or infos[r].first_chain('nanobody_vnar')
        targets.append(CleanRepKDTarget(
            row_idx=r, domain=infos[r].domain, teacher_name='esm2_650m',
            chains=[(sp_n.token_positions, torch.randn(len(sp_n.token_positions), 80))],
        ))

    loss, diag = clean_repkd_loss(hidden, targets, bank, w_tok=0.35, w_chain=0.45, w_rel=0.20)
    assert torch.isfinite(loss) and loss.item() > 0.0
    assert diag['n_rows'] == 4 and diag['n_chains'] == 6 and diag['n_rel_groups'] == 2
    assert diag['loss_tok'] > 0.0 and diag['loss_chain'] > 0.0 and diag['loss_rel'] > 0.0

    (loss + logits.sum() * 0.0).backward()
    # Every student parameter and every projector parameter (including unused_teacher!) must have finite grad
    for name, p in student.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad student grad: {name}'
    assert student.backbone.transformer.ln_f.weight.grad.abs().sum().item() > 0.0
    for name, p in bank.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad projector grad: {name}'
    # Unused projector must receive exact zero grad (never modifies weights, keeps DDP synced)
    for p in bank.projectors['unused_teacher'].parameters():
        assert torch.all(p.grad == 0)


def test_13_raw_space_relational_gram_loss_aligns_unprojected_kernel():
    torch.manual_seed(23)
    student_hidden = nn.Parameter(torch.randn(6, 5, 32))
    bank = RepKDProjectorBank(32, {'ophiuchus_ab': 48})
    # Freeze projector completely to prove raw-space Gram loss works WITHOUT any projector
    for p in bank.parameters():
        p.requires_grad_(False)
    targets = [
        CleanRepKDTarget(row_idx=i, domain='ab_full', teacher_name='ophiuchus_ab',
                         chains=[([0, 1, 2, 3, 4], torch.randn(5, 48))])
        for i in range(6)
    ]
    opt = torch.optim.Adam([student_hidden], lr=5e-2)
    l0 = None
    for _ in range(30):
        opt.zero_grad()
        loss, diag = clean_repkd_loss(student_hidden, targets, bank, w_tok=0.0, w_chain=0.0, w_rel=1.0)
        if l0 is None:
            l0 = diag['loss_rel']
        loss.backward()
        opt.step()
    _, diag_end = clean_repkd_loss(student_hidden, targets, bank, w_tok=0.0, w_chain=0.0, w_rel=1.0)
    assert diag_end['loss_rel'] < l0 * 0.25


def test_14_m4_wrapper_all_params_and_pure_student_export():
    from safetensors.torch import load_file
    from scripts.research.distill_v14_2.train_v14_2_distill_ddp import (
        V142DistillWrapper,
        save_full_checkpoint,
    )

    torch.manual_seed(31)
    cfg = _tiny_cfg()
    model = V142FixedContextDiffusionModel(cfg)
    bank = RepKDProjectorBank(cfg.d_model, {'ophiuchus_ab': 64, 'esm2_650m': 48})
    wrapper = V142DistillWrapper(model, projector_bank=bank)
    collator = V142DiffusionCollator(cfg)
    recs = _make_sample_records()[:2]
    raw = collator(recs)
    infos = extract_row_chains(raw, collator.tokenizer, sources=[r.source for r in recs])
    clean = build_clean_repkd_view(raw, collator.tokenizer)
    aa20_ids = torch.tensor(student_aa20_token_ids(model.tokenizer), dtype=torch.long)

    targets = [
        CleanRepKDTarget(
            row_idx=r, domain=infos[r].domain, teacher_name='ophiuchus_ab',
            chains=[(infos[r].first_chain('antibody_heavy').token_positions,
                     torch.randn(len(infos[r].first_chain('antibody_heavy').token_positions), 64))],
        )
        for r in (0, 1)
    ]
    logits, hidden, l_repkd, diag = wrapper(
        'repkd', clean, targets=targets, w_tok=0.35, w_chain=0.45, w_rel=0.20,
    )
    (l_repkd + logits.index_select(-1, aa20_ids).sum() * 0.0).backward()
    for name, p in wrapper.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Missing/non-finite grad in wrapper: {name}'

    opt = torch.optim.AdamW(wrapper.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_full_checkpoint(
            Path(tmp), model, opt, sched, dict(step=1, seen_records=2, best_checkpoints=[]),
            rank=0, world=1, projector_bank=bank,
        )
        assert (ckpt / 'projectors.pt').is_file()
        sd = load_file(str(ckpt / 'model.safetensors'))
        assert set(sd.keys()) == set(model.state_dict().keys())
        assert not any('projector' in k for k in sd.keys())
        reloaded = V142DiffusionModel.from_pretrained(ckpt)
        assert isinstance(reloaded, V142FixedContextDiffusionModel)


def test_15_centered_repkd_invariant_to_teacher_dc_offset_and_outlier_channel():
    torch.manual_seed(41)
    student_hidden = nn.Parameter(torch.randn(6, 8, 32))
    bank = RepKDProjectorBank(32, {'esm2_650m': 48})

    base_feats = [torch.randn(8, 48) for _ in range(6)]
    t_clean = [
        CleanRepKDTarget(row_idx=i, domain='nb_vhh', teacher_name='esm2_650m',
                         chains=[(list(range(8)), base_feats[i])])
        for i in range(6)
    ]
    # Add massive shared DC mean shift (+100) AND 50x outlier channel on dim 0
    dc_shift = torch.full((1, 48), 100.0)
    scale = torch.ones(1, 48)
    scale[0, 0] = 50.0
    t_corrupt = [
        CleanRepKDTarget(row_idx=i, domain='nb_vhh', teacher_name='esm2_650m',
                         chains=[(list(range(8)), base_feats[i] * scale + dc_shift)])
        for i in range(6)
    ]

    l_clean, d_clean = clean_repkd_loss(student_hidden, t_clean, bank, centered=True)
    l_corrupt, d_corrupt = clean_repkd_loss(student_hidden, t_corrupt, bank, centered=True)
    assert torch.isfinite(l_clean) and torch.isfinite(l_corrupt)
    assert abs(d_clean['loss_tok'] - d_corrupt['loss_tok']) < 1e-4
    assert abs(d_clean['loss_chain'] - d_corrupt['loss_chain']) < 1e-4
    assert abs(d_clean['loss_rel'] - d_corrupt['loss_rel']) < 1e-4

    # Verify uniform DC mean shift on student_hidden after LN does not get pulled by centered loss
    # (and specifically raw-space Gram loss has exact zero gradient along the batch-mean direction)
    student_hidden.grad = None
    l_rel_only, _ = clean_repkd_loss(student_hidden, t_corrupt, bank, w_tok=0.0, w_chain=0.0, w_rel=1.0, centered=True)
    l_rel_only.backward()
    # Sum of gradients over batch rows must be 0 (orthogonal to shared DC offset!)
    assert student_hidden.grad.sum(dim=0).abs().max().item() < 1e-5


def test_16_seq_isotropy_guardrail_recovers_collapsed_cone():
    torch.manual_seed(43)
    # 1. Nearly orthogonal sequences -> zero penalty
    orth = torch.randn(8, 12, 64)
    mask = torch.ones(8, 12, dtype=torch.bool)
    l_ok, d_ok = ln_f_seq_isotropy_loss(orth, mask, tau_seq=0.72)
    assert l_ok.item() < 1e-6 and d_ok['seq_cos_off'] < 0.3

    # 2. Collapsed cone (mu/std ~ 10, cos_off ~ 0.99 like M4 v1) -> strong penalty & recovery
    shared_dir = F.normalize(torch.randn(1, 1, 64), dim=-1) * 25.0
    collapsed = nn.Parameter(shared_dir + torch.randn(10, 12, 64) * 1.0)
    mask10 = torch.ones(10, 12, dtype=torch.bool)
    l0, d0 = ln_f_seq_isotropy_loss(collapsed, mask10, tau_seq=0.72)
    assert d0['seq_cos_off'] > 0.98 and d0['seq_mu_over_std'] > 8.0 and l0.item() > 0.06

    opt = torch.optim.Adam([collapsed], lr=0.4)
    for _ in range(60):
        opt.zero_grad()
        loss, _ = ln_f_seq_isotropy_loss(collapsed, mask10, tau_seq=0.72)
        loss.backward()
        opt.step()
    l_end, d_end = ln_f_seq_isotropy_loss(collapsed, mask10, tau_seq=0.72)
    assert l_end.item() < l0.item() * 0.05
    assert d_end['seq_cos_off'] < 0.75
    assert d_end['seq_mu_over_std'] < 2.0


def test_17_centered_repkd_ddp_all_params_and_small_group_edge_cases():
    torch.manual_seed(47)
    cfg = _tiny_cfg()
    student = V142FixedContextDiffusionModel(cfg)
    collator = V142DiffusionCollator(cfg)
    recs = _make_sample_records()
    raw = collator(recs)
    infos = extract_row_chains(raw, collator.tokenizer, sources=[r.source for r in recs])
    clean = build_clean_repkd_view(raw, collator.tokenizer)
    logits, hidden = student.denoise(**student.feature_args(clean), output_hidden_states=True)
    aa20_ids = torch.tensor(student_aa20_token_ids(student.tokenizer), dtype=torch.long)

    bank = RepKDProjectorBank(cfg.d_model, {'ophiuchus_ab': 96, 'esm2_650m': 80, 'unused_teacher': 48})
    # Edge case: 1 single nanobody row for esm2_650m (C=1, N=1), 2 antibody rows for ophiuchus_ab (N=2 < 3)
    sp_n = infos[6].first_chain('nanobody_vhh')
    targets = [
        CleanRepKDTarget(
            row_idx=6, domain='nb_vhh', teacher_name='esm2_650m',
            chains=[(sp_n.token_positions, torch.randn(len(sp_n.token_positions), 80))],
        ),
        CleanRepKDTarget(
            row_idx=0, domain='ab_full', teacher_name='ophiuchus_ab',
            chains=[(infos[0].first_chain('antibody_heavy').token_positions,
                     torch.randn(len(infos[0].first_chain('antibody_heavy').token_positions), 96))],
        ),
        CleanRepKDTarget(
            row_idx=1, domain='ab_ag', teacher_name='ophiuchus_ab',
            chains=[(infos[1].first_chain('antibody_heavy').token_positions,
                     torch.randn(len(infos[1].first_chain('antibody_heavy').token_positions), 96))],
        ),
    ]
    loss, diag = clean_repkd_loss(hidden, targets, bank, centered=True)
    assert torch.isfinite(loss) and loss.item() > 0.0
    assert diag['n_rel_groups'] == 0  # centered Gram requires N >= 3

    rec_m = clean['residue_mask'].bool() & clean['attention_mask'].bool() & clean['target_slot_mask'].bool()
    l_seq, seq_d = ln_f_seq_isotropy_loss(hidden, rec_m, tau_seq=0.72)
    assert torch.isfinite(l_seq) and seq_d['n_seqs'] == len(recs)

    (loss + l_seq + logits.index_select(-1, aa20_ids).sum() * 0.0).backward()
    for name, p in student.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad student grad: {name}'
    for name, p in bank.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad projector grad: {name}'


def test_18_m4_1_wrapper_centered_end_to_end_and_pure_student_export():
    from safetensors.torch import load_file
    from scripts.research.distill_v14_2.train_v14_2_distill_ddp import (
        V142DistillWrapper,
        save_full_checkpoint,
    )

    torch.manual_seed(53)
    cfg = _tiny_cfg()
    model = V142FixedContextDiffusionModel(cfg)
    bank = RepKDProjectorBank(cfg.d_model, {'ophiuchus_ab': 64, 'esm2_650m': 48})
    wrapper = V142DistillWrapper(model, projector_bank=bank)
    collator = V142DiffusionCollator(cfg)
    recs = _make_sample_records()
    raw = collator(recs)
    infos = extract_row_chains(raw, collator.tokenizer, sources=[r.source for r in recs])
    clean = build_clean_repkd_view(raw, collator.tokenizer)
    aa20_ids = torch.tensor(student_aa20_token_ids(model.tokenizer), dtype=torch.long)

    # 3 rows for esm2_650m so centered raw-space Gram is also active
    targets = []
    for r, role in ((0, 'antibody_heavy'), (1, 'antibody_heavy'), (6, 'nanobody_vhh')):
        sp = infos[r].first_chain(role)
        targets.append(CleanRepKDTarget(
            row_idx=r, domain=infos[r].domain, teacher_name='esm2_650m',
            chains=[(sp.token_positions, torch.randn(len(sp.token_positions), 48) + 25.0)],
        ))

    logits, hidden, l_repkd, diag = wrapper(
        'repkd', clean, targets=targets, w_tok=0.35, w_chain=0.45, w_rel=0.20, centered=True,
    )
    assert diag['n_rel_groups'] == 1 and diag['loss_rel'] > 0.0
    rec_m = clean['residue_mask'].bool() & clean['attention_mask'].bool() & clean['target_slot_mask'].bool()
    l_seq, _ = ln_f_seq_isotropy_loss(hidden, rec_m, tau_seq=0.72)
    (l_repkd + l_seq + logits.index_select(-1, aa20_ids).sum() * 0.0).backward()
    for name, p in wrapper.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad wrapper grad: {name}'

    opt = torch.optim.AdamW(wrapper.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_full_checkpoint(
            Path(tmp), model, opt, sched, dict(step=1, seen_records=len(recs), best_checkpoints=[]),
            rank=0, world=1, projector_bank=bank,
        )
        sd = load_file(str(ckpt / 'model.safetensors'))
        assert set(sd.keys()) == set(model.state_dict().keys())
        assert not any('projector' in k for k in sd.keys())
        reloaded = V142DiffusionModel.from_pretrained(ckpt)
        assert isinstance(reloaded, V142FixedContextDiffusionModel)
        assert len(targets) == 3


def test_19_linear_cka_repkd_scale_and_rotation_invariant_unprojected_alignment():
    torch.manual_seed(59)
    student_hidden = nn.Parameter(torch.randn(8, 6, 32))
    bank = RepKDProjectorBank(32, {'ophiuchus_ab': 48})
    for p in bank.parameters():
        p.requires_grad_(False)
    targets = [
        CleanRepKDTarget(
            row_idx=i, domain='ab_full', teacher_name='ophiuchus_ab',
            chains=[([0, 1, 2], torch.randn(3, 48)), ([3, 4, 5], torch.randn(3, 48))],
        )
        for i in range(8)
    ]
    # Verify exact scale invariance of raw-space CKA loss
    l1, d1 = clean_repkd_loss(student_hidden, targets, bank, w_tok=0.0, w_chain=0.0, w_rel=1.0, centered=True, rel_mode='cka')
    l2, d2 = clean_repkd_loss(student_hidden * 3.7, targets, bank, w_tok=0.0, w_chain=0.0, w_rel=1.0, centered=True, rel_mode='cka')
    assert abs(d1['loss_rel'] - d2['loss_rel']) < 1e-5

    # Optimize raw unprojected student_hidden directly via CKA without any projector
    opt = torch.optim.Adam([student_hidden], lr=5e-2)
    l0 = d1['loss_rel']
    for _ in range(40):
        opt.zero_grad()
        loss, _ = clean_repkd_loss(student_hidden, targets, bank, w_tok=0.0, w_chain=0.0, w_rel=1.0, centered=True, rel_mode='cka')
        loss.backward()
        opt.step()
    _, d_end = clean_repkd_loss(student_hidden, targets, bank, w_tok=0.0, w_chain=0.0, w_rel=1.0, centered=True, rel_mode='cka')
    assert d_end['loss_rel'] < l0 * 0.25


def test_20_per_domain_seq_isotropy_isolates_domains():
    torch.manual_seed(61)
    # 4 collapsed nanobodies (cos ~ 0.99) + 4 well-spread antibodies (cos ~ 0.0)
    nb_dir = F.normalize(torch.randn(1, 1, 64), dim=-1) * 20.0
    nb_h = nb_dir + torch.randn(4, 8, 64) * 0.5
    ab_h = torch.randn(4, 8, 64) * 2.0
    hid = torch.cat([nb_h, ab_h], dim=0)
    mask = torch.ones(8, 8, dtype=torch.bool)
    doms = ['nb_vhh', 'nb_vhh', 'nb_ag', 'nb_vnar', 'ab_full', 'ab_full', 'ab_ag', 'ab_full']
    loss, diag = ln_f_seq_isotropy_loss(hid, mask, tau_seq=0.80, domain_labels=doms)
    assert torch.isfinite(loss) and loss.item() > 0.01
    assert diag['dom_cos_off'] > diag['seq_cos_off']


def test_21_ln_f_norm_anchor_preserves_norm_under_isotropy_push():
    torch.manual_seed(67)
    shared = F.normalize(torch.randn(1, 1, 64), dim=-1) * 14.0
    anchor = (shared + torch.randn(8, 10, 64) * 1.5).detach()
    student = nn.Parameter(anchor.clone())
    mask = torch.ones(8, 10, dtype=torch.bool)
    target_norm = anchor.mean(dim=1).norm(dim=-1).mean().item()

    opt = torch.optim.Adam([student], lr=0.15)
    for _ in range(50):
        opt.zero_grad()
        l_iso, _ = ln_f_seq_isotropy_loss(student, mask, tau_seq=0.80)
        l_norm = ln_f_norm_anchor_loss(student, anchor, mask)
        (l_iso + 0.10 * l_norm).backward()
        opt.step()

    _, d_end = ln_f_seq_isotropy_loss(student, mask, tau_seq=0.80)
    assert d_end['seq_cos_off'] < 0.83
    assert abs(d_end['seq_norm'] - target_norm) / target_norm < 0.12


def test_22_m4_2_wrapper_cka_end_to_end_and_pure_student_export():
    from safetensors.torch import load_file
    from scripts.research.distill_v14_2.train_v14_2_distill_ddp import (
        V142DistillWrapper,
        save_full_checkpoint,
    )

    torch.manual_seed(71)
    cfg = _tiny_cfg()
    model = V142FixedContextDiffusionModel(cfg)
    anchor = V142FixedContextDiffusionModel(cfg)
    anchor.load_state_dict(model.state_dict())
    anchor.eval().requires_grad_(False)
    bank = RepKDProjectorBank(cfg.d_model, {'ophiuchus_ab': 64, 'esm2_650m': 48})
    wrapper = V142DistillWrapper(model, projector_bank=bank)
    collator = V142DiffusionCollator(cfg)
    recs = _make_sample_records()
    raw = collator(recs)
    infos = extract_row_chains(raw, collator.tokenizer, sources=[r.source for r in recs])
    clean = build_clean_repkd_view(raw, collator.tokenizer)
    aa20_ids = torch.tensor(student_aa20_token_ids(model.tokenizer), dtype=torch.long)

    targets = []
    for r, role in ((0, 'antibody_heavy'), (1, 'antibody_heavy'), (6, 'nanobody_vhh')):
        sp = infos[r].first_chain(role)
        targets.append(CleanRepKDTarget(
            row_idx=r, domain=infos[r].domain, teacher_name='esm2_650m',
            chains=[(sp.token_positions, torch.randn(len(sp.token_positions), 48) + 25.0)],
        ))

    logits, hidden, l_repkd, diag = wrapper(
        'repkd', clean, targets=targets, w_tok=0.25, w_chain=0.30, w_rel=0.45,
        centered=True, rel_mode='cka',
    )
    assert diag['n_rel_groups'] == 1 and diag['loss_rel'] > 0.0
    rec_m = clean['residue_mask'].bool() & clean['attention_mask'].bool() & clean['target_slot_mask'].bool()
    l_seq, seq_d = ln_f_seq_isotropy_loss(hidden, rec_m, tau_seq=0.80, domain_labels=[x.domain for x in infos])
    with torch.no_grad():
        anc_logits, anc_hidden = anchor.denoise(**anchor.feature_args(clean), output_hidden_states=True)
    l_norm = ln_f_norm_anchor_loss(hidden, anc_hidden, rec_m)
    l_canc, _ = self_anchor_kl_loss(logits, anc_logits, rec_m, aa20_ids)
    assert l_norm.item() < 1e-4 and l_canc.item() < 1e-4
    (l_repkd + 0.25 * l_seq + 0.05 * l_norm + 0.10 * l_canc).backward()
    for name, p in wrapper.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad M4.2 wrapper grad: {name}'
    assert all(p.grad is None for p in anchor.parameters())

    opt = torch.optim.AdamW(wrapper.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_full_checkpoint(
            Path(tmp), model, opt, sched, dict(step=1, seen_records=len(recs), best_checkpoints=[]),
            rank=0, world=1, projector_bank=bank,
        )
        sd = load_file(str(ckpt / 'model.safetensors'))
        assert set(sd.keys()) == set(model.state_dict().keys())
        assert not any('projector' in k for k in sd.keys())


def test_23_orthogonal_procrustes_projector_transfers_mid_pcs_losslessly():
    torch.manual_seed(73)
    d = 32
    n = 48
    # Synthetic teacher with strong PC 1..3 + informative mid-tier PC 6..15 carrying a target signal y
    u_t = torch.linalg.qr(torch.randn(n, d)).Q
    sv = torch.cat([torch.tensor([10.0, 6.0, 4.0, 2.5, 2.0]), torch.linspace(1.5, 0.8, 10), torch.linspace(0.4, 0.1, d - 15)])
    teacher = u_t @ torch.diag(sv)  # [n, d]
    # True target y lives ONLY in mid-tier PCs 6..15!
    w_true = torch.zeros(d)
    w_true[5:15] = torch.randn(10)
    y = teacher @ w_true

    # Student starts random; optimize with orthogonal Procrustes projector Q in O(d)
    student = nn.Parameter(torch.randn(n, 4, d))
    bank = RepKDProjectorBank(d, {'ophiuchus_ab': d, 'decodertcr_600m': 24}, projector_mode='orthogonal')
    # Verify exact row-orthonormality for both square and rectangular orthogonal projectors
    q_sq = bank.projectors['ophiuchus_ab'].weight
    q_rect = bank.projectors['decodertcr_600m'].weight
    assert (q_sq @ q_sq.T - torch.eye(d)).abs().max().item() < 1e-4
    assert (q_rect @ q_rect.T - torch.eye(24)).abs().max().item() < 1e-4

    targets = [
        CleanRepKDTarget(row_idx=i, domain='ab_full', teacher_name='ophiuchus_ab',
                         chains=[(list(range(4)), teacher[i].unsqueeze(0).expand(4, d))])
        for i in range(n)
    ]
    opt = torch.optim.Adam([
        {'params': [student], 'lr': 8e-2},
        {'params': bank.parameters(), 'lr': 1.5e-1},
    ])
    for _ in range(80):
        opt.zero_grad()
        loss, _ = clean_repkd_loss(
            student, targets, bank,
            w_tok=0.30, w_chain=0.45, w_rel=0.25,
            centered=True, align_mode='procrustes', rel_mode='cos_cka',
        )
        loss.backward()
        opt.step()

    # After DISCARDING Q, verify raw unprojected student mean recovers y (PC 6..15!) via Ridge regression
    x_raw = student.detach().mean(dim=1)
    x_c = x_raw - x_raw.mean(0, keepdim=True)
    y_c = y - y.mean()
    # Closed-form ridge solve on train split (36 rows) -> eval correlation on held-out 12 rows
    x_tr, y_tr = x_c[:36], y_c[:36]
    x_te, y_te = x_c[36:], y_c[36:]
    w_hat = torch.linalg.solve(x_tr.T @ x_tr + 1.0 * torch.eye(d), x_tr.T @ y_tr)
    pred = x_te @ w_hat
    corr = float(F.cosine_similarity(pred.unsqueeze(0), y_te.unsqueeze(0)).item())
    assert corr > 0.85, f'Expected lossless mid-PC transfer after dropping Q, got corr={corr:.3f}'


def test_24_m4_3_clean_repkd_pool_excludes_weak_teachers():
    from scripts.research.distill_v14_2.domain_teachers import M4_3_REPKD_POOL

    assert M4_3_REPKD_POOL['ab_full'] == ('ophiuchus_ab',)
    assert M4_3_REPKD_POOL['nb_vhh'] == ('esm2_650m',)
    assert M4_3_REPKD_POOL['nb_ag'] == ('esm2_650m',)
    assert 'evonb_1' not in str(M4_3_REPKD_POOL)
    assert 'tcr_short' not in M4_3_REPKD_POOL
    assert 'tcr_pmhc_short' not in M4_3_REPKD_POOL


def test_25_m4_3_wrapper_ortho_procrustes_end_to_end_and_roundtrip():
    from safetensors.torch import load_file
    from scripts.research.distill_v14_2.train_v14_2_distill_ddp import (
        V142DistillWrapper,
        save_full_checkpoint,
    )

    torch.manual_seed(79)
    cfg = _tiny_cfg()
    model = V142FixedContextDiffusionModel(cfg)
    bank = RepKDProjectorBank(
        cfg.d_model,
        {'ophiuchus_ab': cfg.d_model, 'esm2_650m': cfg.d_model, 'decodertcr_600m': cfg.d_model - 8},
        projector_mode='orthogonal',
    )
    wrapper = V142DistillWrapper(model, projector_bank=bank)
    collator = V142DiffusionCollator(cfg)
    recs = _make_sample_records()
    raw = collator(recs)
    infos = extract_row_chains(raw, collator.tokenizer, sources=[r.source for r in recs])
    clean = build_clean_repkd_view(raw, collator.tokenizer)
    aa20_ids = torch.tensor(student_aa20_token_ids(model.tokenizer), dtype=torch.long)

    targets = [
        CleanRepKDTarget(
            row_idx=r, domain=infos[r].domain, teacher_name='ophiuchus_ab',
            chains=[(infos[r].first_chain('antibody_heavy').token_positions,
                     torch.randn(len(infos[r].first_chain('antibody_heavy').token_positions), cfg.d_model))],
        )
        for r in (0, 1)
    ]
    targets.append(CleanRepKDTarget(
        row_idx=6, domain='nb_vhh', teacher_name='esm2_650m',
        chains=[(infos[6].first_chain('nanobody_vhh').token_positions,
                 torch.randn(len(infos[6].first_chain('nanobody_vhh').token_positions), cfg.d_model))],
    ))
    logits, hidden, l_repkd, diag = wrapper(
        'repkd', clean, targets=targets, w_tok=0.30, w_chain=0.45, w_rel=0.25,
        centered=True, align_mode='procrustes', rel_mode='cos_cka',
    )
    assert torch.isfinite(l_repkd) and l_repkd.item() > 0.0
    (l_repkd + logits.index_select(-1, aa20_ids).sum() * 0.0).backward()
    for name, p in wrapper.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad M4.3 grad: {name}'

    opt = torch.optim.AdamW(wrapper.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_full_checkpoint(
            Path(tmp), model, opt, sched, dict(step=1, seen_records=len(recs), best_checkpoints=[]),
            rank=0, world=1, projector_bank=bank,
        )
        sd = load_file(str(ckpt / 'model.safetensors'))
        assert set(sd.keys()) == set(model.state_dict().keys())
        assert not any('projector' in k for k in sd.keys())
        # Verify orthogonal projectors.pt exact reload roundtrip
        bank2 = RepKDProjectorBank(
            cfg.d_model,
            {'ophiuchus_ab': cfg.d_model, 'esm2_650m': cfg.d_model, 'decodertcr_600m': cfg.d_model - 8},
            projector_mode='orthogonal',
        )
        bank2.load_state_dict(torch.load(ckpt / 'projectors.pt', map_location='cpu', weights_only=False))
        for k in bank.projectors:
            assert (bank2.projectors[k].weight - bank.projectors[k].weight).abs().max().item() < 1e-5


def _ddp_sync_worker(rank: int, world: int, url: str, dims: dict, out_q) -> None:
    import torch.distributed as dist
    from scripts.research.distill_v14_2.train_v14_2_distill_ddp import sync_module_state_from_rank0

    dist.init_process_group(backend='gloo', init_method=url, rank=rank, world_size=world)
    try:
        # Deliberately use DIFFERENT seeds so buffers diverge before broadcast
        torch.manual_seed(100 + rank * 77)
        bk = RepKDProjectorBank(32, dims, projector_mode='orthogonal')
        n_p, n_b, dg = sync_module_state_from_rank0(bk, world=world)
        out_q.put((rank, n_p, n_b, dg))
    finally:
        dist.destroy_process_group()


def _ddp_sync_ortho_worker(rank: int, world: int, init_file: str, q):
    import torch.distributed as dist
    from scripts.research.distill_v14_2.train_v14_2_distill_ddp import sync_module_state_from_rank0

    dims = {'ophiuchus_ab': 32, 'esm2_650m': 32, 'decodertcr_600m': 24}
    dist.init_process_group(backend='gloo', init_method=f'file://{init_file}', rank=rank, world_size=world)
    try:
        torch.manual_seed(100 + rank * 777)
        b = RepKDProjectorBank(32, dims, projector_mode='orthogonal')
        _, _, dg = sync_module_state_from_rank0(b, world=world)
        q.put((rank, dg, b.projectors['ophiuchus_ab'].weight.detach().clone()))
    finally:
        dist.destroy_process_group()


def test_26_orthogonal_projector_rank_invariant_seed_and_state_sync():
    from scripts.research.distill_v14_2.train_v14_2_distill_ddp import sync_module_state_from_rank0

    dims = {'ophiuchus_ab': 32, 'esm2_650m': 32, 'decodertcr_600m': 24}
    # Simulate two ranks with DIFFERENT rank-specific seeds (like seed+rank in DDP)
    banks = []
    digests = []
    for rank in (0, 1):
        torch.manual_seed(1234 + rank * 999)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42 + 7919)
            b = RepKDProjectorBank(32, dims, projector_mode='orthogonal')
        np_, nb_, dg = sync_module_state_from_rank0(b, world=1)
        assert np_ == 3 and nb_ == 3
        banks.append(b)
        digests.append(dg)

    assert digests[0] == digests[1], f'Orthogonal projector digest diverged across ranks: {digests}'
    for k in dims:
        w0 = banks[0].projectors[k].weight
        w1 = banks[1].projectors[k].weight
        assert torch.allclose(w0, w1, atol=1e-6), f'Weight mismatch for {k}'
        b0 = dict(banks[0].named_buffers())[f'projectors.{k}.parametrizations.weight.0.base']
        b1 = dict(banks[1].named_buffers())[f'projectors.{k}.parametrizations.weight.0.base']
        assert torch.equal(b0, b1), f'Buffer base mismatch for {k}'

    # Also verify real multi-rank dist.broadcast handles non-contiguous QR `base` buffers!
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmp:
        init_file = str(Path(tmp) / 'pg_init')
        ctx = mp.get_context('spawn')
        q = ctx.Queue()
        procs = [ctx.Process(target=_ddp_sync_ortho_worker, args=(r, 2, init_file, q)) for r in range(2)]
        for p in procs:
            p.start()
        out = [q.get(timeout=30) for _ in range(2)]
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0, f'DDP worker failed with exitcode={p.exitcode}'
        out.sort(key=lambda x: x[0])
        assert out[0][1] == out[1][1], f'Post-broadcast digest mismatch: {out[0][1]} vs {out[1][1]}'
        assert torch.allclose(out[0][2], out[1][2], atol=1e-6), 'Post-broadcast orthogonal weights diverged'

    # Also test real 2-rank torch.distributed (gloo) broadcast on non-contiguous orthogonal.base buffers!
    import torch.multiprocessing as mp
    ctx = mp.get_context('spawn')
    with tempfile.TemporaryDirectory() as tmp:
        init_file = f'file://{Path(tmp) / "ddp_sync_init"}'
        q = ctx.SimpleQueue()
        procs = [ctx.Process(target=_ddp_sync_worker, args=(r, 2, init_file, dims, q)) for r in (0, 1)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0, f'DDP sync worker failed with exitcode={p.exitcode}'
        res = sorted([q.get(), q.get()])
        assert res[0][1:] == res[1][1:], f'2-rank DDP broadcast failed to match digests: {res}'


def test_27_m4_4_mode_tau_058_lowers_domain_cos_at_preserved_norm():
    from scripts.research.distill_v14_2.train_v14_2_distill_ddp import build_arg_parser

    # Verify CLI accepts m4_4_synced_ortho_iso
    args = build_arg_parser().parse_args([
        '--name', 'smoke_m4_4',
        '--output', '/tmp/smoke_m4_4',
        '--mode', 'm4_4_synced_ortho_iso',
    ])
    assert args.mode == 'm4_4_synced_ortho_iso'

    # Verify per-domain tau=0.58 + norm_anchor=0.10 drives Nb cos_off from ~0.94 into [0.58, 0.78]
    # while preserving exact anchor L2 norm (~16.8)
    torch.manual_seed(83)
    nb_dir = F.normalize(torch.randn(1, 1, 64), dim=-1) * 16.3
    nb_anc = (nb_dir + torch.randn(10, 6, 64) * 1.4).detach()
    ab_dir = F.normalize(torch.randn(1, 1, 64), dim=-1) * 13.0
    ab_anc = (ab_dir + torch.randn(10, 6, 64) * 1.8).detach()
    anchor = torch.cat([nb_anc, ab_anc], dim=0)
    student = nn.Parameter(anchor.clone())
    mask = torch.ones(20, 6, dtype=torch.bool)
    doms = ['nb_vhh'] * 10 + ['ab_full'] * 10
    target_norm = anchor.mean(dim=1).norm(dim=-1).mean().item()

    opt = torch.optim.Adam([student], lr=0.15)
    for _ in range(60):
        opt.zero_grad()
        l_iso, _ = ln_f_seq_isotropy_loss(student, mask, tau_seq=0.58, domain_labels=doms)
        l_norm = ln_f_norm_anchor_loss(student, anchor, mask)
        (0.60 * l_iso + 0.10 * l_norm).backward()
        opt.step()

    _, d_end = ln_f_seq_isotropy_loss(student, mask, tau_seq=0.58, domain_labels=doms)
    assert d_end['dom_cos_off'] < 0.65, f'Expected dom_cos_off < 0.65, got {d_end["dom_cos_off"]}'
    assert abs(d_end['seq_norm'] - target_norm) / target_norm < 0.08, (
        f'Norm drifted too much: {d_end["seq_norm"]:.2f} vs {target_norm:.2f}'
    )
