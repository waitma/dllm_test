"""Activate pllm; python -B -m pytest THIS_FILE -q from the repository root."""
import torch
from downstream.tcr_cdr3_only import beta_batch, generate_beta
from dllm.pipelines.immune_llada.fixed_chain import FixedChainModel, FixedChainConfig
from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID


def setup():
    torch.set_num_threads(1)
    model = FixedChainModel(FixedChainConfig(d_model=24, n_heads=3, n_layers=2,
        mlp_hidden_size=48, max_length=512, first_chain_capacity=167,
        second_chain_capacity=135, full_capacity=304))
    scaffold = dict(sequence='A'*90+'CASSLGF'+'G'*10, cdr3_indices=list(range(90,97)))
    return model, scaffold


def test_hidden_scaffold_cdr3_does_not_leak():
    model, scaffold = setup()
    one = beta_batch(model, 'ACDEFGHIK', 'A'*34, scaffold)
    other = dict(scaffold, sequence='A'*90+'GGGGGGG'+'G'*10)
    two = beta_batch(model, 'ACDEFGHIK', 'A'*34, other)
    assert all(torch.equal(v, two[k]) for k,v in one.items())
    assert int(one['target_slot_mask'].sum()) == 7
    alpha = one['role_ids'].eq(CHAIN_ROLE_TO_ID['tcr_alpha'])
    assert int(alpha.sum()) == 135
    assert one['input_ids'][alpha].eq(model.tokenizer.mask_token_id).all()
    assert not one['target_slot_mask'][alpha].any()


def test_only_window_changes_even_when_eos_has_highest_logit():
    model, scaffold = setup()
    batch = beta_batch(model, 'ACDEFGHIK', 'A'*34, scaffold)
    def logits(**features):
        shape = (*features['input_ids'].shape, model.allowed_target.numel())
        scores = torch.zeros(shape)
        scores[...,model.tokenizer.eos_token_id] = 100
        scores[...,model.tokenizer.encode_residues('A')[0]] = 10
        return scores, None
    model.denoise = logits
    result = generate_beta(model, batch, 42, greedy=True)
    assert result['direct_window'] == 'A'*7
    assert result['chains'] == ['A'*97+'G'*10]
    raw = torch.tensor(result['raw_input_ids']).reshape_as(batch['input_ids'])
    assert torch.equal(raw[~batch['target_slot_mask']], batch['input_ids'][~batch['target_slot_mask']])
    assert result['every_step_context_unchanged'] and sum(result['committed_per_step']) == 7


def test_stochastic_seed_is_reproducible_and_context_fixed():
    model, scaffold = setup()
    batch = beta_batch(model, 'ACDEFGHIK', 'A'*34, scaffold)
    a = generate_beta(model, batch, 42)
    b = generate_beta(model, batch, 42)
    assert a == b
    assert a['beta_status'] == 'ok' and len(a['chains'][0]) == len(scaffold['sequence'])
