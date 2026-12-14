"""Activate pllm; python -B -m pytest THIS_FILE -q from the repository root."""
from copy import deepcopy
import pytest
import torch
from downstream.tcr_pair_generation import beta_batch, target_result
from downstream.tcr_beta_context import beta_batch as control_batch
from dllm.pipelines.immune_llada.fixed_chain import FixedChainModel, FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.generation import parse_chain
from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID


def setup():
    torch.set_num_threads(1)
    model = FixedChainModel(FixedChainConfig(d_model=24, n_heads=3, n_layers=2,
        mlp_hidden_size=48, max_length=512, first_chain_capacity=167,
        second_chain_capacity=135, full_capacity=304))
    return model, beta_batch(model, 'ACDEFGHIK', 'A'*34)


def native_example(model, batch, invalid_role=None):
    ids = batch['input_ids'][0].clone()
    chains = []
    for role in ('tcr_beta', 'tcr_alpha'):
        region = batch['role_ids'][0].eq(CHAIN_ROLE_TO_ID[role])
        content = ([] if role == invalid_role else model.tokenizer.encode_residues('CASSF'))
        content += [model.tokenizer.eos_token_id]
        ids[region.nonzero().flatten()[:len(content)]] = torch.tensor(content)
        chains.append(dict(role=role, target=True, **parse_chain(model.tokenizer, ids[region])))
    return dict(status='invalid' if invalid_role else 'ok', chains=chains,
                raw_input_ids=ids.tolist(), steps=32)


def test_identical_initial_context_only_target_mask_changes():
    model, batch = setup()
    control = control_batch(model, 'ACDEFGHIK', 'A'*34)
    for key in batch:
        if key != 'target_slot_mask':
            assert torch.equal(batch[key], control[key]), key
    assert int(batch['target_slot_mask'].sum()) == 302
    assert int(control['target_slot_mask'].sum()) == 167


def test_both_chains_are_returned_and_validated():
    model, batch = setup()
    result = target_result(native_example(model, batch), batch, model.tokenizer)
    assert result['chains'] == ['CASSF', 'CASSF']
    assert result['pair_decode_valid'] and result['status'] == 'ok'


@pytest.mark.parametrize('role', ['tcr_alpha', 'tcr_beta'])
def test_chain_failures_are_separate_from_joint_validity(role):
    model, batch = setup()
    result = target_result(native_example(model, batch, role), batch, model.tokenizer)
    assert not result['pair_decode_valid']
    assert (result['status'] == 'ok') == (role == 'tcr_alpha')
    assert result[role.removeprefix('tcr_')+'_status'] == 'empty_chain'


def test_fixed_context_corruption_is_rejected():
    model, batch = setup()
    native = native_example(model, batch)
    position = int((~batch['target_slot_mask'][0]).nonzero()[0])
    native['raw_input_ids'][position] = model.tokenizer.eos_token_id
    with pytest.raises(ValueError, match='modified'):
        target_result(native, batch, model.tokenizer)
