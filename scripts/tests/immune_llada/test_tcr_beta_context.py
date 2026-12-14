"""Activate pllm; python -B -m pytest THIS_FILE -q from the repository root."""
from copy import deepcopy
import pytest
import torch
from downstream.tcr_beta_context import beta_batch, target_result
from dllm.pipelines.immune_llada.fixed_chain import FixedChainModel, FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.generation import parse_chain
from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID


def setup():
    torch.set_num_threads(1)
    model = FixedChainModel(FixedChainConfig(d_model=24,n_heads=3,n_layers=2,
        mlp_hidden_size=48,max_length=512,first_chain_capacity=167,
        second_chain_capacity=135,full_capacity=304))
    batch = beta_batch(model, 'ACDEFGHIK', 'A'*34)
    return model,batch


def native_example(model,batch,valid=True):
    beta = batch['target_slot_mask'][0]
    ids = batch['input_ids'][0].clone()
    residues = model.tokenizer.encode_residues('CASSF') if valid else []
    content = residues+[model.tokenizer.eos_token_id]
    ids[beta.nonzero().flatten()[:len(content)]] = torch.tensor(content)
    alpha = batch['role_ids'][0].eq(CHAIN_ROLE_TO_ID['tcr_alpha'])
    chains = [dict(role='tcr_beta',target=True,**parse_chain(model.tokenizer,ids[beta])),
              dict(role='tcr_alpha',target=False,**parse_chain(model.tokenizer,ids[alpha]))]
    return dict(status='invalid',chains=chains,raw_input_ids=ids.tolist(),steps=32)


def test_missing_alpha_is_visible_mask_canvas_not_target_or_eos_label():
    model,batch=setup()
    alpha=batch['role_ids'].eq(CHAIN_ROLE_TO_ID['tcr_alpha'])
    assert int(alpha.sum())==135 and int(batch['target_slot_mask'].sum())==167
    assert batch['attention_mask'][alpha].all()
    assert not batch['target_slot_mask'][alpha].any()
    assert batch['input_ids'][alpha].eq(model.tokenizer.mask_token_id).all()
    assert batch['labels'][alpha].eq(-100).all()
    assert not batch['terminal_mask'][alpha].any()


def test_missing_context_does_not_invalidate_valid_beta():
    model,batch=setup();native=native_example(model,batch)
    out=target_result(native,batch,model.tokenizer)
    assert out['status']=='ok' and out['chains']==['CASSF']
    assert out['native_whole_result_status']=='invalid'


def test_invalid_beta_is_not_hidden_by_missing_context_exception():
    model,batch=setup();native=native_example(model,batch,False)
    out=target_result(native,batch,model.tokenizer)
    assert out['status']=='invalid' and out['beta_status']=='empty_chain'


def test_context_mutation_and_generated_alpha_are_rejected():
    model,batch=setup();native=native_example(model,batch)
    corrupted=deepcopy(native)
    pos=int(batch['role_ids'][0].eq(CHAIN_ROLE_TO_ID['tcr_alpha']).nonzero()[0])
    corrupted['raw_input_ids'][pos]=model.tokenizer.eos_token_id
    with pytest.raises(ValueError,match='modified'):
        target_result(corrupted,batch,model.tokenizer)
    native['chains'][1]['target']=True
    with pytest.raises(ValueError,match='must not'):
        target_result(native,batch,model.tokenizer)
