"""Activate pllm; run USE_TF=0 python -B -m pytest THIS_FILE -q.

Check VHH identity, parent compatibility, supervision and old-input invariance.
"""
import pytest
import torch
from dllm.pipelines.immune_llada.data.records import BioSeqRecord, BioSeqChain, CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.unbinding_mlm import UnbindingMLMCollator, UnbindingMLMModel
from dllm.pipelines.immune_llada.fixed_chain.unbinding_vhh import VHHUnbindingCollator, VHHUnbindingModel, corrupt
from dllm.pipelines.immune_llada.fixed_chain.full_token_mlm import FullTokenMLMModel
from scripts.tests.immune_llada.test_full_token_mlm import config, record


def vhh(label):
    return BioSeqRecord([BioSeqChain('ACDEFG', 'antigen'), BioSeqChain('HIKLMN', 'nanobody_vhh')],
                        'nanobody_antigen', 'fixture', labels={'relation': label})


def test_existing_antibody_tcr_inputs_are_unchanged():
    rows=[record(x) for x in ('binding','nonbinding','unknown')]
    old,new=UnbindingMLMCollator(config())(rows),VHHUnbindingCollator(config())(rows)
    assert old.keys()==new.keys()
    assert all(torch.equal(v,new[k]) for k,v in old.items())


def test_vhh_role_marker_single_chain_and_negative_sequence_mask():
    collator=VHHUnbindingCollator(config());r=vhh('nonbinding')
    batch=collator([r]);noisy=corrupt(batch,collator.tokenizer,torch.Generator().manual_seed(2))
    assert r.chain_roles==['antigen','nanobody_vhh']
    assert batch['input_ids'].eq(collator.tokenizer.special_id('<nb>')).sum()==1
    assert not batch['input_ids'].eq(collator.tokenizer.special_id('<ab>')).any()
    assert not batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light']).any()
    assert batch['role_ids'].eq(CHAIN_ROLE_TO_ID['nanobody_vhh']).sum()==config().first_chain_capacity
    assert torch.equal(noisy['labels'].ne(-100),batch['explicit_relation_mask'])
    other=~batch['explicit_relation_mask']
    assert torch.equal(noisy['input_ids'][other],batch['input_ids'][other])
    with pytest.raises(ValueError,match='excluded'):
        UnbindingMLMCollator(config())([r])


def test_positive_vhh_has_sequence_targets_and_blind_probe_hides_relation():
    c=VHHUnbindingCollator(config());batch=c([vhh('binding')])
    assert (batch['eligible_mask'] & batch['receptor_residue_mask']).sum()==6
    blind=VHHUnbindingCollator(config(),hide_relation=True)([vhh('binding'),vhh('nonbinding')])
    for value in VHHUnbindingModel.feature_args(blind).values():
        assert torch.equal(value[0],value[1])


def test_parent_roundtrip_gradient_and_nonzero_receptor_pooling(tmp_path):
    parent=FullTokenMLMModel(config());parent.save_pretrained(tmp_path/'parent')
    model=VHHUnbindingModel.from_parent(tmp_path/'parent')
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in parent.state_dict().items())
    c=VHHUnbindingCollator(config());clean=c([vhh('binding'),vhh('nonbinding')])
    batch=corrupt(clean,c.tokenizer,torch.Generator().manual_seed(2));result=model(**batch)
    result['logits'].retain_grad();result['loss_sum'].backward()
    assert torch.isfinite(result['loss_sum'])
    assert not result['logits'].grad[1,~clean['explicit_relation_mask'][1]].any()
    vectors=model.receptor_vectors(clean)
    assert vectors[:,:config().d_model].abs().sum()>0
    assert not vectors[:,config().d_model:].any()
    model.save_pretrained(tmp_path/'new');restored=VHHUnbindingModel.from_pretrained(tmp_path/'new')
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items())
    with pytest.raises(ValueError):UnbindingMLMModel.from_pretrained(tmp_path/'new')


def test_mixed_vhh_and_light_chain_is_rejected():
    r=vhh('binding');r.chains.append(BioSeqChain('ACD','antibody_light'))
    with pytest.raises(ValueError,match='no light'):
        VHHUnbindingCollator(config())([r])
