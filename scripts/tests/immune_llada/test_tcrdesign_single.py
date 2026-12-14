"""Activate pllm; run USE_TF=0 python -m pytest scripts/tests/immune_llada/test_tcrdesign_single.py."""
import json
import pytest
import torch
from scripts.data import prepare_tcrdesign_single_v8 as builder
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v_family import VFamilyCollator, corrupt

@pytest.mark.parametrize('kind',['alpha','beta'])
@pytest.mark.parametrize('relation',['','binding','nonbinding'])
def test_observed_chain_and_relation(kind,relation):
    builder.setup(kind)
    cfg=FixedChainConfig(**json.loads((builder.PARENT/'immune_config.json').read_text()))
    spec=json.loads((builder.ROOT/'output/bert_v8_vfamily_all_relations_scratch_300k_20261027/train/checkpoint-40000/research_config.json').read_text())['family_spec']
    r=dict(j='CAVRDSNYQLIW',core='AVRDSNYQLI',ep='GILGFVFTL' if relation else '',mhc='',label=relation,file='smoke',row=0,split='train')
    row=builder.make_record(r,builder.modal_profile());builder.assert_row(row,r)
    collator=VFamilyCollator(cfg,family_spec=spec);batch=collator([row])
    present=2 if kind=='beta' else 3;absent=3 if kind=='beta' else 2
    assert batch['family_labels'][0,present]==spec['classes'].index('unknown')
    assert batch['family_labels'][0,absent]==-100
    assert int(batch['residue_mask'].sum())==len(r['j'])+len(r['ep'])
    assert int(batch['terminal_mask'].sum())==1
    synthetic=batch['target_slot_mask'] & ~batch['residue_mask'] & ~batch['terminal_mask']
    assert not batch['eligible_mask'][synthetic].any()
    noisy=corrupt(batch,collator.tokenizer,torch.Generator().manual_seed(42))
    assert torch.equal(noisy['input_ids'][synthetic],batch['input_ids'][synthetic])
    if relation=='nonbinding':
        assert not (noisy['labels'].ne(-100)&batch['residue_mask']).any()
    assert row['chain_roles'][-2:]==['tcr_beta','tcr_alpha']


def test_real_pseudo_context():
    builder.setup('alpha')
    for r in builder.raw_rows():
        if r['mhc'] and set(r['mhc'])<=builder.AA and len(r['mhc'])==34 and set(r['ep'])<=builder.AA and 6<=len(r['ep'])<=25:
            r.update(core=builder.raw_core(r['j']),split='train');break
    row=builder.make_record(r,builder.modal_profile());builder.assert_row(row,r)
    assert row['chains'][0]==r['mhc'] and row['chain_roles'][0]=='mhc'
    assert row['chain_metadata']['0']['sequence_scope']=='mhc_pseudo'
