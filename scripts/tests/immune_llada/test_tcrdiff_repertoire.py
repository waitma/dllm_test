"""Activate pllm; run python -m pytest on this file from the project root."""
import json

import pytest
import torch

from dllm.pipelines.immune_llada.data.sources import complete_tcr_chain, default_region_profile
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.unbinding_vhh import VHHUnbindingCollator, corrupt
from dllm.pipelines.immune_llada.fixed_chain.v_family import family_targets
from scripts.data.prepare_tcrdiff_repertoire_v8 import make_record, PARENT


def test_six_cdr_supervision_and_no_condition_labels():
    raw = dict(cdr1a='DSSSTY', cdr2a='IFSNMDM', cdr3a='CAGDYSSASKIIF',
               cdr1b='MNHNS', cdr2b='SASEGT', cdr3b='CASSGAEGGFTEAFF',
               va='TRAV5*01', ja='TRAJ3*01', vb='TRBV6-1*01', jb='TRBJ1-1*01')
    row = make_record(raw, 0, default_region_profile())
    assert row['chain_roles'] == ['tcr_beta', 'tcr_alpha']
    collator = VHHUnbindingCollator(FixedChainConfig(**json.loads((PARENT/'immune_config.json').read_text())))
    batch = collator([row])
    assert int(batch['residue_mask'].sum()) == 52
    assert not batch['explicit_relation_mask'].any()
    assert int(batch['terminal_mask'].sum()) == 2
    synthetic_slots = batch['target_slot_mask'] & ~batch['residue_mask'] & ~batch['terminal_mask']
    assert not batch['eligible_mask'][synthetic_slots].any()
    noised = corrupt(batch, collator.tokenizer, torch.Generator().manual_seed(42))
    assert torch.equal(noised['input_ids'][synthetic_slots], batch['input_ids'][synthetic_slots])
    assert family_targets(row)[0] == [None, None, 'unknown', 'unknown']


def test_observed_cdrs_cannot_silently_replace_framework_or_core():
    with pytest.raises(ValueError, match='CDR1/CDR2'):
        complete_tcr_chain('tcr_beta', profile=default_region_profile(), source='test',
                           row_index=0, core='ASSL', observed_cdrs={'FR1':'ACD'})
    with pytest.raises(ValueError, match='Invalid observed'):
        complete_tcr_chain('tcr_beta', profile=default_region_profile(), source='test',
                           row_index=0, core='ASSL', observed_cdrs={'CDR1':'XXX'})
