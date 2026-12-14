"""Activate pllm; run USE_TF=0 OMP_NUM_THREADS=1 python -B -m pytest THIS_FILE -q.

Check label isolation, empty-rank DDP, gradient accumulation and checkpoint state.
"""
from contextlib import nullcontext
from dataclasses import replace
import json

import pytest
import torch

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.v_family import (
    VFamilyCollator, VFamilyModel, family_targets, corrupt, SCHEMA)
from scripts.tests.immune_llada.test_full_token_mlm import config

SPEC = dict(schema=SCHEMA, classes=['human:IGHV1', 'human:IGHV3', 'mouse:IGHV1', 'unknown'], loss_weight=.1)


def row(call='IGHV3-23*01', species='human', relation='unknown'):
    chains = [BioSeqChain('ACDEFGHIK', 'antibody_heavy', metadata={'h_v_call': call})]
    if relation != 'unknown':
        chains.insert(0, BioSeqChain('LMNPQRST', 'antigen'))
    return BioSeqRecord(chains, 'antibody' if relation == 'unknown' else 'antibody_antigen',
                        'oas_paired', metadata={'species': species}, labels={'relation': relation})


@pytest.mark.parametrize('record,expected', [
    (row(), 'human:IGHV3'), (row('IGHV1-2*01', 'mouse_balb/c'), 'mouse:IGHV1'),
    (row(relation='nonbinding'), 'human:IGHV3'), (row('IGKV1-2*01'), 'unknown'),
    (row('IGHV1-2*01,IGHV3-23*01'), 'unknown'), (row(species='unknown'), 'unknown')])
def test_source_label_filter(record, expected):
    assert family_targets(record)[0][0] == expected


def test_shared_trav_gene_and_chain_conflict():
    chain = BioSeqChain('ACDEFG', 'tcr_alpha', metadata={'chain2_v': 'TRAV23/DV6*01', 'chain2_anarci_type': 'A'})
    r = BioSeqRecord([chain], 'tcr', 'ots_paired', metadata={'species': 'human'})
    assert family_targets(r)[0][3] == 'human:TRAV23'
    chain = replace(chain, metadata={**chain.metadata, 'chain2_anarci_type': 'D'})
    assert family_targets(replace(r, chains=[chain]))[0][3] == 'unknown'


def test_labels_do_not_enter_encoder_and_unseen_class_is_unknown():
    c = VFamilyCollator(config(), family_spec=SPEC)
    batch = c([row('IGHV1-2*01'), row('IGHV3-23*01'), row('IGHV7-1*01')])
    for value in VFamilyModel.feature_args(batch).values():
        assert torch.equal(value[0], value[1])
    assert batch['family_labels'][:, 0].tolist() == [0, 1, 3]
    assert batch['family_labels'][:, 1:].eq(-100).all()


@pytest.mark.parametrize('relation', ['binding', 'nonbinding'])
def test_missing_annotation_and_vhh_train_unknown(relation):
    c = VFamilyCollator(config(), family_spec=SPEC)
    missing = replace(row(), chains=[replace(row().chains[0], metadata={})])
    vhh = BioSeqRecord([BioSeqChain('LMNPQRST', 'antigen'), BioSeqChain('ACDEFGHIK', 'nanobody_vhh')],
                      'nanobody_antigen', 'avida_hil6', labels={'relation': relation})
    clean = c([missing, vhh])
    assert clean['family_labels'][:, 0].tolist() == [3, 3]
    assert clean['family_labels'][:, 1:].eq(-100).all()
    model = VFamilyModel(config(), family_spec=SPEC)
    batch = corrupt(clean, c.tokenizer, torch.Generator().manual_seed(3))
    result = model(**batch)
    result['family_loss_sum'].backward()
    assert result['family_loss_sum'] > 0
    assert model.family_head.weight.grad[3].abs().sum() > 0


def test_synthetic_only_chain_has_no_unknown_target():
    c = VFamilyCollator(config(), family_spec=SPEC)
    chain = replace(row().chains[0], metadata={'synthetic_residue_mask': [1]*9})
    assert c([replace(row(), chains=[chain])])['family_labels'].eq(-100).all()


def test_family_gradients_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(1)
    model = VFamilyModel(config(), family_spec=SPEC)
    c = VFamilyCollator(config(), family_spec=SPEC)
    batch = corrupt(c([row()]), c.tokenizer, torch.Generator().manual_seed(3))
    result = model(**batch)
    result['family_loss_sum'].backward()
    assert model.family_head.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone.parameters())
    model.save_pretrained(tmp_path)
    restored = VFamilyModel.from_pretrained(tmp_path)
    assert restored.family_spec == SPEC
    assert all(torch.equal(v, restored.state_dict()[k]) for k,v in model.state_dict().items())


@pytest.mark.parametrize('call,expected', [('IGHV3-23*01', 1), ('', 3)])
def test_negative_has_family_gradient_but_no_sequence_mlm_targets(call, expected):
    model = VFamilyModel(config(), family_spec=SPEC)
    c = VFamilyCollator(config(), family_spec=SPEC)
    clean = c([row(call, relation='nonbinding')])
    batch = corrupt(clean, c.tokenizer, torch.Generator().manual_seed(3))
    assert batch['family_labels'][0,0] == expected
    assert batch['family_labels'][0,1:].eq(-100).all()
    assert torch.equal(batch['labels'].ne(-100), clean['explicit_relation_mask'])
    assert torch.equal(batch['input_ids'][~clean['explicit_relation_mask']], clean['input_ids'][~clean['explicit_relation_mask']])
    result = model(**batch)
    (result['loss_sum'] + result['family_loss_sum']).backward()
    assert model.family_head.weight.grad is not None
    assert model.family_head.weight.grad[expected].abs().sum() > 0
    assert result['family_loss_sum'].item() > 0


def test_validation_reports_auxiliary_metrics(tmp_path):
    from scripts.research.bert_mlm_eval import token_validation
    from scripts.research.bert_mlm_data import sha
    path = tmp_path / 'valid.jsonl'
    rows = [row(), row('IGHV1-2*01'), row(relation='nonbinding')]
    path.write_text(''.join(json.dumps(dict(source_group='oas', record=r.to_dict()))+'\n' for r in rows))
    index = dict(files=dict(token_valid=dict(path=str(path), sha256=sha(path), records=3)))
    model = VFamilyModel(config(), family_spec=SPEC)
    metrics = token_validation(model, index, torch.device('cpu'), batch_size=2)['all']
    assert metrics['family_chains'] == 3
    assert metrics['family_supported_classes'] == 2
    assert 0 <= metrics['family_macro_f1'] <= 1
    assert metrics['family_loss'] > 0


def test_profile_preserves_chain_label_dimensions(monkeypatch):
    from functools import partial
    from scripts.research import profile_bert_mlm as profile
    spec = dict(SPEC, classes=sorted(SPEC['classes']+['human:IGKV1']))
    monkeypatch.setattr(profile, 'BertMLMCollator', partial(VFamilyCollator, family_spec=spec))
    batch, _ = profile.synthetic_batch(config(), 2, 600)
    assert batch['input_ids'].shape == (2, 600)
    assert batch['family_labels'].shape == (2, 4)
    assert batch['family_labels'].ne(-100).sum() == 4


def ddp_worker(rank, rendezvous, expected_path):
    from torch.nn.parallel import DistributedDataParallel
    from scripts.research.run_bert_mlm import update
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2)
    try:
        c = VFamilyCollator(config(), family_spec=SPEC)
        # Rank 1 has no auxiliary labels; rank 0 has two, split into microbatches.
        rows = [row(), no_observed_chain(), row('IGHV1-2*01'), no_observed_chain()]
        batch = corrupt(c(rows), c.tokenizer, torch.Generator().manual_seed(7))
        torch.manual_seed(9)
        model = VFamilyModel(config(), family_spec=SPEC)
        ddp = DistributedDataParallel(model, find_unused_parameters=False)
        optimizer = torch.optim.SGD(ddp.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        metrics = update(ddp, {k:v[rank::2] for k,v in batch.items()}, optimizer, scheduler,
                         micro=1, world=2, bf16=False)
        expected = torch.load(expected_path, weights_only=False)
        assert metrics['family_chains'] == 2
        for k,v in model.state_dict().items():
            torch.testing.assert_close(v, expected[k], atol=2e-6, rtol=2e-5)
    finally:
        torch.distributed.destroy_process_group()


def test_ddp_global_chain_normalization_with_empty_rank(tmp_path):
    torch.set_num_threads(1)
    c = VFamilyCollator(config(), family_spec=SPEC)
    batch = corrupt(c([row(), no_observed_chain(), row('IGHV1-2*01'), no_observed_chain()]),
                    c.tokenizer, torch.Generator().manual_seed(7))
    torch.manual_seed(9)
    model = VFamilyModel(config(), family_spec=SPEC)
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    output = model(**batch)
    loss = output['loss_sum'] / batch['labels'].ne(-100).sum() + .1 * output['family_loss_sum'] / 2
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    expected = tmp_path / 'expected.pt'; torch.save(model.state_dict(), expected)
    torch.multiprocessing.spawn(ddp_worker, args=('file://' + str(tmp_path/'gloo'), str(expected)), nprocs=2, join=True)


def no_observed_chain():
    record = row(relation='nonbinding')
    return replace(record, chains=[record.chains[0], replace(record.chains[1],
                   metadata={'synthetic_residue_mask': [1]*len(record.chains[1].sequence)})])
