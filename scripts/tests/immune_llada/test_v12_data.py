"""Activate pllm; USE_TF=0 python -B -m pytest scripts/tests/immune_llada/test_v12_data.py -q.

Qualify native VNAR's absent CDR2, immutable reader semantics and V10 training gates.
"""
from copy import deepcopy
from dataclasses import asdict, replace
import json

import pytest
import torch

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.v10_airgen_qk_swiglu_bias import V10Collator, RECIPE as OLD_RECIPE
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator, corrupt, RECIPE
from scripts.research.prepare_bert_v12 import select_smoke, include_vnar_edge_cases
from scripts.research import run_bert_mlm as trainer
from scripts.tests.immune_llada.test_v10_airgen_qk_swiglu_bias import config


def native_vnar(cdr2=''):
    parts = dict(FR1='AA', CDR1='GC', FR2='TT', CDR2=cdr2, FR3='CC', CDR3='CAG', FR4='FG')
    return BioSeqRecord([BioSeqChain(''.join(parts.values()), 'nanobody_vnar', parts)],
                        'antibody', 'vnar_fixture', metadata={'receptor_type': 'VNAR', 'relation_supervised': False})


def collator(**kwargs):
    return V12Collator(replace(config(), second_chain_capacity=65, full_capacity=132), **kwargs)


@pytest.mark.parametrize('prepared_dict', [False, True])
@pytest.mark.parametrize('cdr2', ['', 'WYP', 'WYPC', 'WYPCDEF', 'WYPCDEFG'])
def test_native_vnar_only_CDR1_and_CDR3_and_storage_is_unchanged(prepared_dict, cdr2):
    record = native_vnar(cdr2)
    item = record.to_dict() if prepared_dict else record
    original = deepcopy(item)
    c = collator()
    raw = c([item])
    assert item == original and record.chain_roles == ['nanobody_vnar']
    assert record.chains[0].regions['CDR2'] == cdr2
    assert set(raw['cdr_region_ids'].flatten().tolist()) == {0, 1, 3}
    assert raw['cdr_region_ids'].eq(1).sum() == 2 and raw['cdr_region_ids'].eq(3).sum() == 3
    assert raw['residue_mask'].sum() == len(record.chains[0].sequence)
    assert raw['terminal_mask'].sum() == 1 and not raw['explicit_relation_mask'].any()
    assert 'family_labels' not in raw and 'scope_ids' not in raw
    mask = raw['residue_mask']
    assert raw['role_ids'][mask].eq(3).all()
    assert torch.equal(raw['input_ids'][mask], torch.tensor(c.tokenizer.encode_residues(record.chains[0].sequence)))
    numbered_bin = raw['position_ids'].ge(7) & raw['position_ids'].lt(7+len(cdr2)) & mask
    assert not raw['cdr_region_ids'][numbered_bin].any()
    start = 2+2+2+len(cdr2)+2+1
    assert raw['position_ids'][raw['cdr_region_ids'].eq(3)].tolist() == list(range(start, start+3))
    marker = c.tokenizer.special_id('<nb>')
    assert raw['input_ids'][0, raw['type_token_indices'][mask].unique()].eq(marker).all()


@pytest.mark.parametrize('mode', ['span_mask', 'span_mutation'])
@pytest.mark.parametrize('cdr2', ['', 'WYPCDEFG'])
def test_vnar_whole_region_corruption_preserves_native_C_targets(mode, cdr2):
    c = collator()
    raw = c([native_vnar(cdr2)])
    for region, size in ((1, 2), (3, 3)):
        one = {k: v.clone() for k, v in raw.items()}
        one['cdr_region_ids'].masked_fill_(one['cdr_region_ids'].ne(region), 0)
        noisy = corrupt(one, c.tokenizer, torch.Generator().manual_seed(73), mode=mode)
        span = noisy['span_mask']
        assert span.sum() == size and one['cdr_region_ids'][span].eq(region).all()
        assert torch.equal(noisy['labels'][span], raw['input_ids'][span])
        assert torch.equal(noisy['input_ids'][~span], raw['input_ids'][~span])
        assert (noisy['labels'][span] == c.tokenizer.encode_residues('C')[0]).any()
        if mode == 'span_mask':
            assert noisy['input_ids'][span].eq(c.tokenizer.mask_token_id).all()
        else:
            assert noisy['input_ids'][span].ne(c.tokenizer.encode_residues('C')[0]).all()
            assert noisy['input_ids'][span].ne(raw['input_ids'][span]).all()


@pytest.mark.parametrize('defect', ['binding_label', 'identity', 'relation_supervision', 'reconstruction'])
def test_vnar_reader_rejects_wrong_contract(defect):
    row = native_vnar().to_dict()
    if defect == 'binding_label': row['labels'] = {'relation': 'binding'}
    if defect == 'identity': row['metadata']['receptor_type'] = 'VHH'
    if defect == 'relation_supervision': row['metadata']['relation_supervised'] = True
    if defect == 'reconstruction': row['chains'][0] += 'A'
    with pytest.raises(ValueError):
        collator()([row])


def test_empty_other_region_falls_back_and_does_not_relax_non_vnar_rules():
    row = native_vnar().to_dict()
    row['regions']['0']['CDR1'] = ''
    row['chains'][0] = ''.join(row['regions']['0'].values())
    assert not collator()([row])['cdr_region_ids'].any()
    # Even a VNAR metadata flag cannot grant an ordinary VHH empty-CDR2 eligibility.
    row = native_vnar().to_dict()
    row['chain_roles'] = ['nanobody_vhh']
    c = collator()
    before, after = V10Collator(c.config)([row]), c([row])
    assert not after['cdr_region_ids'].any()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert 'all_seven_nonempty' in OLD_RECIPE['region_corruption']['annotation']
    assert OLD_RECIPE != RECIPE


def test_representation_mode_never_uses_vnar_reference_regions():
    c = collator(hide_relation=True)
    c.mode = 'repr'
    assert not c([native_vnar()])['cdr_region_ids'].any()


def test_smoke_round_robin_is_train_only_unique_and_includes_small_sources():
    index = {'shards': [dict(split='valid', source='vnar', records=4),
                        dict(split='train', source='large', records=12),
                        dict(split='train', source='empty', records=0),
                        dict(split='train', source='vnar', records=2),
                        dict(split='train', source='large', records=3)]}
    values = select_smoke(index, 9)
    assert values == [0, 12, 1, 13, 2, 3, 4, 5, 6]
    assert len(set(values)) == 9
    with pytest.raises(ValueError): select_smoke(index, 18)
    assert include_vnar_edge_cases(values, [13, 11]) == [13, 11, 0, 12, 1, 2, 3, 4, 5]
    with pytest.raises(ValueError): include_vnar_edge_cases(values, [13, 13])


def test_semantic_reader_check_covers_nonempty_CDR2_and_valid(tmp_path):
    from scripts.research.verify_v12_vnar_reader import verify_vnar_reader
    train, valid = tmp_path/'train.jsonl', tmp_path/'valid.jsonl'
    train.write_text('\n'.join(json.dumps(r.to_dict()) for r in (native_vnar(), native_vnar('WYP')))+'\n')
    valid.write_text(json.dumps(native_vnar('WYPCDEF').to_dict())+'\n')
    index = {'shards': [dict(source='other', split='train', records=5),
                        dict(source='vnar_repertoire', split='train', path=str(train), records=2),
                        dict(source='vnar_repertoire', split='valid', path=str(valid), records=1)]}
    path = tmp_path/'index.json'
    path.write_text(json.dumps(index))
    report = verify_vnar_reader(path, collator().config)
    assert report['records'] == 3 and report['residues_preserved']
    assert report['counts'] == {'train/empty': 1, 'train/nonempty': 1, 'valid/nonempty': 1}
    assert report['nonempty_CDR2_indices'] == {'train': [6], 'valid': [0]}


def test_v10_gate_dispatches_full_release_verification_and_rejects_wrong_version(tmp_path, monkeypatch):
    from dllm.pipelines.immune_llada import release_versions as release
    from scripts.research import immune_v10_data as reader
    from scripts.research import verify_v12_vnar_reader as semantic
    data_model = {'layout': 'fixture'}
    (tmp_path/'immune_config.json').write_text(json.dumps(data_model))
    index_path = tmp_path/'index.json'
    index = dict(binding_kind=reader.BINDING_KIND, release_label=release.DATA_VERSION,
                 revision=release.DATA_REVISION, records=release.DATA_RECORDS, data_dir=str(tmp_path),
                 manifest_sha256='qualified_manifest')
    index_path.write_text(json.dumps(index))
    digest = trainer.sha(index_path)
    monkeypatch.setattr(release, 'DATA_INDEX', index_path)
    monkeypatch.setattr(release, 'DATA_INDEX_SHA256', digest)
    monkeypatch.setattr(trainer, 'data_model_for_plan', lambda plan: data_model)
    checked = []
    def verify(path, *, full_hash):
        checked.append((path, full_hash))
        return dict(status='passed', records=release.DATA_RECORDS)
    monkeypatch.setattr(reader, 'verify_release', verify)
    semantic_check = dict(status='passed', nonempty_CDR2_indices={'train': [3], 'valid': []})
    monkeypatch.setattr(semantic, 'verify_vnar_reader', lambda path, cfg: semantic_check)
    plan = dict(architecture=release.MODEL_ARCHITECTURE, model_version='V12', data_version='V10',
                data_revision=release.DATA_REVISION, data_dir=str(tmp_path), data_index=str(index_path),
                data_index_sha256=digest,
                model=asdict(config()), smoke_indices=[3], vnar_reader_qualification=semantic_check,
                data_reader='dllm.pipelines.immune_llada.fixed_chain.v12_airgen.V12Collator')
    assert trainer.data_gate(plan)['train'] == 10583642
    assert checked == [(str(index_path), True)]
    with pytest.raises(ValueError): trainer.data_gate(dict(plan, smoke_indices=[]))
    for field, value in [('model_version', 'V10'), ('data_version', 'V9'),
                         ('data_reader', reader.READER), ('data_index_sha256', 'changed')]:
        with pytest.raises(ValueError): trainer.data_gate(dict(plan, **{field: value}))
    assert len(checked) == 2
