"""Activate pllm; run python -m pytest on this file from the repository root."""
from collections import defaultdict
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.data import clean_v9_all_benchmarks as cleaning


def banks(**overrides):
    result = {b: [] for _, _, b in cleaning.RULES}
    result.update(overrides)
    return result


def tcr(ep='PEPTIDE', beta='ASSLGQETQY', alpha='AVRDSNYQLI', relation='binding'):
    row = dict(chains=[ep, 'C' + beta + 'F', 'C' + alpha + 'F'],
        chain_roles=['peptide', 'tcr_beta', 'tcr_alpha'], split='train',
        regions={'1': {'CDR3': beta}, '2': {'CDR3': alpha}},
        labels={'relation': relation}, chain_metadata={}, identifiers={})
    return row


@pytest.mark.parametrize('relation', ['binding', 'nonbinding', 'unknown'])
def test_binding_exact_beta_projection_ignores_alpha_and_relation(relation):
    cleaning.init(banks(bp=['ASSLGQETQY|PEPTIDE']))
    r = tcr(alpha='AGGGGG', relation=relation)
    assert 'binding_beta_epitope' in cleaning.match(r)
    assert not cleaning.match(tcr(ep='AAAAAAAAA'))
    assert not cleaning.match(tcr(beta='ASSGGGGGG'))


def test_seen_peptide_alone_is_preserved_and_synthetic_core_is_not_evidence():
    cleaning.init(banks(bp=['ASSLGQETQY|PEPTIDE']))
    r = tcr()
    r['chain_metadata']['1'] = {'synthetic_residue_mask': [1] * len(r['chains'][1])}
    assert not cleaning.match(r)
    r = tcr(beta='AGGGGG')
    assert not cleaning.match(r)
    cleaning.init(banks(unseen_peptide=['PEPTIDE']))
    assert 'inherited_unseen_epitope' in cleaning.match(r)


def test_representation_core_cleaning_does_not_require_cdr2_or_epitope():
    cleaning.init(banks(t2_cdr3b=['ASSLGQETQY']))
    assert 'tcrvalid_beta_core' in cleaning.match(tcr(ep='AAAAAAAAA'))
    cleaning.init(banks(sceptr_ab=['AVRDSNYQLI|ASSLGQETQY']))
    assert 'sceptr_cdr3_pair' in cleaning.match(tcr(ep='AAAAAAAAA'))
    assert not cleaning.match(tcr(alpha='AGGGGG'))


def test_long_chain_projection_catches_noncanonical_cdr3_annotation():
    r = tcr()
    r['regions']['2']['CDR3'] = 'GGGGGG'  # Does not occur in the observed alpha.
    cleaning.init(banks(fva_peptide=[r['chains'][2] + '|PEPTIDE']))
    assert 'binding_long_alpha_epitope' in cleaning.match(r)


def test_exact_light_chain_protection_is_role_agnostic_without_antigen_blacklist():
    cleaning.init(banks(ab_chain=['LIGHT']))
    r = dict(chains=['ANTIGEN', 'HEAVY', 'LIGHT'],
             chain_roles=['antigen', 'antibody_heavy', 'antibody_light'])
    assert 'antibody_light_sequence' in cleaning.match(r)
    r['chains'][2] = 'GGGGG'
    assert not cleaning.match(r)
    r['chains'][1] = 'LIGHT'
    assert 'antibody_heavy_sequence' in cleaning.match(r)


def setup_shard(tmp_path, monkeypatch):
    parent, child, work = [tmp_path / x for x in ('parent', 'child', 'work')]
    (parent / 'train').mkdir(parents=True)
    for directory in ('data', 'shards', 'removed_rows'):
        (work / directory).mkdir(parents=True)
    monkeypatch.setattr(cleaning, 'PARENT', parent)
    monkeypatch.setattr(cleaning, 'NEW', child)
    monkeypatch.setattr(cleaning, 'WORK', work)
    (work / 'filtering_policy.json').write_text('{}\n')
    cleaning.init(banks(bp=['ASSLGQETQY|PEPTIDE'], t2_cdr3b=['ASSLGQETQY']))
    records = [tcr(beta='AGGGGG'), tcr(), tcr(beta='ATTTTT'), tcr(relation='nonbinding')]
    raw = [(json.dumps(x) + '\n').encode() for x in records]
    offsets = np.cumsum([0] + [len(x) for x in raw[:-1]]).astype('uint64')
    path = parent / 'train/test.jsonl'
    path.write_bytes(b''.join(raw))
    idx = work / 'parent.npy'
    np.save(idx, offsets)
    spec = dict(path=str(path), records=4, original_records=4, excluded={}, split='train', source='test',
        sha256=cleaning.sha(path), index=str(idx), index_sha256=cleaning.sha(idx),
        observed_residues={'tcr_beta': sum(len(x['chains'][1]) for x in records),
                           'tcr_alpha': sum(len(x['chains'][2]) for x in records)})
    cleaning.audit.init({}, {})
    return spec, raw, offsets


def test_union_filter_preserves_prefix_bytes_offsets_and_parent(tmp_path, monkeypatch):
    spec, raw, offsets = setup_shard(tmp_path, monkeypatch)
    receipt = cleaning.build_shard((spec, {int(offsets[2])}))
    child = receipt['index']
    assert receipt['removed'] == 2  # Multiple exact reasons do not double count.
    assert receipt['reasons']['binding_beta_epitope'] == 2
    assert receipt['reasons']['tcrvalid_beta_core'] == 2
    assert open(child['path'], 'rb').read() == raw[0] + raw[2]
    assert np.load(child['index']).tolist() == [0, len(raw[0])]
    assert receipt['old_to_new_requested_offsets'][str(offsets[2])] == len(raw[0])
    assert open(spec['path'], 'rb').read() == b''.join(raw)
    assert cleaning.verify_shard((spec, receipt))['records'] == 2


def test_replay_rejects_corrupted_child_and_missing_ledger(tmp_path, monkeypatch):
    spec, raw, offsets = setup_shard(tmp_path, monkeypatch)
    receipt = cleaning.build_shard((spec, set()))
    path = receipt['index']['path']
    with open(path, 'wb') as handle:
        handle.write(raw[0])
    with pytest.raises(AssertionError):
        cleaning.verify_shard((spec, receipt))
