"""Activate pllm; run python -m pytest on this file from the repository root."""
import hashlib
import json

import numpy as np
import pytest

from scripts.data import clean_binding_unseen_v9 as cleaning
from scripts.research.bert_mlm_data import sha

EP = 'AAFKRSCLK'


def row(ep, relation='binding', paired=True):
    roles = ['peptide', 'tcr_beta'] + (['tcr_alpha'] if paired else [])
    return dict(chain_roles=roles, chains=[ep, 'CASSTF'] + (['CAVRTF'] if paired else []),
                labels={'relation':relation})


@pytest.mark.parametrize('relation', ['binding','nonbinding','unknown'])
@pytest.mark.parametrize('paired', [True, False])
def test_exclusion_ignores_label_and_partner(relation, paired):
    assert cleaning.matched_peptides(row(EP,relation,paired), {EP}) == {EP}


def test_only_observed_exact_peptide_inputs_are_excluded():
    r = row(EP)
    r['chain_metadata'] = {'0': {'synthetic_residue_mask':[1]*len(EP)}}
    assert not cleaning.matched_peptides(r, {EP})
    r = row('AAFKRSCLQ')
    r['identifiers'] = {'epitope':EP}
    assert not cleaning.matched_peptides(r, {EP})
    r['chains'][0] = EP
    r['chain_roles'][0] = 'antigen'
    assert not cleaning.matched_peptides(r, {EP})


def setup_shard(tmp_path, monkeypatch):
    parent, child, work = (tmp_path / name for name in ('parent','child','work'))
    (parent / 'train').mkdir(parents=True)
    (work / 'data').mkdir(parents=True)
    (work / 'shards').mkdir()
    monkeypatch.setattr(cleaning,'PARENT',parent)
    monkeypatch.setattr(cleaning,'NEW',child)
    monkeypatch.setattr(cleaning,'WORK',work)
    cleaning.init({'epitopes':[EP]})
    records = [row(EP), row('AAAAAAAAA'), row(EP,'nonbinding'), row('TTTTTTTTT')]
    raw = [(json.dumps(r)+'\n').encode() for r in records]
    offsets = np.cumsum([0]+[len(r) for r in raw[:-1]]).astype('uint64')
    path = parent / 'train/test.jsonl'
    path.write_bytes(b''.join(raw))
    idx = work / 'parent.npy'
    np.save(idx, offsets)
    spec = dict(path=str(path), records=4, original_records=4, excluded={}, split='train',source='test',
        sha256=sha(path), index=str(idx), index_sha256=sha(idx), observed_residues={'tcr_beta':24,'tcr_alpha':24})
    return spec, raw, offsets


def test_rewrite_preserves_parent_retained_bytes_and_remaps_offsets(tmp_path,monkeypatch):
    spec, raw, offsets = setup_shard(tmp_path,monkeypatch)
    result = cleaning.build_shard((spec,{int(offsets[0]),int(offsets[2])},{int(offsets[3])}))
    current = result['index']
    assert cleaning.sha(spec['path']) == spec['sha256']
    assert open(current['path'],'rb').read() == raw[1]+raw[3]
    assert np.load(current['index']).tolist() == [0,len(raw[1])]
    assert result['old_to_new_requested_offsets'][str(offsets[3])] == len(raw[1])
    assert result['removed_labels'] == {'binding':1,'nonbinding':1}
    assert current['observed_residues'] == {'tcr_beta':12,'tcr_alpha':12}
    assert cleaning.verify_shard((spec,current))['records'] == 2


def test_independent_replay_rejects_missing_candidate(tmp_path,monkeypatch):
    spec, _, offsets = setup_shard(tmp_path,monkeypatch)
    result = cleaning.build_shard((spec,{int(offsets[0])},set()))
    with pytest.raises(AssertionError):
        cleaning.verify_shard((spec,result['index']))


def test_rejects_deleting_a_nonmatching_record(tmp_path,monkeypatch):
    spec, _, offsets = setup_shard(tmp_path,monkeypatch)
    with pytest.raises(AssertionError):
        cleaning.build_shard((spec,{int(offsets[1])},set()))
