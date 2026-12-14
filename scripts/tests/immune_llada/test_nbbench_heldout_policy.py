"""Activate pllm; run pytest on this file to check NbBench exclusion boundaries."""
from unittest.mock import patch

from scripts.data import build_immune_v10_nbheldout as build


def test_train_source_is_not_a_blanket_exclusion():
    row = {'source': 'nbbench_example', 'metadata': {
        'source_file': '/data/nbbench/example/train.csv'}}
    with patch.object(build, 'observed_ab', return_value=[]):
        assert build.nb_reasons(row) == []
        for split in ('val', 'test'):
            row['metadata']['source_file'] = f'/data/nbbench/example/{split}.csv'
            assert build.nb_reasons(row) == ['nbbench_heldout_source']


def test_train_overlap_still_obeys_heldout_keys():
    row = {'source': 'nbbench_example', 'metadata': {
        'source_file': '/data/nbbench/example/train.csv'}}
    with patch.object(build, 'NB_SEQUENCES', {'heldout'}), \
            patch.object(build, 'NB_H3', {'heldout_core'}):
        for key, core, expected in (
            ('train_only', '', []),
            ('heldout', '', ['nbbench_normalized_receptor_exact']),
            ('train_only', 'heldout_core', ['nbbench_observed_H3_exact']),
        ):
            with patch.object(build, 'observed_ab', return_value=[
                ('observed', key, core, 'nanobody_vhh')]):
                assert build.nb_reasons(row) == expected


def test_bank_rejects_accidental_train_protection():
    import pytest
    for split in ('val', 'test'):
        bank = {'sequences': [], 'h3': [], 'files': {f'/data/{split}.csv': 1}}
        with patch.object(build, 'read', return_value=bank), \
                patch.object(build, 'NB_SEQUENCES', set()), \
                patch.object(build, 'NB_H3', set()):
            build.init_nb()
    with patch.object(build, 'read', return_value={
        'sequences': [], 'h3': [], 'files': {'/data/train.csv': 1}}):
        with pytest.raises(AssertionError):
            build.init_nb()
