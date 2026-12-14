"""Check V10 native VNAR storage, unchanged legacy tensors and source filtering.

Activate pllm, then run:
  USE_TF=0 python -m unittest scripts.tests.immune_llada.test_immune_v10_data -v
"""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.data import build_immune_v10 as build
from scripts.research.immune_v10_data import V10DataCollator, reader_view, family_targets
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v9_bert import V9Collator, corrupt
from dllm.pipelines.immune_llada.fixed_chain.v_family import SCHEMA
from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID


def fixture(kind='VNAR', h3='RSTVWYAC'):
    """Artificial parser fixture only; complete source replay uses the real release."""
    regions = dict(FR1='A' * 22, CDR1='CDEFG', FR2='H' * 14,
                   CDR2='' if kind == 'VNAR' else 'KLMNP', FR3='Q' * 35,
                   CDR3=h3, FR4='D' * 11)
    return SimpleNamespace(kind=kind, cleaned_seq=''.join(regions.values()), **regions,
        source='fixture', origin_path='/tmp/qualified_fixture.parquet', origin_row=2,
        origin_candidate_id='example', record_id=kind.lower() + ':example', joint_full95_cluster=5)


class V10DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.spec = dict(schema=SCHEMA, classes=['unknown'], loss_weight=.1,
                        fit_split='train', fit_manifest_sha256='fixture')
        cls.config = FixedChainConfig(first_chain_capacity=167, second_chain_capacity=135,
                                      full_capacity=304, max_length=2048)

    def test_native_identity_empty_CDR2_and_no_binding_label(self):
        row = build.make_record(fixture(), 'train'); original = deepcopy(row)
        self.assertEqual(row['chain_roles'], ['nanobody_vnar'])
        self.assertEqual(row['regions']['0']['CDR2'], '')
        self.assertNotIn('labels', row)
        view = reader_view(row)
        self.assertEqual(view.chain_roles, ['nanobody_vhh'])
        self.assertEqual(view.chains[0].sequence, row['chains'][0])
        self.assertEqual(row, original)

    def test_VNAR_all_observed_unknown_family_and_single_EOS(self):
        roles = deepcopy(CHAIN_ROLE_TO_ID)
        row = build.make_record(fixture(), 'valid')
        collator = V10DataCollator(self.config, family_spec=self.spec)
        batch = collator([row])
        self.assertEqual(int(batch['residue_mask'].sum()), len(row['chains'][0]))
        self.assertEqual(int(batch['terminal_mask'].sum()), 1)
        self.assertFalse(batch['explicit_relation_mask'].any())
        self.assertEqual(batch['family_labels'].tolist(), [[0, -100, -100, -100]])
        self.assertEqual(family_targets(row)[0], ['unknown', None, None, None])
        self.assertEqual(CHAIN_ROLE_TO_ID, roles)

    def test_VNAR_cannot_gain_binding_supervision_or_wrong_identity(self):
        for change in ('label', 'identity', 'regions'):
            row = build.make_record(fixture(), 'train')
            if change == 'label':
                row['labels'] = {'relation': 'binding'}
            elif change == 'identity':
                row['metadata']['receptor_type'] = 'VHH'
            else:
                row['regions']['0']['CDR2'] = 'A'
            with self.assertRaises(ValueError):
                reader_view(row)

    def test_observed_slot_capacity_does_not_truncate(self):
        row = build.make_record(fixture(), 'train')
        extra = 166 - len(row['chains'][0])
        row['regions']['0']['FR3'] += 'Q' * extra
        row['chains'][0] = ''.join(row['regions']['0'][r] for r in build.REGIONS)
        collator = V10DataCollator(self.config, family_spec=self.spec)
        self.assertEqual(int(collator([row])['residue_mask'].sum()), 166)
        row['regions']['0']['FR3'] += 'Q'; row['chains'][0] += 'Q'
        # Preserve reconstruction while intentionally crossing the slot capacity.
        row['chains'][0] = ''.join(row['regions']['0'][r] for r in build.REGIONS)
        with self.assertRaisesRegex(ValueError, 'capacity_overflow'):
            collator([row])

    def test_legacy_tensors_and_negative_corruption_are_identical(self):
        row = build.make_record(fixture('VHH'), 'train')
        row['chains'] = ['ACDEFGHIKLMNPQRSTVWY', row['chains'][0]]
        row['chain_roles'] = ['antigen', 'antibody_heavy']
        row['regions'] = {'1': row['regions']['0']}
        row['chain_metadata'] = {'1': row['chain_metadata']['0']}
        row['task_type'] = 'antibody_antigen'
        row['metadata'] = {'relation_supervised': True}
        row['labels'] = {'relation': 'nonbinding'}
        old = V9Collator(self.config, family_spec=self.spec)
        new = V10DataCollator(self.config, family_spec=self.spec)
        a, b = old([row]), new([row])
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)
        a = corrupt(a, old.tokenizer, torch.Generator().manual_seed(17))
        b = corrupt(b, new.tokenizer, torch.Generator().manual_seed(17))
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)
        self.assertFalse((b['labels'].ne(-100) & ~b['explicit_relation_mask']).any())

    def test_supplied_infilling_CDRs_reconstruct_without_guessing(self):
        self.assertEqual(build.restored_infilling('AA---CC---DD---EE',
            dict(CDR1='FG', CDR2='HI', CDR3='KL')), 'AAFGCCHIDDKLEE')
        self.assertEqual(build.restored_infilling('AA---CC', dict(CDR1='FG')), 'AA---CC')

    def test_split_hash_depends_on_CDR3_and_is_deterministic(self):
        values = {s: build.propose_validation(s) for s in ('CDEFG', 'HIKLMNP', 'RSTVWYAC')}
        self.assertEqual(values, {s: build.propose_validation(s) for s in reversed(values)})

    def test_real_edit_guard_matches_independent_distance_at_indel_boundary(self):
        from rapidfuzz.distance import Levenshtein
        references = ['ACDEFGHIKL', 'MNPQRSTVWY']
        queries = ['ACDEFGHIK', 'ACDEFGHIKLWW', 'ACDEFGHIKLWWW', 'TTTTTTTTTT']
        expected = {q for q in queries if any(5 * Levenshtein.distance(q, r) <= max(len(q), len(r))
                                              for r in references)}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(build, 'WORK', Path(directory)):
                self.assertEqual(build.edit_flags(queries, references, 'fixture_guard', 2), expected)

    def test_base_removal_cross_source_and_byte_offset_replay(self):
        first = build.make_record(fixture('VHH'), 'train')
        second = build.make_record(fixture('VHH', 'GGGGGGGG'), 'train')
        first['source'] = second['source'] = 'independent_cross_source'
        raw1, raw2 = build.orjson.dumps(first) + b'\n', json.dumps(second).encode() + b'\n'
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory); work = directory / 'work'; work.mkdir()
            new = directory / 'prepared'; new.mkdir()
            parent = directory / 'source.jsonl'; parent.write_bytes(raw1 + raw2)
            offsets = directory / 'source.npy'; np.save(offsets, np.array([0, len(raw1)], dtype=np.uint64))
            (work / 'policy.json').write_text('{}')
            bank = dict(sequences=[build.normalize(first['chains'][0])], h3=[])
            (work / 'nbbench_bank.json').write_text(json.dumps(bank))
            spec = dict(path=str(parent), index=str(offsets), records=2, split='train',
                        source='fixture', sha256=build.sha(parent), index_sha256=build.sha(offsets))
            with patch.object(build, 'WORK', work), patch.object(build, 'NEW', new):
                build.init_nb()
                result = build.base_shard((spec, {len(raw1)}))
                self.assertEqual(result['removed'], 1)
                self.assertEqual(Path(result['index']['path']).read_bytes(), raw2)
                self.assertEqual(result['remapped_auxiliary'], {str(len(raw1)): 0})
                replay = build.replay_base(result)
                self.assertEqual((replay['rows'], replay['removed']), (1, 1))


if __name__ == '__main__':
    unittest.main()
