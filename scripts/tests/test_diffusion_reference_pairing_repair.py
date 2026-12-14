"""Activate pllm; pytest -q /absolute/path/to/this/file.

Reproduce the real empty-prefix failure, verify the production repair for empty
and nonempty prefixes, and check that frozen model context stays unchanged.
"""
import importlib.util
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import pandas as pd
import torch

SOURCE = Path('/project_c20250601/251105016/project/dllm_test/scripts/downstream/repair_diffusion_reference_pairing.py')
spec = importlib.util.spec_from_file_location('reference_pairing_repair_test', SOURCE)
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(tokenizer=SimpleNamespace(
            encode_residues=lambda value: [{'A': 5, 'C': 6, 'D': 7}[letter] for letter in value]))
        self.features = {'input_ids': torch.tensor([[2, 3, 4, 4, 4, 4, 8, 4]], dtype=torch.long),
                         'attention_mask': torch.ones((1, 8), dtype=torch.bool)}
        self.target = torch.tensor([[False, False, True, True, True, True, False, False]])
        self.positions = torch.arange(2, 8)

    def test_original_failure_and_empty_prefix_noop(self):
        before = {k: v.clone() for k, v in self.features.items()}
        target = self.target.clone()
        with self.assertRaisesRegex(RuntimeError, 'dtypes match'):
            self.features['input_ids'][0, self.positions[:0]] = torch.tensor([])
        repair.apply_prefix(self.model, self.features, self.target, self.positions, '')
        self.assertTrue(all(torch.equal(value, self.features[key]) for key, value in before.items()))
        self.assertTrue(torch.equal(target, self.target))

    def test_prefix_matches_prior_nonempty_semantics_and_keeps_context(self):
        expected = {k: v.clone() for k, v in self.features.items()}
        target = self.target.clone()
        expected['input_ids'][0, self.positions[:3]] = torch.tensor([5, 6, 7])
        target[0, self.positions[:3]] = False
        repair.apply_prefix(self.model, self.features, self.target, self.positions, 'ACD')
        self.assertTrue(all(torch.equal(value, self.features[key]) for key, value in expected.items()))
        self.assertTrue(torch.equal(target, self.target))
        self.assertEqual(self.features['input_ids'].dtype, torch.long)

    def test_interrupted_mid_heavy_resumes_without_repeating_saved_candidates(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            bundle = run / 'repair'
            out = run / repair.TASK
            bundle.mkdir()
            out.mkdir()
            spec = dict(kind='pairing', prefix=0, steps=16, length_condition='reference')
            repair.write(bundle / 'manifest.json', dict(task_spec=spec))
            repair.write(run / 'plan.json', dict(benchmark=dict(path='temporary_test_only.csv')))
            frame = pd.DataFrame([dict(h_sequence='ACD', l_sequence='ACD') for _ in range(500)])
            model = SimpleNamespace(config=SimpleNamespace(second_chain_capacity=8),
                                    tokenizer=SimpleNamespace(eos_token_id=2, mask_token_id=1))
            generated = []
            fail_once = [True]

            def decode(_model, features, target, positions, *, seed, steps):
                if seed == 55 and fail_once[0]:
                    fail_once[0] = False
                    raise RuntimeError('simulated process interruption')
                generated.append(seed)
                return dict(status='ok', sequence='AAA', seed=seed, conditions_unchanged=True,
                            raw_light_token_ids=[3, 3, 3, 2, 1, 1, 1, 1])

            def reference_input(_model, heavy, length):
                features = {'input_ids': torch.ones((1, 8), dtype=torch.long)}
                features['input_ids'][0, length] = 2
                target = torch.zeros((1, 8), dtype=torch.bool)
                target[0, :length] = True
                return features, target, torch.arange(8)

            scored = []
            eos = SimpleNamespace(decode=decode, core=SimpleNamespace(
                score_cell=lambda *args: scored.append(True)))
            core = SimpleNamespace(module=lambda *args: eos)
            injected = {
                'downstream.diffusion_edit_eval': SimpleNamespace(sequence_vocabulary=lambda *args: nullcontext()),
                'scripts.downstream.run_fixed_chain_pairing_reference': SimpleNamespace(reference_input=reference_input),
                'dllm.pipelines.immune_llada.fixed_chain.generation': SimpleNamespace(
                    parse_chain=lambda *args: dict(status='ok', sequence='AAA'))}
            with patch.object(pd, 'read_csv', return_value=frame), patch.dict(sys.modules, injected), patch('builtins.print'):
                with self.assertRaisesRegex(RuntimeError, 'simulated process interruption'):
                    repair.pairing(core, bundle, run, repair.TASK, spec, model, {})
                journal = out / 'predictions.jsonl'
                prefix = journal.read_bytes()
                self.assertEqual(len(prefix.splitlines()), 13)
                repair.write(bundle / 'manifest.json', dict(task_spec=spec,
                    saved_candidate_prefix_bytes=len(prefix),
                    saved_candidate_prefix_sha256=hashlib.sha256(prefix).hexdigest()))
                repair.pairing(core, bundle, run, repair.TASK, spec, model, {})
            rows = [json.loads(line) for line in journal.read_text().splitlines()]
            self.assertEqual(len(rows), 4000)
            self.assertEqual(generated, list(range(42, 4042)))
            self.assertEqual(journal.read_bytes()[:len(prefix)], prefix)
            self.assertEqual([(r['row_index'], r['variant_idx']) for r in rows],
                             [(i // 8, i % 8) for i in range(4000)])
            self.assertEqual(scored, [True])


if __name__ == '__main__':
    unittest.main()
