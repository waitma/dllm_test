"""Check VNAR codon provenance, partial-domain rejection and two-loop clustering.

Activate pllm, then run using flow Python and its libstdc++ preloaded:
  python -m unittest scripts.tests.immune_llada.test_vnar_cleaning
"""
import subprocess
import gzip
import tempfile
import unittest
from unittest.mock import patch
import json
from pathlib import Path

import numpy as np
from Bio.Data import CodonTable
from Bio.Seq import Seq
from rapidfuzz.distance import Levenshtein

from scripts.data.clean_vnar_sources import (ROOT, coding_candidates, quality_record,
                                            prepare_observations, normalize, read_geo_table,
                                            duplicate_DNA_flags, exact_reference_flags)


def encode(protein):
    table = CodonTable.unambiguous_dna_by_name['Standard'].forward_table
    reverse = {amino: next(codon for codon, residue in table.items() if residue == amino)
               for amino in set(protein)}
    return ''.join(reverse[residue] for residue in protein)


class VnarCleaningTest(unittest.TestCase):
    def test_tagged_benchmark_construct_cannot_bypass_domain_exclusion(self):
        sequence = 'ARVDQTPQTITKETGESLTINC'
        flags = exact_reference_flags([sequence, 'DIFFERENT'], set(),
                                      {'LEADER' + sequence + 'HHHHHH'})
        self.assertEqual(flags.tolist(), [True, False])

    def test_annotation_duplicates_do_not_increase_read_support(self):
        import pandas as pd
        frame = pd.DataFrame(dict(dna=['ATG', 'ATG', 'CCC', 'CCC', 'AAA'],
                                  dna_count=[1, 1, 2, 3, 5]))
        conflicts, duplicates = duplicate_DNA_flags(frame)
        self.assertEqual(conflicts.tolist(), [False, False, True, True, False])
        self.assertEqual(duplicates.tolist(), [False, True, False, False, False])
        self.assertEqual(frame.loc[~(conflicts | duplicates), 'dna_count'].tolist(), [1, 5])

    def test_both_deposited_schemas_and_original_line_offsets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.txt.gz'
            with gzip.open(path, 'wt') as handle:
                handle.write('ATG\t3\tM\t5\n')
            frame, offset, schema = read_geo_table(path)
            self.assertEqual((frame.iloc[0].dna, int(frame.iloc[0].dna_count), offset), ('ATG', 3, 1))
            with gzip.open(path, 'wt') as handle:
                handle.write('VNAR\tDNA_seq\tDNA_count\tProtein_count\nM\tATG\t3\t5\n')
            frame, offset, schema = read_geo_table(path)
            self.assertEqual((frame.iloc[0].dna, int(frame.iloc[0].dna_count), offset), ('ATG', 3, 2))

    def test_both_strands_and_offsets_reproduce_original_codons(self):
        protein = 'VHV' + 'A' * 19 + 'C' + 'G' * 8 + 'W' + 'A' * 35 + 'C' + 'D' * 15 + 'WGAGTKVEVKP'
        dna = 'AT' + encode(protein) + 'TAA'
        for original in [dna, str(Seq(dna).reverse_complement())]:
            candidates = coding_candidates(original, skate=True)
            self.assertTrue(any(r['orf_sequence'] == protein for r in candidates))
            for row in candidates:
                oriented = original if row['strand'] == '+' else str(Seq(original).reverse_complement())
                offset = row['coding_start_oriented_nt']
                observed = oriented[offset:offset + 3 * len(row['orf_sequence'])]
                self.assertEqual(str(Seq(observed).translate()), row['orf_sequence'])

    def test_partial_framework_is_never_filled(self):
        partial = 'C' + 'G' * 8 + 'W' + 'A' * 35 + 'C' + 'D' * 15 + 'WGAGTKVEVKP'
        self.assertEqual(coding_candidates(encode(partial)), [])
        self.assertEqual(coding_candidates(encode(partial), skate=True), [])

    def test_stop_and_ambiguous_DNA_are_not_repaired(self):
        self.assertEqual(coding_candidates('N' * 360), [])
        self.assertEqual(coding_candidates('TAA' * 120), [])

    def test_singletons_cannot_become_supported_by_frame_expansion(self):
        protein = 'VHV' + 'A' * 19 + 'C' + 'G' * 8 + 'W' + 'A' * 35 + 'C' + 'D' * 15 + 'WGAGTKVEVKP'
        common = dict(sample='fixture', project='synthetic')
        rows, reasons, multiplicity = prepare_observations([encode(protein)], [1], [1], common, skate=True)
        self.assertEqual(rows, [])
        self.assertEqual(multiplicity, [0])
        self.assertEqual(reasons, ['fewer_than_two_same_DNA_reads_in_sample'])

    @staticmethod
    def complete_numbering():
        numbered = []
        for position in range(1, 129):
            if 56 <= position <= 65:
                numbered.append(((position, ' '), '-'))
            else:
                residue = ('C' if position in (23, 104) else 'W' if position in (41, 118)
                           else 'G' if position in (119, 121) else 'A')
                numbered.append(((position, ' '), residue))
        sequence = ''.join(a for _, a in numbered if a != '-')
        result = dict(numbering=numbered, query_start=0, query_end=len(sequence) - 1,
                      chain_type='H', error=None, score=26)
        return sequence, result

    def test_absent_CDR2_is_accepted(self):
        sequence, result = self.complete_numbering()
        checked = quality_record(sequence, result)
        self.assertTrue(checked['passed'], checked['failures'])
        self.assertEqual(checked['CDR2'], '')

    def test_elasmobranch_FR4_glutamate_is_accepted(self):
        sequence, result = self.complete_numbering()
        result['numbering'][117] = ((118, ' '), 'E')
        sequence = ''.join(a for _, a in result['numbering'] if a != '-')
        checked = quality_record(sequence, result)
        self.assertTrue(checked['passed'], checked['failures'])

    def test_raw_reader_receipt_and_duplicate_support_end_to_end(self):
        import scripts.data.clean_vnar_sources as module
        protein = 'VHV' + 'A' * 19 + 'C' + 'G' * 8 + 'W' + 'A' * 35 + 'C' + 'D' * 15 + 'EGAGTKLTVKP'
        dna = encode(protein)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / 'catalog.json'
            source.write_text(json.dumps(dict(verified_projects=[dict(accession='PRJNA953503',
                runs=[dict(run_accession='fixture')])])) )
            (work / 'fixture_merge_receipt.json').write_text('{}')
            with gzip.open(work / 'fixture.merged.fastq.gz', 'wt') as handle:
                for i in range(2):
                    handle.write(f'@read{i}\n{dna}\n+\n' + 'I' * len(dna) + '\n')
            with patch.object(module, 'WORK', work), patch.object(module, 'SOURCES', source), \
                 patch.object(module, 'done', side_effect=lambda name: name != 'raw_ingestion.json'):
                module.raw()
            receipt = json.loads((work / 'raw_ingestion.json').read_text())
            self.assertEqual(len(receipt['runs']), 1)
            self.assertEqual(receipt['runs'][0]['merged_reads'], 2)
            self.assertEqual(receipt['runs'][0]['candidate_ORF_observations'], 1)
            import pandas as pd
            self.assertEqual(pd.read_parquet(work / 'fixture_orfs.parquet').dna_read_count.tolist(), [2])

    def test_numberer_cannot_silently_delete_observed_residues(self):
        sequence, result = self.complete_numbering()
        result['numbering'][10] = ((11, ' '), '-')
        checked = quality_record(sequence, result)
        self.assertFalse(checked['passed'])
        self.assertIn('original_contiguous_domain', checked['failures'])

    def test_terminal_tag_equivalence(self):
        self.assertEqual(normalize('ARVHVQVTVSSHHHHHH'), 'ARVHV')

    def test_two_loop_equivalence_and_indels_against_exhaustive_greedy(self):
        pairs = [('ACDEF', 'GHIKLMNPQR'), ('ACDEFG', 'GHIKLMNPQR'),
                 ('ACDEF', 'GHIKLMNPQRS'), ('ACDEY', 'GHIKLMNPQR'),
                 ('ATTFF', 'GHIKLMNPQR'), ('TTTTT', 'GHIKLMNPQR'),
                 ('ACDEF', 'GGGGGGGGGG'), ('TTTTT', 'GGGGGGGGGG')]
        values = sorted({a + '|' + a + '|' + b for a, b in pairs})
        loops = [(value.split('|')[0], value.split('|')[2]) for value in values]
        expected, representatives = [], []
        for i, pair in enumerate(loops):
            hit = next((j for j in representatives if all(
                5 * Levenshtein.distance(a, b) <= max(len(a), len(b))
                for a, b in zip(pair, loops[j]))), None)
            expected.append(i if hit is None else hit)
            if hit is None:
                representatives.append(i)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            binary, data, mapping = path / 'cluster', path / 'input.txt', path / 'mapping.u32'
            subprocess.run(['g++', '-O3', '-std=c++17', '-fopenmp',
                str(ROOT / 'scripts/data/cluster_vhh_cdr_edit.cpp'), '-o', str(binary)], check=True)
            data.write_text('\n'.join(values) + '\n')
            for workers in (1, 4):
                subprocess.run([str(binary), str(data), '80', str(mapping), str(workers)], check=True,
                               capture_output=True)
                self.assertEqual(np.fromfile(mapping, dtype=np.uint32).tolist(), expected)


if __name__ == '__main__':
    unittest.main()
