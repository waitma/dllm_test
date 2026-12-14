"""Independently replay VNAR cluster exclusion, greedy choices and VHH overlap.

Activate pllm, then run:
  python -u -m scripts.data.verify_vnar_cleaning
Requires final_qualification.json from the full VNAR cleaning pipeline.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
WORK = ROOT / 'output/vnar_clean_20261105_v3'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for data in iter(lambda: handle.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def main():
    if (WORK / 'STOP').exists():
        raise RuntimeError('Existing STOP preserved')
    qualification = json.loads((WORK / 'final_qualification.json').read_text())
    assert qualification['status'] == 'passed'
    bound = {}
    for name in ['acquisition_binding.json', 'binding.json', 'geo_ingestion.json', 'raw_ingestion.json', 'annotation.json',
                 'protection.json', 'clustering.json']:
        receipt = json.loads((WORK / name).read_text())
        assert receipt['status'] == 'passed'
        for field in ('inputs', 'outputs'):
            for path, expected in receipt[field].items():
                assert path not in bound or bound[path] == expected, path
                bound[path] = expected
    source = json.loads((WORK / 'download_manifest.json').read_text())
    for entry in source['files']:
        bound[entry['path']] = entry['sha256']
    controls = json.loads((WORK / 'existing_binding_controls.json').read_text())
    bound.update(controls)

    def verify(item):
        path, expected = item
        assert Path(path).is_absolute() and sha(path) == expected, path

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(verify, bound.items()))
    candidates = pd.read_parquet(qualification['candidate_path'])
    assert len(candidates) == qualification['candidate_records']
    assert sha(qualification['candidate_path']) == qualification['candidate_sha256']
    annotation = json.loads((WORK / 'annotation.json').read_text())
    protection = json.loads((WORK / 'protection.json').read_text())
    clustering = json.loads((WORK / 'clustering.json').read_text())
    assert annotation['quality_unique_domains'] == protection['quality_unique']
    assert protection['quality_unique'] == sum(protection[k] for k in
        ('exact_removed', 'h3_edit80_removed', 'full95_removed', 'kept'))
    assert protection['kept'] == clustering['protected_clean']
    assert len(candidates) == clustering['full95_representatives']
    assert 0 <= len(candidates) <= clustering['cdr13_edit80_representatives'] <= protection['kept']
    filter_counts = dict(unique_candidate_ORFs=annotation['unique_ORFs'],
        quality_unique_domains=annotation['quality_unique_domains'],
        benchmark_exact_removed=protection['exact_removed'],
        benchmark_H3_edit80_removed=protection['h3_edit80_removed'],
        benchmark_full95_removed=protection['full95_removed'],
        benchmark_clean=protection['kept'],
        CDR13_edit80_representatives=clustering['cdr13_edit80_representatives'],
        internal_full95_removed=clustering['cdr13_edit80_representatives'] - len(candidates),
        final_complete_VNAR=len(candidates))
    assert candidates.numbering_score.ge(24).all()
    declared = pd.read_csv(ROOT / 'data/nanobody_raw/plabdab_nano/vnar_sequences.csv.gz',
                           keep_default_na=False)
    benchmark_constructs = set(s.upper().replace('-', '').replace(' ', '') for s in declared.sequence)
    assert all(not any(sequence in construct for construct in benchmark_constructs)
               for sequence in candidates.cleaned_seq)
    benchmark_groups = set()
    if len(candidates):
        sequences = (WORK / 'benchmark_full95.txt').read_text().splitlines()
        mapping = np.load(WORK / 'benchmark_full95_mapping.npy')
        assert len(sequences) == len(mapping)
        references = set((WORK / 'protected_sequences.txt').read_text().splitlines())
        benchmark_groups = {int(mapping[i]) for i, seq in enumerate(sequences) if seq in references}
        lookup = dict(zip(sequences, mapping))
        assert all(int(lookup[seq]) not in benchmark_groups for seq in candidates.sequence_key)
        sequences = (WORK / 'internal_full95.txt').read_text().splitlines()
        mapping = np.load(WORK / 'internal_full95_mapping.npy')
        lookup = dict(zip(sequences, mapping))
        assert len({int(lookup[seq]) for seq in candidates.sequence_key}) == len(candidates)
        assert all(int(lookup[row.sequence_key]) == row.full95_cluster_id
                   for row in candidates.itertuples())
    greedy_checked = 0
    tuple_file = WORK / 'cdr13_edit80_input.txt'
    if tuple_file.exists():
        values = tuple_file.read_text().splitlines()
        mapping = np.fromfile(WORK / 'cdr13_mapping.u32', dtype=np.uint32)
        pairs = [(value.split('|')[0], value.split('|')[2]) for value in values]
        representatives = np.flatnonzero(mapping == np.arange(len(mapping)))
        # Check all earlier retained representatives for deterministic true-input samples.
        sampled = np.unique(np.linspace(0, len(pairs) - 1, min(64, len(pairs)), dtype=int))
        for i in sampled:
            earlier_match = next((j for j in representatives if j < i and all(
                5 * Levenshtein.distance(a, b) <= max(len(a), len(b))
                for a, b in zip(pairs[i], pairs[j]))), None)
            # The index deterministically chooses a qualifying earlier cluster,
            # but does not promise the smallest representative ID. Greedy keeps
            # a tuple exactly when no earlier retained representative matches.
            assigned = int(mapping[i])
            assert (assigned == i) == (earlier_match is None), (int(i), assigned, earlier_match)
            if assigned != i:
                assert assigned < i and mapping[assigned] == assigned
                assert all(5 * Levenshtein.distance(a, b) <= max(len(a), len(b))
                           for a, b in zip(pairs[i], pairs[assigned]))
            greedy_checked += 1
    # This is an exact overlap check, not a new mixed-data near-neighbor split.
    vhh_receipt = json.loads((ROOT / 'output/vhh_indel_full95_20261105/combined95/candidate_exports.json').read_text())
    vhh = Path(vhh_receipt['dataset']['path'])
    assert sha(vhh) == vhh_receipt['dataset']['sha256']
    query = set(candidates.cleaned_seq)
    overlap = set()
    examined = 0
    for batch in pq.ParquetFile(vhh).iter_batches(batch_size=65536, columns=['cleaned_seq']):
        seqs = batch.column(0).to_pylist()
        examined += len(seqs)
        overlap.update(query.intersection(seqs))
    assert examined == vhh_receipt['dataset']['records']
    geo = json.loads((WORK / 'geo_ingestion.json').read_text())
    raw = json.loads((WORK / 'raw_ingestion.json').read_text())
    code = WORK / 'code_snapshot'
    code.mkdir(exist_ok=True)
    snapshots = []
    for original in [ROOT / 'scripts/data/clean_vnar_sources.py', Path(__file__),
                     ROOT / 'scripts/data/download_vnar_sources.py',
                     ROOT / 'scripts/tests/immune_llada/test_vnar_cleaning.py',
                     ROOT / 'scripts/data/edit80_filter.cpp',
                     ROOT / 'scripts/data/cluster_vhh_cdr_edit.cpp',
                     ROOT / 'scripts/data/collect_negative_expansion.py']:
        saved = code / original.name
        if not saved.exists():
            saved.write_bytes(original.read_bytes())
        assert sha(saved) == sha(original)
        snapshots.append(dict(source=str(original), path=str(saved), sha256=sha(saved)))
    fasta = WORK / 'vnar_cdr13_edit80_full95_representatives.fasta'
    with fasta.open('w') as handle:
        for row in candidates.itertuples():
            handle.write(f'>VNAR_{row.candidate_id} project={row.project} sample={row.sample}\n{row.cleaned_seq}\n')
    export = dict(status='passed', timestamp=datetime.now(timezone.utc).isoformat(),
        primary='complete_observed_VNAR_CDR13_edit80_full95',
        dataset=dict(path=qualification['candidate_path'], records=len(candidates),
                     sha256=qualification['candidate_sha256']),
        fasta=dict(path=str(fasta), sha256=sha(fasta)),
        filter_counts=filter_counts,
        code_snapshots=snapshots,
        source_counts=qualification['by_project'],
        qualification_path=str(WORK / 'final_qualification.json'),
        qualification_sha256=sha(WORK / 'final_qualification.json'),
        verification_path=str(WORK / 'delivery_verification.json'),
        existing_VHH_exact_overlap=len(overlap),
        mixed_training_index_created=False, training_started=False)
    exports_path = WORK / 'candidate_exports.json'
    exports_path.write_text(json.dumps(export, ensure_ascii=False, indent=2) + '\n')
    summary = dict(status='passed', timestamp=datetime.now(timezone.utc).isoformat(),
        input_hashes_verified=len(bound), final_qualification_sha256=sha(WORK / 'final_qualification.json'),
        candidate_records=len(candidates), benchmark95_protected_clusters=len(benchmark_groups),
        filter_counts=filter_counts,
        real_greedy_samples_exhaustively_checked=greedy_checked,
        existing_VHH_records_examined=examined, exact_existing_VHH_overlap=len(overlap),
        GEO_input_annotation_rows=sum(s['input_DNA_rows'] for s in geo['samples']),
        GEO_unique_DNA_rows_summed_per_sample=sum(s['unique_DNA_rows'] for s in geo['samples']),
        GEO_duplicate_annotation_rows=sum(s['duplicate_annotation_rows'] for s in geo['samples']),
        GEO_read_support_sum=sum(s['input_DNA_read_count'] for s in geo['samples']),
        GEO_count_conflict_rows=sum(s['count_conflict_rows'] for s in geo['samples']),
        raw_merged_read_pairs=sum(s['merged_reads'] for s in raw['runs']),
        candidate_exports_sha256=sha(exports_path), fasta_sha256=sha(fasta),
        verifier_source_sha256=sha(Path(__file__)),
        scope='Independent source/cluster replay and exact VHH overlap only; no joint mixed-data near-neighbor or train/validation qualification.')
    (WORK / 'delivery_verification.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
