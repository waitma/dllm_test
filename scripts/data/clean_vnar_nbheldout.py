"""Clean the three independently deposited VNAR repertoires without training.

Activate pllm, then use the existing flow interpreter (ANARCII 2.0.5):
  LD_PRELOAD=/project_c20250601/251105016/conda/envs/flow/lib/libstdc++.so.6 \
  /project_c20250601/251105016/conda/envs/flow/bin/python -u \
  /project_c20250601/251105016/project/dllm_test/scripts/data/clean_vnar_nbheldout.py STAGE
Stages: geo, merge, raw, annotate, protect, cluster, verify, run.
The download manifest must already exist. All stages write a new candidate root;
existing training data and the accepted VHH package are never rewritten.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

# Load the environment's libtorch before Arrow can load another libstdc++.
import torch
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from Bio.Seq import Seq
from rapidfuzz.distance import Levenshtein

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
WORK = ROOT / 'output/vnar_clean_nbheldout_20261106'
ACQUISITION = ROOT / 'output/vnar_clean_20261105'
PREPROCESSING = ROOT / 'output/vnar_clean_20261105_v2'
PARENT_REFS = ROOT / 'output/vhh_next_data_audit_20261104'
SOURCES = ROOT / 'output/vnar_sources_20261105/source_catalog.json'
MMSEQS = Path('/project_c20250601/251105016/conda/envs/flow/bin/mmseqs')
AA = set('ACDEFGHIKLMNPQRSTVWY')
# A permissive prefilter, followed by model numbering and complete-domain QC.
# The leading residues must be observed; no framework is filled in.
FULL_MOTIF = re.compile(r'[ACDEFGHIKLMNPQRSTVWY]{18,30}C.{3,30}[WF].{20,85}C.{2,65}.G.G')
REGIONS = ('FR1', 'CDR1', 'FR2', 'CDR2', 'FR3', 'CDR3', 'FR4')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def read(name):
    return json.loads((WORK / name).read_text())


def stop_check():
    if (WORK / 'STOP').exists():
        raise RuntimeError(f'Existing STOP preserved: {WORK / "STOP"}')


def emit(stage, **values):
    print(json.dumps(dict(stage=stage, timestamp=stamp()) | values), flush=True)


def verify_files(files):
    for path, expected in files.items():
        assert Path(path).is_absolute() and sha(path) == expected, path


def done(name):
    path = WORK / name
    if not path.exists():
        return False
    receipt = read(name)
    verify_files(receipt.get('inputs', {}))
    verify_files(receipt.get('outputs', {}))
    return True


def receipt(name, inputs, outputs, **values):
    result = dict(status='passed', timestamp=stamp(), **values,
                  inputs={str(p): sha(p) for p in inputs},
                  outputs={str(p): sha(p) for p in outputs})
    write(WORK / name, result)
    return result


def established_normalizer():
    """Load the existing pure function without its unrelated training imports."""
    path = ROOT / 'scripts/data/collect_negative_expansion.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'normalized_vhh')
    namespace = {'re': re}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['normalized_vhh']


_normalize = established_normalizer()


def normalize(sequence):
    return _normalize(str(sequence).strip().upper().replace('-', '').replace(' ', ''))


def exact_reference_flags(sequences, references, known_benchmark_sequences):
    """Protect complete benchmark domains even inside tagged VNAR constructs."""
    return np.array([sequence in references or any(sequence in reference
        for reference in known_benchmark_sequences) for sequence in sequences], dtype=bool)


def freeze():
    stop_check()
    if done('binding.json'):
        return
    # Import only validated acquisitions/merges, never the rejected prototype's
    # ORF selection or annotation. Explicit absolute paths preserve provenance.
    if not done('acquisition_binding.json'):
        paths = [ACQUISITION / 'download_manifest.json',
                 ACQUISITION / 'tools/fastp', ACQUISITION / 'tools/fastp_provenance.json']
        paths += list((ACQUISITION / 'raw').glob('GSM*.gz'))
        for pattern in ('SRR*_merge_receipt.json', 'SRR*.fastp.json', 'SRR*.fastp.html',
                        'SRR*.fastp.log', 'SRR*.merged.fastq.gz'):
            paths += list(ACQUISITION.glob(pattern))
        imported = []
        for path in paths:
            child = WORK / path.relative_to(ACQUISITION)
            child.parent.mkdir(parents=True, exist_ok=True)
            if not child.exists():
                os.link(path, child)
            assert sha(child) == sha(path)
            imported.append(child)
        geometry = ['coding_candidates', 'prepare_observations', 'read_geo_table',
                    'duplicate_DNA_flags', 'geo', 'raw', 'quality_record']
        previous = ast.parse((PREPROCESSING / 'cpu_source_snapshot.py').read_text())
        current = ast.parse(Path(__file__).read_text())
        for name in geometry:
            a = next(n for n in previous.body if isinstance(n, ast.FunctionDef) and n.name == name)
            b = next(n for n in current.body if isinstance(n, ast.FunctionDef) and n.name == name)
            assert ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False), name
        preprocessing_paths = [PREPROCESSING / 'geo_ingestion.json', PREPROCESSING / 'raw_ingestion.json']
        for pattern in ('*_orfs.parquet', '*_input_ledger.parquet', '*_partial_or_unresolved.parquet'):
            preprocessing_paths += list(PREPROCESSING.glob(pattern))
        for path in preprocessing_paths:
            child = WORK / path.name
            if not child.exists():
                os.link(path, child)
            assert sha(child) == sha(path)
            imported.append(child)
        paths += preprocessing_paths + [PREPROCESSING / 'cpu_source_snapshot.py',
            PREPROCESSING / 'cuda_numbering_probe.json', PREPROCESSING / 'cuda_large_batch_profile.json']
        receipt('acquisition_binding.json', paths, imported,
                origin=str(ACQUISITION), preprocessing_origin=str(PREPROCESSING),
                identical_preprocessing_functions=geometry,
                scope='Unchanged source downloads, valid FASTQ merges and identical GxG preprocessing. No CPU numbering cache imported.')
    controls = {}
    for path in [ROOT / 'data/prepared/LATEST_V9.json',
                 ROOT / 'data/prepared/LATEST_BENCHMARK_CLEAN.json',
                 ROOT / 'output/vhh_indel_full95_20261105/combined95/candidate_exports.json',
                 ROOT / 'output/vhh_indel_full95_20261105/combined95/final_qualification.json']:
        controls[str(path)] = sha(path)
    write(WORK / 'existing_binding_controls.json', controls)
    write(WORK / 'processing_policy.json', dict(
        schema='immune.vnar_candidates.v1', timestamp=stamp(),
        source_catalog=str(SOURCES), source_catalog_sha256=sha(SOURCES),
        projects=['PRJNA1049480', 'PRJNA1200776', 'PRJNA953503'],
        counts='Same exact DNA must have >=2 reads within a source sample. Protein counts are not summed across DNA rows.',
        translation='NCBI standard code, both strands/all three frames, stop-separated observed ORFs; no substitutions, frame repair or framework padding.',
        skate_terminals='Source-paper observed full-domain VHV..VKP, 85..166 residues.',
        numbering='Existing ANARCII 2.0.5 shark model, original cutoff24; candidates CUDA/batch1024 with 4 host CPUs, length-then-lex ordering in 8192-input blocks. Reference CDR3 augmentation uses CPU4/batch64. All output residues must exactly reproduce a contiguous original translation.',
        device_check='2048 real CPU/CUDA numberings had zero differences in numbering/type/start/end/error; 17/17 native quality decisions agreed. Scores can differ numerically; no bitwise CPU equivalence claimed.',
        numbering_tool_limit='The external shark model was trained on PLAbDab VNARs overlapping NbBench. It is a frozen annotation tool; those sequences are not training candidates and its numbering is not an independent benchmark evaluation.',
        quality='Observed 85..166-aa domains, IMGT span <=5..>=125, Cys23/Cys104, FR1/2/3/4 >=18/10/25/9, CDR1 length3..25 and CDR3 length3..60, conserved FR4 G119-x-G121; position118 is not restricted to mammalian W/F. CDR2 may be empty.',
        protections='Inherited current AB benchmarks and source heldouts, plus NbBench val/test and matching cross-source copies: exact normalized domain OR H3 global edit80 OR frozen full95/coverage80 MMseqs cluster.',
        redundancy='Independent CDR1 AND CDR3 global edit80, including unequal lengths, then internal full95/coverage90 representative selection.',
        full95_limit='Operational MMseqs cluster exclusion/selection, not exhaustive all-pairs certification.',
        partials='Source fragments/unresolved translations remain in separate ledgers; no framework completion and no admission to complete-domain primary candidates.',
        labels='No antigen or binding labels inferred; no unlabelled sequence converted to a negative.',
        release='Independent candidates only. Existing VHH package and training pointers remain fixed; a mixed release still needs joint split/duplicate/family checks.'))
    receipt('binding.json', [Path(__file__), SOURCES, WORK / 'acquisition_binding.json',
        ROOT / 'scripts/data/collect_negative_expansion.py'],
        [WORK / 'existing_binding_controls.json', WORK / 'processing_policy.json'],
        existing_bindings=controls)


def coding_candidates(dna, skate=False):
    """Translate only observed codons in both strands; do not pad or correct DNA."""
    dna = dna.upper()
    if not dna or not set(dna) <= set('ACGT'):
        return []
    output = {}
    for strand, nt in (('+', dna), ('-', str(Seq(dna).reverse_complement()))):
        for frame in range(3):
            usable = len(nt) - (len(nt) - frame) % 3
            protein = str(Seq(nt[frame:usable]).translate())
            aa_offset = 0
            for orf in protein.split('*'):
                if skate:
                    # These are the source paper's observed terminal motifs.
                    fragments = []
                    for start in (m.start() for m in re.finditer('VHV', orf)):
                        for end in (m.end() for m in re.finditer('VKP', orf)):
                            if 85 <= end - start <= 166:
                                fragments.append((start, orf[start:end]))
                else:
                    fragments = [(0, orf)] if 85 <= len(orf) <= 220 else []
                for offset, fragment in fragments:
                    if set(fragment) <= AA and FULL_MOTIF.search(fragment):
                        output.setdefault(fragment, dict(orf_sequence=fragment,
                            strand=strand, frame=frame,
                            coding_start_oriented_nt=frame + 3 * (aa_offset + offset)))
                aa_offset += len(orf) + 1
    return list(output.values())


def prepare_observations(dnas, counts, source_rows, common, provided=None, skate=False):
    records, reasons, multiplicities = [], [], []
    for j, (dna, count, source_row) in enumerate(zip(dnas, counts, source_rows)):
        if j % 10000 == 0:
            stop_check()
        if count < 2:
            reason, candidates = 'fewer_than_two_same_DNA_reads_in_sample', []
        elif not isinstance(dna, str) or not set(dna.upper()) <= set('ACGT'):
            reason, candidates = 'noncanonical_DNA', []
        else:
            candidates = coding_candidates(dna, skate=skate)
            reason = 'candidate_ORF_found' if candidates else 'no_observed_complete_domain_motif'
        reasons.append(reason)
        multiplicities.append(len(candidates))
        for candidate in candidates:
            records.append(dict(**common, source_row=int(source_row), dna_sequence=dna,
                dna_read_count=int(count), provided_aa=(str(provided[j]) if provided is not None else ''),
                **candidate))
    return records, reasons, multiplicities


def read_geo_table(path):
    """Support both the headerless four-column and named 21-column deposits."""
    with gzip.open(path, 'rt') as handle:
        fields = handle.readline().rstrip('\n').split('\t')
    if fields[0] == 'VNAR' and {'DNA_seq', 'DNA_count', 'Protein_count'} <= set(fields):
        frame = pd.read_csv(path, sep='\t', usecols=['DNA_seq', 'DNA_count', 'VNAR', 'Protein_count'],
                            keep_default_na=False).rename(columns=dict(
                                DNA_seq='dna', DNA_count='dna_count', VNAR='provided_aa',
                                Protein_count='provided_aa_count'))
        return frame, 2, 'named_21_columns'
    assert len(fields) == 4, (str(path), fields)
    return pd.read_csv(path, sep='\t', header=None,
        names=['dna', 'dna_count', 'provided_aa', 'provided_aa_count'], keep_default_na=False), 1, 'headerless_4_columns'


def duplicate_DNA_flags(frame):
    """Duplicate annotations do not add independent DNA read support."""
    conflicts = frame.groupby('dna', sort=False).dna_count.transform('nunique').gt(1)
    duplicates = frame.dna.duplicated() & ~conflicts
    return conflicts, duplicates


def geo():
    stop_check()
    if done('geo_ingestion.json'):
        return
    source = json.loads(SOURCES.read_text())
    outputs, summaries, inputs = [], [], [SOURCES]
    for project in source['verified_projects']:
        for sample in project['geo_samples']:
            stop_check()
            identifier = sample['accession']
            path = WORK / 'raw' / sample['processed_url'].rsplit('/', 1)[1]
            inputs.append(path)
            frame, row_offset, file_schema = read_geo_table(path)
            counts = pd.to_numeric(frame.dna_count, errors='coerce')
            assert counts.notna().all() and counts.ge(1).all()
            assert bool((counts == counts.astype('int64')).all())
            conflicts, duplicates = duplicate_DNA_flags(frame)
            selected_rows = np.flatnonzero(~(conflicts | duplicates))
            common = dict(project=project['accession'], sample=identifier,
                          source_path=str(path), source_kind='GEO_processed_DNA')
            records, selected_reasons, selected_multiplicities = prepare_observations(
                frame.dna.iloc[selected_rows].tolist(), counts.iloc[selected_rows].astype('int64').tolist(),
                selected_rows + row_offset, common, frame.provided_aa.iloc[selected_rows].tolist())
            reasons = np.full(len(frame), 'duplicate_DNA_annotation', dtype=object)
            reasons[conflicts.to_numpy()] = 'conflicting_DNA_count_annotations'
            reasons[selected_rows] = selected_reasons
            multiplicities = np.zeros(len(frame), dtype=np.int32)
            multiplicities[selected_rows] = selected_multiplicities
            candidates_path = WORK / f'{identifier}_orfs.parquet'
            columns = ['project', 'sample', 'source_path', 'source_kind', 'source_row',
                       'dna_sequence', 'dna_read_count', 'provided_aa', 'orf_sequence',
                       'strand', 'frame', 'coding_start_oriented_nt']
            pd.DataFrame(records, columns=columns).to_parquet(candidates_path, index=False)
            ledger = WORK / f'{identifier}_input_ledger.parquet'
            pd.DataFrame(dict(source_row=np.arange(row_offset, len(frame) + row_offset),
                dna_read_count=counts.astype('int64'), reason=reasons,
                candidate_orf_count=multiplicities)).to_parquet(ledger, index=False)
            unresolved = frame.loc[(counts >= 2) & (np.array(multiplicities) == 0)
                                   & ~(conflicts | duplicates),
                                   ['dna', 'dna_count', 'provided_aa']].copy()
            unresolved['source_row'] = unresolved.index + row_offset
            unresolved_path = WORK / f'{identifier}_partial_or_unresolved.parquet'
            unresolved.to_parquet(unresolved_path, index=False)
            outputs += [candidates_path, ledger, unresolved_path]
            summary = dict(project=project['accession'], sample=identifier,
                input_DNA_rows=len(frame), unique_DNA_rows=int(frame.dna.nunique()),
                input_DNA_read_count=int(counts.iloc[selected_rows].sum()),
                repeated_DNA_rows=int((counts.iloc[selected_rows] >= 2).sum()), reasons=dict(Counter(reasons)),
                count_conflict_rows=int(conflicts.sum()), duplicate_annotation_rows=int(duplicates.sum()),
                candidate_ORF_observations=len(records),
                candidate_ORF_unique=len({r['orf_sequence'] for r in records}), file_schema=file_schema)
            summaries.append(summary)
            emit('geo', **summary)
    receipt('geo_ingestion.json', inputs, outputs, samples=summaries,
            count_rule='DNA read counts are used; repeated protein-count values are not summed.')


def merge():
    stop_check()
    manifest = read('download_manifest.json')
    inputs = [WORK / 'download_manifest.json', WORK / 'tools/fastp']
    for item in manifest['files']:
        assert sha(item['path']) == item['sha256']
    project = next(p for p in json.loads(SOURCES.read_text())['verified_projects']
                   if p['accession'] == 'PRJNA953503')
    for run in project['runs']:
        name = run['run_accession']
        if done(f'{name}_merge_receipt.json'):
            continue
        paths = sorted(Path(item['path']) for item in manifest['files']
                       if item.get('run') == name
                       and item['kind'] in ('raw_fastq', 'sra_derived_fastq'))
        assert len(paths) == 2, name
        out = WORK / f'{name}.merged.fastq.gz'
        report, html = WORK / f'{name}.fastp.json', WORK / f'{name}.fastp.html'
        command = [str(WORK / 'tools/fastp'), '-i', str(paths[0]), '-I', str(paths[1]),
            '--merge', '--merged_out', str(out), '--thread', '4',
            '--qualified_quality_phred', '20', '--unqualified_percent_limit', '20',
            '--n_base_limit', '0', '--length_required', '100',
            '--overlap_len_require', '30', '--overlap_diff_limit', '3',
            '--overlap_diff_percent_limit', '10', '--detect_adapter_for_pe',
            '--cut_right', '--cut_right_window_size', '4', '--cut_right_mean_quality', '20',
            '--json', str(report), '--html', str(html), '--dont_overwrite']
        assert not any(p.exists() for p in [out, report, html]), name
        with (WORK / f'{name}.fastp.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        stats = json.loads(report.read_text())
        assert stats['summary']['before_filtering']['total_reads'] == 2 * int(run['read_count'])
        receipt(f'{name}_merge_receipt.json', inputs + paths, [out, report, html],
                command=command, raw_read_pairs=int(run['read_count']))
        emit('merge', run=name, raw_read_pairs=int(run['read_count']))


def raw():
    stop_check()
    if done('raw_ingestion.json'):
        return
    outputs, inputs, summaries = [], [SOURCES], []
    source = json.loads(SOURCES.read_text())
    project = next(p for p in source['verified_projects'] if p['accession'] == 'PRJNA953503')
    for run in project['runs']:
        name = run['run_accession']
        path = WORK / f'{name}.merged.fastq.gz'
        assert done(f'{name}_merge_receipt.json')
        inputs += [path, WORK / f'{name}_merge_receipt.json']
        counts, first_rows, total = Counter(), {}, 0
        with gzip.open(path, 'rt') as handle:
            while identifier := handle.readline():
                dna, plus, quality = handle.readline().strip(), handle.readline(), handle.readline().strip()
                assert identifier.startswith('@') and plus.startswith('+') and len(dna) == len(quality)
                total += 1
                counts[dna] += 1
                first_rows.setdefault(dna, total)
        dnas = sorted(counts)
        common = dict(project=project['accession'], sample=name, source_path=str(path),
                      source_kind='merged_raw_NGS')
        records, reasons, multiplicities = prepare_observations(dnas, [counts[s] for s in dnas],
            [first_rows[s] for s in dnas], common, skate=True)
        candidates_path, ledger = WORK / f'{name}_orfs.parquet', WORK / f'{name}_input_ledger.parquet'
        columns = ['project', 'sample', 'source_path', 'source_kind', 'source_row',
                   'dna_sequence', 'dna_read_count', 'provided_aa', 'orf_sequence',
                   'strand', 'frame', 'coding_start_oriented_nt']
        pd.DataFrame(records, columns=columns).to_parquet(candidates_path, index=False)
        pd.DataFrame(dict(dna_sequence=dnas, dna_read_count=[counts[s] for s in dnas],
            first_merged_row=[first_rows[s] for s in dnas], reason=reasons,
            candidate_orf_count=multiplicities)).to_parquet(ledger, index=False)
        outputs += [candidates_path, ledger]
        summary = dict(run=name, merged_reads=total, unique_DNA=len(dnas),
                       repeated_DNA_rows=sum(n >= 2 for n in counts.values()),
                       candidate_ORF_observations=len(records), reasons=dict(Counter(reasons)))
        summaries.append(summary)
        emit('raw', **summary)
    receipt('raw_ingestion.json', inputs, outputs, runs=summaries)


def quality_record(sequence, numbered):
    numbering = numbered.get('numbering') or []
    observed = [(position, residue) for position, residue in numbering if residue != '-']
    domain = ''.join(residue for _, residue in observed)
    regions = {name: '' for name in REGIONS}
    for (position, insertion), residue in observed:
        slot = (0 if position <= 26 else 1 if position <= 38 else 2 if position <= 55
                else 3 if position <= 65 else 4 if position <= 104 else 5 if position <= 117 else 6)
        regions[REGIONS[slot]] += residue
    positions = {position[0]: residue for position, residue in observed}
    start, end = numbered.get('query_start'), numbered.get('query_end')
    roundtrip = (start is not None and end is not None and domain == sequence[start:end + 1])
    conditions = dict(numbering_success=numbered.get('error') is None,
        original_contiguous_domain=roundtrip, standard_residues=bool(domain) and set(domain) <= AA,
        length85_166=85 <= len(domain) <= 166,
        terminal_positions=bool(positions) and min(positions) <= 5 and max(positions) >= 125,
        conserved_cysteines=positions.get(23) == 'C' and positions.get(104) == 'C',
        complete_frameworks=(len(regions['FR1']) >= 18 and len(regions['FR2']) >= 10
                             and len(regions['FR3']) >= 25 and len(regions['FR4']) >= 9),
        CDR1_length=3 <= len(regions['CDR1']) <= 25,
        CDR3_length=3 <= len(regions['CDR3']) <= 60,
        FR4_GxG=positions.get(119) == 'G' and positions.get(121) == 'G',
        reconstruction=''.join(regions.values()) == domain)
    failures = [name for name, passed in conditions.items() if not passed]
    return dict(orf_sequence=sequence, cleaned_seq=domain, **regions,
        numbering_score=float(numbered.get('score') or 0), query_start=start, query_end=end,
        chain_type=numbered.get('chain_type'), passed=not failures,
        failures=';'.join(failures), numbering_error=numbered.get('error') or '')


def annotate():
    stop_check()
    if done('annotation.json'):
        return
    assert done('geo_ingestion.json') and done('raw_ingestion.json')
    from anarcii import Anarcii
    import importlib.metadata
    paths = sorted(WORK.glob('*_orfs.parquet'))
    observations = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    sequences = sorted(set(observations.orf_sequence), key=lambda s: (len(s), s))
    (WORK / 'annotation_inputs.txt').write_text('\n'.join(sequences) + '\n')
    cache = WORK / 'numbering_cache'
    cache.mkdir(exist_ok=True)
    model = Anarcii(seq_type='shark', mode='accuracy', cpu=False, ncpu=4, batch_size=1024)
    assert str(model.device).startswith('cuda'), str(model.device)
    all_records, cache_paths = [], []
    for start in range(0, len(sequences), 8192):
        stop_check()
        subset = sequences[start:start + 8192]
        path = cache / f'{start:09d}.json.gz'
        if path.exists():
            with gzip.open(path, 'rt') as handle:
                numbered = json.load(handle)
            assert list(numbered) == subset
        else:
            output = model.number({s: s for s in subset})
            numbered = {s: output[s] for s in subset}
            temporary = path.with_suffix('.tmp')
            with gzip.open(temporary, 'wt') as handle:
                json.dump(numbered, handle)
            temporary.replace(path)
        all_records.extend(quality_record(s, numbered[s]) for s in subset)
        cache_paths.append(path)
        emit('annotate', completed=min(start + 8192, len(sequences)), total=len(sequences))
    annotations = pd.DataFrame(all_records)
    for field in ('query_start', 'query_end'):
        annotations[field] = pd.array(annotations[field], dtype='Int64')
    annotations.to_parquet(WORK / 'annotations.parquet', index=False)
    accepted = observations.merge(annotations[annotations.passed], on='orf_sequence', validate='many_to_one')
    for field in ('query_start', 'query_end'):
        accepted[field] = accepted[field].astype('int64')
    # More than one distinct qualified domain from one observed DNA is ambiguous.
    group = accepted.groupby(['sample', 'source_row']).cleaned_seq.transform('nunique')
    ambiguous = accepted[group > 1].copy()
    accepted = accepted[group == 1].copy()
    accepted['sequence_key'] = accepted.cleaned_seq.map(normalize)
    accepted = accepted.sort_values(['cleaned_seq', 'sample', 'source_row', 'orf_sequence'])
    candidates = accepted.drop_duplicates('sequence_key').copy()
    candidates['candidate_id'] = candidates.sequence_key.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    candidates['dna_read_support'] = candidates.sequence_key.map(accepted.drop_duplicates(
        ['sample', 'source_row', 'sequence_key']).groupby('sequence_key').dna_read_count.sum())
    candidates['sample_count'] = candidates.sequence_key.map(accepted.groupby('sequence_key')['sample'].nunique())
    accepted.to_parquet(WORK / 'qualified_observations.parquet', index=False)
    ambiguous.to_parquet(WORK / 'ambiguous_observations.parquet', index=False)
    candidates.to_parquet(WORK / 'quality_unique.parquet', index=False)
    package = Path(sys.modules['anarcii'].__file__).parent
    model_files = sorted((package / 'models/shark').glob('*'))
    model_files = [p for p in model_files if p.is_file()]
    receipt('annotation.json', paths + model_files + [Path(__file__)],
        [WORK / n for n in ['annotation_inputs.txt', 'annotations.parquet',
         'qualified_observations.parquet', 'ambiguous_observations.parquet', 'quality_unique.parquet']] + cache_paths,
        package_version=importlib.metadata.version('anarcii'), package_path=str(package),
        device=str(model.device), batch_size=1024, outer_chunk_size=8192,
        input_order='length_then_lexicographic',
        unique_ORFs=len(sequences), qualified_ORFs=int(annotations.passed.sum()),
        quality_unique_domains=len(candidates), qualified_observations=len(accepted),
        ambiguous_observations=len(ambiguous),
        failed_conditions=dict(Counter(c for value in annotations.failures for c in value.split(';') if c)))
    emit('quality', unique_ORFs=len(sequences), full_unique_domains=len(candidates))


def mmseqs_clusters(sequences, prefix_name, coverage, mode):
    """Return frozen, operational full-length95 clusters, preserving every ID."""
    sequences = sorted(set(sequences))
    prefix = WORK / prefix_name
    text, fasta = prefix.with_suffix('.txt'), prefix.with_suffix('.fasta')
    text.write_text('\n'.join(sequences) + '\n')
    with fasta.open('w') as handle:
        for i, sequence in enumerate(sequences):
            handle.write(f'>s{i}\n{sequence}\n')
    command = [str(MMSEQS), 'easy-linclust', str(fasta), str(prefix),
        str(WORK / (prefix_name + '_tmp')), '--min-seq-id', '0.95', '-c', str(coverage),
        '--cov-mode', '0', '--cluster-mode', str(mode), '--threads', '4',
        '--remove-tmp-files', '1']
    with (WORK / (prefix_name + '.log')).open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    tsv = WORK / (prefix_name + '_cluster.tsv')
    mapping = np.full(len(sequences), -1, dtype=np.int64)
    with tsv.open() as handle:
        for line in handle:
            representative, member = line.rstrip().split('\t')
            i, j = int(representative[1:]), int(member[1:])
            assert mapping[j] == -1
            mapping[j] = i
    assert np.all(mapping >= 0) and np.array_equal(mapping[mapping], mapping)
    saved = WORK / (prefix_name + '_mapping.npy')
    np.save(saved, mapping)
    return dict(zip(sequences, mapping.tolist())), [text, fasta, tsv, saved], command


def protect():
    stop_check()
    if done('protection.json'):
        return
    assert done('annotation.json')
    inputs = [WORK / 'annotation.json', WORK / 'quality_unique.parquet',
        PARENT_REFS / 'references.json', PARENT_REFS / 'protected_sequences.parquet',
        PARENT_REFS / 'protected_h3.txt', ROOT / 'scripts/data/collect_negative_expansion.py']
    parent = json.loads((PARENT_REFS / 'references.json').read_text())
    verify_files(parent['inputs'])
    assert sha(PARENT_REFS / 'protected_sequences.parquet') == parent['protected_sequences_sha256']
    inputs += [Path(p) for p in parent['inputs']]
    references = set(pd.read_parquet(PARENT_REFS / 'protected_sequences.parquet').normalized_sequence)
    h3 = set((PARENT_REFS / 'protected_h3.txt').read_text().splitlines())
    # Only NbBench validation/test contribute protection keys.
    for path in sorted((ROOT / 'data/nanobody_raw/nbbench/hf_data').glob('*/*.csv')):
        if path.stem not in ('val', 'test'):
            continue
        frame = pd.read_csv(path, keep_default_na=False)
        field = next(c for c in ('VHH_sequence', 'seq_nanobody', 'seq', 'sequence') if c in frame)
        references.update(normalize(value) for value in frame[field] if value)
        inputs.append(path)
    plab = ROOT / 'data/nanobody_raw/plabdab_nano/vnar_sequences.csv.gz'
    declared = pd.read_csv(plab, keep_default_na=False)
    # Retain cross-source constructs only when their sequence/domain is held out.
    cache = ROOT / 'output/vnar_clean_20261105_v3/protected_vnar_numbering.json.gz'
    expected_cache = json.loads((ROOT / 'output/vnar_clean_20261105_v3/protection.json').read_text())['outputs'][str(cache)]
    assert sha(cache) == expected_cache
    inputs += [cache, Path(__file__)]
    with gzip.open(cache, 'rt') as handle:
        cached_numbering = json.load(handle)
    declared_keys = set(declared.sequence.map(normalize))
    known = {s for s in declared_keys if s in references}
    for sequence, result in cached_numbering.items():
        if result.get('error') is None:
            domain = quality_record(sequence, result)['cleaned_seq']
            if domain and normalize(domain) in references:
                known.add(sequence)
    declared = declared.loc[declared.sequence.map(normalize).isin(known)].copy()
    references.update(known)
    write(WORK / 'heldout_constructs.json', sorted(known))
    for value in declared.cdr_sequences:
        cdr = ast.literal_eval(value).get('CDRH3', '')
        if 3 <= len(cdr) <= 80 and set(cdr) <= AA:
            h3.add(cdr)
    inputs.append(plab)
    # Add shark-model CDR3s without requiring complete-domain candidate QC for refs.
    numbered = {s: cached_numbering[s] for s in sorted(known) if s in cached_numbering}
    for sequence, result in numbered.items():
        if result.get('error') is None:
            annotated = quality_record(sequence, result)
            domain = annotated['cleaned_seq']
            if domain and domain in sequence:
                references.add(normalize(domain))
            cdr = annotated['CDR3']
            if 3 <= len(cdr) <= 80 and set(cdr) <= AA:
                h3.add(cdr)
    annotation_path = WORK / 'protected_vnar_numbering.json.gz'
    with gzip.open(annotation_path, 'wt') as handle:
        json.dump(numbered, handle)
    references.discard('')
    h3 = sorted(s for s in h3 if 3 <= len(s) <= 80 and set(s) <= AA)
    ref_path, h3_path = WORK / 'protected_sequences.txt', WORK / 'protected_h3.txt'
    ref_path.write_text('\n'.join(sorted(references)) + '\n')
    h3_path.write_text('\n'.join(h3) + '\n')
    frame = pd.read_parquet(WORK / 'quality_unique.parquet')
    exact = pd.Series(exact_reference_flags(frame.sequence_key, references, known), index=frame.index)
    remaining = frame.loc[~exact].copy()
    query_h3 = sorted(set(remaining.CDR3))
    query_path = WORK / 'candidate_h3.txt'
    query_path.write_text('\n'.join(query_h3) + '\n')
    binary = WORK / 'tools/edit80_filter'
    source = ROOT / 'scripts/data/edit80_filter.cpp'
    subprocess.run(['g++', '-O3', '-std=c++17', '-fopenmp', str(source), '-o', str(binary)], check=True)
    flags_path = WORK / 'candidate_h3_flags.u8'
    if query_h3:
        subprocess.run([str(binary), str(h3_path), str(query_path), str(flags_path), '4'], check=True)
        flags = np.fromfile(flags_path, dtype=np.uint8)
        assert len(flags) == len(query_h3)
        near_keys = {s for s, flag in zip(query_h3, flags) if flag}
    else:
        flags_path.write_bytes(b'')
        near_keys = set()
    near = remaining.CDR3.isin(near_keys)
    near_removed, remaining = remaining.loc[near].copy(), remaining.loc[~near].copy()
    outputs = [annotation_path, ref_path, h3_path, query_path, flags_path, binary, WORK / 'heldout_constructs.json']
    commands = []
    if len(remaining):
        lower = (4 * remaining.sequence_key.str.len().min() + 4) // 5
        upper = 5 * remaining.sequence_key.str.len().max() // 4
        eligible = {s for s in references if lower <= len(s) <= upper}
        mapping, files, command = mmseqs_clusters(set(remaining.sequence_key) | eligible,
                                                'benchmark_full95', 0.8, 1)
        outputs += files
        commands.append(command)
        protected_groups = {}
        for seq in sorted(eligible):
            protected_groups.setdefault(mapping[seq], seq)
        groups = remaining.sequence_key.map(mapping)
        blocked = groups.isin(protected_groups)
        full_removed = remaining.loc[blocked].copy()
        full_removed['full95_cluster_id'] = groups.loc[blocked]
        full_removed['protected_cluster_member'] = groups.loc[blocked].map(protected_groups)
        remaining = remaining.loc[~blocked].copy()
    else:
        full_removed = remaining.copy()
        eligible = set()
    for name, data in [('exact_removed.parquet', frame.loc[exact]),
                       ('h3_removed.parquet', near_removed),
                       ('full95_removed.parquet', full_removed),
                       ('protected_clean.parquet', remaining)]:
        path = WORK / name
        data.to_parquet(path, index=False)
        outputs.append(path)
    inputs += [source, MMSEQS]
    assert len(frame) == int(exact.sum()) + len(near_removed) + len(full_removed) + len(remaining)
    receipt('protection.json', inputs, outputs, quality_unique=len(frame),
        exact_removed=int(exact.sum()), h3_edit80_removed=len(near_removed),
        full95_removed=len(full_removed), kept=len(remaining),
        known_vnar_protected=len(known), protected_sequences=len(references),
        protected_h3=len(h3), full95_eligible_protected=len(eligible), commands=commands,
        scope='All current antibody benchmarks and source heldouts inherited from the accepted VHH bank, plus NbBench val/test and only matching PLAbDab VNAR copies.',
        full95_limitation='Frozen joint MMseqs clusters; not an exhaustive pairwise identity certificate.')
    emit('protection', input=len(frame), exact=int(exact.sum()), h3=len(near_removed),
         full95=len(full_removed), kept=len(remaining))


def cluster():
    stop_check()
    if done('clustering.json'):
        return
    assert done('protection.json')
    frame = pd.read_parquet(WORK / 'protected_clean.parquet')
    inputs = [WORK / 'protection.json', WORK / 'protected_clean.parquet',
              ROOT / 'scripts/data/cluster_vhh_cdr_edit.cpp', MMSEQS]
    outputs, commands = [], []
    if len(frame):
        # Reuse the qualified three-loop executable without inventing a CDR2:
        # duplicating CDR1 in the comparison input makes ALL3 exactly ALL(CDR1,CDR3).
        # The output sequence and its real numbered CDR2 are never modified.
        frame['comparison_tuple'] = frame.CDR1 + '|' + frame.CDR1 + '|' + frame.CDR3
        tuples = sorted(set(frame.comparison_tuple))
        path, binary = WORK / 'cdr13_edit80_input.txt', WORK / 'tools/cluster_cdr_edit'
        path.write_text('\n'.join(tuples) + '\n')
        command = ['g++', '-O3', '-std=c++17', '-fopenmp', str(inputs[2]), '-o', str(binary)]
        subprocess.run(command, check=True)
        flags = WORK / 'cdr13_mapping.u32'
        command = [str(binary), str(path), '80', str(flags), '4']
        with (WORK / 'cdr13_edit80.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        commands.append(command)
        mapping = np.fromfile(flags, dtype=np.uint32)
        assert len(mapping) == len(tuples) and np.array_equal(mapping[mapping], mapping)
        assert np.all(mapping <= np.arange(len(mapping)))
        lookup = {s: tuples[int(i)] for s, i in zip(tuples, mapping)}
        frame['cdr13_cluster'] = frame.comparison_tuple.map(lookup)
        selected = frame.loc[frame.comparison_tuple == frame.cdr13_cluster].sort_values(
            ['cleaned_seq', 'sample', 'source_row']).drop_duplicates('comparison_tuple').copy()
        assert len(selected) == len(set(mapping))
        outputs += [path, binary, flags]
        full_mapping, files, command = mmseqs_clusters(selected.sequence_key,
                                                      'internal_full95', 0.9, 2)
        commands.append(command)
        outputs += files
        selected['full95_cluster_id'] = selected.sequence_key.map(full_mapping)
        final = selected.sort_values(['cleaned_seq', 'sample', 'source_row']).drop_duplicates(
            'full95_cluster_id').copy()
    else:
        selected, final = frame.copy(), frame.copy()
    for name, data in [('cdr13_membership.parquet', frame),
                       ('cdr13_representatives.parquet', selected),
                       ('vnar_cdr13_edit80_full95_representatives.parquet', final)]:
        path = WORK / name
        data.to_parquet(path, index=False)
        outputs.append(path)
    receipt('clustering.json', inputs, outputs, protected_clean=len(frame),
        cdr13_edit80_representatives=len(selected), full95_representatives=len(final), commands=commands,
        region_rule='CDR1 AND CDR3 each satisfy 5*Levenshtein <= max(lengths), including different lengths; no CDR2 is imputed.',
        full95_rule='MMseqs easy-linclust identity95, bidirectional coverage90, cov-mode0, cluster-mode2 after CDR13 representative selection.',
        label_policy='Unlabelled single observed VNAR domains; no antigen or binding labels inferred.',
        limitation='Operational representative clusters, not all-pairs identity or future mixed-data split certification.')
    emit('clustering', input=len(frame), cdr13=len(selected), final=len(final))


def verify():
    """Replay origin codons, every cluster member, and exhaustive final H3 guards."""
    stop_check()
    from rapidfuzz import process
    for name in ['geo_ingestion.json', 'raw_ingestion.json', 'annotation.json',
                 'protection.json', 'clustering.json']:
        assert done(name)
    final = pd.read_parquet(WORK / 'vnar_cdr13_edit80_full95_representatives.parquet')
    assert final.sequence_key.is_unique and bool(final.passed.all())
    assert final.dna_read_count.ge(2).all()
    assert 'binding' not in final.columns and 'label' not in final.columns
    for row in final.itertuples():
        oriented = row.dna_sequence if row.strand == '+' else str(Seq(row.dna_sequence).reverse_complement())
        nt = oriented[row.coding_start_oriented_nt:row.coding_start_oriented_nt + 3 * len(row.orf_sequence)]
        assert str(Seq(nt).translate()) == row.orf_sequence
        assert row.orf_sequence[row.query_start:row.query_end + 1] == row.cleaned_seq
        assert ''.join(getattr(row, region) for region in REGIONS) == row.cleaned_seq
    references = set((WORK / 'protected_sequences.txt').read_text().splitlines())
    assert not set(final.sequence_key) & references
    queries = sorted(set(final.CDR3))
    refs = (WORK / 'protected_h3.txt').read_text().splitlines()
    reference_lengths = np.array([len(s) for s in refs], dtype=np.int16)
    cutoff = max([len(s) for s in queries + refs], default=0) // 5
    for start in range(0, len(queries), 32):
        stop_check()
        block = queries[start:start + 32]
        distances = process.cdist(block, refs, scorer=Levenshtein.distance,
                                 score_cutoff=cutoff, dtype=np.uint8, workers=4)
        thresholds = np.maximum(np.array([len(s) for s in block])[:, None],
                                reference_lengths[None, :]) // 5
        assert not np.any(distances <= thresholds)
        emit('verify_H3', checked=min(start + 32, len(queries)), total=len(queries))
    members = pd.read_parquet(WORK / 'cdr13_membership.parquet')
    indel_members = 0
    if len(members):
        for row in members.itertuples():
            one, _, three = row.cdr13_cluster.split('|')
            for a, b in [(row.CDR1, one), (row.CDR3, three)]:
                assert 5 * Levenshtein.distance(a, b) <= max(len(a), len(b))
            indel_members += int(len(row.CDR1) != len(one) or len(row.CDR3) != len(three))
        assert final.full95_cluster_id.is_unique
    # Source-row replay independently recounts all retained DNA against the merged FASTQ.
    replayed = 0
    for source_path, group in final.groupby('source_path'):
        path = Path(source_path)
        target = set(group.dna_sequence)
        if path.suffixes[-2:] == ['.fastq', '.gz']:
            counts, first = Counter(), {}
            with gzip.open(path, 'rt') as handle:
                i = 0
                while header := handle.readline():
                    sequence = handle.readline().strip()
                    handle.readline()
                    handle.readline()
                    i += 1
                    if sequence in target:
                        counts[sequence] += 1
                        first.setdefault(sequence, i)
            for row in group.itertuples():
                assert counts[row.dna_sequence] == row.dna_read_count
                assert first[row.dna_sequence] == row.source_row
                replayed += 1
        else:
            requested = {row.source_row: row for row in group.itertuples()}
            with gzip.open(path, 'rt') as handle:
                header = handle.readline().rstrip().split('\t')
            dna_field = header.index('DNA_seq') if header[0] == 'VNAR' else 0
            count_field = header.index('DNA_count') if header[0] == 'VNAR' else 1
            with gzip.open(path, 'rt') as handle:
                for i, line in enumerate(handle, 1):
                    if i in requested:
                        row = requested[i]
                        fields = line.rstrip().split('\t')
                        assert fields[dna_field] == row.dna_sequence and int(fields[count_field]) == row.dna_read_count
                        replayed += 1
    assert replayed == len(final)
    controls_path = WORK / 'existing_binding_controls.json'
    verify_files(json.loads(controls_path.read_text()))
    path = WORK / 'vnar_cdr13_edit80_full95_representatives.parquet'
    release = dict(status='passed', timestamp=stamp(), candidate_records=len(final),
        candidate_path=str(path), candidate_sha256=sha(path),
        by_project=final.project.value_counts().to_dict(),
        by_source_sample=final['sample'].value_counts().to_dict(),
        source_row_replayed=replayed, cdr13_members_independently_checked=len(members),
        different_length_cdr_members=indel_members,
        final_unique_H3_exhaustively_guarded=len(queries), protected_H3=len(refs),
        existing_bindings_unchanged=True, new_training_index_created=False, training_started=False,
        scope='Accepted independent VNAR candidate package only; no new mixed-data train/valid split.')
    write(WORK / 'final_qualification.json', release)
    emit('verified', **release)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'geo', 'merge', 'raw', 'annotate', 'protect', 'cluster', 'verify', 'run'))
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.stage == 'run':
        for stage in ('freeze', 'geo', 'merge', 'raw', 'annotate', 'protect', 'cluster', 'verify'):
            globals()[stage]()
    else:
        globals()[args.stage]()


if __name__ == '__main__':
    main()
