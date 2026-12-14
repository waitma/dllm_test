"""Audit local annotated VHH candidates and compare CDR redundancy policies.

Activate /project_c20250601/251105016/conda/envs/pllm, then from the repo run:
  USE_TF=0 python -m scripts.data.audit_vhh_next inventory
Subsequent stages write only output/vhh_next_data_audit_20261104. Original
datasets, V9 pointers, relation labels and training/checkpoint bindings stay fixed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.data.rebuild_v7_from_v5 import ROOT, sha, write

WORK = ROOT / 'output/vhh_next_data_audit_20261104'
INPUT = ROOT / 'data/nanobody_processed/step3/nanobody_regions.csv'
REGIONS = ('FR1', 'CDR1', 'FR2', 'CDR2', 'FR3', 'CDR3', 'FR4')
AA = 'ACDEFGHIKLMNPQRSTVWY'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def quality(frame):
    """Validate existing annotations without synthesizing or changing residues."""
    s = frame['cleaned_seq']
    joined = frame[REGIONS[0]].copy()
    for field in REGIONS[1:]:
        joined = joined + frame[field]
    conditions = {
        'standard_amino_acids': s.str.fullmatch('[' + AA + ']+', na=False),
        'capacity_90_to_166': s.str.len().between(90, 166),
        'heavy_annotation': frame['anarci_chain_type'].eq('H'),
        'all_seven_regions_present': frame[list(REGIONS)].ne('').all(axis=1),
        'region_reconstruction_exact': joined.eq(s),
        'framework_completeness': (frame.FR1.str.len().ge(20) & frame.FR2.str.len().ge(14)
                                   & frame.FR3.str.len().ge(30) & frame.FR4.str.len().ge(9)),
        'conserved_cysteine_context': (frame.FR1.str.contains('C', regex=False)
                                       & frame.FR3.str.endswith('C')),
        'fr4_aromatic_start': frame.FR4.str.startswith(('W', 'F')),
        'cdr3_length_4_to_40': frame.CDR3.str.len().between(4, 40),
    }
    return conditions


def inventory():
    WORK.mkdir(parents=True, exist_ok=True)
    receipt = WORK / 'inventory.json'
    if receipt.exists():
        result = json.loads(receipt.read_text())
        assert sha(INPUT) == result['input_sha256']
        for path, digest in result['outputs'].items():
            assert sha(path) == digest, path
        print('Verified existing inventory', flush=True)
        return
    started = time.time()
    inputs = {str(INPUT): sha(INPUT)}
    sources, retained_sources, failures = Counter(), Counter(), Counter()
    sequential = Counter()
    writers = {}
    total = accepted = 0
    outputs = {name: WORK / (name + '.parquet') for name in ('qualified_rows', 'annotation_lookup')}
    stale = [p for p in outputs.values() if p.exists()]
    if stale:
        archive = WORK / ('interrupted_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'))
        archive.mkdir()
        for path in stale:
            shutil.move(str(path), archive / path.name)
        print('Preserved interrupted files in', archive, flush=True)
    try:
        for frame in pd.read_csv(INPUT, chunksize=200000, keep_default_na=False):
            n = len(frame)
            frame['annotation_parent_row'] = np.arange(total + 2, total + n + 2, dtype=np.int64)
            total += n
            sources.update(frame.source.value_counts().to_dict())
            # Keep all annotation mappings for protection/reference reannotation;
            # use no benchmark row as a candidate training observation.
            lookup = frame[['vhh_seq', 'cleaned_seq', 'CDR1', 'CDR2', 'CDR3', 'source']]
            flags = quality(frame)
            mask = ~frame.source.str.startswith('nbbench')
            failures['benchmark_source_rows'] += int((~mask).sum())
            for name, passed in flags.items():
                failures[name] += int((~passed).sum())
                sequential[name] += int((mask & ~passed).sum())
                mask &= passed
            qualified = frame.loc[mask].copy()
            # Camelid heavy-chain origin alone does not establish VHH identity.
            qualified['vhh_identity_tier'] = np.where(qualified.source.eq('oas_camelid'),
                                                      'ambiguous_camelid_heavy', 'source_declared_vhh')
            retained_sources.update(qualified.source.value_counts().to_dict())
            accepted += len(qualified)
            for name, value in (('qualified_rows', qualified), ('annotation_lookup', lookup)):
                table = pa.Table.from_pandas(value, preserve_index=False)
                if name not in writers:
                    writers[name] = pq.ParquetWriter(outputs[name], table.schema, compression='zstd')
                writers[name].write_table(table)
            print(json.dumps(dict(stage='inventory', rows=total, qualified=accepted,
                                  elapsed_seconds=round(time.time() - started, 1))), flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    result = dict(status='passed', timestamp=stamp(), input=str(INPUT), input_sha256=inputs[str(INPUT)],
        input_rows=total, source_rows=dict(sources), qualified_rows=accepted,
        qualified_by_source=dict(retained_sources), failed_conditions_overlapping=dict(failures),
        sequential_quality_removals=dict(sequential),
        identity_note='ANARCI H does not establish VHH. OAS camelid-only observations are quarantined unless also supported by a declared-VHH source.',
        outputs={str(path): sha(path) for path in outputs.values()})
    write(receipt, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def normalize_reference(seq):
    """Reuse the established source/benchmark terminal-tag equivalence only."""
    from scripts.data.collect_negative_expansion import normalized_vhh
    return normalized_vhh(str(seq).strip().upper().replace('-', '').replace(' ', ''))


def references():
    """Freeze held-out source sequences and all current antibody test keys."""
    WORK.mkdir(parents=True, exist_ok=True)
    destination = WORK / 'references.json'
    if destination.exists():
        r = json.loads(destination.read_text())
        for p, h in r['inputs'].items():
            assert sha(p) == h, p
        print('Verified frozen references', flush=True)
        return
    raw = ROOT / 'data/nanobody_raw'
    from scripts.downstream.audit_v9_all_benchmarks import verify_banks, OUT
    registry = verify_banks()
    banks = json.loads((OUT / 'banks.json').read_text())
    inputs = {str(OUT / 'registry.json'): sha(OUT / 'registry.json'),
              str(OUT / 'banks.json'): sha(OUT / 'banks.json')}
    refs, explicit_cores = defaultdict(set), set()
    totals = {}

    def add(frame, sequence_column, path, reason):
        inputs[str(path)] = sha(path)
        totals[str(path)] = len(frame)
        for value in frame[sequence_column].fillna('').astype(str):
            seq = normalize_reference(value)
            if seq:
                refs[seq].add(reason)
        for field in ('CDR3', 'CDR3_nogaps', 'cdr3', 'heavy_cdr3'):
            if field in frame:
                for value in frame[field].fillna('').astype(str):
                    if 4 <= len(value) <= 40 and set(value) <= set(AA):
                        explicit_cores.add(value)

    # Retired NbBench is not silently reactivated as a leaderboard. Its locally
    # supplied evaluation sequences are conservatively protected for future use.
    for path in sorted((raw / 'nbbench/hf_data').glob('*/*.csv')):
        if path.name not in ('val.csv', 'test.csv'):
            continue
        frame = pd.read_csv(path, keep_default_na=False)
        field = next(c for c in ('VHH_sequence', 'seq_nanobody', 'seq', 'sequence') if c in frame)
        add(frame, field, path, 'nbbench_heldout/' + path.parent.name + '/' + path.stem)
    for rel, field, reason in (
        ('vhhcorpus/valid.csv', 'VHH_sequence', 'source_vhhcorpus_valid'),
        ('dannyang_indi/clu90_validation.csv', 'sequence', 'source_indi_validation'),
        ('dannyang_indi/clu90_test.csv', 'sequence', 'source_indi_test'),
        ('avida_sarscov2/test.csv', 'VHH_sequence', 'source_avida_test'),
    ):
        path = raw / rel
        add(pd.read_csv(path, keep_default_na=False), field, path, reason)
    for path in sorted((raw / 'agab_db/data').glob('*.parquet')):
        if not path.name.startswith(('validation-', 'test-')):
            continue
        frame = pd.read_parquet(path, columns=['nanobody', 'heavy_sequence', 'heavy_cdr3'])
        frame = frame[frame.nanobody.eq(True)]
        add(frame, 'heavy_sequence', path, 'source_agab_' + path.name.split('-')[0])
    # The locally available Harvey file is explicitly a test artifact.
    path = raw / 'harvey/test.parquet'
    add(pd.read_parquet(path), 'sequence', path, 'source_harvey_test')
    active_ab = [n for n, c in registry['cohorts'].items()
                 if n.startswith('ab_') and c['category'] != 'historical']
    for name in active_ab:
        for field in ('heavy', 'light'):
            for seq in banks[name].get(field, []):
                refs[normalize_reference(seq)].add('current_ab_benchmark/' + name)
        explicit_cores.update(banks[name].get('h3', []))
    records = [dict(normalized_sequence=k, reasons=';'.join(sorted(v))) for k, v in sorted(refs.items())]
    pd.DataFrame(records).to_parquet(WORK / 'protected_sequences.parquet', index=False)
    (WORK / 'explicit_protected_h3.txt').write_text('\n'.join(sorted(explicit_cores)) + '\n')
    write(destination, dict(status='passed', timestamp=stamp(), inputs=inputs,
        source_heldout_rows=totals, unique_normalized_sequences=len(refs),
        explicit_protected_h3=len(explicit_cores), current_ab_cohorts=len(active_ab),
        protected_sequences_sha256=sha(WORK / 'protected_sequences.parquet'),
        explicit_h3_sha256=sha(WORK / 'explicit_protected_h3.txt'),
        scope='All current AB tests plus local supplied NbBench val/test and source INDI/VHHCorpus/AGAB/AVIDa/Harvey heldouts. Protection is at receptor level, independent of antigen or label.'))
    print('Frozen reference sequences', len(refs), 'explicit H3', len(explicit_cores), flush=True)


def supplements():
    """Add explicitly VHH sources omitted from the previous main parser run."""
    WORK.mkdir(parents=True, exist_ok=True)
    inputs, frames = {}, []
    for rel, field, source in (
        ('plabdab_nano/vhh_sequences.csv.gz', 'sequence', 'plabdab_declared_vhh'),
        ('plabdab_nano/all_sequences_latest.csv.gz', 'sequence', 'plabdab_declared_vhh'),
        ('avida_htnfa/corpus-hTNFa.csv', 'VHH_sequence', 'avida_htnfa_corpus'),
    ):
        path = ROOT / 'data/nanobody_raw' / rel
        frame = pd.read_csv(path, keep_default_na=False)
        if 'type' in frame:
            frame = frame[frame['type'].isin(['VHH', 'VHH/sdAb'])]
        frame = frame[[field]].rename(columns={field: 'vhh_seq'})
        frame['vhh_seq'] = frame.vhh_seq.str.upper().str.replace(' ', '', regex=False).str.replace('-', '', regex=False)
        frame['source'] = source
        frames.append(frame)
        inputs[str(path)] = sha(path)
    result = pd.concat(frames, ignore_index=True).drop_duplicates(['vhh_seq', 'source'])
    valid = result.vhh_seq.str.fullmatch('[' + AA + ']+') & result.vhh_seq.str.len().between(50, 300)
    result.loc[valid].to_csv(WORK / 'supplement_inputs.csv', index=False)
    write(WORK / 'supplement_inputs.json', dict(status='passed', inputs=inputs,
        raw_unique_source_rows=len(result), valid_rows=int(valid.sum()),
        source_counts=result.loc[valid, 'source'].value_counts().to_dict(),
        csv_sha256=sha(WORK / 'supplement_inputs.csv')))
    print('Supplement annotation inputs', int(valid.sum()), flush=True)


def prepare():
    """Exact sequence dedup and protection projection before near-CDR filtering."""
    inv = json.loads((WORK / 'inventory.json').read_text())
    assert sha(INPUT) == inv['input_sha256']
    reference_receipt = json.loads((WORK / 'references.json').read_text())
    assert sha(WORK / 'protected_sequences.parquet') == reference_receipt['protected_sequences_sha256']
    protected = set(pd.read_parquet(WORK / 'protected_sequences.parquet').normalized_sequence)
    cores = set((WORK / 'explicit_protected_h3.txt').read_text().splitlines())
    core_origins, unresolved = {}, set(protected)
    # Recover only observed, explicitly numbered reference regions, including
    # rows that are excluded from training on quality or benchmark-source grounds.
    lookups = [WORK / 'annotation_lookup.parquet']
    cache = WORK / 'base_projection_cache'
    if (cache / 'receipt.json').exists():
        cached = json.loads((cache/'receipt.json').read_text())
        assert cached['annotation_sha256'] == sha(WORK/'annotation_lookup.parquet')
        assert cached['references_sha256'] == sha(WORK/'references.json')
        for name,digest in cached['files'].items():
            assert sha(cache/name)==digest
        cores.update((cache/'protected_h3.txt').read_text().splitlines())
        unresolved=set(pd.read_csv(cache/'unresolved_references.csv',keep_default_na=False).vhh_seq)
        core_origins=dict(pd.read_parquet(cache/'protected_region_projection.parquet').itertuples(index=False,name=None))
        lookups=[]
        print('Reused verified base reference projection',len(core_origins),flush=True)
    if (WORK / 'supplement_annotated.csv').exists():
        supplemental = pd.read_csv(WORK / 'supplement_annotated.csv', keep_default_na=False)
        supplemental[['vhh_seq', 'cleaned_seq', 'CDR1', 'CDR2', 'CDR3', 'source']].to_parquet(
            WORK / 'supplement_lookup.parquet', index=False)
        lookups.append(WORK / 'supplement_lookup.parquet')
    for path in lookups:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=200000):
            frame = batch.to_pandas()
            for field in ('vhh_seq', 'cleaned_seq'):
                keys = frame[field].map(normalize_reference)
                chosen = frame[keys.isin(protected)]
                for key, row in zip(keys[keys.isin(protected)], chosen.itertuples(index=False)):
                    h3 = row.CDR3
                    if 4 <= len(h3) <= 40 and set(h3) <= set(AA):
                        cores.add(h3)
                        unresolved.discard(key)
                        core_origins.setdefault(key, h3)
    if (WORK / 'unresolved_references_annotated.csv').exists():
        extra = pd.read_csv(WORK / 'unresolved_references_annotated.csv', keep_default_na=False)
        for row in extra.itertuples(index=False):
            if 4 <= len(row.CDR3) <= 40 and set(row.CDR3) <= set(AA):
                cores.add(row.CDR3)
                unresolved.discard(row.vhh_seq)
                core_origins.setdefault(row.vhh_seq,row.CDR3)
    pd.DataFrame(sorted(core_origins.items()), columns=['normalized_sequence', 'CDR3']).to_parquet(
        WORK / 'protected_region_projection.parquet', index=False)
    pd.DataFrame(dict(vhh_seq=sorted(unresolved), source='protected_reference')).to_csv(
        WORK / 'unresolved_references.csv', index=False)
    (WORK / 'protected_h3.txt').write_text('\n'.join(sorted(cores)) + '\n')
    frame = pd.read_parquet(WORK / 'qualified_rows.parquet')
    frame['annotation_parent_path']=str(INPUT)
    qualified_original = len(frame)
    supplemental_counts = {}
    if (WORK / 'supplement_annotated.csv').exists():
        extra = pd.read_csv(WORK / 'supplement_annotated.csv', keep_default_na=False)
        extra['annotation_parent_row']=np.arange(len(extra),dtype=np.int64)+2
        extra['annotation_parent_path']=str(WORK/'supplement_annotated.csv')
        mask = pd.Series(True, index=extra.index)
        for flag in quality(extra).values():
            mask &= flag
        extra = extra.loc[mask].copy()
        supplemental_counts = extra.source.value_counts().to_dict()
        extra['vhh_identity_tier'] = 'source_declared_vhh'
        frame = pd.concat([frame, extra], ignore_index=True)
    # Prefer declared VHH origin when the same sequence also appears as a
    # camelid heavy chain. Preserve every original observation in the QC files.
    declared = frame.vhh_identity_tier.eq('source_declared_vhh')
    frame = pd.concat([frame.loc[declared], frame.loc[~declared]], ignore_index=True)
    before_dedup = len(frame)
    frame = frame.drop_duplicates('cleaned_seq', keep='first').copy()
    exact_unique = len(frame)
    ambiguous = ~frame.vhh_identity_tier.eq('source_declared_vhh')
    frame.loc[ambiguous].to_parquet(WORK / 'ambiguous_camelid_only.parquet', index=False)
    ambiguous_n = int(ambiguous.sum())
    frame = frame.loc[~ambiguous].copy()
    normalized = frame.cleaned_seq.map(normalize_reference)
    blocked = normalized.isin(protected)
    frame.loc[blocked].to_parquet(WORK / 'exact_protected_candidates.parquet', index=False)
    frame = frame.loc[~blocked].reset_index(drop=True)
    frame['candidate_id'] = np.arange(len(frame), dtype=np.int64)
    frame.to_parquet(WORK / 'exact_clean_candidates.parquet', index=False)
    h3 = sorted(set(frame.CDR3))
    (WORK / 'candidate_h3.txt').write_text('\n'.join(h3) + '\n')
    write(WORK / 'preparation.json', dict(status='passed', timestamp=stamp(),
        qualified_original_rows=qualified_original, supplemental_qualified_by_source=supplemental_counts,
        before_exact_dedup=before_dedup, exact_unique_sequences=exact_unique,
        removed_exact_duplicate_observations=before_dedup-exact_unique,
        quarantined_ambiguous_camelid_only=ambiguous_n, exact_protected_sequences=int(blocked.sum()),
        exact_clean_candidates=len(frame), unique_candidate_h3=len(h3), protected_h3=len(cores),
        unresolved_reference_sequences_without_h3=len(unresolved),
        residual_unresolved_note='Full observed sequence is protected exactly; no CDR3 is invented for missing or failed numbering.',
        source_counts=frame.source.value_counts().to_dict(),
        inputs={str(p): sha(p) for p in lookups},
        outputs={str(WORK/n): sha(WORK/n) for n in ('protected_h3.txt','candidate_h3.txt',
            'exact_clean_candidates.parquet','protected_region_projection.parquet','unresolved_references.csv')}))
    print('PREPARATION', len(frame), 'sequences', len(h3), 'H3; unresolved refs',len(unresolved),flush=True)


def near_clean():
    """Apply the existing lossless global-edit80 guard to every unique CDR3."""
    import hashlib
    binary = WORK / 'edit80_filter'
    refs, queries = WORK / 'protected_h3.txt', WORK / 'candidate_h3.txt'
    identity = dict(reference_sha256=sha(refs), query_sha256=sha(queries), binary_sha256=sha(binary))
    flags_path, receipt_path = WORK / 'protected_h3_flags.u8', WORK / 'near_guard.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        assert receipt['identity'] == identity
        assert sha(flags_path) == receipt['flags_sha256']
    else:
        with (WORK / 'near_guard.log').open('w') as log:
            subprocess.run([str(binary), str(refs), str(queries), str(flags_path), '32'],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        receipt = dict(status='passed', timestamp=stamp(), identity=identity,
                       rule='global Levenshtein distance*5 <= max(lengths); exact integer 80% normalized similarity; lossless trigram bound',
                       flags_sha256=sha(flags_path))
        write(receipt_path, receipt)
    values = queries.read_text().splitlines()
    flags = np.fromfile(flags_path, dtype=np.uint8)
    assert len(flags) == len(values) and set(flags.tolist()) <= {0, 1}
    blocked = {value for value, flag in zip(values, flags) if flag}
    frame = pd.read_parquet(WORK / 'exact_clean_candidates.parquet')
    hits = frame.CDR3.isin(blocked)
    frame.loc[hits].to_parquet(WORK / 'near_protected_candidates.parquet', index=False)
    frame = frame.loc[~hits].reset_index(drop=True)
    frame.to_parquet(WORK / 'clean_candidates.parquet', index=False)
    write(WORK / 'cleaning.json', dict(status='passed', timestamp=stamp(),
        before_near_guard=len(frame)+int(hits.sum()), excluded_near_protected_h3=int(hits.sum()),
        near_protected_unique_h3=len(blocked), clean_sequences=len(frame),
        source_counts=frame.source.value_counts().to_dict(),
        exact_candidates_sha256=sha(WORK/'exact_clean_candidates.parquet'),
        clean_candidates_sha256=sha(WORK/'clean_candidates.parquet'),
        guard_sha256=sha(receipt_path)))
    print('CLEAN',len(frame),'removed by H3 guard',int(hits.sum()),flush=True)


def cluster():
    """Run reproducible CDR3-only and per-loop joint cluster comparisons."""
    frame = pd.read_parquet(WORK / 'clean_candidates.parquet',
                            columns=['cleaned_seq','source','CDR1','CDR2','CDR3'])
    modes = dict(h3=frame.CDR3, three_cdr=frame.CDR1+'|'+frame.CDR2+'|'+frame.CDR3)
    sequences = {}
    for name, series in modes.items():
        values = sorted(set(series))
        sequences[name] = values
        (WORK / (name+'_cluster_input.txt')).write_text('\n'.join(values)+'\n')
    binary = WORK / 'cluster_vhh_cdr'

    def run(job):
        name, identity = job
        inp = WORK / (name+'_cluster_input.txt')
        out = WORK / f'{name}_{identity}.u32'
        identity_fields = dict(binary_sha256=sha(binary), input_sha256=sha(inp), identity_percent=identity)
        receipt = out.with_suffix('.json')
        if receipt.exists():
            result = json.loads(receipt.read_text())
            assert result['identity'] == identity_fields and sha(out) == result['mapping_sha256']
            return result
        with out.with_suffix('.log').open('w') as log:
            subprocess.run([str(binary),str(inp),str(identity),str(out),'8'],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        mapping = np.fromfile(out,dtype=np.uint32)
        assert len(mapping)==len(sequences[name]) and bool(np.all(mapping<=np.arange(len(mapping))))
        representatives = np.flatnonzero(mapping==np.arange(len(mapping)))
        assert np.array_equal(mapping[mapping],mapping)
        result = dict(status='passed', mode=name, identity=identity_fields,
                      input_unique_strings=len(mapping), representatives=len(representatives),
                      mapping_sha256=sha(out),
                      method='Deterministic lexicographic Hobohm-1; exact Hamming within equal-length loops; joint mode requires threshold separately for all three loops; no single-linkage chaining')
        write(receipt,result)
        return result
    jobs = [(name,identity) for name in modes for identity in (95,90,80)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(run,jobs))
    write(WORK / 'clustering_comparison.json',dict(status='passed',timestamp=stamp(),
        clean_sequences=len(frame), rows=results,
        limitations=['Hamming comparisons are equal-length only; indel neighbors are handled by the separate global-edit80 heldout guard.',
            'Clusters are representative-centered; sharing a representative does not imply every pair within the cluster exceeds the identity threshold.',
            'These candidate pools do not establish a joint future train/validation split with all existing AB/TCR data.']))
    print(json.dumps([dict(mode=r['mode'],identity=r['identity']['identity_percent'],representatives=r['representatives']) for r in results]),flush=True)


def full_length_control():
    """Measure full-domain 95% redundancy separately from CDR-level policies."""
    binary=Path('/project_c20250601/251105016/conda/envs/flow/bin/mmseqs')
    frame=pd.read_parquet(WORK/'clean_candidates.parquet',columns=['cleaned_seq'])
    fasta=WORK/'full_length_input.fasta'
    with fasta.open('w') as handle:
        for i,s in enumerate(frame.cleaned_seq): handle.write(f'>s{i}\n{s}\n')
    command=[str(binary),'easy-linclust',str(fasta),str(WORK/'full95'),str(WORK/'full95_tmp'),
             '--min-seq-id','0.95','-c','0.9','--cov-mode','0','--cluster-mode','2',
             '--threads','16','--remove-tmp-files','1']
    with (WORK/'full95.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    mapping=np.full(len(frame),-1,dtype=np.int64)
    with (WORK/'full95_cluster.tsv').open() as handle:
        for line in handle:
            representative,member=line.strip().split('\t')
            i,j=int(representative[1:]),int(member[1:])
            assert mapping[j]==-1
            mapping[j]=i
    assert bool(np.all(mapping>=0))
    np.save(WORK/'full95_mapping.npy',mapping)
    write(WORK/'full_length_control.json',dict(status='passed',timestamp=stamp(),
        clean_sequences=len(frame),representatives=len(set(mapping.tolist())),
        command=command,binary_sha256=sha(binary),input_sha256=sha(fasta),
        cluster_tsv_sha256=sha(WORK/'full95_cluster.tsv'),
        note='Approximate MMseqs2 whole-domain control; alignment identity95 with bidirectional coverage90. Distinct from exact equal-length CDR identity.'))


def export():
    """Export distinct real sequences for each clustering choice; preserve provenance."""
    frame=pd.read_parquet(WORK/'clean_candidates.parquet')
    frame=frame.sort_values('cleaned_seq',kind='stable').reset_index(drop=True)
    # One observed full domain for each representative CDR tuple. Framework
    # variation is not invented, and relation labels are never propagated.
    records=[]
    for mode in ('h3','three_cdr'):
        inputs=(WORK/(mode+'_cluster_input.txt')).read_text().splitlines()
        for identity in (95,90,80):
            mapping=np.fromfile(WORK/f'{mode}_{identity}.u32',dtype=np.uint32)
            representatives={inputs[i] for i in np.flatnonzero(mapping==np.arange(len(mapping)))}
            keys=frame.CDR3 if mode=='h3' else frame.CDR1+'|'+frame.CDR2+'|'+frame.CDR3
            selected=frame.loc[keys.isin(representatives)].copy()
            selected['cluster_representative_key']=keys[keys.isin(representatives)]
            selected=selected.drop_duplicates('cluster_representative_key',keep='first')
            assert len(selected)==len(representatives)
            path=WORK/f'vhh_{mode}_{identity}_representatives.parquet'
            selected.to_parquet(path,index=False)
            records.append(dict(mode=mode,identity_percent=identity,records=len(selected),
                path=str(path),sha256=sha(path),source_counts=selected.source.value_counts().to_dict()))
    write(WORK/'candidate_exports.json',dict(status='passed',timestamp=stamp(),datasets=records,
        recommended_primary='three_cdr_80',
        recommendation='User-selected primary: require80% independently in all three loops for redundancy; retain the separate global-edit80 CDR3 heldout guard. Keep three-CDR90/95 and H3-only sensitivity pools. This is not a demonstrated optimum for downstream model performance.',
        training_started=False,existing_training_bindings_unchanged=True,
        source_semantics='Unlabeled observed VHH domains for MLM candidates. Missing binding information is not a negative binding label.',
        integration_gate='Candidate data only. A future mixed-data release must bind a new index/family vocabulary and check its joint train/validation split; no existing V9/V10 pointer is redirected.'))
    print('EXPORTED',json.dumps([{k:v for k,v in r.items() if k in ('mode','identity_percent','records')} for r in records]),flush=True)


def labeled_audit():
    """Assess the existing VHH relations under the new receptor-level guard."""
    index_path=ROOT/'output/immune_v9_all_benchmarks_exact_20261103/data/index.json'
    index=json.loads(index_path.read_text())
    originals=[]
    for spec in index['shards']:
        if spec['source'] not in ('avida_hil6','avida_htnfa','inferred_antigen_nb'):
            continue
        assert sha(spec['path'])==spec['sha256']
        with open(spec['path'],'rb') as handle:
            offset=0
            for raw in handle:
                row=json.loads(raw)
                h3=row.get('identifiers',{}).get('heavy_h3_core')
                chains=dict(zip(row['chain_roles'],row['chains']))
                assert h3 and h3 in chains['nanobody_vhh']
                originals.append((raw,row,h3,chains['nanobody_vhh'],spec['path'],offset))
                offset+=len(raw)
    cores=sorted({r[2] for r in originals})
    query=WORK/'labeled_h3_queries.txt'
    query.write_text('\n'.join(cores)+'\n')
    flags_file=WORK/'labeled_h3_guard.u8'
    with (WORK/'labeled_h3_guard.log').open('w') as log:
        subprocess.run([str(WORK/'edit80_filter'),str(WORK/'protected_h3.txt'),str(query),str(flags_file),'16'],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    flags=np.fromfile(flags_file,dtype=np.uint8)
    assert len(flags)==len(cores)
    blocked={k for k,v in zip(cores,flags) if v}
    exact=set(pd.read_parquet(WORK/'protected_sequences.parquet').normalized_sequence)
    before,kept,removed=Counter(),Counter(),Counter()
    with (WORK/'labeled_vhh_candidate_kept.jsonl').open('wb') as target,(WORK/'labeled_vhh_candidate_removed.jsonl').open('w') as ledger:
        for raw,row,h3,seq,path,offset in originals:
            reason=[]
            if normalize_reference(seq) in exact: reason.append('source_or_benchmark_receptor_exact')
            if h3 in blocked: reason.append('source_or_benchmark_h3_edit80')
            key=row['source']+'/'+row['labels']['relation']
            before[key]+=1
            if reason:
                removed[key]+=1
                ledger.write(json.dumps(dict(parent_path=path,parent_offset=offset,reasons=reason,
                    source=row['source'],relation=row['labels']['relation']),separators=(',',':'))+'\n')
            else:
                kept[key]+=1;target.write(raw)
    write(WORK/'labeled_audit.json',dict(status='passed',timestamp=stamp(),
        original_index=str(index_path),original_index_sha256=sha(index_path),
        records=len(originals),kept=sum(kept.values()),removed=sum(removed.values()),
        by_source_relation_before=dict(before),by_source_relation_kept=dict(kept),by_source_relation_removed=dict(removed),
        retained_bytes_and_relation_labels_unchanged=True,old_dataset_unchanged=True,
        note='Prospective strict receptor-heldout policy only; not a retroactive claim that original antigen-heldout binding splits were violated. Distinct antigen conditions and negative evidence are preserved; no cluster representative replaces a supervised label.',
        kept_sha256=sha(WORK/'labeled_vhh_candidate_kept.jsonl'),
        ledger_sha256=sha(WORK/'labeled_vhh_candidate_removed.jsonl')))
    print('LABELED',len(originals),'kept',sum(kept.values()),'removed',sum(removed.values()),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('inventory', 'references', 'supplements', 'prepare',
                                       'near_clean','cluster','full_length_control','export','labeled_audit'))
    args = parser.parse_args()
    globals()[args.stage]()
