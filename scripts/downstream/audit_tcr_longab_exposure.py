"""Audit actual V8/V9 final-checkpoint exposure to all official LongAB tests.

Activate /project_c20250601/251105016/conda/envs/pllm, then run from the repo:
  USE_TF=0 python -m scripts.downstream.audit_tcr_longab_exposure --workers 12
Use --check for normalization/masking/pairing/near-match engineering oracles.
Only the new audit output is written; datasets, models and predictions are read.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from downstream.benchmark.tcr_binding.retrained_protocol import (
    RETRAIN_DATA_ZIP, load_official_test, load_official_train,
)
from scripts.data.audit_tcr_exposure import benchmark_keys
from scripts.data.rebuild_v7_from_v5 import keys_for_row, sha, write

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / 'output/downstream_generation/bert_v8_v9_final300000_local_20261101'
OUT = ROOT / 'output/tcr_longab_exposure_v8_v9_final300000_20261101'
PARTS = {
    'cdr3a': ('a',), 'cdr3b': ('b',), 'cdr3ab': ('a', 'b'),
    'longa': ('la',), 'longb': ('lb',), 'longab': ('la', 'lb'),
    'epitope': ('p',), 'cdr3a_epitope': ('a', 'p'),
    'cdr3b_epitope': ('b', 'p'), 'cdr3ab_epitope': ('a', 'b', 'p'),
    'longa_epitope': ('la', 'p'), 'longb_epitope': ('lb', 'p'),
    'longab_epitope': ('la', 'lb', 'p'),
}
NEAR = ('longa_near95', 'longb_near95', 'longab_near95', 'longab_near95_epitope')
KINDS = tuple(PARTS) + NEAR
REFS = {}
UNION = {}
ROWS = {}
CHOICES = {}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def compounds(parts):
    return {kind: '|'.join(parts[k] for k in names)
            for kind, names in PARTS.items() if all(parts.get(k) for k in names)}


def test_keys(row):
    keys, issues = benchmark_keys(dict(cdr3a=row['CDR3A'], cdr3b=row['CDR3B'],
        peptide=row['Epitope'], tcra=row['LongA'], tcrb=row['LongB']), 'generic')
    assert not issues, dict(issues)
    for cdr, full in (('CDR3A', 'LongA'), ('CDR3B', 'LongB')):
        assert row[full].count(row[cdr]) == 1, (cdr, full)
    return compounds(dict(a=keys['cdr3a'], b=keys['cdr3b'],
                          la=keys['fva'], lb=keys['fvb'], p=keys['peptide']))


def training_keys(row):
    keys, issues = keys_for_row(row)
    parts = dict(a=keys.get('cdr3a'), b=keys.get('cdr3b'), la=keys.get('fv_a'),
                 lb=keys.get('fv_b'), p=keys.get('peptide'))
    # Metadata cannot make a fully synthetic or non-observed CDR3 into evidence.
    for core, full in (('a', 'la'), ('b', 'lb')):
        if parts.get(core) and parts[core] not in (parts.get(full) or ''):
            issues.append('core_not_contained_in_observed_' + core)
            parts[core] = None
    return compounds(parts), issues


def init(refs):
    global REFS, UNION, CHOICES
    REFS = refs
    UNION = {kind: set().union(*(v[kind] for v in refs.values())) for kind in KINDS}
    CHOICES = {k: tuple(sorted(UNION[k])) for k in ('longa', 'longb')}
    near_matches.cache_clear()


@lru_cache(maxsize=100000)
def near_matches(kind, sequence):
    if len(sequence) < 60:
        return ()
    return tuple(value for value, score, index in process.extract(
        sequence, CHOICES[kind], scorer=Levenshtein.normalized_similarity,
        score_cutoff=.95, limit=None))


def matched_keys(keys):
    hits = {kind: {value} for kind, value in keys.items() if value in UNION[kind]}
    aa = near_matches('longa', keys['longa']) if 'longa' in keys else ()
    bb = near_matches('longb', keys['longb']) if 'longb' in keys else ()
    if aa:
        hits['longa_near95'] = set(aa)
    if bb:
        hits['longb_near95'] = set(bb)
    ab = {a + '|' + b for a in aa for b in bb if a + '|' + b in UNION['longab']}
    if ab:
        hits['longab_near95'] = ab
        if 'epitope' in keys:
            abp = {value + '|' + keys['epitope'] for value in ab}
            abp &= UNION['longab_epitope']
            if abp:
                hits['longab_near95_epitope'] = abp
    return hits


def scan(spec):
    offsets = np.load(spec['index'], allow_pickle=False)
    assert sha(spec['index']) == spec['index_sha256']
    assert len(offsets) == spec['records']
    assert len(offsets) < 2 or bool(np.all(offsets[1:] > offsets[:-1]))
    hits = {k: set() for k in KINDS}
    witnesses = {}
    counts, issues, labels = Counter(), Counter(), Counter()
    digest = hashlib.sha256()
    cursor = offset = line = 0
    with open(spec['path'], 'rb') as handle:
        for raw in handle:
            digest.update(raw)
            line += 1
            position = offset
            offset += len(raw)
            if cursor == len(offsets) or int(offsets[cursor]) != position:
                continue
            cursor += 1
            if b'tcr_alpha' not in raw and b'tcr_beta' not in raw:
                continue
            row = json.loads(raw)
            assert row['split'] == spec['split']
            keys, warnings = training_keys(row)
            if not any(k in keys for k in ('cdr3a', 'cdr3b', 'longa', 'longb')):
                continue
            counts['tcr_rows'] += 1
            counts['observed_pairs'] += int('longab' in keys)
            issues.update(warnings)
            relation = row.get('labels', {}).get('relation', 'absent')
            labels[relation] += 1
            matched = matched_keys(keys)
            for kind, values in matched.items():
                counts['rows_with_' + kind] += 1
                counts[kind + '/relation/' + relation] += 1
                hits[kind].update(values)
                for value in values:
                    witnesses.setdefault((kind, value), dict(path=spec['path'],
                        resolved_path=str(Path(spec['path']).resolve()), byte_offset=position,
                        line=line, source=spec['source'], split=spec['split'], relation=relation))
    assert cursor == len(offsets), (spec['path'], cursor, len(offsets))
    assert line == spec['original_records'], (spec['path'], line, spec['original_records'])
    assert digest.hexdigest() == spec['sha256'], spec['path']
    return dict(records=cursor, counts=dict(counts), issues=dict(issues), labels=dict(labels),
                hits=hits, witnesses=witnesses, verified_sha256=digest.hexdigest())


def load_refs():
    refs, rows, provenance = {}, {}, {}
    for split, folds in (('seen_test', range(1, 6)), ('seen_independent', (1,)),
                         ('unseen_independent', (1,))):
        for fold in folds:
            cohort = f'{split}/fold{fold}'
            frame, payload, metadata = load_official_test(eval_set=split,
                neg_source='AS', fold=fold, track='cdr3ab')
            values = [test_keys(row) for row in frame.to_dict('records')]
            refs[cohort] = {k: {row[k] for row in values} for k in PARTS}
            for kind, exact in zip(NEAR, ('longa', 'longb', 'longab', 'longab_epitope')):
                refs[cohort][kind] = refs[cohort][exact].copy()
            rows[cohort] = [dict(csv_row=i + 2, label=int(row['Affinity']), keys=keys)
                for i, (row, keys) in enumerate(zip(frame.to_dict('records'), values))]
            provenance[cohort] = metadata
    return refs, rows, provenance


def render(refs, rows, hits):
    result = {}
    for cohort, banks in refs.items():
        metrics = {}
        for kind in KINDS:
            exact_kind = dict(zip(NEAR, ('longa', 'longb', 'longab', 'longab_epitope'))).get(kind, kind)
            selected = [r for r in rows[cohort] if r['keys'][exact_kind] in hits[kind]]
            metrics[kind] = dict(unique_reference=len(banks[kind]),
                unique_overlapping=len(banks[kind] & hits[kind]), test_rows=len(rows[cohort]),
                overlapping_test_rows=len(selected), positive_test_rows=sum(r['label'] for r in selected),
                negative_test_rows=sum(1 - r['label'] for r in selected))
        result[cohort] = metrics
    return result


def verify_witnesses(witnesses):
    # Re-read the recorded byte, derive observed strings independently, and check
    # core presence/exact full strings or a directly computed edit distance.
    verified = 0
    handles = {}
    try:
        for (version, split, kind, value), witness in witnesses.items():
            path = witness['path']
            if path not in handles:
                handles[path] = open(path, 'rb')
            f = handles[path]
            f.seek(witness['byte_offset'])
            row = json.loads(f.readline())
            obs = {}
            for i, (role, sequence) in enumerate(zip(row['chain_roles'], row['chains'])):
                mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask')
                obs[role] = sequence if mask is None else ''.join(x for x, m in zip(sequence, mask) if not m)
            parts = value.split('|')
            exact_kind = dict(zip(NEAR, ('longa', 'longb', 'longab', 'longab_epitope'))).get(kind, kind)
            for part, expected in zip(PARTS[exact_kind], parts):
                role = {'a': 'tcr_alpha', 'b': 'tcr_beta', 'la': 'tcr_alpha',
                        'lb': 'tcr_beta', 'p': 'peptide'}[part]
                actual = obs.get(role, '')
                if part in ('a', 'b'):
                    assert expected in actual, (kind, value, witness)
                elif kind in NEAR and part != 'p':
                    distance = Levenshtein.distance(actual, expected)
                    assert 20 * distance <= max(len(actual), len(expected)), (kind, value, witness)
                else:
                    assert expected == actual, (kind, value, witness)
            verified += 1
    finally:
        for f in handles.values():
            f.close()
    return verified


def check():
    # Concrete counterexamples distinguish one-chain overlap from paired overlap.
    row = dict(chains=['PEPTIDE', 'CASSLGQETQYF', 'CAVRDSNYQLIW'],
        chain_roles=['peptide', 'tcr_beta', 'tcr_alpha'], regions={'1': {'CDR3': 'ASSLGQETQY'},
        '2': {'CDR3': 'AVRDSNYQLI'}}, chain_metadata={}, identifiers={})
    keys, _ = training_keys(row)
    assert keys['cdr3ab'] == 'AVRDSNYQLI|ASSLGQETQY'
    changed = dict(row, chains=['PEPTIDE', 'CASSLGQETQYF', 'CAVRGGGYQLIW'],
                   regions={'1': {'CDR3': 'ASSLGQETQY'}, '2': {'CDR3': 'AVRGGGYQLI'}})
    other, _ = training_keys(changed)
    assert keys['cdr3b'] == other['cdr3b'] and keys['cdr3ab'] != other['cdr3ab']
    synthetic = dict(row, chain_metadata={'2': {'synthetic_residue_mask': [1] * len(row['chains'][2])}})
    masked, _ = training_keys(synthetic)
    assert 'cdr3a' not in masked and 'cdr3ab' not in masked and 'longab' not in masked
    invalid = dict(row, regions={'1': {'CDR3': 'GGGGGGGG'}, '2': {'CDR3': 'AVRDSNYQLI'}})
    safe, issues = training_keys(invalid)
    assert 'cdr3b' not in safe and 'core_not_contained_in_observed_b' in issues
    seq = 'A' * 100
    assert Levenshtein.normalized_similarity(seq, 'A' * 95 + 'G' * 5) >= .95
    assert Levenshtein.normalized_similarity(seq, 'A' * 94 + 'G' * 6) < .95
    print('Engineering oracles passed: pairing, synthetic exclusion, metadata containment, near95 boundary.', flush=True)


def main(workers):
    started = time.time()
    refs, rows, reference_provenance = load_refs()
    init(refs)
    OUT.mkdir(exist_ok=True)
    bindings, indexes = {}, {}
    for version in ('v8', 'v9'):
        checkpoint = FINAL / version / 'checkpoint'
        receipt = json.loads((checkpoint / 'checkpoint_receipt.json').read_text())
        provenance = json.loads((checkpoint / 'run_provenance.json').read_text())
        for filename in ('model.safetensors', 'run_provenance.json', 'state.json'):
            assert sha(checkpoint / filename) == receipt['files'][filename], (version, filename)
        assert receipt['step'] == 300000
        index = Path(provenance['data_index'])
        assert sha(index) == provenance['data_index_sha256']
        indexes[version] = json.loads(index.read_text())
        for field in ('manifest', 'binding'):
            assert sha(indexes[version][field]) == indexes[version][field + '_sha256']
        bindings[version] = dict(checkpoint=str(checkpoint), step=300000,
            model_sha256=receipt['files']['model.safetensors'], index=str(index),
            index_sha256=sha(index), records=indexes[version]['records'])
    jobs, members = {}, defaultdict(list)
    for version, index in indexes.items():
        for spec in index['shards']:
            key = (str(Path(spec['path']).resolve()), spec['sha256'], spec['index_sha256'], spec['split'])
            jobs.setdefault(key, spec)
            members[key].append((version, spec['split']))
    dependencies = ('scripts/data/rebuild_v7_from_v5.py', 'scripts/data/audit_tcr_exposure.py',
        'scripts/data/prepare_immune_v7.py', 'scripts/data/tcr_native/decontam.py',
        'dllm/pipelines/immune_llada/data/sources.py',
        'downstream/benchmark/tcr_binding/retrained_protocol.py')
    plan = dict(created_utc=stamp(), script_sha256=sha(Path(__file__)), workers=workers,
        dependency_sha256={str(ROOT / path): sha(ROOT / path) for path in dependencies},
        bindings=bindings, archive=str(RETRAIN_DATA_ZIP), archive_sha256=sha(RETRAIN_DATA_ZIP),
        references=reference_provenance, unique_scan_jobs=len(jobs),
        kinds=list(KINDS), near_metric='1 - Levenshtein distance / max length >= 0.95; inclusive of exact',
        masks='only observed residues; synthetic positions excluded; CDR3 must occur in observed chain')
    if (OUT / 'plan.json').exists():
        previous = json.loads((OUT / 'plan.json').read_text())
        for k in ('script_sha256', 'dependency_sha256', 'bindings', 'archive_sha256', 'references', 'kinds'):
            assert previous[k] == plan[k], ('audit identity changed', k)
    else:
        write(OUT / 'plan.json', plan)
    write(OUT / 'status.json', dict(status='running', started_utc=stamp(), completed=0, total=len(jobs)))
    hits = {(v, s): {k: set() for k in KINDS} for v in indexes for s in ('train', 'valid')}
    counts = defaultdict(Counter)
    witnesses = {}
    receipts = []
    print('Bound final checkpoints; scanning', len(jobs), 'unique physical/index members.', flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(refs,)) as pool:
        futures = {pool.submit(scan, spec): key for key, spec in jobs.items()}
        for n, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            spec = jobs[key]
            result = future.result()
            receipts.append(dict(spec=spec, members=members[key], records=result['records'],
                counts=result['counts'], issues=result['issues'], labels=result['labels'],
                verified_sha256=result['verified_sha256']))
            for version, split in members[key]:
                counts[version, split].update(result['counts'])
                counts[version, split]['indexed_rows'] += result['records']
                for kind, values in result['hits'].items():
                    hits[version, split][kind].update(values)
                for (kind, value), witness in result['witnesses'].items():
                    witnesses.setdefault((version, split, kind, value), witness)
            if n % 10 == 0 or n == len(jobs):
                status = dict(status='running', updated_utc=stamp(), completed=n, total=len(jobs),
                    elapsed_seconds=round(time.time() - started, 1), last_source=spec['source'])
                write(OUT / 'status.json', status)
                print(json.dumps(status), flush=True)
    for version, index in indexes.items():
        for split, expected in index['records'].items():
            assert counts[version, split]['indexed_rows'] == expected
    checked = verify_witnesses(witnesses)
    summary = dict(status='passed', finished_utc=stamp(), bindings=bindings,
        references=reference_provenance, unique_shards_verified=len(jobs), witnesses_replayed=checked,
        elapsed_seconds=round(time.time() - started, 1), datasets={})
    for version in indexes:
        summary['datasets'][version] = {}
        for split in ('train', 'valid', 'train_or_valid'):
            selected = hits[version, split] if split != 'train_or_valid' else {
                k: hits[version, 'train'][k] | hits[version, 'valid'][k] for k in KINDS}
            summary['datasets'][version][split] = render(refs, rows, selected)
    summary['scan_counts'] = {v: {s: dict(counts[v, s]) for s in ('train', 'valid')} for v in indexes}
    summary['limitations'] = ['Index membership does not estimate AUROC inflation or individual batch consumption.',
        'Near95 is global normalized edit similarity, not local identity or a biological novelty claim.',
        'CDR3 exact keys reuse the existing benchmark junction/core normalization; full chains are observed strings.',
        'Repertoire exposure without the test peptide is distinguished from exact labelled binding-example exposure.',
        'This audit covers final-checkpoint train/valid indexes; no new all-history or external-corpus certification.']
    write(OUT / 'summary.json', summary)
    write(OUT / 'shard_verification.json', receipts)
    with (OUT / 'witnesses.tsv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['version', 'pretrain_split', 'kind', 'matched_value',
            'path', 'resolved_path', 'byte_offset', 'line', 'source', 'split', 'relation'], delimiter='\t')
        writer.writeheader()
        for (version, split, kind, value), witness in sorted(witnesses.items()):
            writer.writerow(dict(version=version, pretrain_split=split, kind=kind, matched_value=value, **witness))
    with (OUT / 'test_row_overlap.tsv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['version', 'cohort', 'csv_row', 'label'] +
            [s + '/' + k for s in ('train', 'valid') for k in KINDS], delimiter='\t')
        writer.writeheader()
        for version in indexes:
            for cohort, records in rows.items():
                for row in records:
                    flags = dict(version=version, cohort=cohort, csv_row=row['csv_row'], label=row['label'])
                    for split in ('train', 'valid'):
                        for kind in KINDS:
                            exact = dict(zip(NEAR, ('longa', 'longb', 'longab', 'longab_epitope'))).get(kind, kind)
                            flags[split + '/' + kind] = int(row['keys'][exact] in hits[version, split][kind])
                    writer.writerow(flags)
    write(OUT / 'verification.json', dict(status='passed', all_shard_sha_and_offsets_verified=True,
        all_checkpoint_and_index_bindings_verified=True, independently_replayed_witnesses=checked,
        files={p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.suffix in ('.json', '.tsv')
               and p.name not in ('verification.json', 'status.json')}))
    write(OUT / 'status.json', dict(status='passed', finished_utc=stamp(), completed=len(jobs), total=len(jobs),
        elapsed_seconds=summary['elapsed_seconds']))
    for version in indexes:
        print(version, 'unseen train_or_valid', json.dumps(
            summary['datasets'][version]['train_or_valid']['unseen_independent/fold1']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    check()
    if not args.check:
        main(args.workers)
