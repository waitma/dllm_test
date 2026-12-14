"""Count exact T1 others cleanup costs without editing training/test data.

Activate /project_c20250601/251105016/conda/envs/pllm, then from the repo run:
  USE_TF=0 python -m scripts.downstream.estimate_tcr_seen_exact_cleanup --workers 6
Writes output/tcr_seen_exact_cleanup_estimate_v8_v9_20261103 only. Reuses the
sealed final-300000 audit's negative shards after rechecking data/offset hashes;
all potentially matching shards are parsed again and every removal is replayed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.downstream import audit_tcr_longab_exposure as audit

ROOT = audit.ROOT
PRIOR = audit.OUT / 'exact_stage'
OUT = ROOT / 'output/tcr_seen_exact_cleanup_estimate_v8_v9_20261103'
KINDS = tuple(k for k in audit.PARTS if k.endswith('_epitope'))
POLICIES = KINDS + ('either_cdr3_epitope', 'both_single_cdr3_epitope')
BANKS = {}


def init(banks):
    global BANKS
    BANKS = banks


def spec_identity(spec):
    return (str(Path(spec['path']).resolve()), spec['sha256'], spec['index_sha256'],
            spec['split'], spec['source'], spec['records'], spec['original_records'])


def match(keys):
    result = {}
    for scope, banks in BANKS.items():
        flags = [k for k in KINDS if keys.get(k) in banks[k]]
        alpha, beta = 'cdr3a_epitope' in flags, 'cdr3b_epitope' in flags
        if alpha or beta:
            flags.append('either_cdr3_epitope')
        if alpha and beta:
            flags.append('both_single_cdr3_epitope')
        if flags:
            result[scope] = flags
    return result


def scan(receipt):
    spec = receipt['spec']
    offsets = np.load(spec['index'], allow_pickle=False)
    assert audit.sha(spec['index']) == spec['index_sha256']
    assert len(offsets) == spec['records']
    assert len(offsets) < 2 or bool(np.all(offsets[1:] > offsets[:-1]))
    candidate = any(receipt['counts'].get('rows_with_' + k, 0) for k in KINDS)
    rows = []
    if candidate:
        digest = hashlib.sha256()
        cursor = position = line = 0
        with open(spec['path'], 'rb') as handle:
            for raw in handle:
                digest.update(raw)
                offset = position
                position += len(raw)
                line += 1
                if cursor == len(offsets) or int(offsets[cursor]) != offset:
                    continue
                cursor += 1
                if b'tcr_alpha' not in raw and b'tcr_beta' not in raw:
                    continue
                row = json.loads(raw)
                assert row['split'] == spec['split']
                keys, _ = audit.training_keys(row)
                matches = match(keys)
                if matches:
                    used = {k for flags in matches.values() for k in flags if k in KINDS}
                    rows.append(dict(path=spec['path'], byte_offset=offset, line=line,
                        raw_sha256=hashlib.sha256(raw).hexdigest(), source=spec['source'],
                        relation=row.get('labels', {}).get('relation', 'absent'),
                        matches=matches, keys={k: keys[k] for k in used}))
        assert cursor == spec['records'] and line == spec['original_records']
        actual_sha = digest.hexdigest()
    else:
        # The sealed prior audit proved these shards have no candidate of any
        # relevant exact kind. Identical files/offsets and normalization retain
        # that result without repeating millions of irrelevant JSON parses.
        actual_sha = audit.sha(spec['path'])
    assert actual_sha == spec['sha256'], spec['path']
    for kind in KINDS:
        n = sum(kind in r['matches'].get('all_others_tests', ()) for r in rows)
        assert n == receipt['counts'].get('rows_with_' + kind, 0), (spec['path'], kind, n)
    return dict(rows=rows, parsed=candidate, sha256=actual_sha)


def count_row(counts, version, split, row):
    for scope, flags in row['matches'].items():
        for policy in flags:
            counts[version, split, scope, policy] += 1


def replay(ledger):
    counts, handles, seen = Counter(), {}, set()
    try:
        with ledger.open() as handle:
            for row in csv.DictReader(handle, delimiter='\t'):
                identity = (row['version'], row['pretrain_split'],
                            str(Path(row['path']).resolve()), int(row['byte_offset']))
                assert identity not in seen, identity
                seen.add(identity)
                source = handles.setdefault(row['path'], None)
                if source is None:
                    source = handles[row['path']] = open(row['path'], 'rb')
                source.seek(int(row['byte_offset']))
                raw = source.readline()
                assert hashlib.sha256(raw).hexdigest() == row['raw_sha256']
                record = json.loads(raw)
                keys, _ = audit.training_keys(record)
                matches = json.loads(row['matches'])
                assert match(keys) == matches
                assert record['split'] == row['pretrain_split']
                assert record.get('labels', {}).get('relation', 'absent') == row['relation']
                # Independent observed-residue check of each exact match.
                observed = {}
                for i, (role, seq) in enumerate(zip(record['chain_roles'], record['chains'])):
                    mask = record.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask')
                    observed[role] = seq if mask is None else ''.join(a for a, m in zip(seq, mask) if not m)
                for kind, value in json.loads(row['matched_keys']).items():
                    assert keys[kind] == value
                    for part, expected in zip(audit.PARTS[kind], value.split('|')):
                        role = dict(a='tcr_alpha', b='tcr_beta', la='tcr_alpha',
                                    lb='tcr_beta', p='peptide')[part]
                        actual = observed[role]
                        assert expected in actual if part in ('a', 'b') else expected == actual
                count_row(counts, row['version'], row['pretrain_split'], dict(matches=matches))
    finally:
        for handle in handles.values():
            if handle is not None:
                handle.close()
    return counts, len(seen)


def main(workers):
    started = time.time()
    OUT.mkdir(exist_ok=True)
    verification = json.loads((PRIOR / 'verification.json').read_text())
    assert verification['status'] == 'passed'
    for name, expected in verification['files'].items():
        assert audit.sha(PRIOR / name) == expected, name
    prior = json.loads((PRIOR / 'summary.json').read_text())
    plan = json.loads((PRIOR / 'plan.json').read_text())
    assert audit.sha(ROOT / 'scripts/downstream/audit_tcr_longab_exposure.py') == plan['script_sha256']
    for path, expected in plan['dependency_sha256'].items():
        assert audit.sha(path) == expected, ('normalization changed', path)
    assert audit.sha(plan['archive']) == plan['archive_sha256']
    refs, test_rows, provenance = audit.load_refs()
    assert provenance == plan['references']
    scopes = {cohort: [cohort] for cohort in refs}
    scopes.update(seen_test_union=[c for c in refs if c.startswith('seen_test/')],
        seen_union=[c for c in refs if c.startswith('seen_')], all_others_tests=list(refs))
    banks = {scope: {kind: set().union(*(refs[c][kind] for c in cohorts)) for kind in KINDS}
             for scope, cohorts in scopes.items()}
    init(banks)
    indexes = {}
    for version, binding in prior['bindings'].items():
        assert audit.sha(binding['index']) == binding['index_sha256']
        assert audit.sha(Path(binding['checkpoint']) / 'model.safetensors') == binding['model_sha256']
        index = indexes[version] = json.loads(Path(binding['index']).read_text())
        assert index['records'] == binding['records']
        for field in ('manifest', 'binding'):
            assert audit.sha(index[field]) == index[field + '_sha256']
    receipts = json.loads((PRIOR / 'shard_verification.json').read_text())
    expected_specs = {v: {spec_identity(s) for s in idx['shards']}
                      for v, idx in indexes.items()}
    checked_offsets = set()
    for index in indexes.values():
        for spec in index['shards']:
            if spec['index'] not in checked_offsets:
                assert audit.sha(spec['index']) == spec['index_sha256']
                checked_offsets.add(spec['index'])
    receipt_specs = defaultdict(set)
    for receipt in receipts:
        for version, split in receipt['members']:
            assert receipt['spec']['split'] == split
            receipt_specs[version].add(spec_identity(receipt['spec']))
    assert dict(receipt_specs) == expected_specs
    audit.write(OUT / 'plan.json', dict(created_utc=audit.stamp(), script=str(Path(__file__).resolve()),
        script_sha256=audit.sha(__file__), prior_verification_sha256=audit.sha(PRIOR / 'verification.json'),
        bindings=prior['bindings'], scope_cohorts=scopes, policies=list(POLICIES),
        semantics='Exact observed normalized CDR3 core/long-chain plus identical epitope; ignore relation when filtering; each indexed record counted once per policy/scope.',
        scope_sizes={s: {k: len(v) for k, v in bank.items()} for s, bank in banks.items()},
        pruning='Reuse sealed negative audit results after rehashing every shard and offset index; reparse every potentially matching shard.',
        workers=workers))
    audit.write(OUT / 'status.json', dict(status='running', completed=0, total=len(receipts)))
    counts, details, verified_rows = Counter(), Counter(), Counter()
    hits = defaultdict(set)
    shard_report = []
    ledger = OUT / 'removal_candidates.tsv'
    fields = ['version', 'pretrain_split', 'path', 'byte_offset', 'line', 'source',
              'relation', 'raw_sha256', 'matches', 'matched_keys']
    with ledger.open('w') as handle, ProcessPoolExecutor(max_workers=workers, initializer=init,
                                                      initargs=(banks,)) as pool:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        futures = {pool.submit(scan, receipt): receipt for receipt in receipts}
        for n, future in enumerate(as_completed(futures), 1):
            receipt = futures[future]
            result = future.result()
            spec = receipt['spec']
            shard_report.append(dict(path=spec['path'], index=spec['index'],
                members=receipt['members'], sha256=result['sha256'],
                indexed_records=spec['records'], reparsed=result['parsed'],
                candidate_records=len(result['rows'])))
            for version, split in receipt['members']:
                verified_rows[version, split] += spec['records']
                for row in result['rows']:
                    count_row(counts, version, split, row)
                    for scope, flags in row['matches'].items():
                        for policy in flags:
                            details[version, split, scope, policy, row['source'], row['relation']] += 1
                    for kind, value in row['keys'].items():
                        hits[version, split, kind].add(value)
                    writer.writerow(dict(version=version, pretrain_split=split,
                        **{k: row[k] for k in ('path', 'byte_offset', 'line', 'source', 'relation', 'raw_sha256')},
                        matches=json.dumps(row['matches'], sort_keys=True),
                        matched_keys=json.dumps(row['keys'], sort_keys=True)))
            if n % 25 == 0 or n == len(receipts):
                status = dict(status='running', completed=n, total=len(receipts),
                              elapsed_seconds=round(time.time() - started, 1))
                audit.write(OUT / 'status.json', status)
                print(json.dumps(status), flush=True)
    replayed, ledger_rows = replay(ledger)
    assert replayed == counts
    rendered = {}
    for version, index in indexes.items():
        rendered[version] = {}
        for split in ('train', 'valid', 'train_or_valid'):
            parts = ('train', 'valid') if split == 'train_or_valid' else (split,)
            total = sum(index['records'][s] for s in parts)
            for s in parts:
                assert verified_rows[version, s] == index['records'][s]
            output = {}
            for scope in scopes:
                policies = {}
                for policy in POLICIES:
                    removed = sum(counts[version, s, scope, policy] for s in parts)
                    policies[policy] = dict(remove=removed, keep=total - removed,
                                           fraction=removed / total)
                a, b, either, both = [policies[k]['remove'] for k in
                    ('cdr3a_epitope', 'cdr3b_epitope', 'either_cdr3_epitope', 'both_single_cdr3_epitope')]
                assert either == a + b - both
                assert policies['cdr3ab_epitope']['remove'] <= both
                output[scope] = policies
            rendered[version][split] = dict(original_records=total, scopes=output)
            for cohort in refs:
                for kind in KINDS:
                    values = set().union(*(hits[version, s, kind] for s in parts))
                    actual = len(values & refs[cohort][kind])
                    assert actual == prior['datasets'][version][split][cohort][kind]['unique_overlapping']
            for s in parts:
                for kind in KINDS:
                    assert counts[version, s, 'all_others_tests', kind] == prior['scan_counts'][version][s].get('rows_with_' + kind, 0)
    summary = dict(status='passed', finished_utc=audit.stamp(), bindings=prior['bindings'],
        datasets=rendered, ledger_records_replayed=ledger_rows,
        shards_rehashed=len(receipts), candidate_shards_reparsed=sum(r['reparsed'] for r in shard_report),
        limitations=['Dry run: original data, official splits, predictions and model weights are unchanged.',
            'Scopes cover official others/AS tests, not the separate large cdr3b dataset or UpTCR.',
            'Repeated biological examples in different indexed records are separate removable records.',
            'Core normalization/observed residue rules match the sealed prior audit; no near-match filter.',
            'Final-checkpoint indexes do not certify all historical training data or predict AUROC changes.'])
    audit.write(OUT / 'summary.json', summary)
    audit.write(OUT / 'shard_verification.json', shard_report)
    with (OUT / 'by_source.tsv').open('w') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(['version', 'pretrain_split', 'scope', 'policy', 'source', 'relation', 'remove'])
        for key, count in sorted(details.items()):
            writer.writerow([*key, count])
    audit.write(OUT / 'verification.json', dict(status='passed', finished_utc=audit.stamp(),
        every_shard_and_offset_hash_verified=True, prior_audit_identity_verified=True,
        prior_removal_counts_and_test_overlap_counts_reproduced=True,
        every_candidate_row_replayed=True, ledger_rows=ledger_rows,
        union_inclusion_exclusion_verified=True,
        files={p.name: audit.sha(p) for p in OUT.iterdir() if p.is_file()
               and p.name not in ('verification.json', 'status.json')}))
    audit.write(OUT / 'status.json', dict(status='passed', finished_utc=audit.stamp(),
        completed=len(receipts), total=len(receipts), elapsed_seconds=round(time.time() - started, 1)))
    for version in indexes:
        for split in ('train', 'valid', 'train_or_valid'):
            for scope in ('seen_test_union', 'seen_independent/fold1', 'seen_union', 'all_others_tests'):
                print(version, split, scope, json.dumps(rendered[version][split]['scopes'][scope]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    main(parser.parse_args().workers)
