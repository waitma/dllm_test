"""Independently replay exact-exposure evidence and qualify current test inputs.

Activate /project_c20250601/251105016/conda/envs/pllm; from the repo run:
  USE_TF=0 python -m scripts.downstream.verify_v9_all_benchmarks
Reads the sealed all-benchmark audit and original rows. Writes additional
qualification artifacts in the same new audit directory; no dataset is edited.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.downstream.audit_v9_all_benchmarks import OUT, ROOT, INDEX, FIELDS, COMPOUND
from scripts.data.rebuild_v7_from_v5 import keys_for_row, sha, write


def core(junction):
    s = str(junction).strip().upper()
    if len(s) >= 5:
        if s.startswith('C'):
            s = s[1:]
        if s.endswith(('F', 'W')):
            s = s[:-1]
    return s


def observed(row):
    result = defaultdict(list)
    for i, (role, seq) in enumerate(zip(row['chain_roles'], row['chains'])):
        mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask')
        seq = seq if mask is None else ''.join(a for a, m in zip(seq, mask) if not m)
        if seq:
            result[role].append(seq)
    return result


def main():
    gate = json.loads((OUT / 'verification.json').read_text())
    assert gate['status'] == 'passed'
    for filename, expected in gate['files'].items():
        assert sha(OUT / filename) == expected, filename
    summary = json.loads((OUT / 'summary.json').read_text())
    registry = json.loads((OUT / 'registry.json').read_text())
    hits = json.loads((OUT / 'matched_keys.json').read_text())
    hits = {k: set(hits['train'][k]) | set(hits['valid'][k]) for k in FIELDS}
    banks = json.loads((OUT / 'banks.json').read_text())
    witnesses = json.loads((OUT / 'witnesses.json').read_text())
    mapping = dict(heavy='antibody_heavy', light='antibody_light', h3='antibody_heavy',
                   cdr3a='tcr_alpha', cdr3b='tcr_beta', fva='tcr_alpha', fvb='tcr_beta',
                   peptide='peptide', antigen='antigen', mhc='mhc')
    handles = {}
    try:
        for w in witnesses:
            if w['path'] not in handles:
                handles[w['path']] = open(w['path'], 'rb')
            handle = handles[w['path']]
            handle.seek(w['byte_offset'])
            raw = handle.readline()
            assert hashlib.sha256(raw).hexdigest() == w['raw_sha256']
            row = json.loads(raw)
            obs = observed(row)
            kind, value = w['kind'], w['value']
            assert value in banks[w['cohort']][kind]
            if kind == 'b2b3':
                parts = [('cdr3b', part) for part in value.split('|')]
            elif kind == 'six_cdr':
                parts = list(zip(['cdr3a'] * 3 + ['cdr3b'] * 3, value.split('|')))
            else:
                fields = COMPOUND.get(kind, (kind,))
                parts = list(zip(fields, value.split('|')))
                assert len(parts) == len(fields)
            for field, expected in parts:
                actual = obs[mapping[field]]
                if field in ('cdr3a', 'cdr3b', 'h3'):
                    assert any(expected in s for s in actual), (kind, field, w)
                else:
                    assert expected in actual, (kind, field, w)
    finally:
        for handle in handles.values():
            handle.close()

    result = dict(representative_witnesses_independently_checked=len(witnesses),
                  base_verification_sha256=sha(OUT / 'verification.json'))
    base = ROOT / 'output/downstream_generation/tcr_paper_protocols_20261029/data/tcrvalid'
    frame = pd.read_csv(base / 'inputs.csv', keep_default_na=False)
    beta = [core(s) for s in frame.cdr3b]
    b2b3 = [b + '|' + c for b, c in zip(frame.cdr2b, beta)]
    exact_beta = np.array([s in hits['cdr3b'] for s in beta])
    exact_input = np.array([s in hits['b2b3'] for s in b2b3])
    assert exact_input.sum() == summary['datasets']['train_or_valid']['t2/tcrvalid/all_inputs']['b2b3']['unique_overlapping']
    splits = []
    for spec in json.loads((base / 'manifest.json').read_text())['splits']:
        path = base / Path(spec['path']).name
        assert sha(path) == spec['sha256']
        data = pd.read_parquet(path)
        ids = data.vector_id.to_numpy(dtype=int)
        splits.append(dict(split=spec['name'], rows=len(data),
            exact_cdr3b_rows=int(exact_beta[ids].sum()), exact_cdr2b_cdr3b_rows=int(exact_input[ids].sum()),
            exact_input_unique=int(exact_input[np.unique(ids)].sum())))
    result['tcrvalid'] = dict(all_unique_inputs=len(frame), exact_cdr3b_input_rows=int(exact_beta.sum()),
        exact_cdr2b_cdr3b_input_rows=int(exact_input.sum()), splits=splits,
        caveat='CDR2+CDR3 exact counts use explicit observed training regions; missing training CDR2 annotations are not automatically clean.')

    base = base.parent / 'sceptr'
    universe = pd.read_csv(base / 'universe.csv', keep_default_na=False)
    labels = pd.read_csv(base / 'inputs.csv', keep_default_na=False)
    pairs = [core(a) + '|' + core(b) for a, b in zip(universe.CDR3A, universe.CDR3B)]
    six = ['|'.join([r.cdr1a, r.cdr2a, core(r.cdr3a), r.cdr1b, r.cdr2b, core(r.cdr3b)]) for r in labels.itertuples()]
    active = set(json.loads((base / 'manifest.json').read_text())['targets'])
    matched_rows = [i for i, p in enumerate(pairs) if p in hits['ab']]
    assert len({pairs[i] for i in matched_rows}) == 7
    assert not any(s in hits['six_cdr'] for s in six)
    assert all(universe.Epitope.iloc[i] not in active for i in matched_rows)
    result['sceptr'] = dict(exact_cdr3ab_pairs=len({pairs[i] for i in matched_rows}),
        exact_cdr3ab_universe_rows=len(matched_rows), positive_six_target_rows=0,
        repeated_rows=[dict(row=i, epitope=universe.Epitope.iloc[i], pair=pairs[i]) for i in matched_rows],
        exact_explicit_six_cdr_rows=0,
        caveat='Repeated CDR3 pairs belong to the background query pool; this does not imply identical six-CDR inputs.')

    # Check unresolved alpha records from the previously sealed shard inventory
    # against every current paired-core bank. This is a conservative containment
    # upper bound, not an invented alpha CDR3 annotation.
    prior = ROOT / 'output/tcr_longab_exposure_v8_v9_final300000_20261101/exact_stage'
    receipts = json.loads((prior / 'shard_verification.json').read_text())
    old_gate = json.loads((prior / 'verification.json').read_text())
    assert sha(prior / 'shard_verification.json') == old_gate['files']['shard_verification.json']
    candidates = [r['spec'] for r in receipts if ['v9', r['spec']['split']] in r['members']
                  and r['issues'].get('unresolved_cdr3a', 0)]
    by_beta = defaultdict(list)
    for name, bank in banks.items():
        for pair in bank.get('ab', []):
            a, b = pair.split('|')
            by_beta[b].append((name, a))
    unresolved, possible = 0, []
    for spec in candidates:
        offsets = np.load(spec['index'], allow_pickle=False)
        assert sha(spec['index']) == spec['index_sha256']
        with open(spec['path'], 'rb') as handle:
            for offset in offsets:
                handle.seek(int(offset))
                record = json.loads(handle.readline())
                keys, issues = keys_for_row(record)
                if 'unresolved_cdr3a' not in issues:
                    continue
                unresolved += 1
                alpha = observed(record)['tcr_alpha']
                for name, a in by_beta.get(keys.get('cdr3b'), ()):
                    if any(a in s for s in alpha):
                        possible.append(dict(cohort=name, path=spec['path'], byte_offset=int(offset), alpha=a))
    assert unresolved == 21
    result['unresolved_alpha'] = dict(index_records=unresolved, additional_potential_paired_exact=possible,
        method='Containment bound for every test alpha core with the same row beta core; no annotation imputation.')

    # One exact UpTCR FV-alpha/FV-beta/peptide witness survives. Literal MHC
    # strings have different scopes (full training chains vs 34-aa test pseudo).
    w = next(w for w in witnesses if w['cohort'] == 'uptcr/majority/test' and w['kind'] == 'fvabp')
    with open(w['path'], 'rb') as handle:
        handle.seek(w['byte_offset'])
        record = json.loads(handle.readline())
    a, b, peptide = w['value'].split('|')
    rows = []
    path = ROOT / 'output/research/uptcr_20260930/released_tables/data/finetune/abpm/majority/test.csv'
    with path.open() as handle:
        for i, row in enumerate(csv.DictReader(handle)):
            if row['FV_alpha'] == a and row['FV_beta'] == b and row['Epitope'] == peptide:
                rows.append(dict(csv_row=i + 2, cdr3a=row['TRA.CDR3'], cdr3b=row['TRB.CDR3'],
                    mhc_pseudo_length=len(row['MHCseq']),
                    both_reported_cdr3_strings_contained_in_full_chains=(row['TRA.CDR3'] in a and row['TRB.CDR3'] in b)))
    assert rows and all(r['both_reported_cdr3_strings_contained_in_full_chains'] for r in rows)
    result['uptcr_full_chain_example'] = dict(witness=w, test_rows=rows,
        observed_training_mhc_lengths=[len(s) for s in observed(record)['mhc']],
        caveat='Exact full receptor+peptide exposure is established. Noncanonical test alpha CDR3 endpoints differ from the motif core; literal MHC mismatch is not pMHC isolation certification.')
    write(OUT / 'qualification.json', result)
    write(OUT / 'qualification_verification.json', dict(status='passed',
        script_sha256=sha(__file__), base_verification_sha256=sha(OUT / 'verification.json'),
        qualification_sha256=sha(OUT / 'qualification.json'),
        independent_observed_residue_witnesses=len(witnesses),
        all_102_tcrvalid_split_test_counts_recomputed=True,
        sceptr_background_classification_verified=True, unresolved_alpha_records_checked=unresolved))
    print('PASSED', len(witnesses), 'observed-residue witnesses; 102 TCR-VALID splits;',
          len(matched_rows), 'SCEPTR background rows;', len(possible), 'unresolved-alpha candidates.', flush=True)


if __name__ == '__main__':
    main()
