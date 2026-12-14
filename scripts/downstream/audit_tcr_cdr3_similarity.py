"""Check CDR3 core similarity in the actual final V8/V9 pretraining indexes.

Activate /project_c20250601/251105016/conda/envs/pllm, then from repository root:
  USE_TF=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m scripts.downstream.audit_tcr_cdr3_similarity --workers 12
Writes a new audit only. Core thresholds use global normalized Levenshtein;
paired hits require both observed cores in the same indexed training record.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from scripts.downstream import audit_tcr_longab_exposure as old

ROOT, PRIOR = old.ROOT, old.OUT
OUT = ROOT / 'output/tcr_cdr3_exposure_v8_v9_final300000_20261101'
METRICS = {k + '_exact': k for k in ('cdr3a', 'cdr3b', 'cdr3ab')}
for cutoff in (80, 95):
    METRICS.update({k + f'_ge{cutoff}': k for k in ('cdr3a', 'cdr3b', 'cdr3ab', 'cdr3ab_epitope')})
UNION, CHOICES, PAIR_BY_A = {}, {}, {}


def init(refs):
    global UNION, CHOICES, PAIR_BY_A
    UNION = {k: set().union(*(r[k] for r in refs.values()))
             for k in ('cdr3a', 'cdr3b', 'cdr3ab', 'cdr3ab_epitope')}
    CHOICES = {k: tuple(sorted(UNION[k])) for k in ('cdr3a', 'cdr3b')}
    PAIR_BY_A = defaultdict(list)
    for pair in UNION['cdr3ab']:
        a, b = pair.split('|')
        PAIR_BY_A[a].append((b, pair))
    near.cache_clear()


@lru_cache(maxsize=50000)
def near(kind, core):
    return tuple((reference, score) for reference, score, _ in process.extract(
        core, CHOICES[kind], scorer=Levenshtein.normalized_similarity,
        score_cutoff=.8, limit=None))


def matches(keys):
    found = {}
    for role in ('cdr3a', 'cdr3b', 'cdr3ab'):
        if keys.get(role) in UNION[role]:
            found[role + '_exact'] = {keys[role]: (1., 1.)}
    aa = dict(near('cdr3a', keys['cdr3a'])) if keys.get('cdr3a') else {}
    bb = dict(near('cdr3b', keys['cdr3b'])) if keys.get('cdr3b') else {}
    for cutoff in (80, 95):
        threshold = cutoff / 100
        for kind, scores in (('cdr3a', aa), ('cdr3b', bb)):
            values = {r: (s, s) for r, s in scores.items() if s >= threshold}
            if values:
                found[kind + f'_ge{cutoff}'] = values
    # Reference pair adjacency avoids a Cartesian product of nearby single chains.
    for a, sa in aa.items():
        for b, pair in PAIR_BY_A.get(a, ()):
            sb = bb.get(b)
            if sb is None:
                continue
            for cutoff in (80, 95):
                if min(sa, sb) < cutoff / 100:
                    continue
                found.setdefault(f'cdr3ab_ge{cutoff}', {})[pair] = (sa, sb)
                if 'epitope' in keys:
                    value = pair + '|' + keys['epitope']
                    if value in UNION['cdr3ab_epitope']:
                        found.setdefault(f'cdr3ab_epitope_ge{cutoff}', {})[value] = (sa, sb)
    return found


def scan(spec):
    offsets = np.load(spec['index'], allow_pickle=False)
    assert len(offsets) == spec['records'] and old.sha(spec['index']) == spec['index_sha256']
    assert len(offsets) < 2 or np.all(offsets[1:] > offsets[:-1])
    hits, witnesses = {k: set() for k in METRICS}, {}
    counts, issues = Counter(), Counter()
    digest = hashlib.sha256()
    cursor = position = line = 0
    with open(spec['path'], 'rb') as handle:
        for raw in handle:
            digest.update(raw); offset = position; position += len(raw); line += 1
            if cursor == len(offsets) or int(offsets[cursor]) != offset:
                continue
            cursor += 1
            if b'tcr_alpha' not in raw and b'tcr_beta' not in raw:
                continue
            row = json.loads(raw)
            keys, warnings = old.training_keys(row)
            issues.update(warnings)
            counts['rows_with_alpha_core'] += 'cdr3a' in keys
            counts['rows_with_beta_core'] += 'cdr3b' in keys
            counts['rows_with_both_cores'] += 'cdr3ab' in keys
            for kind, values in matches(keys).items():
                hits[kind].update(values)
                counts['rows_with_' + kind] += 1
                for value, (sa, sb) in values.items():
                    prior = witnesses.get((kind, value))
                    if prior and prior['score_min'] >= min(sa, sb):
                        continue
                    witnesses[kind, value] = dict(path=spec['path'], byte_offset=offset, line=line,
                        source=spec['source'], split=spec['split'],
                        relation=row.get('labels', {}).get('relation', 'absent'),
                        training_alpha_core=keys.get('cdr3a', ''), training_beta_core=keys.get('cdr3b', ''),
                        score_a=sa, score_b=sb, score_min=min(sa, sb))
    assert cursor == len(offsets) and line == spec['original_records']
    assert digest.hexdigest() == spec['sha256']
    return dict(hits=hits, witnesses=witnesses, counts=dict(counts), issues=dict(issues), records=cursor)


def prior_long_witness_check(refs):
    """Describe saved long-near witnesses, not all possible long-near records."""
    unseen = refs['unseen_independent/fold1']
    pairs = {r['keys']['longab']: r['keys']['cdr3ab'] for r in old.load_refs()[1]['unseen_independent/fold1']}
    selected, handles = {}, {}
    with (PRIOR / 'witnesses.tsv').open() as f:
        for witness in csv.DictReader(f, delimiter='\t'):
            if witness['kind'] != 'longab_near95' or witness['matched_value'] not in unseen['longab']:
                continue
            path = witness['path']
            if path not in handles:
                handles[path] = open(path, 'rb')
            handle = handles[path]; handle.seek(int(witness['byte_offset']))
            keys, _ = old.training_keys(json.loads(handle.readline()))
            a, b = pairs[witness['matched_value']].split('|')
            sa = Levenshtein.normalized_similarity(a, keys.get('cdr3a', ''))
            sb = Levenshtein.normalized_similarity(b, keys.get('cdr3b', ''))
            key = (witness['version'], witness['matched_value'])
            prior = selected.get(key)
            if prior and prior['score_min'] >= min(sa, sb):
                continue
            selected[key] = dict(witness=witness, test_alpha_core=a, test_beta_core=b,
                training_alpha_core=keys.get('cdr3a', ''), training_beta_core=keys.get('cdr3b', ''),
                score_a=sa, score_b=sb, score_min=min(sa, sb))
    for f in handles.values():
        f.close()
    result = {}
    for version in ('v8', 'v9'):
        values = [v for (ver, _), v in selected.items() if ver == version]
        assert len(values) == 426
        result[version] = dict(saved_long_near_pairs=len(values),
            cdr3_both_ge80=sum(v['score_min'] >= .8 for v in values),
            cdr3_both_ge95=sum(v['score_min'] >= .95 for v in values),
            examples=sorted(values, key=lambda v: v['score_min'])[:5])
    old.write(OUT / 'prior_long_witness_cdr3.json', dict(scope='Representative saved long95 witnesses only; not exhaustive joint long/CDR3 matching', datasets=result))
    print('Saved long-near witnesses:', json.dumps({k: {a: b for a, b in v.items() if a != 'examples'} for k, v in result.items()}), flush=True)


def verify(witnesses):
    handles = {}
    try:
        for (version, split, kind, reference), w in witnesses.items():
            if w['path'] not in handles:
                handles[w['path']] = open(w['path'], 'rb')
            f = handles[w['path']]; f.seek(w['byte_offset'])
            row = json.loads(f.readline())
            observed = {}
            for i, (role, sequence) in enumerate(zip(row['chain_roles'], row['chains'])):
                mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask')
                observed[role] = sequence if mask is None else ''.join(x for x, m in zip(sequence, mask) if not m)
            role = METRICS[kind]
            threshold = 100 if kind.endswith('_exact') else int(kind.rsplit('ge', 1)[1])
            parts = reference.split('|')
            for i, core_role in enumerate(('cdr3a', 'cdr3b') if role.startswith('cdr3ab') else (role,)):
                actual = w['training_alpha_core' if core_role == 'cdr3a' else 'training_beta_core']
                assert actual and actual in observed['tcr_alpha' if core_role == 'cdr3a' else 'tcr_beta']
                ref = parts[i]
                distance = Levenshtein.distance(ref, actual)
                assert 100 * distance <= (100 - threshold) * max(len(ref), len(actual))
            if role.endswith('_epitope'):
                assert parts[-1] == observed['peptide']
    finally:
        for f in handles.values():
            f.close()
    return len(witnesses)


def main(workers):
    started = time.time()
    OUT.mkdir(exist_ok=True)
    refs, rows, reference_provenance = old.load_refs()
    init(refs)
    assert Levenshtein.normalized_similarity('A' * 10, 'A' * 8 + 'GG') >= .8
    assert Levenshtein.normalized_similarity('A' * 10, 'A' * 7 + 'GGG') < .8
    parent_plan = json.loads((PRIOR / 'plan.json').read_text())
    indexes = {}
    for version, binding in parent_plan['bindings'].items():
        assert old.sha(binding['index']) == binding['index_sha256']
        indexes[version] = json.loads(Path(binding['index']).read_text())
        assert old.sha(Path(binding['checkpoint']) / 'model.safetensors') == binding['model_sha256']
    plan = dict(created_utc=old.stamp(), scope='All official others test views; observed normalized CDR3 cores',
        metrics=METRICS, bindings=parent_plan['bindings'], references=reference_provenance,
        script_sha256=old.sha(__file__), parent_audit_sha256=old.sha(PRIOR / 'FINAL_VERIFIED.json'),
        thresholds='global normalized Levenshtein >=80% and >=95%; paired chains in same row',
        unresolved='Unparsed observed alpha cores are counted separately; no imputation')
    assert not (OUT / 'summary.json').exists(), 'Completed audit exists; do not overwrite.'
    old.write(OUT / 'plan.json', plan)
    prior_long_witness_check(refs)
    jobs, members = {}, defaultdict(list)
    for version, index in indexes.items():
        for spec in index['shards']:
            key = (str(Path(spec['path']).resolve()), spec['sha256'], spec['index_sha256'], spec['split'])
            jobs.setdefault(key, spec); members[key].append((version, spec['split']))
    hits = {(v, s): {k: set() for k in METRICS} for v in indexes for s in ('train', 'valid')}
    counts, witnesses, receipts = defaultdict(Counter), {}, []
    old.write(OUT / 'status.json', dict(status='running', completed=0, total=len(jobs)))
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(refs,)) as pool:
        futures = {pool.submit(scan, spec): key for key, spec in jobs.items()}
        for n, future in enumerate(as_completed(futures), 1):
            key = futures[future]; spec = jobs[key]; result = future.result()
            receipts.append(dict(spec=spec, members=members[key], records=result['records'],
                counts=result['counts'], issues=result['issues']))
            for version, split in members[key]:
                counts[version, split].update(result['counts'])
                counts[version, split]['indexed_rows'] += result['records']
                for kind, values in result['hits'].items():
                    hits[version, split][kind].update(values)
                for (kind, value), w in result['witnesses'].items():
                    wkey = (version, split, kind, value)
                    if wkey not in witnesses or witnesses[wkey]['score_min'] < w['score_min']:
                        witnesses[wkey] = w
            if n % 10 == 0 or n == len(jobs):
                status = dict(status='running', completed=n, total=len(jobs), elapsed_seconds=round(time.time()-started,1), updated_utc=old.stamp())
                old.write(OUT / 'status.json', status); print(json.dumps(status), flush=True)
    for version, index in indexes.items():
        for split, total in index['records'].items():
            assert counts[version, split]['indexed_rows'] == total
    checked = verify(witnesses)
    report = dict(status='passed', bindings=plan['bindings'], references=reference_provenance,
        metric=plan['thresholds'], unique_shard_index_combinations=len(jobs),
        witnesses_replayed=checked, datasets={},
        limitation='Confirmed matches on extractable observed CDR3 cores; 47 unresolved-alpha index memberships require the supplementary bound check.')
    previous = json.loads((PRIOR / 'summary.json').read_text())
    for version in indexes:
        report['datasets'][version] = {}
        for split in ('train', 'valid', 'train_or_valid'):
            selected = hits[version, split] if split != 'train_or_valid' else {k: hits[version,'train'][k] | hits[version,'valid'][k] for k in METRICS}
            report['datasets'][version][split] = {}
            for cohort, bank in refs.items():
                metrics = {}
                for kind, refkind in METRICS.items():
                    values = bank[refkind] & selected[kind]
                    test_rows = [r for r in rows[cohort] if r['keys'][refkind] in values]
                    metrics[kind] = dict(unique_reference=len(bank[refkind]), unique_overlapping=len(values),
                        overlapping_test_rows=len(test_rows), positive_test_rows=sum(r['label'] for r in test_rows), test_rows=len(rows[cohort]))
                    if kind.endswith('_exact'):
                        assert len(values) == previous['datasets'][version][split][cohort][refkind]['unique_overlapping']
                report['datasets'][version][split][cohort] = metrics
    old.write(OUT / 'summary.json', report)
    old.write(OUT / 'shard_verification.json', receipts)
    with (OUT / 'witnesses.tsv').open('w') as f:
        fields = ['version','pretrain_split','kind','reference','path','byte_offset','line','source','split','relation',
                  'training_alpha_core','training_beta_core','score_a','score_b','score_min']
        writer = csv.DictWriter(f, fieldnames=fields, delimiter='\t'); writer.writeheader()
        for (version, split, kind, value), w in sorted(witnesses.items()):
            writer.writerow(dict(version=version, pretrain_split=split, kind=kind, reference=value, **w))
    old.write(OUT / 'verification.json', dict(status='passed', exact_counts_match_prior_audit=True,
        witnesses_replayed=checked, script_sha256=old.sha(__file__),
        files_sha256={p.name:old.sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ('verification.json','status.json')}))
    old.write(OUT / 'status.json', dict(status='passed', completed=len(jobs), total=len(jobs), finished_utc=old.stamp(), elapsed_seconds=round(time.time()-started,1)))
    for version in indexes:
        print(version, 'unseen', json.dumps(report['datasets'][version]['train_or_valid']['unseen_independent/fold1']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    main(parser.parse_args().workers)
