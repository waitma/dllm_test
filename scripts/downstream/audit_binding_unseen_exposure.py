"""Audit downstream unseen splits and their actual pretraining-index exposure.

Activate pllm, then run from /project_c20250601/251105016/project/dllm_test:
  python -m scripts.downstream.audit_binding_unseen_exposure --workers 12
Only output/tcr_binding_unseen_exposure_20261029 is written. Dataset rows and
weights are untouched. Index membership does not prove individual batch use.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.data.audit_tcr_exposure import benchmark_keys
from scripts.data.rebuild_v7_from_v5 import keys_for_row, sha, write
from downstream.benchmark.tcr_binding.retrained_protocol import (
    load_official_test, load_official_train, RETRAIN_DATA_ZIP,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/tcr_binding_unseen_exposure_20261029'
BANKS = ROOT / 'output/v7_from_v5_scaffold_20261015/test_scope_v2/banks.json'
INDEXES = {
    'V7': ROOT / 'output/bert_mlm_v7_300k_20261016/data/index_test_clean.json',
    'V7_CDR': ROOT / 'output/diffusion_bert287000_cdr_20261026/launch/index.json',
    'V8_R2': ROOT / 'output/bert_unbinding_v8_four_relations_from287000_20261026_r2/data/index.json',
    'V9': ROOT / 'output/tcrdesign_clustered_v9_20261028/data/index.json',
}
PROVENANCE = {
    'V7': ROOT / 'output/downstream_generation/diffusion_edit_v7_75m_step76500_single_gpu_20261023/checkpoint/run_provenance.json',
    'V7_CDR': ROOT / 'output/downstream_generation/diffusion_cdr_step57500_pairing_free_eos_20261029/checkpoint/run_provenance.json',
    'V8_R2': ROOT / 'output/downstream_generation/bert_v8_vfamily_step40000_20261027/checkpoint/run_provenance.json',
}
COHORTS = (
    'nm2025_official/cdr3b/unseen_independent/fold1',
    'nm2025_official/cdr3ab/unseen_independent/fold1',
    'uptcr/zero-shot/test',
)
REFS = None


def init(refs):
    global REFS
    REFS = refs


def normalize(value):
    return str(value).strip().upper().replace('-', '').replace('J', 'L')


def assert_bank(frame, cohort, kind):
    actual = defaultdict(set)
    for row in frame.to_dict('records'):
        if kind == 'generic':
            row = dict(cdr3b=row['CDR3B'], cdr3a=row.get('CDR3A'),
                       peptide=row['Epitope'], tcra=row.get('LongA'), tcrb=row.get('LongB'))
        keys, _ = benchmark_keys(row, kind)
        for role, value in keys.items():
            actual[role].add(value)
    assert dict(actual) == REFS[cohort], cohort


def downstream_splits():
    report = {}
    for track in ('cdr3b', 'cdr3ab'):
        cohort = f'nm2025_official/{track}/unseen_independent/fold1'
        test, _, meta = load_official_test(eval_set='unseen_independent', neg_source='AS', fold=1, track=track)
        assert_bank(test, cohort, 'generic')
        eps = set(test['Epitope'].map(normalize))
        folds = []
        for fold in range(1, 6):
            train, _, train_meta = load_official_train(neg_source='AS', fold=fold, track=track)
            train_eps = set(train['Epitope'].map(normalize))
            folds.append(dict(fold=fold, train=train_meta, train_unique_epitopes=len(train_eps),
                              test_epitopes_in_downstream_train=sorted(eps & train_eps)))
        report[cohort] = dict(test=meta, test_unique_epitopes=len(eps), folds=folds)
    import pandas as pd
    data = ROOT / 'output/research/uptcr_20260930/released_tables/data/finetune/abpm/zero-shot'
    frames = {s: pd.read_csv(data / f'{s}.csv', keep_default_na=False) for s in ('train', 'valid', 'test')}
    cohort = 'uptcr/zero-shot/test'
    assert_bank(frames['test'], cohort, 'uptcr')
    eps = set(frames['test']['Epitope'].map(normalize))
    report[cohort] = dict(test_unique_epitopes=len(eps), splits={
        s: dict(path=str(data / f'{s}.csv'), sha256=sha(data / f'{s}.csv'), rows=len(f),
                unique_epitopes=f['Epitope'].map(normalize).nunique(),
                test_epitopes_in_split=sorted(eps & set(f['Epitope'].map(normalize))))
        for s, f in frames.items()
    })
    return report


def scan(spec):
    offsets = np.load(spec['index'], allow_pickle=False)
    assert len(offsets) == spec['records'] and sha(spec['index']) == spec['index_sha256']
    assert len(offsets) < 2 or bool(np.all(offsets[1:] > offsets[:-1]))
    counters = {c: Counter() for c in COHORTS}
    hits = {c: {k: set() for k in ('peptide', 'bp', 'abp')} for c in COHORTS}
    witnesses = {c: {} for c in COHORTS}
    wanted = set().union(*(r['peptide'] for r in REFS.values()))
    digest = hashlib.sha256()
    offset = line_number = selected = cursor = 0
    with open(spec['path'], 'rb') as handle:
        for raw in handle:
            digest.update(raw)
            line_number += 1
            position = offset
            offset += len(raw)
            if cursor == len(offsets) or int(offsets[cursor]) != position:
                continue
            cursor += 1
            selected += 1
            if b'"peptide"' not in raw:
                continue
            row = json.loads(raw)
            # Only visible chain content counts; identifiers and synthetic
            # placeholder residues are never treated as observed epitopes.
            observed_eps = set()
            for i, (role, seq) in enumerate(zip(row['chain_roles'], row['chains'])):
                if role != 'peptide':
                    continue
                mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask')
                observed = seq if mask is None else ''.join(a for a, m in zip(seq, mask) if not m)
                if observed in wanted:
                    observed_eps.add(observed)
            if not observed_eps:
                continue
            keys, _ = keys_for_row(row)
            relation = row.get('labels', {}).get('relation', 'absent')
            for cohort, refs in REFS.items():
                for ep in observed_eps & refs['peptide']:
                    counts = counters[cohort]
                    counts['rows_with_test_epitope'] += 1
                    counts['relation/' + relation] += 1
                    counts['paired' if keys['paired_tcr'] else 'unpaired'] += 1
                    counts['epitope/' + ep] += 1
                    hits[cohort]['peptide'].add(ep)
                    witness = dict(epitope=ep, cdr3a_core=keys.get('cdr3a'), cdr3b_core=keys.get('cdr3b'),
                                   paired_tcr=keys['paired_tcr'], relation=relation, path=spec['path'],
                                   resolved_path=str(Path(spec['path']).resolve()), line=line_number,
                                   byte_offset=position, source=spec['source'], split=spec['split'])
                    witnesses[cohort].setdefault(('peptide', ep), witness)
                    if relation == 'binding':
                        witnesses[cohort].setdefault(('binding_peptide', ep), witness)
                    for role, value in (
                        ('bp', keys.get('cdr3b', '') + '|' + ep if keys.get('cdr3b') else ''),
                        ('abp', keys.get('ab', '') + '|' + ep if keys.get('ab') else ''),
                    ):
                        if value in refs.get(role, set()):
                            hits[cohort][role].add(value)
                            counts['rows_with_test_' + role] += 1
                            counts[role + '_relation/' + relation] += 1
                            witnesses[cohort].setdefault((role, value), witness)
    assert selected == len(offsets) and cursor == len(offsets), spec['path']
    assert line_number == spec['original_records'], spec['path']
    assert digest.hexdigest() == spec['sha256'], spec['path']
    return dict(records=selected, cohorts={c: dict(counts=counters[c], hits=hits[c], witnesses=witnesses[c]) for c in COHORTS})


def job_key(spec):
    return (str(Path(spec['path']).resolve()), spec['sha256'], spec['index_sha256'], spec['records'], spec['split'])


def main(workers):
    OUT.mkdir(exist_ok=True)
    banks = json.loads(BANKS.read_text())
    refs = {c: {k: set(v) for k, v in banks[c].items()} for c in COHORTS}
    init(refs)
    downstream = downstream_splits()
    write(OUT / 'downstream_splits.json', dict(archive=str(RETRAIN_DATA_ZIP), archive_sha256=sha(RETRAIN_DATA_ZIP), cohorts=downstream))
    indexes = {name: json.loads(path.read_text()) for name, path in INDEXES.items()}
    bindings = {}
    for name, path in PROVENANCE.items():
        prov = json.loads(path.read_text())
        assert prov['data_index'] == str(INDEXES[name]) and prov['data_index_sha256'] == sha(INDEXES[name])
        bindings[name] = dict(path=str(path), sha256=sha(path), data_index_sha256=prov['data_index_sha256'])
    jobs = {}
    members = defaultdict(list)
    for name, index in indexes.items():
        for spec in index['shards']:
            key = job_key(spec)
            jobs.setdefault(key, spec)
            members[key].append((name, spec['split']))
    summary = {(name, split, c): dict(counts=Counter(), hits={k: set() for k in ('peptide', 'bp', 'abp')}, witnesses={})
               for name in indexes for split in ('train', 'valid') for c in COHORTS}
    totals = Counter()
    by_source = []
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(refs,)) as executor:
        for n, (key, result) in enumerate(zip(jobs, executor.map(scan, jobs.values())), 1):
            spec = jobs[key]
            for name, split in members[key]:
                totals[(name, split)] += result['records']
                for c, data in result['cohorts'].items():
                    dest = summary[(name, split, c)]
                    dest['counts'].update(data['counts'])
                    for k, v in data['hits'].items():
                        dest['hits'][k].update(v)
                    for k, v in data['witnesses'].items():
                        dest['witnesses'].setdefault(k, v)
                    if data['counts']:
                        by_source.append(dict(dataset=name, split=split, cohort=c, source=spec['source'],
                                              path=spec['path'], counts=dict(data['counts'])))
            if n % 25 == 0:
                print('Verified shards', n, '/', len(jobs), flush=True)
    rendered = {}
    witness_rows = []
    for name, index in indexes.items():
        rendered[name] = dict(index=str(INDEXES[name]), index_sha256=sha(INDEXES[name]),
                              records=index['records'], checkpoint_binding=bindings.get(name), splits={})
        for split, expected in index['records'].items():
            assert totals[(name, split)] == expected
            rendered[name]['splits'][split] = {}
            for c in COHORTS:
                data = summary[(name, split, c)]
                rendered[name]['splits'][split][c] = dict(
                    reference_unique={k: len(refs[c].get(k, ())) for k in ('peptide', 'bp', 'abp')},
                    overlap_unique={k: len(v) for k, v in data['hits'].items()},
                    overlap_values={k: sorted(v) for k, v in data['hits'].items()}, counts=dict(data['counts']))
                for (kind, value), witness in sorted(data['witnesses'].items()):
                    witness_rows.append(dict(dataset=name, cohort=c, kind=kind, matched_value=value, **witness))
    with (OUT / 'witnesses.tsv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(witness_rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(witness_rows)
    write(OUT / 'exposure.json', dict(status='passed', banks=str(BANKS), banks_sha256=sha(BANKS),
        unique_shards_verified=len(jobs), all_shard_and_offset_hashes_verified=True,
        scope='exact observed peptide, normalized beta_core|peptide and alpha_core|beta_core|peptide; all labels; indexed rows only',
        limitations=['No homology or long-antigen substring audit', 'No per-batch checkpoint consumption claim',
                     'V9 is prepared, not trained; historical V5/V6 indexes are not audited here'],
        datasets=rendered, by_source=by_source))
    write(OUT / 'receipt.json', dict(script=str(Path(__file__).resolve()), script_sha256=sha(Path(__file__)),
        files={p.name: sha(p) for p in OUT.iterdir() if p.name != 'receipt.json'}))
    for name, data in rendered.items():
        print(name, {s: {c: v['overlap_unique'] for c, v in d.items()} for s, d in data['splits'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    main(parser.parse_args().workers)
