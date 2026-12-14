"""Estimate removal costs without editing any dataset or model.

Activate pllm, then from /project_c20250601/251105016/project/dllm_test run:
  python -m scripts.downstream.estimate_binding_unseen_cleanup --workers 12
Writes output/tcr_binding_cleanup_estimate_20261029 only. Primary policy removes
exact visible test peptides; optional policy also removes containing antigens.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from scripts.downstream.audit_binding_unseen_exposure import INDEXES, BANKS, COHORTS, job_key
from scripts.data.rebuild_v7_from_v5 import keys_for_row, sha, write

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/tcr_binding_cleanup_estimate_20261029'
REFS = None
PATTERN = None


def init(refs):
    global REFS, PATTERN
    REFS = refs
    PATTERN = re.compile('|'.join(sorted(set().union(*refs), key=lambda s: (-len(s), s))))


def scan(spec):
    offsets = np.load(spec['index'], allow_pickle=False)
    assert sha(spec['index']) == spec['index_sha256'] and len(offsets) == spec['records']
    assert len(offsets) < 2 or bool(np.all(offsets[1:] > offsets[:-1]))
    digest = hashlib.sha256()
    cursor = position = n = 0
    stats = defaultdict(Counter)
    candidates = []
    wanted = set().union(*REFS)
    with open(spec['path'], 'rb') as f:
        for raw in f:
            digest.update(raw)
            offset = position
            position += len(raw)
            n += 1
            if cursor == len(offsets) or int(offsets[cursor]) != offset:
                continue
            cursor += 1
            if b'"peptide"' not in raw and b'"antigen"' not in raw:
                continue
            row = json.loads(raw)
            eps, antigen_hit = set(), ''
            for i, (role, seq) in enumerate(zip(row['chain_roles'], row['chains'])):
                if role not in ('peptide', 'antigen'):
                    continue
                mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask')
                if mask is not None:
                    assert len(mask) == len(seq)
                    seq = ''.join(a for a, m in zip(seq, mask) if not m)
                if role == 'peptide' and seq in wanted:
                    eps.add(seq)
                elif role == 'antigen':
                    match = PATTERN.search(seq)
                    if match:
                        antigen_hit = match.group()
            if not eps and not antigen_hit:
                continue
            policy = 'exact_peptide' if eps else 'antigen_contains_additional'
            relation = row.get('labels', {}).get('relation', 'absent')
            keys, _ = keys_for_row(row)
            counts = stats[policy]
            counts['rows'] += 1
            counts['relation/' + relation] += 1
            counts['paired_tcr' if keys['paired_tcr'] else 'other'] += 1
            if eps:
                mask = sum(1 << i for i, refs in enumerate(REFS) if eps & refs)
                counts['cohort_mask/' + str(mask)] += 1
                for i, refs in enumerate(REFS):
                    if eps & refs:
                        counts['cohort/' + COHORTS[i]] += 1
            candidates.append(dict(path=spec['path'], line=n, byte_offset=offset, source=spec['source'],
                split=spec['split'], policy=policy, relation=relation, paired_tcr=keys['paired_tcr'],
                matched_peptides='|'.join(sorted(eps)), contained_peptide_example=antigen_hit))
    assert cursor == len(offsets) and n == spec['original_records'], spec['path']
    assert digest.hexdigest() == spec['sha256'], spec['path']
    return dict(stats={k: dict(v) for k, v in stats.items()}, candidates=candidates)


def main(workers):
    OUT.mkdir(exist_ok=True)
    banks = json.loads(BANKS.read_text())
    refs = [set(banks[c]['peptide']) for c in COHORTS]
    indexes = {name: json.loads(path.read_text()) for name, path in INDEXES.items()}
    jobs = {job_key(s): s for s in indexes['V9']['shards']}
    members = defaultdict(list)
    for name, index in indexes.items():
        for s in index['shards']:
            key = job_key(s)
            assert key in jobs
            members[key].append((name, s['split']))
    summary = defaultdict(Counter)
    sources = defaultdict(Counter)
    verified_rows = Counter()
    with (OUT / 'v9_removal_candidates.tsv').open('w') as ledger, ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(refs,)
    ) as executor:
        writer = None
        for n, (key, result) in enumerate(zip(jobs, executor.map(scan, jobs.values())), 1):
            spec = jobs[key]
            for name, split in members[key]:
                verified_rows[name, split] += spec['records']
                for policy, counts in result['stats'].items():
                    summary[name, split, policy].update(counts)
                    sources[name, split, policy, spec['source']].update(counts)
            for row in result['candidates']:
                if writer is None:
                    writer = csv.DictWriter(ledger, fieldnames=list(row), delimiter='\t')
                    writer.writeheader()
                writer.writerow(row)
            if n % 25 == 0:
                print('Verified', n, '/', len(jobs), flush=True)
    rendered = {}
    for name, index in indexes.items():
        splits = {}
        for split, total in index['records'].items():
            assert verified_rows[name, split] == total
            primary = dict(summary[name, split, 'exact_peptide'])
            additional = dict(summary[name, split, 'antigen_contains_additional'])
            remove = primary.get('rows', 0)
            extra = additional.get('rows', 0)
            splits[split] = dict(original=total, exact_peptide_remove=remove, exact_peptide_keep=total-remove,
                exact_peptide_remove_fraction=remove/total, exact_peptide_counts=primary,
                additional_antigen_remove=extra, additional_antigen_counts=additional,
                including_antigen_remove=remove+extra, including_antigen_keep=total-remove-extra)
        rendered[name] = dict(index=str(INDEXES[name]), index_sha256=sha(INDEXES[name]), splits=splits)
    previous = json.loads((ROOT / 'output/tcr_binding_unseen_exposure_20261029/exposure.json').read_text())
    for name in indexes:
        for split in ('train', 'valid'):
            for c in COHORTS:
                assert summary[name, split, 'exact_peptide']['cohort/' + c] == previous['datasets'][name]['splits'][split][c]['counts']['rows_with_test_epitope']
    write(OUT / 'summary.json', dict(status='passed', policy='union of exact observed peptide matches; every indexed row counted once',
        cohorts=list(COHORTS), unique_test_epitopes=len(set().union(*refs)), banks=str(BANKS), banks_sha256=sha(BANKS),
        shards_verified=len(jobs), all_shard_and_offset_hashes_verified=True, datasets=rendered,
        by_source=[dict(dataset=n, split=s, policy=p, source=src, counts=dict(c)) for (n,s,p,src),c in sorted(sources.items())],
        limitations=['Estimate only; no data or weights modified', 'No peptide homology screen',
            'Optional containment checks antigen roles only, not arbitrary receptor or MHC motifs',
            'No automatic epitope assignment to unannotated repertoires', 'Current checkpoints are not retroactively cleaned']))
    write(OUT / 'receipt.json', dict(script=str(Path(__file__).resolve()), script_sha256=sha(Path(__file__)),
        files={p.name: sha(p) for p in OUT.iterdir() if p.name != 'receipt.json'}))
    print(json.dumps({n: d['splits'] for n,d in rendered.items()}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    main(parser.parse_args().workers)
