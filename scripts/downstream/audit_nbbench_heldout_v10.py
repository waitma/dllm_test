"""Audit the heldout-only V10 candidate against all selected NbBench splits.

Activate pllm; from /project_c20250601/251105016/project/dllm_test run:
  USE_TF=0 OMP_NUM_THREADS=1 python -m scripts.downstream.audit_nbbench_heldout_v10 --workers 4
Read-only for all source/release files; writes a separate audit, never cleans splits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

from scripts.data.build_immune_v10 import AA, normalize, observed_ab, sha
from dllm.pipelines.immune_llada.data.sources import _h3_core_from_chain

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
OUT = ROOT / 'output/immune_v10_nbheldout_20261106/independent_nbbench_audit'
RAW = ROOT / 'data/nanobody_raw/nbbench/hf_data'
TASKS = ('SARS-CoV-2', 'hIL6', 'Paratope', 'thermo-seq', 'thermo-tm', 'polyreaction')
ROLES = {'antibody_heavy', 'antibody_light', 'nanobody_vhh', 'nanobody_vnar'}
SEQUENCE_BANK, H3_BANK = {}, {}


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def h3_keys(row, sequence):
    keys = {str(row.get(k, '')) for k in ('CDR3', 'CDR3_nogaps', 'cdr3', 'heavy_cdr3')}
    keys.add(_h3_core_from_chain(sequence))
    return {k for k in keys if 3 <= len(k) <= 80 and set(k) <= AA and k in sequence}


def scan_shard(shard):
    count = 0
    ab_rows = 0
    digest = hashlib.sha256()
    exact_counts, h3_counts = Counter(), Counter()
    sequence_hits, h3_hits = set(), set()
    source_rows = 0
    examples = []
    # Even shards without antibody roles are hashed and counted in full.
    has_ab = bool(ROLES.intersection(shard.get('observed_residues', {})))
    with Path(shard['path']).open('rb') as handle:
        for line in handle:
            digest.update(line)
            count += 1
            if not has_ab:
                continue
            row = json.loads(line)
            roles = set(row['chain_roles'])
            if not roles.intersection(ROLES):
                continue
            ab_rows += 1
            chains = observed_ab(row)
            for i, (role, seq) in enumerate(zip(row['chain_roles'], row['chains'])):
                if role == 'nanobody_vnar':
                    core = row.get('regions', {}).get(str(i), {}).get('CDR3', '')
                    assert not core or core in seq
                    chains.append((seq, normalize(seq), core, role))
            seq_mask, h3_mask = 0, 0
            for seq, key, core, role in chains:
                if key in SEQUENCE_BANK:
                    seq_mask |= SEQUENCE_BANK[key]
                    sequence_hits.add(key)
                if core in H3_BANK:
                    h3_mask |= H3_BANK[core]
                    h3_hits.add(core)
            for i in range(18):
                if seq_mask & (1 << i):
                    exact_counts[i] += 1
                if h3_mask & (1 << i):
                    h3_counts[i] += 1
            md = row.get('metadata', {})
            source_hit = any('/nbbench/' in str(md.get(k, '')) and
                Path(str(md.get(k, ''))).stem in ('val', 'test')
                for k in ('source_file', 'source_split_file'))
            source_rows += int(source_hit)
            if (seq_mask or h3_mask or source_hit) and len(examples) < 10:
                examples.append({'row_1based': count, 'sequence_mask': seq_mask, 'H3_mask': h3_mask})
    assert count == shard['records'], shard['path']
    assert digest.hexdigest() == shard['sha256'], shard['path']
    return dict(path=shard['path'], split=shard['split'], source=shard['source'],
                records=count, ab_rows=ab_rows, sha256=digest.hexdigest(),
                exact_counts=dict(exact_counts), h3_counts=dict(h3_counts),
                sequence_hits=sorted(sequence_hits), h3_hits=sorted(h3_hits),
                nbbench_source_rows=source_rows, examples=examples)


def main():
    global SEQUENCE_BANK, H3_BANK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pointer = ROOT / 'output/immune_v10_nbheldout_20261106/candidate_release.json'
    release = json.loads(pointer.read_text())
    assert sha(release['index']) == release['index_sha256']
    index = json.loads(Path(release['index']).read_text())
    policy = json.loads(Path(index['mix_policy']).read_text())
    assert sha(index['mix_policy']) == index['mix_policy_sha256']
    files, frames, inventories, splits = {}, {}, [], {}
    for task in TASKS:
        for split in ('train', 'val', 'test'):
            path = RAW / task / (split + '.csv')
            fingerprint = sha(path)
            if split in ('val', 'test'):
                assert policy['inputs'][str(path)] == fingerprint, path
            else:
                assert str(path) not in policy['inputs'], path
            frame = pd.read_csv(path, keep_default_na=False, dtype=str)
            seq_col = next(k for k in ('VHH_sequence', 'seq_nanobody', 'seq') if k in frame)
            frame['_seq'] = frame[seq_col].str.upper().str.replace('-', '', regex=False).str.replace(' ', '', regex=False)
            frame['_key'] = frame['_seq'].map(normalize)
            frame['_h3'] = [h3_keys(row, row['_seq']) for row in frame.to_dict('records')]
            antigen = next((k for k in ('Ag_sequence', 'seq_antigen') if k in frame), None)
            frame['_input'] = list(zip(frame['_seq'], frame[antigen])) if antigen else frame['_seq']
            label = 'paratope' if task == 'Paratope' else 'label'
            bit = 1 << len(inventories)
            for key in set(frame['_key']):
                if key:
                    SEQUENCE_BANK[key] = SEQUENCE_BANK.get(key, 0) | bit
            for core in set().union(*frame['_h3']):
                H3_BANK[core] = H3_BANK.get(core, 0) | bit
            label_sets = frame.groupby('_input')[label].nunique()
            inventories.append(dict(task=task, split=split, rows=len(frame),
                unique_receptors=frame['_seq'].nunique(), unique_normalized_receptors=frame['_key'].nunique(),
                unique_inputs=frame['_input'].nunique(),
                duplicate_input_extra_rows=len(frame) - frame['_input'].nunique(),
                conflicting_input_label_groups=int((label_sets > 1).sum()),
                rows_with_observed_H3=int(frame['_h3'].map(bool).sum()),
                file=str(path), sha256=fingerprint, covered_by_frozen_V10_policy=True))
            files[str(path)] = fingerprint
            frames[(task, split)] = frame
        train, valid, test = [frames[(task, s)] for s in ('train', 'val', 'test')]
        held = pd.concat([valid, test])
        train_seen = set(train['_seq'])
        trainval_seen = set(pd.concat([train, valid])['_seq'])
        train_inputs = set(train['_input'])
        trainval_inputs = set(pd.concat([train, valid])['_input'])
        splits[task] = dict(
            test_rows_receptor_in_train=int(test['_seq'].isin(train_seen).sum()),
            test_rows_receptor_in_train_or_val=int(test['_seq'].isin(trainval_seen).sum()),
            test_rows_input_in_train=int(test['_input'].isin(train_inputs).sum()),
            test_rows_input_in_train_or_val=int(test['_input'].isin(trainval_inputs).sum()),
            val_rows_input_in_train=int(valid['_input'].isin(train_inputs).sum()),
            strict_receptor_holdout_remove_train_rows=int(train['_key'].isin(set(held['_key'])).sum()),
            strict_receptor_holdout_remove_val_rows=int(valid['_key'].isin(set(test['_key'])).sum()),
            strict_input_holdout_remove_train_rows=int(train['_input'].isin(set(held['_input'])).sum()),
            strict_input_holdout_remove_val_rows=int(valid['_input'].isin(set(test['_input'])).sum()))
        if task in ('Paratope', 'thermo-seq', 'thermo-tm'):
            refs = sorted(set(train['_seq']))
            nearest = {}
            for query in set(test['_seq']):
                nearest[query] = min((Levenshtein.distance(query, ref), ref) for ref in refs)
            splits[task]['test_rows_nearest_train_edit_distance_le2'] = sum(nearest[q][0] <= 2 for q in test['_seq'])
            # A separate explicit global edit definition; not MMseqs identity.
            near95 = {q: any(20 * Levenshtein.distance(q, ref) <= max(len(q), len(ref)) for ref in refs)
                      for q in set(test['_seq'])}
            splits[task]['test_rows_global_edit_similarity_ge95'] = sum(near95[q] for q in test['_seq'])
    write('inventory.json', dict(files=files, datasets=inventories, official_split_diagnostics=splits))
    print(json.dumps(dict(stage='inventory', datasets=len(inventories), rows=sum(x['rows'] for x in inventories)), ensure_ascii=False), flush=True)
    receipts = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(scan_shard, shard) for shard in index['shards']]
        for future in as_completed(futures):
            receipts.append(future.result())
            if len(receipts) % 20 == 0:
                print(json.dumps(dict(stage='V10_scan', shards=len(receipts), records=sum(x['records'] for x in receipts))), flush=True)
    receipts.sort(key=lambda x: x['path'])
    write('shard_receipts.json', receipts)
    results = []
    for i, inventory in enumerate(inventories):
        row = dict(inventory)
        frame = frames[(row['task'], row['split'])]
        for split in ('train', 'valid'):
            group = [r for r in receipts if r['split'] == split]
            seq_hits = set().union(*(set(r['sequence_hits']) for r in group))
            core_hits = set().union(*(set(r['h3_hits']) for r in group))
            row['pretrain_' + split + '_rows_sequence_exact'] = sum(r['exact_counts'].get(i, 0) for r in group)
            row['pretrain_' + split + '_rows_H3_exact'] = sum(r['h3_counts'].get(i, 0) for r in group)
            row['benchmark_rows_sequence_in_pretrain_' + split] = int(frame['_key'].isin(seq_hits).sum())
            row['benchmark_rows_H3_in_pretrain_' + split] = int(frame['_h3'].map(lambda keys: bool(keys & core_hits)).sum())
        results.append(row)
    counts = {split: sum(r['records'] for r in receipts if r['split'] == split) for split in ('train', 'valid')}
    assert counts == release['records']
    exact_clean = all(not row['pretrain_' + s + '_rows_' + key + '_exact']
        for row in results if row['split'] in ('val', 'test')
        for s in ('train', 'valid') for key in ('sequence', 'H3')) and not any(
            r['nbbench_source_rows'] for r in receipts)
    # Validate source files stayed unchanged throughout this read-only run.
    assert sha(release['index']) == release['index_sha256']
    for path, expected in files.items():
        assert sha(path) == expected
    report = dict(status='passed' if exact_clean else 'overlap_found', timestamp=datetime.now(timezone.utc).isoformat(),
        release_pointer=str(pointer), release_pointer_sha256=sha(pointer), index=release['index'], index_sha256=release['index_sha256'],
        records_scanned=counts, shards=len(receipts), ab_rows=sum(r['ab_rows'] for r in receipts),
        benchmark_rows=sum(r['rows'] for r in results), heldout_12_files_match_V10_frozen_policy=True, train_6_files_not_in_protection_policy=True,
        datasets=results, official_split_diagnostics=splits,
        exclusion_scope='Only val/test; train overlaps are descriptive and permitted',
        method=dict(sequence='V10 normalizer: uppercase, gap/space removal, known leader/His6 and short terminal suffix normalization',
            H3='Observed annotated or established junction-extracted H3; absent/invalid H3 not guessed',
            source='All AB heavy/light/VHH/VNAR roles across all indexed train/valid shards; every shard hash and row count verified',
            strict_preview='Rows removed from downstream train against original val+test; val against test; original files unchanged',
            near95='Small-task diagnostic only: global Levenshtein similarity 1-d/max(lengths), >=95%; not MMseqs identity',
            limitation='Exact sequence/observed-H3 audit does not certify absent near-neighbors across all legacy pretraining data; external baseline pretraining not audited'),
        files=files, audit_script_sha256=sha(Path(__file__)), training_data_modified=False, downstream_splits_modified=False)
    write('audit.json', report)
    pd.DataFrame(results).to_csv(OUT / 'audit_by_task_split.csv', index=False)
    print(json.dumps({k: report[k] for k in ('status', 'records_scanned', 'shards', 'benchmark_rows')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
