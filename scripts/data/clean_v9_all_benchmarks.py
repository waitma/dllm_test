"""Publish an immutable exact-benchmark-clean child of the actual V9 dataset.

Activate /project_c20250601/251105016/conda/envs/pllm, then from the repo run:
  USE_TF=0 python -m scripts.data.clean_v9_all_benchmarks --workers 6
Creates a new prepared dataset and output/immune_v9_all_benchmarks_exact_20261103.
Keeps original rows/splits, writes removal ledgers and independent replay gates,
refits train-only family labels, and publishes LATEST_BENCHMARK_CLEAN.json only.
Existing V9/V10 training bindings, LATEST_V9.json and checkpoints are preserved.
"""
from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from scripts.downstream import audit_v9_all_benchmarks as audit
from scripts.data.rebuild_v7_from_v5 import ROOT, sha, write

PARENT_INDEX = ROOT / 'output/immune_v9_binding_clean_20261029/data/index.json'
PARENT = ROOT / 'data/prepared/immune_v9_tcrdesign_clustered_binding_clean_20261029'
NEW = ROOT / 'data/prepared/immune_v9_all_benchmarks_exact_20261103'
WORK = ROOT / 'output/immune_v9_all_benchmarks_exact_20261103'
AUDIT = audit.OUT
REVISION = 'all_benchmarks_exact_20261103'
RULES = (
    ('antibody_heavy_sequence', 'heavy', 'ab_chain'),
    ('antibody_light_sequence', 'light', 'ab_chain'),
    ('antibody_h3_core', 'h3', 'h3'),
    ('antibody_pair', 'pair', 'pair'),
    ('binding_alpha_epitope', 'ap', 'ap'),
    ('binding_beta_epitope', 'bp', 'bp'),
    ('binding_long_alpha_epitope', 'fva_peptide', 'fva_peptide'),
    ('binding_long_beta_epitope', 'fvb_peptide', 'fvb_peptide'),
    ('binding_long_pair_epitope', 'fvabp', 'fvabp'),
    ('tcrvalid_beta_core', 'cdr3b', 't2_cdr3b'),
    ('tcrvalid_cdr2_cdr3', 'b2b3', 't2_b2b3'),
    ('sceptr_cdr3_pair', 'ab', 'sceptr_ab'),
    ('sceptr_six_cdr', 'six_cdr', 'six_cdr'),
    ('inherited_unseen_epitope', 'peptide', 'unseen_peptide'),
)
BANKS = {}
ALPHA_BY_BETA = {}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def init(banks):
    global BANKS, ALPHA_BY_BETA
    BANKS = {k: set(v) for k, v in banks.items()}
    values = defaultdict(set)
    for value in BANKS['sceptr_ab']:
        a, b = value.split('|')
        values[b].add(a)
    ALPHA_BY_BETA = dict(values)


def match(row):
    """Return exact reasons without changing or inferring any source annotation."""
    keys, _ = audit.training_keys(row)
    if keys.get('peptide'):
        for full in ('fva', 'fvb'):
            if keys.get(full):
                keys[full + '_peptide'] = keys[full] + '|' + keys['peptide']
    reasons = {name: keys[field] for name, field, bank in RULES
               if keys.get(field) in BANKS[bank]}
    if not keys.get('cdr3a') and keys.get('cdr3b') in ALPHA_BY_BETA:
        observed = keys.get('fva') or ''
        possible = sorted(a for a in ALPHA_BY_BETA[keys['cdr3b']] if a in observed)
        if possible:
            reasons['quarantine_unresolved_alpha_pair'] = '|'.join(possible) + '|' + keys['cdr3b']
    return reasons


def freeze():
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / 'filtering_policy.json'
    if path.exists():
        policy = json.loads(path.read_text())
        for source, digest in policy['inputs'].items():
            assert sha(source) == digest, source
        assert sha(WORK / 'protected_keys.json') == policy['protected_keys_sha256']
        return policy
    gate = json.loads((AUDIT / 'verification.json').read_text())
    qualification = json.loads((AUDIT / 'qualification_verification.json').read_text())
    assert gate['status'] == qualification['status'] == 'passed'
    for name, digest in gate['files'].items():
        assert sha(AUDIT / name) == digest, name
    assert sha(AUDIT / 'qualification.json') == qualification['qualification_sha256']
    registry = audit.verify_banks()
    source_banks = json.loads((AUDIT / 'banks.json').read_text())
    active = [n for n, c in registry['cohorts'].items() if c['category'] != 'historical']
    ab = [n for n in active if n.startswith('ab_')]
    binding = [n for n in active if n.startswith(('nm2025', 'uptcr/', 't4/'))]
    banks = defaultdict(set)
    for name in ab:
        for field in ('heavy', 'light'):
            banks['ab_chain'].update(source_banks[name].get(field, []))
        for field in ('h3', 'pair'):
            banks[field].update(source_banks[name].get(field, []))
    for name in binding:
        for field in ('ap', 'bp', 'fvabp'):
            banks[field].update(source_banks[name].get(field, []))
        for value in source_banks[name].get('fvabp', []):
            a, b, peptide = value.split('|')
            banks['fva_peptide'].add(a + '|' + peptide)
            banks['fvb_peptide'].add(b + '|' + peptide)
    banks['t2_cdr3b'] = set(source_banks['t2/tcrvalid/all_inputs']['cdr3b'])
    banks['t2_b2b3'] = set(source_banks['t2/tcrvalid/all_inputs']['b2b3'])
    banks['sceptr_ab'] = set(source_banks['t3/sceptr/all_support_query']['ab'])
    banks['six_cdr'] = set(source_banks['t3/sceptr/all_support_query']['six_cdr'])
    unseen_path = ROOT / 'output/immune_v9_binding_clean_20261029/filtering_policy.json'
    banks['unseen_peptide'] = set(json.loads(unseen_path.read_text())['epitopes'])
    assert len(banks['unseen_peptide']) == 395
    write(WORK / 'protected_keys.json', {k: sorted(v) for k, v in banks.items()})
    inputs = {str(AUDIT / f): sha(AUDIT / f) for f in
              ('registry.json', 'banks.json', 'verification.json', 'qualification.json', 'qualification_verification.json')}
    inputs.update({str(unseen_path): sha(unseen_path), str(PARENT_INDEX): sha(PARENT_INDEX)})
    for name in ('scripts/data/clean_v9_all_benchmarks.py', 'scripts/downstream/audit_v9_all_benchmarks.py',
                 'scripts/data/rebuild_v7_from_v5.py', 'scripts/data/audit_tcr_exposure.py',
                 'scripts/data/prepare_immune_v7.py', 'scripts/data/tcr_native/decontam.py',
                 'dllm/pipelines/immune_llada/data/sources.py',
                 'dllm/pipelines/immune_llada/fixed_chain/v_family.py',
                 'dllm/pipelines/immune_llada/fixed_chain/v9_bert.py',
                 'scripts/data/build_v_family_labels.py',
                 'scripts/research/bert_mlm_filtered_data.py', 'scripts/research/bert_mlm_v8_data.py'):
        inputs[str(ROOT / name)] = sha(ROOT / name)
    policy = dict(schema='immune.benchmark_exact_subset.v1', created_utc=stamp(),
        parent_dataset=str(PARENT), parent_index=str(PARENT_INDEX), parent_index_sha256=sha(PARENT_INDEX),
        dataset=str(NEW), revision=REVISION, inputs=inputs,
        protected_keys_sha256=sha(WORK / 'protected_keys.json'),
        rules=[dict(name=n, training_field=f, bank=b, keys=len(banks[b])) for n, f, b in RULES],
        included_cohorts=active, excluded_historical_cohorts=registry['historical_not_current'],
        ab_rule='Observed H/L exact sequence (either provided test chain column), observed parsed H3 core and complete pair; all current and retained supplementary AB tests.',
        binding_rule='Same observed epitope plus either exact alpha/beta core or exact long chain; no extra MHC matching requirement; no removal for seen peptide alone.',
        representation_rule='TCR-VALID exact beta core irrespective of missing/different CDR2; SCEPTR exact alpha-beta core pair and explicit six-CDR input.',
        unresolved_alpha_rule='Quarantine conservative same-beta/observed-alpha-substring candidates from SCEPTR; no annotation is imputed.',
        inheritance='Keep the existing 395 exact unseen-peptide exclusion, original clustering, split membership, order and retained row bytes.',
        limitations=['Exact defined keys only; no new near-identity cutoff or biological numbering.',
            'No standalone antigen blacklist; shared seen antigens alone are retained.',
            'Binding single-chain exposure to a different epitope and SCEPTR single-chain reuse may remain.',
            'Raw long BioMap references are not guessed into variable domains.',
            'Existing checkpoints retain historical exposure; existing training bindings are not redirected.'])
    write(path, policy)
    return policy


def receipt_path(spec):
    return WORK / 'shards' / (spec['split'] + '__' + Path(spec['path']).name + '.json')


def build_shard(job):
    spec, requests = job
    rel = Path(spec['path']).relative_to(PARENT)
    receipt = receipt_path(spec)
    if receipt.exists():
        result = json.loads(receipt.read_text())
        assert result['parent_sha256'] == spec['sha256']
        assert result['policy_sha256'] == sha(WORK / 'filtering_policy.json')
        assert sha(NEW / rel) == result['sha256']
        assert sha(result['index']['index']) == result['index']['index_sha256']
        assert sha(result['removed_ledger']) == result['removed_ledger_sha256']
        return result
    assert spec['records'] == spec['original_records'] and not spec['excluded']
    original_offsets = np.load(spec['index'], allow_pickle=False)
    assert sha(spec['index']) == spec['index_sha256']
    assert len(original_offsets) == spec['records']
    dest = NEW / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    assert not dest.exists(), dest
    temp = dest.with_suffix('.jsonl.tmp')
    offset_file = WORK / 'data' / (spec['split'] + '_' + dest.stem + '.npy')
    ledger = WORK / 'removed_rows' / (spec['split'] + '__' + dest.name)
    parent_digest, child_digest = hashlib.sha256(), hashlib.sha256()
    counts, labels, kept_labels, removed_labels = Counter(), Counter(), Counter(), Counter()
    removed_residues = Counter()
    offsets, remap = array('Q'), {}
    position = new_position = kept = removed = seen = 0
    target = None
    try:
        with open(spec['path'], 'rb') as source, ledger.open('w') as removed_file:
            for raw in source:
                assert seen < len(original_offsets) and int(original_offsets[seen]) == position
                seen += 1
                parent_digest.update(raw)
                old_offset = position
                position += len(raw)
                row = json.loads(raw)
                assert row['split'] == spec['split']
                reasons = match(row)
                relation = row.get('labels', {}).get('relation', 'absent')
                labels[relation] += 1
                if reasons:
                    if target is None:
                        target = temp.open('wb')
                        with open(spec['path'], 'rb') as prefix:
                            remaining = old_offset
                            while remaining:
                                block = prefix.read(min(8 * 1024 * 1024, remaining))
                                assert block
                                target.write(block)
                                remaining -= len(block)
                    removed += 1
                    counts.update(reasons.keys())
                    removed_labels[relation] += 1
                    for i, (role, seq) in enumerate(zip(row['chain_roles'], row['chains'])):
                        if role in spec['observed_residues']:
                            mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask', [])
                            removed_residues[role] += len(seq) - sum(mask)
                    removed_file.write(json.dumps(dict(parent_path=spec['path'], parent_offset=old_offset,
                        parent_line=seen, raw_sha256=hashlib.sha256(raw).hexdigest(), source=spec['source'],
                        split=spec['split'], relation=relation, reasons=reasons), separators=(',', ':')) + '\n')
                    continue
                if old_offset in requests:
                    remap[str(old_offset)] = new_position
                offsets.append(new_position)
                child_digest.update(raw)
                if target is not None:
                    target.write(raw)
                new_position += len(raw)
                kept += 1
                kept_labels[relation] += 1
    finally:
        if target is not None:
            target.close()
    assert seen == spec['records'] == kept + removed
    assert parent_digest.hexdigest() == spec['sha256']
    assert set(remap) == {str(p) for p in requests}
    if removed:
        temp.replace(dest)
        with offset_file.open('wb') as stream:
            np.save(stream, np.asarray(offsets, dtype=np.uint64))
    else:
        dest.symlink_to(Path(spec['path']).resolve(strict=True))
        os.link(spec['index'], offset_file)
    new_spec = deepcopy(spec)
    new_spec.update(path=str(dest), resolved_path=str(dest.resolve(strict=True)), sha256=child_digest.hexdigest(),
        index=str(offset_file), index_sha256=sha(offset_file), records=kept,
        original_records=kept, excluded={}, observed_residues={k: v - removed_residues[k]
            for k, v in spec['observed_residues'].items()})
    assert all(v >= 0 for v in new_spec['observed_residues'].values())
    result = dict(parent_sha256=spec['sha256'], parent_records=seen, sha256=new_spec['sha256'],
        removed=removed, removed_labels=dict(removed_labels), kept_labels=dict(kept_labels),
        parent_labels=dict(labels), reasons=dict(counts), index=new_spec,
        policy_sha256=sha(WORK / 'filtering_policy.json'),
        old_to_new_requested_offsets=remap, removed_ledger=str(ledger), removed_ledger_sha256=sha(ledger))
    write(receipt, result)
    return result


def verify_shard(job):
    """Reconstruct the expected subset from parent bytes and replay every offset."""
    old, receipt = job
    current = receipt['index']
    offsets = np.load(current['index'], allow_pickle=False)
    assert sha(current['index']) == current['index_sha256']
    parent_digest, child_digest = hashlib.sha256(), hashlib.sha256()
    kept = removed = position = old_position = 0
    labels, reasons, residues = Counter(), Counter(), Counter()
    examples = {}
    # Independently audit every remaining component against the original 67
    # benchmark banks; allowed partial component matches remain explicitly visible.
    benchmark_counts = Counter()
    with open(old['path'], 'rb') as parent, open(current['path'], 'rb') as child, open(receipt['removed_ledger']) as ledger:
        for line, raw in enumerate(parent, 1):
            parent_digest.update(raw)
            row = json.loads(raw)
            flags = match(row)
            relation = row.get('labels', {}).get('relation', 'absent')
            if flags:
                entry = json.loads(ledger.readline())
                assert entry['parent_offset'] == old_position and entry['parent_line'] == line
                assert entry['raw_sha256'] == hashlib.sha256(raw).hexdigest()
                assert entry['reasons'] == flags and entry['relation'] == relation
                reasons.update(flags.keys())
                removed += 1
            else:
                actual = child.readline()
                assert actual == raw, current['path']
                assert kept < len(offsets) and int(offsets[kept]) == position
                child_digest.update(actual)
                position += len(actual)
                kept += 1
                labels[relation] += 1
                for i, (role, seq) in enumerate(zip(row['chain_roles'], row['chains'])):
                    if role in old['observed_residues']:
                        mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask', [])
                        residues[role] += len(seq) - sum(mask)
                keys, _ = audit.training_keys(row)
                for kind, mask in audit.matched(keys).items():
                    for i in audit.bit_indices(mask):
                        benchmark_counts[audit.NAMES[i] + '/' + kind] += 1
                examples.setdefault(relation, row)
            old_position += len(raw)
        assert not child.read(1) and not ledger.read(1)
    assert parent_digest.hexdigest() == old['sha256']
    assert child_digest.hexdigest() == current['sha256']
    assert kept == current['records'] == len(offsets) and removed == receipt['removed']
    assert dict(labels) == receipt['kept_labels'] and dict(reasons) == receipt['reasons']
    assert {k: residues[k] for k in current['observed_residues']} == current['observed_residues']
    return dict(source=current['source'], split=current['split'], records=kept, removed=removed,
        reasons=dict(reasons), kept_labels=dict(labels), every_retained_byte_and_offset_verified=True,
        examples=list(examples.values()), remaining_benchmark_counts=dict(benchmark_counts))


def verify_init(banks, benchmark_banks, cohorts):
    init(banks)
    audit.init(benchmark_banks, cohorts)


def auxiliary_requests(index):
    physical = {str(Path(s['path']).resolve()): str(Path(s['path']).relative_to(PARENT)) for s in index['shards']}
    requests = defaultdict(set)
    for spec in index['files'].values():
        if not spec['path'].endswith('.jsonl'):
            continue
        assert sha(spec['path']) == spec['sha256']
        with open(spec['path']) as handle:
            for line in handle:
                sample = json.loads(line)
                if match(sample['record']):
                    continue
                origin = sample.get('origin')
                resolved = str(Path(origin['path']).resolve()) if origin else None
                if resolved in physical:
                    requests[physical[resolved]].add(int(origin['offset']))
    return requests


def filter_auxiliary(index, receipts):
    physical = {str(Path(s['path']).resolve()): str(Path(s['path']).relative_to(PARENT)) for s in index['shards']}
    files, statistics = {}, {}
    for name, spec in index['files'].items():
        assert sha(spec['path']) == spec['sha256']
        if not spec['path'].endswith('.jsonl'):
            continue
        target = WORK / 'data' / (name + '.jsonl')
        n = kept = remapped = 0
        reasons = Counter()
        with open(spec['path']) as source, target.open('w') as dest:
            for line in source:
                sample = json.loads(line)
                n += 1
                flags = match(sample['record'])
                if flags:
                    reasons.update(flags.keys())
                    continue
                original_record = deepcopy(sample['record'])
                origin = sample.get('origin')
                resolved = str(Path(origin['path']).resolve()) if origin else None
                if resolved in physical:
                    rel = physical[resolved]
                    offset = receipts[rel]['old_to_new_requested_offsets'][str(origin['offset'])]
                    with open(NEW / rel, 'rb') as handle:
                        handle.seek(offset)
                        actual = json.loads(handle.readline())
                    assert {k: v for k, v in actual.items() if k != 'metadata'} == {
                        k: v for k, v in original_record.items() if k != 'metadata'}
                    sample['benchmark_clean_parent_origin'] = deepcopy(origin)
                    sample['origin'] = dict(path=str(NEW / rel), offset=offset)
                    remapped += 1
                assert sample['record'] == original_record
                dest.write(json.dumps(sample, separators=(',', ':')) + '\n')
                kept += 1
        assert n == spec['records'] and kept > 0
        files[name] = dict(path=str(target), sha256=sha(target), records=kept)
        statistics[name] = dict(parent=n, kept=kept, removed=n - kept, remapped_origins=remapped,
                                reasons=dict(reasons), retained_record_fields_unchanged=True)
    scope_path = WORK / 'data/probe_scope_audit.json'
    write(scope_path, dict(status='passed', policy_sha256=sha(WORK / 'filtering_policy.json'),
        parent_scope_audit=index['files']['probe_scope_audit'], auxiliary=statistics,
        inherited_probe_valid_receptor_separation=True, original_probe_splits_preserved=True))
    files['probe_scope_audit'] = dict(path=str(scope_path), sha256=sha(scope_path))
    write(WORK / 'auxiliary_filter.json', statistics)
    return files


def accept_reader(examples, family_spec):
    import torch
    from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
    from dllm.pipelines.immune_llada.fixed_chain.v9_bert import V9Collator, corrupt
    from dllm.pipelines.immune_llada.data.preprocessing.validators import validate_prepared_row
    torch.set_num_threads(2)
    config = FixedChainConfig(**json.loads((NEW / 'immune_config.json').read_text()))
    collator = V9Collator(config, family_spec=family_spec)
    rng = torch.Generator().manual_seed(20261103)
    maximum = count = 0
    relations = Counter()
    for start in range(0, len(examples), 8):
        rows = examples[start:start + 8]
        for row in rows:
            validate_prepared_row(row)
            assert not match(row)
        batch = collator(rows)
        noisy = corrupt(batch, collator.tokenizer, rng)
        assert noisy['labels'].ne(-100).any()
        for j, row in enumerate(rows):
            relation = row.get('labels', {}).get('relation', 'absent')
            relations[relation] += 1
            if relation == 'nonbinding':
                assert not (noisy['labels'][j].ne(-100) & ~batch['explicit_relation_mask'][j]).any()
        maximum = max(maximum, int(batch['attention_mask'].sum(1).max()))
        count += len(rows)
    return dict(sampled_records=count, relation_counts=dict(relations), max_tokens=maximum,
        actual_v9_collator=True, actual_label_independent_corruption=True,
        negative_relation_only_targets_verified=True, family_spec=family_spec)


def main(workers):
    started = time.time()
    policy = freeze()
    banks = json.loads((WORK / 'protected_keys.json').read_text())
    init(banks)
    if (WORK / 'release_receipt.json').exists():
        from scripts.research.bert_mlm_v8_data import release_binding
        bound = release_binding(NEW)
        assert bound['manifest_sha256'] == json.loads((WORK / 'release_receipt.json').read_text())['manifest_sha256']
        print('Already verified:', WORK / 'data/index.json', flush=True)
        return
    index = json.loads(PARENT_INDEX.read_text())
    assert sha(PARENT_INDEX) == policy['parent_index_sha256']
    from scripts.research.bert_mlm_v8_data import release_binding
    parent_bound = release_binding(PARENT)
    old_manifest = json.loads((PARENT / 'dataset_manifest.json').read_text())
    assert parent_bound['manifest_sha256'] == index['manifest_sha256']
    for name in ('data', 'shards', 'removed_rows'):
        (WORK / name).mkdir(exist_ok=True)
    NEW.mkdir(exist_ok=True)
    requests = auxiliary_requests(index)
    write(WORK / 'status.json', dict(status='building', started_utc=stamp(), completed=0, total=len(index['shards'])))
    jobs = [(s, requests[str(Path(s['path']).relative_to(PARENT))]) for s in index['shards']]
    receipts = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(banks,)) as pool:
        futures = {pool.submit(build_shard, job): job[0] for job in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            result = future.result()
            rel = str(Path(result['index']['path']).relative_to(NEW))
            receipts[rel] = result
            if n % 10 == 0 or n == len(jobs):
                status = dict(status='building', completed=n, total=len(jobs), elapsed_seconds=round(time.time() - started, 1))
                write(WORK / 'status.json', status)
                print(json.dumps(status), flush=True)
    # Preserve original shard ordering and within-shard retained row ordering.
    receipts = {str(Path(s['path']).relative_to(PARENT)): receipts[str(Path(s['path']).relative_to(PARENT))] for s in index['shards']}
    write(WORK / 'shard_receipts.json', dict(shards=receipts))
    totals = {s: sum(v['index']['records'] for v in receipts.values() if v['index']['split'] == s) for s in ('train', 'valid')}
    removed = {s: index['records'][s] - totals[s] for s in totals}
    for split in totals:
        assert removed[split] == sum(r['removed'] for r in receipts.values() if r['index']['split'] == split)
    shutil.copy2(PARENT / 'immune_config.json', NEW / 'immune_config.json')
    manifest = {k: deepcopy(old_manifest[k]) for k in ('format', 'schema_version', 'reader_contract', 'sources')}
    manifest.update(dataset_version=NEW.name, release_label='V9', revision=REVISION,
        inherited_cluster_policy=old_manifest['inherited_cluster_policy'], splits={},
        binding_unseen_filter=dict(parent=str(PARENT), parent_manifest_sha256=parent_bound['manifest_sha256'],
            parent_index=str(PARENT_INDEX), parent_index_sha256=sha(PARENT_INDEX),
            policy_path=str(WORK / 'filtering_policy.json'), policy_sha256=sha(WORK / 'filtering_policy.json'),
            shard_receipts=str(WORK / 'shard_receipts.json'), shard_receipts_sha256=sha(WORK / 'shard_receipts.json'),
            filter_scope='all_current_and_retained_supplementary_benchmarks_exact'))
    for split in totals:
        specs = [dict(path=rel, **{k: r['index'][k] for k in ('source', 'split', 'records', 'sha256')})
                 for rel, r in receipts.items() if r['index']['split'] == split]
        sources = Counter()
        for spec in specs:
            sources[spec['source']] += spec['records']
        manifest['splits'][split] = dict(records=totals[split], shards=specs,
            sources={k: dict(records=v) for k, v in sorted(sources.items())})
    write(NEW / 'dataset_manifest.json', manifest)
    files = filter_auxiliary(index, receipts)
    # Train-only vocabulary must bind the new manifest, never the old V9 fit.
    from scripts.data.build_v_family_labels import build as build_family
    family_path = WORK / 'family_labels/family_spec.json'
    if not family_path.exists():
        build_family(NEW, family_path.parent, workers)
    family_spec = json.loads(family_path.read_text())
    assert family_spec['fit_split'] == 'train' and family_spec['fit_manifest_sha256'] == sha(NEW / 'dataset_manifest.json')
    benchmark_banks = json.loads((AUDIT / 'banks.json').read_text())
    cohorts = json.loads((AUDIT / 'registry.json').read_text())['cohorts']
    audit.init(benchmark_banks, cohorts)
    replay, examples, remaining = [], [], defaultdict(Counter)
    write(WORK / 'status.json', dict(status='verifying', completed=0, total=len(jobs)))
    with ProcessPoolExecutor(max_workers=workers, initializer=verify_init, initargs=(banks, benchmark_banks, cohorts)) as pool:
        futures = {pool.submit(verify_shard, (old, receipts[str(Path(old['path']).relative_to(PARENT))])): old for old in index['shards']}
        for n, future in enumerate(as_completed(futures), 1):
            result = future.result()
            examples.extend(result.pop('examples'))
            remaining[result['split']].update(result.pop('remaining_benchmark_counts'))
            replay.append(result)
            if n % 10 == 0 or n == len(jobs):
                status = dict(status='verifying', completed=n, total=len(jobs), elapsed_seconds=round(time.time() - started, 1))
                write(WORK / 'status.json', status)
                print(json.dumps(status), flush=True)
    # Independently verify all promised old-audit key intersections are zero.
    for name, meta in cohorts.items():
        if meta['category'] == 'historical':
            continue
        required = (('heavy', 'light', 'h3', 'pair') if name.startswith('ab_') else
                    ('ap', 'bp', 'abp', 'fvabp') if name.startswith(('nm2025', 'uptcr/', 't4/')) else
                    ('cdr3b', 'b2b3') if name.startswith('t2/') else
                    ('ab', 'six_cdr') if name.startswith('t3/') else ())
        for split in totals:
            for kind in required:
                assert remaining[split][name + '/' + kind] == 0, (split, name, kind)
    for name, spec in files.items():
        if spec['path'].endswith('.jsonl'):
            assert sha(spec['path']) == spec['sha256']
            with open(spec['path']) as handle:
                for line in handle:
                    assert not match(json.loads(line)['record'])
    reader = accept_reader(examples, family_spec)
    write(WORK / 'remaining_benchmark_components.json', {s: dict(v) for s, v in remaining.items()})
    write(WORK / 'independent_replay.json', dict(status='passed', shards=replay,
        all_retained_bytes_and_offsets_verified=True, all_removed_ledger_rows_replayed=True,
        all_required_benchmark_intersections_zero=True, all_auxiliary_rows_policy_clean=True,
        remaining_components_sha256=sha(WORK / 'remaining_benchmark_components.json')))
    base = dict(status='passed', dataset_manifest_sha256=sha(NEW / 'dataset_manifest.json'),
        config_sha256=sha(NEW / 'immune_config.json'), policy_sha256=sha(WORK / 'filtering_policy.json'),
        shard_receipts_sha256=sha(WORK / 'shard_receipts.json'), records=totals, removed=removed,
        independent_replay=str(WORK / 'independent_replay.json'), independent_replay_sha256=sha(WORK / 'independent_replay.json'),
        reader=reader, family_spec_sha256=sha(family_path))
    for key, filename in (('collator_sha256', 'layout.py'), ('objective_sha256', 'unbinding_mlm.py'), ('vhh_objective_sha256', 'unbinding_vhh.py')):
        base[key] = sha(ROOT / 'dllm/pipelines/immune_llada/fixed_chain' / filename)
    for name in ('verification.json', 'reader_acceptance.json', 'independent_acceptance.json'):
        write(NEW / name, base)
    bound = release_binding(NEW)
    write(WORK / 'data/binding.json', bound)
    child_index = deepcopy(index)
    child_index.update(dataset_version=NEW.name, release_label='V9', revision=REVISION,
        data_dir=str(NEW), manifest=bound['manifest'], manifest_sha256=bound['manifest_sha256'],
        binding=str(WORK / 'data/binding.json'), binding_sha256=sha(WORK / 'data/binding.json'),
        shards=[r['index'] for r in receipts.values()], files=files, records=totals,
        parent_index=str(PARENT_INDEX), parent_index_sha256=sha(PARENT_INDEX),
        benchmark_filter_policy=str(WORK / 'filtering_policy.json'), benchmark_filter_policy_sha256=sha(WORK / 'filtering_policy.json'),
        family_spec=str(family_path), family_spec_sha256=sha(family_path), full_shard_hashes_verified=len(receipts))
    write(WORK / 'data/index.json', child_index)
    from scripts.research.run_bert_mlm import data_gate
    from dllm.pipelines.immune_llada.fixed_chain.v9_bert import OBJECTIVE
    gate = data_gate(dict(data_index=str(WORK / 'data/index.json'), data_index_sha256=sha(WORK / 'data/index.json'),
        model=bound['model'], objective=OBJECTIVE, family_prediction=family_spec))
    from scripts.research.bert_mlm_data import IndexedPreparedDataset
    for split in totals:
        dataset = IndexedPreparedDataset(WORK / 'data/index.json', split=split)
        assert len(dataset) == totals[split]
        for i in (0, len(dataset) // 2, len(dataset) - 1):
            assert dataset[i].split == split
    freeze()  # All frozen policy/data/source inputs must still match at publication.
    receipt = dict(status='passed', timestamp=stamp(), release_label='V9', revision=REVISION,
        dataset=str(NEW), index=str(WORK / 'data/index.json'), index_sha256=sha(WORK / 'data/index.json'),
        manifest_sha256=sha(NEW / 'dataset_manifest.json'), policy_sha256=sha(WORK / 'filtering_policy.json'),
        parent_records=index['records'], records=totals, removed=removed,
        rewritten_shards=sum(bool(r['removed']) for r in receipts.values()), total_shards=len(receipts),
        family_spec=str(family_path), family_spec_sha256=sha(family_path),
        auxiliary=json.loads((WORK / 'auxiliary_filter.json').read_text()),
        data_gate=gate, script_sha256=sha(__file__), training_started=False,
        existing_training_bindings_unchanged=True)
    write(WORK / 'release_receipt.json', receipt)
    write(ROOT / 'data/prepared/LATEST_BENCHMARK_CLEAN.json', dict(**receipt,
        release_receipt=str(WORK / 'release_receipt.json'), release_receipt_sha256=sha(WORK / 'release_receipt.json')))
    write(WORK / 'status.json', dict(status='passed', finished_utc=stamp(), elapsed_seconds=round(time.time() - started, 1)))
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    main(args.workers)
