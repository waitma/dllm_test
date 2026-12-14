"""Publish V9 with the agreed exact unseen-binding epitope exclusion.

Activate pllm; from /project_c20250601/251105016/project/dllm_test run:
  USE_TF=0 python -m scripts.data.clean_binding_unseen_v9 --workers 12
Creates an immutable child, verifies retained bytes/offsets/reader inputs, then
publishes LATEST_V9.json. Parent data and checkpoint bindings are never rewritten.
"""
import argparse
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from scripts.research.bert_mlm_data import sha, write_json
from scripts.research.bert_mlm_v8_data import release_binding
from scripts.downstream.audit_binding_unseen_exposure import BANKS, COHORTS

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'data/prepared/immune_v9_tcrdesign_clustered_20261028'
PARENT_INDEX = ROOT / 'output/tcrdesign_clustered_v9_20261028/data/index.json'
NEW = ROOT / 'data/prepared/immune_v9_tcrdesign_clustered_binding_clean_20261029'
WORK = ROOT / 'output/immune_v9_binding_clean_20261029'
ESTIMATE = ROOT / 'output/tcr_binding_cleanup_estimate_20261029'
POLICY = None


def init(policy):
    global POLICY
    POLICY = set(policy['epitopes'])


def matched_peptides(row, epitopes):
    """Match observed peptide inputs, independently of receptor pairing/label."""
    hits = set()
    for i, (role, seq) in enumerate(zip(row['chain_roles'], row['chains'])):
        if role != 'peptide':
            continue
        mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask')
        if mask is not None:
            if len(mask) != len(seq) or any(x not in (0, 1) for x in mask):
                raise ValueError('Invalid synthetic peptide mask')
            seq = ''.join(a for a, m in zip(seq, mask) if not m)
        if seq in epitopes:
            hits.add(seq)
    return hits


def build_shard(job):
    spec, removed_offsets, requests = job
    rel = str(Path(spec['path']).relative_to(PARENT))
    receipt = WORK / 'shards' / (rel.replace('/', '__') + '.json')
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        assert saved['parent_sha256'] == spec['sha256']
        assert sha(NEW / rel) == saved['sha256']
        assert sha(saved['index']['index']) == saved['index']['index_sha256']
        assert saved['removed'] == len(removed_offsets)
        return saved
    assert spec['records'] == spec['original_records'] and not spec['excluded']
    assert sha(spec['index']) == spec['index_sha256']
    original_offsets = np.load(spec['index'], allow_pickle=False)
    assert len(original_offsets) == spec['records']
    dest = NEW / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    offsets_path = WORK / 'data' / (spec['split'] + '_' + dest.stem + '.npy')
    removed_labels, removed_residues = Counter(), Counter()
    remap = {}
    if not removed_offsets:
        assert sha(spec['path']) == spec['sha256']
        if not dest.exists():
            dest.symlink_to(Path(spec['path']).resolve(strict=True))
        if not offsets_path.exists():
            os.link(spec['index'], offsets_path)
        digest = spec['sha256']
        remap = {str(p): p for p in requests}
    else:
        h, output_digest = hashlib.sha256(), hashlib.sha256()
        position = new_position = seen = removed = 0
        offsets = array('Q')
        with open(spec['path'], 'rb') as source, dest.open('wb') as out:
            for raw in source:
                h.update(raw)
                assert position == int(original_offsets[seen])
                old_position = position
                position += len(raw)
                seen += 1
                if old_position in removed_offsets:
                    row = json.loads(raw)
                    assert matched_peptides(row, POLICY)
                    removed += 1
                    removed_labels[row.get('labels', {}).get('relation', 'absent')] += 1
                    for i, (role, seq) in enumerate(zip(row['chain_roles'], row['chains'])):
                        if role in spec['observed_residues']:
                            mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask', [])
                            removed_residues[role] += len(seq) - sum(mask)
                    continue
                if old_position in requests:
                    remap[str(old_position)] = new_position
                offsets.append(new_position)
                out.write(raw)
                output_digest.update(raw)
                new_position += len(raw)
        assert seen == spec['records'] and removed == len(removed_offsets)
        assert h.hexdigest() == spec['sha256']
        np.save(offsets_path, np.asarray(offsets, dtype=np.uint64))
        digest = output_digest.hexdigest()
    new_spec = deepcopy(spec)
    new_spec.update(path=str(dest), resolved_path=str(dest.resolve(strict=True)), sha256=digest,
        index=str(offsets_path), index_sha256=sha(offsets_path), records=spec['records']-len(removed_offsets),
        original_records=spec['records']-len(removed_offsets), excluded={},
        observed_residues={k: v-removed_residues[k] for k,v in spec['observed_residues'].items()})
    assert all(v >= 0 for v in new_spec['observed_residues'].values())
    result = dict(parent_sha256=spec['sha256'], parent_records=spec['records'],
        sha256=digest, removed=len(removed_offsets), removed_labels=dict(removed_labels),
        old_to_new_requested_offsets=remap, index=new_spec)
    write_json(receipt, result)
    return result


def verify_shard(job):
    """Replay selection from parent content, not from candidate offset lists."""
    old, current = job
    path = Path(current['path'])
    offsets = np.load(current['index'], allow_pickle=False)
    h = hashlib.sha256()
    retained = removed = position = 0
    labels = Counter()
    examples = {}
    with open(old['path'], 'rb') as parent, path.open('rb') as child:
        for raw in parent:
            row = json.loads(raw) if b'"peptide"' in raw else None
            hit = bool(row is not None and matched_peptides(row, POLICY))
            if hit:
                removed += 1
                labels[row.get('labels', {}).get('relation', 'absent')] += 1
                continue
            actual = child.readline()
            assert actual == raw, str(path)
            assert retained < len(offsets) and int(offsets[retained]) == position
            h.update(actual)
            position += len(actual)
            retained += 1
            # Sample every shard plus both labels of conditional sources.
            if row is None and not examples:
                row = json.loads(raw)
            if row is not None:
                key = row.get('labels', {}).get('relation', 'absent')
                examples.setdefault(key, row)
        assert not child.read(1)
    assert retained == current['records'] == len(offsets)
    assert removed == old['records'] - retained
    assert h.hexdigest() == current['sha256'] and sha(current['index']) == current['index_sha256']
    return dict(records=retained, removed=removed, removed_labels=dict(labels),
        split=current['split'], source=current['source'], examples=list(examples.values()))


def filter_auxiliary(old_index, receipts, policy):
    files, summary = {}, {}
    physical = {str(Path(s['path']).resolve()): str(Path(s['path']).relative_to(PARENT)) for s in old_index['shards']}
    for name, spec in old_index['files'].items():
        assert sha(spec['path']) == spec['sha256']
        if not str(spec['path']).endswith('.jsonl'):
            continue
        target = WORK / 'data' / (name + '.jsonl')
        kept = removed = metadata_only_differences = 0
        with target.open('w') as out:
            for raw in Path(spec['path']).read_text().splitlines():
                sample = json.loads(raw)
                if matched_peptides(sample['record'], set(policy['epitopes'])):
                    removed += 1
                    continue
                if name == 'token_valid':
                    origin = sample['origin']
                    rel = physical[str(Path(origin['path']).resolve())]
                    new_offset = receipts[rel]['old_to_new_requested_offsets'][str(origin['offset'])]
                    new_path = NEW / rel
                    with new_path.open('rb') as f:
                        f.seek(new_offset)
                        row = json.loads(f.readline())
                    assert {k:v for k,v in row.items() if k != 'metadata'} == {
                        k:v for k,v in sample['record'].items() if k != 'metadata'}
                    metadata_only_differences += int(row != sample['record'])
                    sample['parent_origin'] = deepcopy(origin)
                    sample['origin'] = dict(path=str(new_path), offset=new_offset)
                out.write(json.dumps(sample, separators=(',', ':')) + '\n')
                kept += 1
        assert kept + removed == spec['records']
        assert kept > 0
        files[name] = dict(path=str(target), sha256=sha(target), records=kept)
        summary[name] = dict(parent=spec['records'], removed=removed, kept=kept,
            retained_input_fields_preserved=True, historical_provenance_metadata_differences=metadata_only_differences)
    audit = WORK / 'data/probe_scope_audit.json'
    original = old_index['files']['probe_scope_audit']
    write_json(audit, dict(status='passed', parent_scope_audit=original,
        policy_sha256=sha(WORK / 'filtering_policy.json'), auxiliary=summary,
        probe_protocol='Only remove exact protected peptides; retain all remaining external probe records/splits unchanged',
        inherited_no_probe_valid_receptor_in_training='Retained probes and pretraining rows are subsets of their accepted parents'))
    files['probe_scope_audit'] = dict(path=str(audit), sha256=sha(audit))
    write_json(WORK / 'auxiliary_filter.json', summary)
    return files


def accept_reader(examples, manifest):
    import torch
    from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
    from dllm.pipelines.immune_llada.fixed_chain.v_family import VFamilyCollator, corrupt
    from dllm.pipelines.immune_llada.data.preprocessing.validators import validate_prepared_row
    torch.set_num_threads(2)
    family = json.loads((ROOT / 'output/downstream_generation/bert_v8_vfamily_step40000_20261027/checkpoint/research_config.json').read_text())['family_spec']
    collator = VFamilyCollator(FixedChainConfig(**json.loads((NEW / 'immune_config.json').read_text())), family_spec=family)
    generator = torch.Generator().manual_seed(42)
    count = maximum = 0
    for start in range(0, len(examples), 8):
        rows = examples[start:start+8]
        for row in rows:
            validate_prepared_row(row)
            assert not matched_peptides(row, POLICY)
        batch = collator(rows)
        noisy = corrupt(batch, collator.tokenizer, generator)
        assert noisy['labels'].ne(-100).any()
        for j,row in enumerate(rows):
            if row.get('labels', {}).get('relation') == 'nonbinding':
                assert not (noisy['labels'][j].ne(-100) & ~batch['explicit_relation_mask'][j]).any()
        count += len(rows)
        maximum = max(maximum, int(batch['attention_mask'].sum(1).max()))
    return dict(sampled_records=count, actual_v_family_collator=True, actual_corruption=True,
        nonbinding_relation_only_verified=True, max_tokens=maximum, family_spec=family)


def main(workers):
    if (WORK / 'release_receipt.json').exists():
        release_binding(NEW)
        print('Already published', WORK / 'data/index.json')
        return
    assert sha(PARENT_INDEX) == '60e4a6a8255604fc9da308fade9be2c1ad33381e5469223e4009d0180d946499'
    parent_bound = release_binding(PARENT)
    old_index = json.loads(PARENT_INDEX.read_text())
    old_manifest = json.loads((PARENT / 'dataset_manifest.json').read_text())
    estimate_receipt = json.loads((ESTIMATE / 'receipt.json').read_text())
    for name, digest in estimate_receipt['files'].items():
        assert sha(ESTIMATE / name) == digest
    banks = json.loads(BANKS.read_text())
    eps = sorted(set().union(*(set(banks[c]['peptide']) for c in COHORTS)))
    assert len(eps) == 395
    policy = dict(schema='immune.binding_unseen.exact_peptide_filter.v1', epitopes=eps, cohorts=list(COHORTS),
        banks=str(BANKS), banks_sha256=sha(BANKS), parent_index=str(PARENT_INDEX), parent_index_sha256=sha(PARENT_INDEX),
        estimate_summary=str(ESTIMATE / 'summary.json'), estimate_summary_sha256=sha(ESTIMATE / 'summary.json'),
        candidate_ledger=str(ESTIMATE / 'v9_removal_candidates.tsv'), candidate_ledger_sha256=sha(ESTIMATE / 'v9_removal_candidates.tsv'),
        rule='Delete entire records with exact observed peptide in protected epitope union, all labels and paired/unpaired, train/valid and auxiliary JSONL',
        limitations=['No additional homology screen', 'No epitope inference for unannotated repertoires', 'Existing checkpoints retain their historical data exposure'])
    WORK.mkdir(exist_ok=True)
    (WORK / 'data').mkdir(exist_ok=True)
    (WORK / 'shards').mkdir(exist_ok=True)
    NEW.mkdir(exist_ok=True)
    if (WORK / 'filtering_policy.json').exists():
        assert json.loads((WORK / 'filtering_policy.json').read_text()) == policy
    else:
        write_json(WORK / 'filtering_policy.json', policy)
    init(policy)
    removals = defaultdict(set)
    with (ESTIMATE / 'v9_removal_candidates.tsv').open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            assert row['policy'] == 'exact_peptide'
            rel = str(Path(row['path']).relative_to(PARENT))
            removals[rel].add(int(row['byte_offset']))
    physical = {str(Path(s['path']).resolve()): str(Path(s['path']).relative_to(PARENT)) for s in old_index['shards']}
    requests = defaultdict(set)
    for raw in Path(old_index['files']['token_valid']['path']).read_text().splitlines():
        sample = json.loads(raw)
        if not matched_peptides(sample['record'], POLICY):
            rel = physical[str(Path(sample['origin']['path']).resolve())]
            requests[rel].add(sample['origin']['offset'])
    jobs = [(s, removals[str(Path(s['path']).relative_to(PARENT))], requests[str(Path(s['path']).relative_to(PARENT))]) for s in old_index['shards']]
    receipts = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(policy,)) as pool:
        for n,result in enumerate(pool.map(build_shard, jobs), 1):
            rel = str(Path(result['index']['path']).relative_to(NEW))
            receipts[rel] = result
            if n % 25 == 0:
                print('Built', n, '/', len(jobs), flush=True)
    write_json(WORK / 'shard_receipts.json', dict(shards=receipts))
    totals = {s: sum(r['index']['records'] for r in receipts.values() if r['index']['split'] == s) for s in ('train', 'valid')}
    assert totals == {'train': 9198999, 'valid': 77702}
    assert {s: sum(r['removed'] for r in receipts.values() if r['index']['split'] == s) for s in totals} == {'train':77576, 'valid':1697}
    shutil.copy2(PARENT / 'immune_config.json', NEW / 'immune_config.json')
    manifest = {k: deepcopy(old_manifest[k]) for k in ('format','schema_version','reader_contract')}
    manifest.update(dataset_version=NEW.name, release_label='V9', revision='binding_unseen_clean_20261029',
        sources=old_manifest['sources'], inherited_cluster_policy=old_manifest['single_chain_expansion']['cluster_policy'],
        splits={}, binding_unseen_filter=dict(parent=str(PARENT), parent_manifest_sha256=parent_bound['manifest_sha256'],
            parent_index=str(PARENT_INDEX), parent_index_sha256=sha(PARENT_INDEX),
            policy_path=str(WORK / 'filtering_policy.json'), policy_sha256=sha(WORK / 'filtering_policy.json'),
            shard_receipts=str(WORK / 'shard_receipts.json'), shard_receipts_sha256=sha(WORK / 'shard_receipts.json')))
    for split in totals:
        specs = [{k:r['index'][k] for k in ('source','split','records','sha256')} |
                 dict(path=rel) for rel,r in receipts.items() if r['index']['split'] == split]
        sources = Counter()
        for s in specs:
            sources[s['source']] += s['records']
        manifest['splits'][split] = dict(records=totals[split], shards=specs,
            sources={k:dict(records=v) for k,v in sorted(sources.items())})
    write_json(NEW / 'dataset_manifest.json', manifest)
    files = filter_auxiliary(old_index, receipts, policy)
    replay, examples = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(policy,)) as pool:
        for n,result in enumerate(pool.map(verify_shard, [(old, receipts[str(Path(old['path']).relative_to(PARENT))]['index']) for old in old_index['shards']]), 1):
            examples.extend(result.pop('examples'))
            replay.append(result)
            if n % 25 == 0:
                print('Independently replayed', n, '/', len(jobs), flush=True)
    for spec in files.values():
        if spec['path'].endswith('.jsonl'):
            for line in Path(spec['path']).read_text().splitlines():
                assert not matched_peptides(json.loads(line)['record'], POLICY)
    reader = accept_reader(examples, manifest)
    write_json(WORK / 'independent_replay.json', dict(status='passed', shards=replay,
        zero_protected_epitopes_in_retained_rows=True, every_retained_row_byte_identical_to_parent=True,
        every_retained_offset_verified=True, all_auxiliary_rows_zero_protected_epitopes=True))
    base = dict(status='passed', dataset_manifest_sha256=sha(NEW / 'dataset_manifest.json'),
        config_sha256=sha(NEW / 'immune_config.json'), policy_sha256=sha(WORK / 'filtering_policy.json'),
        shard_receipts_sha256=sha(WORK / 'shard_receipts.json'), records=totals,
        removed={'train':77576,'valid':1697}, independent_replay=str(WORK / 'independent_replay.json'),
        independent_replay_sha256=sha(WORK / 'independent_replay.json'), reader=reader)
    for key, filename in (('collator_sha256','layout.py'),('objective_sha256','unbinding_mlm.py'),('vhh_objective_sha256','unbinding_vhh.py')):
        base[key] = sha(ROOT / 'dllm/pipelines/immune_llada/fixed_chain' / filename)
    for name in ('verification.json','reader_acceptance.json','independent_acceptance.json'):
        write_json(NEW / name, base)
    bound = release_binding(NEW)
    write_json(WORK / 'data/binding.json', bound)
    index = deepcopy(old_index)
    historical = {k:index.pop(k) for k in tuple(index) if k.startswith(('additional_', 'version_promotion_'))}
    index.update(dataset_version=NEW.name, release_label='V9', revision=manifest['revision'], data_dir=str(NEW),
        manifest=bound['manifest'], manifest_sha256=bound['manifest_sha256'], binding=str(WORK / 'data/binding.json'),
        binding_sha256=sha(WORK / 'data/binding.json'), shards=[r['index'] for r in receipts.values()],
        files=files, records=totals, parent_index=str(PARENT_INDEX), parent_index_sha256=sha(PARENT_INDEX),
        historical_parent_metadata=historical, full_shard_hashes_verified=len(receipts))
    write_json(WORK / 'data/index.json', index)
    from scripts.research.run_bert_mlm import data_gate
    gate = data_gate(dict(data_index=str(WORK / 'data/index.json'), data_index_sha256=sha(WORK / 'data/index.json'),
        model=bound['model'], objective='binding_mlm_nonbinding_relation_only_vhh_v_family', family_prediction=reader['family_spec']))
    from scripts.research.bert_mlm_data import IndexedPreparedDataset
    for split in totals:
        dataset = IndexedPreparedDataset(WORK / 'data/index.json', split=split)
        assert len(dataset) == totals[split]
        for i in (0,len(dataset)//2,len(dataset)-1):
            record = dataset[i]
            assert not any(c.role == 'peptide' and c.sequence in POLICY for c in record.chains)
    timestamp = datetime.now(timezone.utc).isoformat()
    receipt = dict(status='passed', release_label='V9', revision=manifest['revision'], dataset=str(NEW),
        index=str(WORK / 'data/index.json'), index_sha256=sha(WORK / 'data/index.json'),
        manifest_sha256=sha(NEW / 'dataset_manifest.json'), records=totals,
        removed={'train':77576,'valid':1697}, auxiliary=json.loads((WORK / 'auxiliary_filter.json').read_text()),
        data_gate=gate, script_sha256=sha(Path(__file__)), training_started=False, timestamp=timestamp)
    write_json(WORK / 'release_receipt.json', receipt)
    marker = dict(status='superseded', reason='User requested exact binding unseen epitope cleanup as latest V9',
        timestamp=timestamp, replacement=str(NEW), replacement_index=str(WORK / 'data/index.json'),
        replacement_index_sha256=receipt['index_sha256'], replacement_status='ready', training_started=False)
    write_json(PARENT / 'SUPERSEDED.json', marker)
    write_json(PARENT_INDEX.parent.parent / 'SUPERSEDED.json', marker)
    # The immutable child remains valid with an archived ancestor. New direct
    # bindings to the old root must now fail.
    release_binding(NEW)
    try:
        release_binding(PARENT)
    except ValueError as e:
        assert 'Superseded' in str(e)
    else:
        raise AssertionError('Old V9 root remained eligible for new training')
    write_json(ROOT / 'data/prepared/LATEST_V9.json', dict(**receipt, release_receipt=str(WORK / 'release_receipt.json'),
        release_receipt_sha256=sha(WORK / 'release_receipt.json')))
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    main(parser.parse_args().workers)
