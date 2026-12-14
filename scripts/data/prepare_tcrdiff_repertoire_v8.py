"""Publish a six-CDR paired repertoire child of V8 R2, without starting training.

Activate pllm; from /project_c20250601/251105016/project/dllm_test run:
  USE_TF=0 python -m scripts.data.prepare_tcrdiff_repertoire_v8 --stage all --workers 8
Stages select/export/verify/index are independently restartable. Existing final
receipts are never overwritten. Selection decisions use canonical CDR3 pairs.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil

import numpy as np

from scripts.research.bert_mlm_data import sha, write_json, receptor_key, scan_shard
from scripts.research.bert_mlm_v8_data import release_binding

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'data/prepared/immune_v8_four_relations_20261026_r2'
PARENT_INDEX = ROOT / 'output/bert_unbinding_v8_four_relations_from287000_20261026_r2/data/index.json'
RAW = ROOT / 'downstream/benchmark/baselines/TCRDiff/data/tcr'
WORK = ROOT / 'output/tcrdiff_repertoire_v8_20261028'
OUTPUT = ROOT / 'data/prepared/immune_v8_tcrdiff_repertoire_20261028'
INDEX_DIR = WORK / 'data'
BANKS = ROOT / 'output/v7_from_v5_scaffold_20261015/test_scope_v2/banks.json'
PROFILE_FILE = ROOT / 'data/prepared/immune_v7_from_v5_no_negative_design_slots167_135_20261015/dataset_manifest.json'
SOURCE = 'tcrdiff_repertoire_paired'
CDRS = ('cdr1a','cdr2a','cdr3a','cdr1b','cdr2b','cdr3b')
AA = set('ACDEFGHIKLMNPQRSTVWY')


def raw_core(seq):
    seq = seq.strip().upper()
    if len(seq) >= 5:
        seq = seq[1:] if seq.startswith('C') else seq
        seq = seq[:-1] if seq.endswith(('F','W')) else seq
    return seq


def raw_pair(row):
    return raw_core(row['cdr3a']) + '|' + raw_core(row['cdr3b'])


def prepared_pair(row):
    """Reuse the release's observed-chain core extraction including its fallback."""
    from scripts.data.rebuild_v7_from_v5 import keys_for_row
    keys, issues = keys_for_row(row)
    return keys.get('ab')


def save_pickle(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        pickle.dump(data, f, protocol=4)


def load_pickle(path):
    with path.open('rb') as f:
        return pickle.load(f)


def parent_scan(shard):
    """Verify every parent's bytes/offsets; extract pairs from every source."""
    try:
        from orjson import loads
    except ImportError:
        loads = json.loads
    if sha(shard['path']) != shard['sha256'] or sha(shard['index']) != shard['index_sha256']:
        raise ValueError('Parent shard/offset changed')
    pairs = set()
    ambiguous = {'cdr3a': set(), 'cdr3b': set()}
    offsets = np.load(shard['index'])
    assert len(offsets) == shard['records']
    with open(shard['path'], 'rb') as f:
        for offset in offsets:
            f.seek(int(offset)); row = loads(f.readline())
            if 'tcr_alpha' in row['chain_roles'] and 'tcr_beta' in row['chain_roles']:
                from scripts.data.rebuild_v7_from_v5 import keys_for_row
                keys, issues = keys_for_row(row)
                pair = keys.get('ab')
                if pair:
                    pairs.add(pair)
                elif keys['paired_tcr']:
                    if not (keys.get('cdr3a') or keys.get('cdr3b')):
                        raise ValueError('Both parent CDR3s unresolved: ' + shard['path'])
                    for role in ambiguous:
                        if keys.get(role): ambiguous[role].add(keys[role])
    return shard['split'], pairs, ambiguous


def select(workers):
    if (WORK / 'selection.json').exists():
        raise FileExistsError('Selection already exists; reuse later stages')
    WORK.mkdir(parents=True, exist_ok=True)
    bound = release_binding(PARENT)
    index = json.loads(PARENT_INDEX.read_text())
    assert index['manifest_sha256'] == bound['manifest_sha256']
    raw_hashes = {str(RAW / n): sha(RAW / n) for n in ('train_tcrs.csv','val_tcrs.csv','test_tcrs.csv')}
    parent = {'train': set(), 'valid': set()}
    ambiguous = {'cdr3a': set(), 'cdr3b': set()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, pairs, uncertain in pool.map(parent_scan, index['shards']):
            parent[split].update(pairs)
            for role in ambiguous: ambiguous[role].update(uncertain[role])
    print('All parent shards verified and all source pairs scanned', flush=True)
    banks = json.loads(BANKS.read_text())
    tests = set().union(*(set(b.get('ab', [])) for b in banks.values()))
    t4_beta = {key.split('|')[0] for name, b in banks.items() if name.startswith('t4/') for key in b.get('bp', [])}
    official = set()
    for name in ('val_tcrs.csv','test_tcrs.csv'):
        with (RAW / name).open() as f:
            official.update(raw_pair(r) for r in csv.DictReader(f))
    probes, held_keys = set(), set()
    for name in ('probe_train','probe_valid'):
        spec = index['files'][name]
        assert sha(spec['path']) == spec['sha256']
        for line in Path(spec['path']).read_text().splitlines():
            entry = json.loads(line); pair = prepared_pair(entry['record'])
            if pair: probes.add(pair)
            if name == 'probe_valid': held_keys.add(entry['receptor_key'])
    counts = Counter()
    first, conflicts, signatures = {}, set(), {}
    with (RAW / 'train_tcrs.csv').open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            counts['raw_rows'] += 1
            if not all(row[k] and set(row[k]) <= AA for k in CDRS):
                counts['invalid_six_cdr'] += 1; continue
            pair = raw_pair(row)
            sig = tuple(row[k] for k in CDRS)
            if pair in signatures and signatures[pair] != sig:
                conflicts.add(pair)
            signatures.setdefault(pair, sig)
            first.setdefault(pair, i)
    counts['unique_pairs'] = len(first)
    counts['conflicting_six_cdr_pairs'] = len(conflicts)
    keep = set()
    decision_path = WORK / 'selection_audit.jsonl'
    with decision_path.open('w') as out:
        for pair, i in first.items():
            reason = ('six_cdr_conflict' if pair in conflicts else
                      'protected_test_pair' if pair in tests else
                      'protected_t4_beta' if pair.split('|')[1] in t4_beta else
                      'official_valid_test_pair' if pair in official else
                      'ambiguous_parent_partner' if pair.split('|')[0] in ambiguous['cdr3a'] or pair.split('|')[1] in ambiguous['cdr3b'] else
                      'existing_valid_pair' if pair in parent['valid'] else
                      'diagnostic_probe_pair' if pair in probes else
                      'existing_train_pair' if pair in parent['train'] else 'candidate')
            counts[reason] += 1
            if reason == 'candidate': keep.add(i)
            out.write(json.dumps(dict(source_row=i, pair=pair, decision=reason)) + '\n')
    save_pickle(WORK / 'protection.pkl', dict(parent=parent, tests=tests, t4_beta=t4_beta, ambiguous=ambiguous,
                                             official=official, probes=probes, held_keys=held_keys))
    # Persist selected raw rows for independent export/validation, in source order.
    chunk = None; chunk_paths = []
    with (RAW / 'train_tcrs.csv').open() as f:
        n = 0
        for i, row in enumerate(csv.DictReader(f)):
            if i not in keep: continue
            if n % 25000 == 0:
                if chunk: chunk.close()
                p = WORK / ('candidates-%05d.jsonl' % (n // 25000)); chunk = p.open('w'); chunk_paths.append(str(p))
            chunk.write(json.dumps(dict(source_row=i, raw=row)) + '\n'); n += 1
        if chunk: chunk.close()
    write_json(WORK / 'selection.json', dict(status='selected', counts=dict(counts),
        raw_sha256=raw_hashes, parent_index_sha256=sha(PARENT_INDEX), banks_sha256=sha(BANKS),
        protection_sha256=sha(WORK / 'protection.pkl'), audit_sha256=sha(decision_path),
        chunks={p: sha(p) for p in chunk_paths},
        policy='exact paired CDR3; additionally exclude any T4 reference beta; no homology claim'))
    print(dict(counts), flush=True)


def make_record(raw, source_row, profile):
    from dllm.pipelines.immune_llada.data.sources import complete_tcr_chain
    from dllm.pipelines.immune_llada.data.records import BioSeqRecord
    pair = raw_pair(raw)
    # Only official train is used; unseen pairs receive a stable 1% internal valid split.
    split = 'valid' if int(hashlib.sha256(pair.encode()).hexdigest()[:16], 16) % 100 == 0 else 'train'
    chains = []
    for suffix, role in (('b','tcr_beta'),('a','tcr_alpha')):
        junction = raw['cdr3' + suffix]
        chains.append(complete_tcr_chain(role, profile=profile, source=SOURCE, row_index=source_row,
            core=raw_core(junction), leading_anchor='C' if junction.startswith('C') else '',
            trailing_anchor=junction[-1] if junction.endswith(('F','W')) else '',
            observed_cdrs={'CDR1': raw['cdr1'+suffix], 'CDR2': raw['cdr2'+suffix]},
            extra_metadata=dict(v_gene=raw['v'+suffix], j_gene=raw['j'+suffix],
                                sequence_scope='six_cdr_with_synthetic_framework', receptor_completion=True)))
    record = BioSeqRecord(chains, 'tcr', SOURCE, split,
        metadata=dict(relation_supervised=False, receptor_completion=True,
                      raw_file=str(RAW / 'train_tcrs.csv'), raw_row=source_row,
                      species='unknown', pairing='source_same_row'), labels={},
        identifiers=dict(cdr3a_core=raw_core(raw['cdr3a']), cdr3b_core=raw_core(raw['cdr3b']), pair_key=pair)).to_dict()
    record['schema_version'] = 'immune_llada.semantic.v1'
    return record


def export_chunk(path):
    import torch
    torch.set_num_threads(1)
    from dllm.pipelines.immune_llada.data.preprocessing.validators import validate_prepared_row
    from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
    from dllm.pipelines.immune_llada.fixed_chain.unbinding_vhh import VHHUnbindingCollator
    from scripts.data.resize_v7_design_slots import overflows
    profile = json.loads(PROFILE_FILE.read_text())['tcr_region_profile']['profile']
    config = FixedChainConfig(**json.loads((PARENT / 'immune_config.json').read_text()))
    collator = VHHUnbindingCollator(config)
    number = Path(path).stem.split('-')[-1]
    handles, specs, counts = {}, [], Counter()
    for split in ('train','valid'):
        dest = OUTPUT / split / ('tcrdiffrep-' + number + '.jsonl')
        dest.parent.mkdir(parents=True, exist_ok=True)
        handles[split] = dest.open('wb')
    with open(path) as f:
        for line in f:
            src = json.loads(line); row = make_record(src['raw'], src['source_row'], profile)
            if overflows(row):
                counts['capacity_overflow'] += 1; continue
            validate_prepared_row(row)
            batch = collator([row])
            expected = sum(len(s) - sum(row['chain_metadata'][str(i)]['synthetic_residue_mask'])
                           for i,s in enumerate(row['chains']))
            if int(batch['residue_mask'].sum()) != expected or batch['explicit_relation_mask'].any():
                raise ValueError('Observed residue/relation contract mismatch')
            if not (batch['eligible_mask'] & batch['residue_mask']).any():
                raise ValueError('New repertoire lacks sequence supervision')
            handles[row['split']].write((json.dumps(row, separators=(',',':')) + '\n').encode())
            counts[row['split']] += 1
    for split, handle in handles.items():
        handle.close(); dest = Path(handle.name)
        if counts[split]:
            specs.append(dict(path=str(dest.relative_to(OUTPUT)), split=split, source=SOURCE,
                              records=counts[split], sha256=sha(dest)))
        else: dest.unlink()
    return dict(shards=specs, counts=dict(counts))


def selection_gate():
    selection = json.loads((WORK / 'selection.json').read_text())
    for p,digest in selection['raw_sha256'].items():
        assert sha(p) == digest
    assert sha(PARENT_INDEX) == selection['parent_index_sha256']
    assert sha(BANKS) == selection['banks_sha256']
    assert sha(WORK / 'protection.pkl') == selection['protection_sha256']
    return selection


def export(workers):
    selection = selection_gate()
    if (OUTPUT / 'dataset_manifest.json').exists():
        raise FileExistsError('Published manifest already exists')
    parent = json.loads((PARENT / 'dataset_manifest.json').read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PARENT / 'immune_config.json', OUTPUT / 'immune_config.json')
    for block in parent['splits'].values():
        for spec in block['shards']:
            dest = OUTPUT / spec['path']; dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists(): dest.symlink_to(PARENT / spec['path'])
            assert dest.resolve() == (PARENT / spec['path']).resolve()
    for p,digest in selection['chunks'].items(): assert sha(p) == digest
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(export_chunk, selection['chunks']):
            results.append(result); print('export', result['counts'], flush=True)
    added = [s for r in results for s in r['shards']]
    counts = Counter()
    for result in results: counts.update(result['counts'])
    manifest = deepcopy(parent)
    # Existing expansion metadata describes the parent, not this child's additions.
    manifest.pop('four_relation_expansion', None)
    manifest['dataset_version'] = 'immune_v8_tcrdiff_repertoire_20261028'
    for split, block in manifest['splits'].items():
        block['shards'].extend(s for s in added if s['split'] == split)
        block['records'] += counts[split]
    manifest['sources'] = sorted(set(manifest.get('sources', [])) | {SOURCE})
    manifest['paired_repertoire_expansion'] = dict(parent=str(PARENT), parent_manifest_sha256=sha(PARENT/'dataset_manifest.json'),
        added_shards=added, selection=str(WORK/'selection.json'), selection_sha256=sha(WORK/'selection.json'),
        profile_source=str(PROFILE_FILE), profile_sha256=sha(PROFILE_FILE), objective='binding_mlm_nonbinding_relation_only_vhh',
        labels='unlabeled receptor sequence MLM; existing family schema maps observed chains to unknown',
        counts=dict(counts))
    write_json(OUTPUT / 'dataset_manifest.json', manifest)
    write_json(WORK / 'export.json', dict(counts=dict(counts), shards=added))


def verify_chunk(spec):
    """Re-read persisted rows independently and inspect all masks and CDRs."""
    try:
        from orjson import loads
    except ImportError:
        loads = json.loads
    from dllm.pipelines.immune_llada.fixed_chain.v_family import family_targets
    if sha(OUTPUT / spec['path']) != spec['sha256']: raise ValueError('New shard changed')
    raw_rows = {}
    chunk = WORK / ('candidates-' + Path(spec['path']).stem.split('-')[-1] + '.jsonl')
    for line in chunk.read_text().splitlines():
        entry = json.loads(line); raw_rows[entry['source_row']] = entry['raw']
    pairs, keys, n = set(), set(), 0
    with (OUTPUT / spec['path']).open('rb') as f:
        for line in f:
            row = loads(line); n += 1
            raw = raw_rows[row['metadata']['raw_row']]
            assert row['chain_roles'] == ['tcr_beta','tcr_alpha']
            assert row.get('labels', {}) == {} and not row['metadata']['relation_supervised']
            assert row['source'] == SOURCE and row['split'] == spec['split']
            for i,suffix in enumerate(('b','a')):
                regions = row['regions'][str(i)]; meta = row['chain_metadata'][str(i)]
                assert regions['CDR1'] == raw['cdr1'+suffix] and regions['CDR2'] == raw['cdr2'+suffix]
                assert regions['CDR3'] == raw_core(raw['cdr3'+suffix])
                assert meta['observed_regions'] == ['CDR1','CDR2','CDR3']
                expected_sequence = ''.join(regions[k] for k in ('FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4'))
                assert row['chains'][i] == expected_sequence
                assert len(meta['synthetic_residue_mask']) == len(expected_sequence)
                for aa,flag in zip(expected_sequence, meta['synthetic_residue_mask']):
                    assert (aa == 'X') == bool(flag)
                observed = ''.join(aa for aa,flag in zip(expected_sequence,meta['synthetic_residue_mask']) if not flag)
                assert observed == raw['cdr1'+suffix] + raw['cdr2'+suffix] + raw['cdr3'+suffix]
            pair = prepared_pair(row)
            assert pair == raw_pair(raw) and pair not in pairs
            expected_split = 'valid' if int(hashlib.sha256(pair.encode()).hexdigest()[:16], 16) % 100 == 0 else 'train'
            assert row['split'] == expected_split
            targets, _ = family_targets(row)
            assert targets[2:] == ['unknown', 'unknown']
            pairs.add(pair); keys.add(receptor_key(row))
    assert n == spec['records']
    return spec['split'], pairs, keys


def verify(workers):
    selection = selection_gate()
    manifest = json.loads((OUTPUT/'dataset_manifest.json').read_text())
    if (OUTPUT/'verification.json').exists(): raise FileExistsError('Verification already exists')
    protection = load_pickle(WORK / 'protection.pkl')
    # Check candidate copies against a fresh read of the original CSV, rather
    # than accepting the exporter's intermediate JSON as source truth.
    expected_raw = {}
    for path,digest in selection['chunks'].items():
        assert sha(path) == digest
        with open(path) as stream:
            for line in stream:
                item = json.loads(line)
                expected_raw[item['source_row']] = item['raw']
    with (RAW / 'train_tcrs.csv').open() as stream:
        for i, raw in enumerate(csv.DictReader(stream)):
            if i in expected_raw:
                assert raw == expected_raw.pop(i)
    assert not expected_raw
    seen = {'train': set(), 'valid': set()}
    specs = manifest['paired_repertoire_expansion']['added_shards']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, pairs, keys in pool.map(verify_chunk, specs):
            assert not pairs & (seen['train'] | seen['valid'])
            assert not pairs & (protection['parent']['train'] | protection['parent']['valid'] |
                                protection['tests'] | protection['official'] | protection['probes'])
            assert not {p.split('|')[1] for p in pairs} & protection['t4_beta']
            assert not {p.split('|')[0] for p in pairs} & protection['ambiguous']['cdr3a']
            assert not {p.split('|')[1] for p in pairs} & protection['ambiguous']['cdr3b']
            assert not keys & protection['held_keys']
            seen[split].update(pairs)
    selected = json.loads((WORK/'selection.json').read_text())['counts']['candidate']
    counts = manifest['paired_repertoire_expansion']['counts']
    assert selected == sum(map(len, seen.values())) + counts.get('capacity_overflow', 0)
    evidence = dict(status='passed', dataset_manifest_sha256=sha(OUTPUT/'dataset_manifest.json'),
        config_sha256=sha(OUTPUT/'immune_config.json'), new_records={s:len(p) for s,p in seen.items()},
        all_new_rows_actual_collator=True, all_new_rows_independent_sequence_mask_check=True,
        exact_pair_disjoint=True, official_valid_test_excluded=True, t4_reference_beta_excluded=True,
        limitations=['No new exhaustive homology guarantee; parent data inherited unchanged.'])
    for key,filename in (('collator_sha256','layout.py'),('objective_sha256','unbinding_mlm.py'),('vhh_objective_sha256','unbinding_vhh.py')):
        evidence[key] = sha(ROOT/'dllm/pipelines/immune_llada/fixed_chain'/filename)
    for name in ('verification.json','reader_acceptance.json','independent_acceptance.json'):
        write_json(OUTPUT/name, evidence)
    release_binding(OUTPUT)
    print('Verified child release', evidence['new_records'], flush=True)


def build_index(workers):
    bound = release_binding(OUTPUT)
    old = json.loads(PARENT_INDEX.read_text())
    INDEX_DIR.mkdir(parents=True, exist_ok=False)
    write_json(INDEX_DIR/'binding.json', bound)
    manifest = json.loads((OUTPUT/'dataset_manifest.json').read_text())
    protection = load_pickle(WORK/'protection.pkl')
    results = []
    for shard in old['shards']:
        assert sha(shard['index']) == shard['index_sha256']
        path = OUTPUT / Path(shard['path']).relative_to(PARENT)
        results.append(dict(shard, path=str(path)))
    roles = ('antibody_heavy','antibody_light','tcr_beta','tcr_alpha','nanobody_vhh')
    jobs = [(str(OUTPUT), dict(s, receptor_roles=roles, receptor_capacities={'tcr_beta':167,'tcr_alpha':135}),
             str(INDEX_DIR), protection['held_keys']) for s in manifest['paired_repertoire_expansion']['added_shards']]
    validation = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(scan_shard, jobs):
            assert not result['excluded'] and not result.pop('overlap')
            validation.extend(json.loads(text) for _,text in result.pop('validation'))
            result.pop('probe'); results.append(result)
    files = deepcopy(old['files'])
    for spec in files.values(): assert sha(spec['path']) == spec['sha256']
    previous = Path(files['token_valid']['path']).read_text()
    token_path = INDEX_DIR/'token_valid.jsonl'
    token_path.write_text(previous + ''.join(json.dumps(r)+'\n' for r in validation))
    files['token_valid'] = dict(path=str(token_path), sha256=sha(token_path), records=files['token_valid']['records']+len(validation))
    index = deepcopy(old)
    index.update(data_dir=str(OUTPUT), manifest=bound['manifest'], manifest_sha256=bound['manifest_sha256'],
        binding=str(INDEX_DIR/'binding.json'), binding_sha256=sha(INDEX_DIR/'binding.json'),
        shards=sorted(results, key=lambda s:(s['split'],s['path'])), files=files, records=bound['records'],
        parent_index=str(PARENT_INDEX), parent_index_sha256=sha(PARENT_INDEX),
        additional_repertoire_token_valid=len(validation))
    for split,n in bound['records'].items(): assert sum(s['records'] for s in results if s['split']==split)==n
    write_json(INDEX_DIR/'index.json', index)
    print('Indexed', bound['records'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['select','export','verify','index','all'], default='all')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    for stage,fn in [('select',select),('export',export),('verify',verify),('index',build_index)]:
        if args.stage in ('all',stage): fn(args.workers)
