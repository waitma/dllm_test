"""Filter expanded recognition data and construct explicitly inferred train negatives.

Activate pllm; run USE_TF=0 python -B -m scripts.data.build_negative_expansion --stage all.
The immutable child preserves parent shards, while provenance separates measured
screen labels from inferred mismatches. Never alter a receptor/antigen sequence.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import shutil

from scripts.data.collect_negative_expansion import (
    ROOT, WORK, PARENT, audit_keys, receptor_identity, interaction_identity, task_family, normalized_vhh)
from scripts.data.explore_negative_sources import RAW, csv_rows
from scripts.data.rebuild_v7_from_v5 import sha, write
from scripts.data.export_v7_binding_design import bank_index, reasons, save_pickle, read_pickle
from scripts.data import export_v7_no_negative_design as filters
from scripts.data.v7_rebuild_scope import verify as verify_scope, SCOPE_DIR
from scripts.data.tcr_native.common import cdr3_core

OUTPUT = ROOT / 'data/prepared/immune_v8_four_relations_20261026_r2'
STAGE = OUTPUT.with_name(OUTPUT.name + '.building')


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def positive_guard_key(row):
    """Conservative conflicts: beta-peptide or heavy-antigen, regardless partner/HLA."""
    keys, _ = audit_keys(row)
    if keys.get('heavy') and keys.get('antigen'):
        return (('nb', normalized_vhh(keys['heavy']), keys['antigen'].removesuffix('HHHHHH'))
                if 'nanobody_vhh' in row['chain_roles'] else ('ab', keys['heavy'], keys['antigen']))
    if keys.get('cdr3b') and keys.get('peptide'):
        return ('tcr', keys['cdr3b'], keys['peptide'])
    return None


def verify_candidates():
    report = json.loads((WORK / 'candidates.json').read_text())
    if sha(WORK / 'candidate_records.jsonl') != report['records_sha256']:
        raise ValueError('Candidate records changed')
    if sha(PARENT / 'dataset_manifest.json') != report['parent_manifest_sha256']:
        raise ValueError('Parent changed')
    for path, digest in report['files'].items():
        if sha(path) != digest:
            raise ValueError('Pinned source changed: ' + path)
    verify_scope()
    return report


def match(workers):
    verify_candidates()
    values, unpaired = defaultdict(set), []
    for row in rows(WORK / 'candidate_records.jsonl'):
        key, _ = audit_keys(row)
        for role in ('heavy', 'h3', 'antigen'):
            if key.get(role):
                values[role].add(key[role])
        if not key['paired_tcr'] and key.get('peptide'):
            unpaired.append(key)
    names, exact, t4 = bank_index()
    filters.RUN = WORK
    near = {'peptide': filters.near_matches('peptide', {r['peptide'] for r in unpaired},
                                            exact.get('peptide', {}), workers) if unpaired else {}}
    # Any peptide match already rejects the row. Compute remaining receptor
    # comparisons only where they can affect admission; the OR rule is unchanged.
    for role in ('cdr3a', 'cdr3b'):
        values_to_check = {r[role] for r in unpaired if r.get(role) and r['peptide'] not in near['peptide']}
        near[role] = filters.near_matches(role, values_to_check, exact.get(role, {}), workers) if values_to_check else {}
    clusters = {role: filters.clustered_matches(role, values[role], exact.get(role, {}), threshold, workers)
                for role, threshold in (('heavy', .95), ('h3', .8), ('antigen', .7))}
    contained = {}
    for antigen in values['antigen']:
        mask = 0
        for peptide, bits in exact.get('peptide', {}).items():
            if peptide in antigen:
                mask |= bits
        if mask:
            contained[antigen] = mask
    save_pickle(WORK / 'match_index.pkl', dict(names=names, exact=exact, t4=t4,
                near=near, clusters=clusters, contained=contained))
    write(WORK / 'matching.json', dict(status='complete', candidates_sha256=sha(WORK / 'candidates.json'),
          registry_sha256=sha(SCOPE_DIR / 'registry.json'), index_sha256=sha(WORK / 'match_index.pkl')))


def inspect_parent(job):
    """Check every parent byte and collect conflicts/exposure without changing rows."""
    spec, candidates = job
    counts, exposure, positive_keys, valid_ids, pool = 0, defaultdict(set), set(), set(), []
    previous = set()
    digest = hashlib.sha256()
    with (PARENT / spec['path']).open('rb') as stream:
        for number, raw in enumerate(stream):
            digest.update(raw); counts += 1
            row = json.loads(raw)
            ident = receptor_identity(row)
            if ident in candidates:
                exposure[ident].add(spec['split'])
            if 'antigen' in row['chain_roles'] or 'peptide' in row['chain_roles']:
                previous.add((interaction_identity(row), row.get('labels', {}).get('relation')))
            if spec['split'] == 'valid':
                valid_ids.add(ident)
            if row.get('labels', {}).get('relation') == 'binding':
                key = positive_guard_key(row)
                if key:
                    positive_keys.add(key)
                    if spec['split'] == 'train':
                        pool.append(dict(record=row, origin=dict(path=str(PARENT / spec['path']), row=number)))
    if counts != spec['records'] or digest.hexdigest() != spec['sha256']:
        raise ValueError('Parent shard bytes/counts changed')
    return dict(path=spec['path'], records=counts, sha256=digest.hexdigest(), exposure=dict(exposure),
                positives=positive_keys, valid=valid_ids, previous=previous, pool=pool)


def external_positive_guard():
    """Use source positives only to reject false negatives, never as test training rows."""
    keys, files = set(), {}
    path = RAW / 'Jiadong001__Hi-TpH/data/Hi-TpH-level-I.csv'
    files[str(path)] = sha(path)
    for r in csv_rows(path):
        keys.add(('tcr', cdr3_core(r['beta.cdr3'], has_anchors=True), r['antigen.epitope']))
    path = RAW / 'ddiem-ri-4D__epiTCR/data/finalData/finalWithHLAConverted.csv.zip'
    files[str(path)] = sha(path)
    for r in csv_rows(path):
        if r['binder'] == '1':
            keys.add(('tcr', cdr3_core(r['CDR3b'], has_anchors=True), r['epitope']))
    for directory, filename in (('avida_hil6', 'AVIDa-hIL6.csv'), ('avida_htnfa', 'AVIDa-hTNFa.csv')):
        path = ROOT / 'data/nanobody_raw' / directory / filename
        mapping = path.parent / 'antigen_sequences.csv'
        files[str(path)], files[str(mapping)] = sha(path), sha(mapping)
        antigens = {r['Ag_label']: r['Ag_sequence'].removesuffix('HHHHHH') for r in csv_rows(mapping)}
        for r in csv_rows(path):
            if r['label'] == '1':
                keys.add(('nb', normalized_vhh(r['VHH_sequence']), antigens[r['Ag_label']]))
    write(WORK / 'positive_guard_sources.json', dict(files=files, unique_keys=len(keys),
        use='exclusion_only; source heldout examples never added to training'))
    return keys


def parent_audit(workers):
    verify_candidates()
    manifest = json.loads((PARENT / 'dataset_manifest.json').read_text())
    candidates = {receptor_identity(r) for r in rows(WORK / 'candidate_records.jsonl')}
    exposure, positives, valid, previous, pool, receipts = defaultdict(set), set(), set(), set(), [], []
    jobs = [(dict(s, split=split), candidates) for split, block in manifest['splits'].items() for s in block['shards']]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for report in executor.map(inspect_parent, jobs):
            for key, splits in report.pop('exposure').items():
                exposure[key].update(splits)
            positives.update(report.pop('positives')); valid.update(report.pop('valid'))
            previous.update(report.pop('previous')); pool.extend(report.pop('pool')); receipts.append(report)
    positives.update(external_positive_guard())
    for row in rows(WORK / 'candidate_records.jsonl'):
        if row['labels']['relation'] == 'binding':
            key = positive_guard_key(row)
            if key:
                positives.add(key)
    pool = [r for r in pool if receptor_identity(r['record']) not in valid]
    save_pickle(WORK / 'parent_audit.pkl', dict(exposure=dict(exposure), positives=positives,
                valid=valid, previous=previous, pool=pool))
    write(WORK / 'parent_audit.json', dict(status='complete', receipts=receipts,
        parent_manifest_sha256=sha(PARENT / 'dataset_manifest.json'),
        candidate_sha256=sha(WORK / 'candidates.json'), cache_sha256=sha(WORK / 'parent_audit.pkl'),
        positive_guard_keys=len(positives), positive_train_pool=len(pool)))
    print(json.dumps(dict(stage='parent_audit', positive_train_pool=len(pool), positives=len(positives))), flush=True)


def swap_receptor(context, donor, origin, donor_origin):
    """Create an inferred interaction from two observed train records, never new sequences."""
    receptor_roles = {'antibody_heavy', 'antibody_light', 'nanobody_vhh', 'tcr_alpha', 'tcr_beta'}
    result = deepcopy(context)
    selected = [(context, i) for i, role in enumerate(context['chain_roles']) if role not in receptor_roles]
    selected += [(donor, i) for i, role in enumerate(donor['chain_roles']) if role in receptor_roles]
    result['chains'] = [row['chains'][i] for row, i in selected]
    result['chain_roles'] = [row['chain_roles'][i] for row, i in selected]
    for field in ('regions', 'chain_metadata'):
        result[field] = {str(j): deepcopy(row[field][str(i)]) for j, (row, i) in enumerate(selected)
                         if str(i) in row.get(field, {})}
        if not result[field]:
            result.pop(field)
    result['identifiers'] = deepcopy(donor.get('identifiers', {}))
    if 'peptide' in result['chain_roles']:
        peptide = result['chains'][result['chain_roles'].index('peptide')]
        result['identifiers']['epitope'] = peptide
        keys, _ = audit_keys(result)
        if keys.get('cdr3b'):
            pair = keys['cdr3b'] + '|' + peptide
            result['identifiers'].update(pair_key=pair, **{'cdr3b_core|epitope': pair})
    result['metadata'] = dict(relation_supervised=True, evidence_kind='inferred_mismatch',
        task_family=task_family(result), negative_method='train_only_context_preserving_receptor_permutation',
        context_origin=origin, receptor_origin=donor_origin, assumed_negative=True,
        mhc_conditioning='MHC chains held together with peptide; matched MHC representation within group')
    result.update(source='inferred_' + task_family(result), split='train', labels={'relation': 'nonbinding'}, weight=1.0)
    return result


def inferred_candidates(pool, positive_keys, index):
    """One proposal per eligible train positive; preserve empirical target marginals."""
    groups, stats, seen = defaultdict(list), Counter(), set()
    held_vhh = set()
    for target in ('hIL6', 'hTNFa'):
        for split in ('val', 'test'):
            for row in csv_rows(ROOT / 'data/nanobody_raw/nbbench/hf_data' / target / (split + '.csv')):
                held_vhh.add(('nb', normalized_vhh(row['VHH_sequence']), row['Ag_sequence'].removesuffix('HHHHHH')))
    for item in pool:
        r = item['record']
        roles = tuple(x for x in r['chain_roles'] if x in ('antibody_heavy','antibody_light','nanobody_vhh','tcr_beta','tcr_alpha'))
        mhc = tuple(seq for role, seq in zip(r['chain_roles'], r['chains']) if role == 'mhc')
        groups[(task_family(r), roles, mhc)].append(item)
    rng = random.Random(42)
    for group, items in sorted(groups.items()):
        family = group[0]
        unique, compact = set(), []
        for item in items:
            key = interaction_identity(item['record'])
            if key not in unique:
                unique.add(key); compact.append(item)
        items = compact
        stats[family + '/positive_pool'] += len(items)
        permutation = list(range(len(items))); rng.shuffle(permutation)
        for i, j in enumerate(permutation):
            if i == j:
                stats[family + '/self_pair'] += 1; continue
            a, b = items[i], items[j]
            row = swap_receptor(a['record'], b['record'], a['origin'], b['origin'])
            key = interaction_identity(row)
            if positive_guard_key(row) in positive_keys:
                stats[family + '/known_positive_collision'] += 1; continue
            if positive_guard_key(row) in held_vhh:
                stats[family + '/source_heldout_pair'] += 1; continue
            if key in seen:
                stats[family + '/duplicate'] += 1; continue
            keys, _ = audit_keys(row)
            # Parent receptors/contexts already passed the active scope. Swapping
            # can create a new protected beta-peptide combination (T4).
            if index['t4'].get(keys.get('bp'), 0):
                stats[family + '/new_t4_overlap'] += 1; continue
            seen.add(key); stats[family + '/retained'] += 1
            yield row
    write(WORK / 'inferred_generation.json', dict(status='complete', counts=dict(stats),
        label_status='assumed_negative_not_experimentally_confirmed', sampling='one deterministic proposal per positive; no sequence alteration'))


def qualify_shard(spec):
    """Exercise the actual VHH-aware collator and corruption on every new row."""
    import torch
    from dllm.pipelines.immune_llada.fixed_chain.unbinding_vhh import VHHUnbindingCollator, corrupt
    from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
    from dllm.pipelines.immune_llada.data.preprocessing.validators import validate_prepared_row
    torch.set_num_threads(1)
    collator = VHHUnbindingCollator(FixedChainConfig(**json.loads((PARENT / 'immune_config.json').read_text())))
    generator = torch.Generator().manual_seed(42)
    labels, maximum, count, chunk = Counter(), 0, 0, []
    def check(batch_rows):
        batch = collator(batch_rows); noisy = corrupt(batch, collator.tokenizer, generator)
        negative = torch.tensor([r['labels']['relation'] == 'nonbinding' for r in batch_rows])
        relation = batch['explicit_relation_mask'][negative]
        if (not torch.equal(noisy['labels'][negative].ne(-100), relation)
                or not torch.equal(noisy['input_ids'][negative][~relation], batch['input_ids'][negative][~relation])):
            raise ValueError('Negative sequence target/corruption')
        return int(batch['attention_mask'].sum(1).max())
    for row in rows(STAGE / spec['path']):
        validate_prepared_row(row); chunk.append(row); labels[row['labels']['relation']] += 1; count += 1
        if len(chunk) == 32:
            maximum = max(maximum, check(chunk)); chunk = []
    if chunk:
        maximum = max(maximum, check(chunk))
    if count != spec['records'] or sha(STAGE / spec['path']) != spec['sha256']:
        raise ValueError('New shard identity mismatch')
    return dict(path=spec['path'], records=count, max_tokens=maximum, labels=dict(labels), status='passed')


def export(workers):
    from scripts.research.bert_mlm_v8_data import release_binding
    verify_candidates(); bound = release_binding(PARENT)
    for name, cache in (('matching', 'match_index.pkl'), ('parent_audit', 'parent_audit.pkl')):
        receipt = json.loads((WORK / (name + '.json')).read_text())
        expected = receipt.get('index_sha256', receipt.get('cache_sha256'))
        if sha(WORK / cache) != expected:
            raise ValueError('Stale ' + name)
        if receipt.get('candidates_sha256', receipt.get('candidate_sha256')) != sha(WORK / 'candidates.json'):
            raise ValueError('Stale candidate binding')
    for path, digest in json.loads((WORK / 'positive_guard_sources.json').read_text())['files'].items():
        if sha(path) != digest:
            raise ValueError('Positive exclusion source changed')
    index, parent = read_pickle(WORK / 'match_index.pkl'), read_pickle(WORK / 'parent_audit.pkl')
    if OUTPUT.exists() or STAGE.exists():
        raise FileExistsError('Refusing to overwrite release or stage')
    STAGE.mkdir(); shutil.copyfile(PARENT / 'immune_config.json', STAGE / 'immune_config.json')
    counts, kept, emitted = defaultdict(Counter), [], set()
    retained_path = WORK / 'retained_source_records.jsonl'
    retained_stream = retained_path.open('w')
    audit = (WORK / 'selection_audit.jsonl').open('w')
    for row in rows(WORK / 'candidate_records.jsonl'):
        keys, _ = audit_keys(row); hits = reasons(keys, index)
        identity = receptor_identity(row); key = interaction_identity(row)
        seen = parent['exposure'].get(identity, set())
        relation = row['labels']['relation']
        decision = None
        if hits:
            decision = 'protected_test_overlap'
        elif relation == 'nonbinding' and positive_guard_key(row) in parent['positives']:
            decision = 'known_positive_conflict'
        elif relation == 'binding' and (key, 'nonbinding') in parent['previous']:
            decision = 'parent_negative_conflict'
        elif len(seen) > 1:
            decision = 'parent_train_valid_overlap'
        elif (key, relation) in parent['previous']:
            decision = 'already_in_parent'
        elif key in emitted:
            decision = 'duplicate_candidate'
        elif 'nanobody_vhh' in row['chain_roles'] and len(row['chains'][-1]) + 1 > bound['model']['first_chain_capacity']:
            decision = 'capacity_overflow'
        if decision is None:
            if row['split'] == 'train':
                # Source train stays train; it is never repurposed as validation.
                if identity in parent['valid']:
                    decision = 'source_train_parent_valid_overlap'
            else:
                row['split'] = ('valid' if seen == {'valid'} else 'train' if seen == {'train'} else
                    'valid' if int(hashlib.sha256(repr(identity).encode()).hexdigest()[:8], 16) % 100 == 0 else 'train')
        if decision is None:
            kept.append(row); emitted.add(key); decision = 'retained_' + relation
            retained_stream.write(json.dumps(row, separators=(',', ':')) + '\n')
            if row['split'] == 'train' and relation == 'binding':
                parent['pool'].append(dict(record=row, origin=dict(path=str(retained_path), row=len(kept)-1)))
        counts[row['source']][decision] += 1
        audit.write(json.dumps(dict(source=row['source'], source_row=row['metadata']['source_row'],
            decision=decision, split=row['split'], reasons=hits)) + '\n')
    audit.close()
    retained_stream.close()
    write(WORK / 'selection_report.json', dict(status='complete', by_source={k: dict(v) for k, v in counts.items()}))
    generated = list(inferred_candidates(parent['pool'], parent['positives'], index))
    # Duplicates already available as negatives are not an expansion.
    generated = [r for r in generated if interaction_identity(r) not in emitted
                 and (interaction_identity(r), 'nonbinding') not in parent['previous']]
    groups = defaultdict(list)
    for row in kept + generated:
        groups[(row['split'], row['source'])].append(row)
    added = []
    for (split, source), records in sorted(groups.items()):
        for start in range(0, len(records), 10000):
            batch = records[start:start+10000]
            path = Path(split) / f'negx_{source}-{start//10000:05d}.jsonl'
            (STAGE / path).parent.mkdir(exist_ok=True)
            (STAGE / path).write_text(''.join(json.dumps(r, separators=(',', ':')) + '\n' for r in batch))
            added.append(dict(path=str(path), split=split, source=source, records=len(batch),
                sha256=sha(STAGE / path), labels=dict(Counter(r['labels']['relation'] for r in batch)),
                evidence=dict(Counter(r['metadata']['evidence_kind'] for r in batch))))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        qualification = list(executor.map(qualify_shard, added))
    old = json.loads((PARENT / 'dataset_manifest.json').read_text())
    manifest = {k: deepcopy(old[k]) for k in ('format', 'schema_version', 'reader_contract')}
    manifest.update(dataset_version=OUTPUT.name, splits={})
    for split, block in old['splits'].items():
        specs = []
        for spec in block['shards']:
            path = STAGE / spec['path']; path.parent.mkdir(exist_ok=True)
            path.symlink_to(PARENT / spec['path']); specs.append(deepcopy(spec))
        specs.extend(s for s in added if s['split'] == split)
        sources = Counter()
        for spec in specs:
            sources[spec['source']] += spec['records']
        manifest['splits'][split] = dict(records=sum(s['records'] for s in specs), shards=specs,
            sources={s: dict(records=n) for s, n in sources.items()})
    manifest['sources'] = sorted({s['source'] for b in manifest['splits'].values() for s in b['shards']})
    manifest['four_relation_expansion'] = dict(parent=str(PARENT), parent_manifest_sha256=bound['manifest_sha256'],
        added_shards=added, work=str(WORK), objective='binding_mlm_nonbinding_relation_only_vhh',
        source_evidence='screen labels and inferred negatives are separately annotated, never claimed equivalent',
        inferred_negative_weight='unit weight under selected-token objective; no unimplemented downweighting claim',
        vhh_split='source train only; source val/test never used as train; active V7 protections retained')
    write(STAGE / 'dataset_manifest.json', manifest)
    evidence = dict(status='passed', dataset_manifest_sha256=sha(STAGE / 'dataset_manifest.json'),
        config_sha256=bound['config_sha256'], collator_sha256=sha(ROOT / 'dllm/pipelines/immune_llada/fixed_chain/layout.py'),
        objective_sha256=sha(ROOT / 'dllm/pipelines/immune_llada/fixed_chain/unbinding_mlm.py'),
        vhh_objective_sha256=sha(ROOT / 'dllm/pipelines/immune_llada/fixed_chain/unbinding_vhh.py'),
        records={s: b['records'] for s, b in manifest['splits'].items()},
        added_records=sum(s['records'] for s in added), added_labels=dict(Counter(r['labels']['relation'] for r in kept + generated)),
        all_new_rows_actual_collator=True, negative_sequence_targets=0, negative_context_unchanged=True,
        inherited_shards_sha256_verified=True, qualifications=qualification)
    write(STAGE / 'verification.json', evidence); write(STAGE / 'reader_acceptance.json', evidence)
    from scripts.data.verify_negative_expansion import verify_additions
    independent = verify_additions(STAGE, parent, index)
    write(STAGE / 'independent_acceptance.json', dict(evidence, **independent))
    STAGE.rename(OUTPUT)
    write(WORK / 'release.json', dict(**evidence, output=str(OUTPUT)))
    print(json.dumps({k: v for k, v in evidence.items() if k != 'qualifications'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('match', 'parent', 'export', 'all'), default='all')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    for name, operation in (('match', match), ('parent', parent_audit), ('export', export)):
        if args.stage in ('all', name):
            operation(args.workers)
