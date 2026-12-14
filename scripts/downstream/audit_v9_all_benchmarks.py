"""Read-only V9 exact exposure audit for all current downstream benchmarks.

Activate /project_c20250601/251105016/conda/envs/pllm; from the repo run:
  USE_TF=0 python -m scripts.downstream.audit_v9_all_benchmarks freeze
  USE_TF=0 python -m scripts.downstream.audit_v9_all_benchmarks scan --workers 6
Only output/v9_all_benchmarks_exact_20261103 is written. Original data, model
weights, downstream splits and scores are unchanged. Exact keys do not certify
homology isolation, label exposure, or unavailable baseline training corpora.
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
import pandas as pd

from scripts.data.rebuild_v7_from_v5 import ROOT, keys_for_row, sha, write
from scripts.data.audit_tcr_exposure import benchmark_keys
from dllm.pipelines.immune_llada.data.sources import _h3_core_from_chain

OUT = ROOT / 'output/v9_all_benchmarks_exact_20261103'
OLD = ROOT / 'output/v7_from_v5_scaffold_20261015/test_scope_v2'
INDEX = ROOT / 'output/immune_v9_binding_clean_20261029/data/index.json'
CHECKPOINT = ROOT / 'output/downstream_generation/bert_v8_v9_final300000_local_20261101/v9/checkpoint'
FIELDS = ('heavy', 'light', 'h3', 'pair', 'antigen', 'ag_pair', 'cdr3a', 'cdr3b',
          'fva', 'fvb', 'fvab', 'peptide', 'mhc', 'ab', 'ap', 'bp', 'abp',
          'bpmhc', 'abpmhc', 'fvabp', 'fvabpmhc', 'b2b3', 'six_cdr')
COMPOUND = dict(pair=('heavy', 'light'), ag_pair=('antigen', 'heavy', 'light'),
    fvab=('fva', 'fvb'), ab=('cdr3a', 'cdr3b'), ap=('cdr3a', 'peptide'),
    bp=('cdr3b', 'peptide'), abp=('cdr3a', 'cdr3b', 'peptide'),
    bpmhc=('cdr3b', 'peptide', 'mhc'), abpmhc=('cdr3a', 'cdr3b', 'peptide', 'mhc'),
    fvabp=('fva', 'fvb', 'peptide'), fvabpmhc=('fva', 'fvb', 'peptide', 'mhc'))
INVERSE = {}
NAMES = []
COHORTS = {}


def stamp():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def norm(value):
    return str(value or '').strip().upper().replace('-', '').replace('J', 'L')


def compound(keys):
    keys = {k: v for k, v in keys.items() if k in FIELDS and v}
    for name, fields in COMPOUND.items():
        if all(keys.get(k) for k in fields):
            keys[name] = '|'.join(keys[k] for k in fields)
    return keys


def ab_keys(h, l, antigen=None, h3=None):
    h, l = norm(h), norm(l)
    core = norm(h3) or _h3_core_from_chain(h)
    return compound(dict(heavy=h, light=l, antigen=norm(antigen), h3=core))


def tcr_keys(row, kind='generic'):
    keys, _ = benchmark_keys(row, kind)
    return compound(keys)


def freeze():
    if (OUT / 'registry.json').exists():
        return verify_banks()
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads((OLD / 'registry.json').read_text())
    assert sha(OLD / 'banks.json') == old['banks_sha256']
    inputs, banks, cohorts = {}, {}, {}

    def bind(path, expected=None):
        path = Path(path)
        assert path.is_absolute() and path.exists(), path
        digest = sha(path)
        assert expected is None or expected == digest, path
        assert str(path) not in inputs or inputs[str(path)] == digest
        inputs[str(path)] = digest
        return path

    for path, digest in old['inputs'].items():
        if Path(path).suffix != '.py':
            bind(path, digest)
    bind(OLD / 'registry.json')
    bind(OLD / 'banks.json', old['banks_sha256'])
    inherited = json.loads((OLD / 'banks.json').read_text())

    def add(name, records, selection, primary, category='current', aliases=()):
        assert name not in banks, name
        bank = banks[name] = defaultdict(set)
        n = 0
        for keys in records:
            n += 1
            for k, v in keys.items():
                if k in FIELDS and v:
                    bank[k].add(v)
        cohorts[name] = dict(rows=n, selection=selection, primary_key=primary,
                             category=category, aliases=list(aliases))
        return bank

    for name, bank in inherited.items():
        category = 'historical' if name.startswith(('tcr_representation', 'tcr_clustering/')) else 'current'
        primary = ('pair' if name.startswith('ab_') else 'bp' if name.startswith('t4/') or
                   name.startswith('nm2025_official/cdr3b/') else 'abp')
        banks[name] = defaultdict(set, {k: set(v) for k, v in bank.items() if k in FIELDS})
        cohorts[name] = dict(old['cohorts'][name], primary_key=primary, category=category,
                             inherited=True, aliases=[])

    # All AS test members are checked against the original archive, with full
    # observed-chain combinations added for the LongAB view of the same rows.
    from downstream.benchmark.tcr_binding.retrained_protocol import load_official_test, RETRAIN_DATA_ZIP
    bind(RETRAIN_DATA_ZIP)
    for track in ('cdr3b', 'cdr3ab'):
        for split, folds in (('seen_test', range(1, 6)), ('seen_independent', (1,)), ('unseen_independent', (1,))):
            for fold in folds:
                name = f'nm2025_official/{track}/{split}/fold{fold}'
                frame, _, _ = load_official_test(eval_set=split, neg_source='AS', fold=fold, track=track)
                rebuilt = defaultdict(set)
                for row in frame.to_dict('records'):
                    k = tcr_keys(dict(cdr3a=row.get('CDR3A'), cdr3b=row['CDR3B'],
                        peptide=row['Epitope'], tcra=row.get('LongA'), tcrb=row.get('LongB')))
                    for field, value in k.items():
                        rebuilt[field].add(value)
                for field, values in banks[name].items():
                    assert values == rebuilt[field], (name, field)
                banks[name] = rebuilt
                if track == 'cdr3ab':
                    cohorts[name]['aliases'] = ['T1 others beta-only', 'T1 others CDR3alpha-beta', 'T1 others LongAB']

    # UpTCR models receive MHC too; distinguish sequence-pair+peptide matches
    # from the complete sequence tuple including the provided MHC sequence.
    for track in ('majority', 'few-shot', 'zero-shot'):
        name = f'uptcr/{track}/test'
        path = bind(ROOT / f'output/research/uptcr_20260930/released_tables/data/finetune/abpm/{track}/test.csv')
        rebuilt = defaultdict(set)
        with path.open() as handle:
            for row in csv.DictReader(handle):
                for field, value in tcr_keys(row, 'uptcr').items():
                    rebuilt[field].add(value)
        for field, values in banks[name].items():
            assert values == rebuilt[field], (name, field)
        banks[name] = rebuilt
        cohorts[name]['primary_key'] = 'fvabpmhc'

    # Native T4 references, never the training-binder lists.
    path = bind(ROOT / 'downstream/benchmark/data/tcr_generation_bench/eval_conditional.json')
    payload = json.loads(path.read_text())
    for category in ('benchmark14', 'held20'):
        name = 't4/' + category
        for entry in payload.values():
            if entry['category'] != category:
                continue
            peptide = entry['epitope'].strip().upper()
            banks[name]['peptide'].add(peptide)
            banks[name]['mhc'].add(entry['mhc_pseudo'])
            for value in list(banks[name]['bp']):
                core, ep = value.split('|')
                if ep == peptide:
                    banks[name]['cdr3b'].add(core)
                    banks[name]['bpmhc'].add(value + '|' + entry['mhc_pseudo'])
        cohorts[name]['primary_key'] = 'bpmhc'

    # Current original-paper T2: all 102 split files, including GLIPH reference
    # and every spike-in. Persist input-index memberships for independent checks.
    base = ROOT / 'output/downstream_generation/tcr_paper_protocols_20261029/data/tcrvalid'
    manifest = json.loads(bind(base / 'manifest.json').read_text())
    frame = pd.read_csv(bind(base / 'inputs.csv', manifest['inputs_sha256']), keep_default_na=False)
    keys = []
    for row in frame.to_dict('records'):
        k = tcr_keys(row)
        k['b2b3'] = row['cdr2b'] + '|' + k['cdr3b']
        keys.append(k)
    assert len(keys) == manifest['input_count']
    used, reference_ids = set(), {}
    split_inventory = []
    for spec in manifest['splits']:
        path = bind(base / Path(spec['path']).name, spec['sha256'])
        data = pd.read_parquet(path)
        assert len(data) == spec['rows']
        ids = set(map(int, data.vector_id))
        assert all(0 <= i < len(keys) for i in ids)
        used.update(ids)
        if spec['spike_x'] == 0:
            reference_ids[spec['reference']] = ids
        split_inventory.append(dict(spec, path=str(path), input_ids=sorted(ids)))
    assert used == set(range(len(keys)))
    add('t2/tcrvalid/all_inputs', (keys[i] for i in sorted(used)),
        'Union of all 102 original-paper reference/spike-in input pools', 'b2b3')
    for name, ids in reference_ids.items():
        add('t2/tcrvalid/reference_' + name, (keys[i] for i in sorted(ids)),
            '0x original-paper reference input pool', 'b2b3')
    write(OUT / 'tcrvalid_split_membership.json', split_inventory)

    # Current original-paper T3: entire shared support/query universe and the
    # six targets; pairing is not replaced with the retired local deep pool.
    base = base.parent / 'sceptr'
    manifest = json.loads(bind(base / 'manifest.json').read_text())
    frame = pd.read_csv(bind(base / 'inputs.csv', manifest['inputs_sha256']), keep_default_na=False)
    universe = pd.read_csv(bind(base / 'universe.csv', manifest['universe_sha256']), keep_default_na=False)
    bind(base / 'episodes.json', manifest['episode_sha256'])
    assert len(frame) == len(universe) == manifest['rows']
    records = []
    for row, label in zip(frame.to_dict('records'), universe.to_dict('records')):
        k = tcr_keys(dict(row, peptide=label['Epitope']))
        k['six_cdr'] = '|'.join(row[x] for x in ('cdr1a', 'cdr2a')) + '|' + k['cdr3a'] + '|' + '|'.join(row[x] for x in ('cdr1b', 'cdr2b')) + '|' + k['cdr3b']
        records.append(k)
    add('t3/sceptr/all_support_query', records,
        '7168 rows; complete support/query universe for all 6950 shared episodes', 'six_cdr')
    add('t3/sceptr/six_targets', (k for k, label in zip(records, universe.Epitope) if label in manifest['targets']),
        'Rows assigned to the six original-paper positive target groups', 'six_cdr')

    # Extend the registered AB-Ag bank with the actual antigen context. All
    # current binding/SPR rows appear as held-out rows under the reported CVs.
    from downstream.benchmark.ab_antigen.abbibench_scope import select_rows, ASSAYS
    base = ROOT / 'data/downstream/ab_antigen_sequence_v2_raw_rows'
    for task in ('binding', 'spr', 'abbibench'):
        rows = [json.loads(line) for line in bind(base / f'{task}.jsonl').read_text().splitlines() if line.strip()]
        if task == 'abbibench':
            rows = select_rows(rows)
            assert {row['assay'] for row in rows} == set(ASSAYS)
        name = 'ab_ag/' + task
        for row in rows:
            for field, value in ab_keys(row['heavy'], row['light'], row['antigen']).items():
                banks[name][field].add(value)
        cohorts[name]['primary_key'] = 'ag_pair'
        if task == 'abbibench':
            for assay in ASSAYS:
                add('ab_ag/abbibench_assay/' + assay,
                    (ab_keys(r['heavy'], r['light'], r['antigen']) for r in rows if r['assay'] == assay),
                    'One of the locked 16 official leaderboard assays', 'ag_pair')
    path = bind(ROOT / 'data/downstream/chimera_h3_epitope_group_v1/imgt.jsonl')
    for row in map(json.loads, path.read_text().splitlines()):
        if row['split'] == 'test':
            for field, value in ab_keys(row['heavy'], row['light'], row['antigen'], row['native_h3']).items():
                banks['ab_ag/chimera_h3'][field].add(value)
    cohorts['ab_ag/chimera_h3']['primary_key'] = 'ag_pair'

    # Independent retained Stage1 diagnostics: original 500 native pairs, all
    # scored non-native candidates, and both query/gallery structure pools.
    base = ROOT / 'output/stage1_downstream_9770_20261025/native_partner'
    plan = json.loads(bind(base / 'plan.json').read_text())
    records = json.loads(bind(base / 'records.json', plan['files']['records.json']).read_text())
    candidates = json.loads(bind(base / 'candidates.json', plan['files']['candidates.json']).read_text())
    add('ab_diagnostic/native_partner/native', (ab_keys(r['h'], r['l']) for r in records),
        'All 500 native holdout pairs; same references as light-chain generation', 'pair', 'supplementary')
    add('ab_diagnostic/native_partner/candidates',
        (ab_keys(records[r['h_row']]['h'], records[r['l_row']]['l']) for r in candidates),
        'All 15882 scored candidates; rematched candidates are not experimental negatives', 'pair', 'supplementary')
    base = base.parent / 'experimental_structure'
    plan = json.loads(bind(base / 'geometry_plan.json').read_text())
    structures = json.loads(bind(base / 'structures.json', plan['files']['structures.json']).read_text())
    for split in ('queries', 'gallery'):
        ids = plan[split]
        add('ab_diagnostic/structure/' + split,
            (ab_keys(structures[i]['h'], structures[i]['l'], h3=structures[i]['h_regions']['CDR3']) for i in ids),
            'Frozen original structure retrieval ' + split, 'pair', 'supplementary')

    # Later CDR exploration sets retained in RESULTS. Reserve rows that have not
    # been scored are explicitly excluded; ablation/left-to-right share rows.
    for tag, rel in (
        ('modern', 'cdr_marginal_exploration_20261015'),
        ('oas_context', 'cdr_block_context_20261015'),
        ('oas_ablation', 'cdr_block_ablation_20261016')):
        path = bind(ROOT / f'output/downstream_generation/{rel}/rows.json')
        rows = json.loads(path.read_text())
        splits = sorted({r.get('split', 'all') for r in rows})
        for split in splits:
            if split == 'reserve':
                continue
            chosen = [r for r in rows if r.get('split', 'all') == split]
            add(f'ab_diagnostic/cdr/{tag}/{split}',
                (ab_keys(r['gold_h'], r['gold_l']) for r in chosen),
                'Retained CDR exploration/confirmation rows; repeated H1/H2/H3 references kept in row count',
                'pair', 'supplementary')

    # BioMap remains an authorized supplemental official benchmark. Audit the
    # saved exact test membership, retaining the author's declared H/L columns.
    path = bind(ROOT / 'output/downstream_generation/ab_antigen_official_20260924/biomap_seed3/split_membership.csv')
    with path.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r['split'] == 'test']
    assert len(rows) == 170
    add('ab_ag/biomap_official/test',
        (ab_keys(r['antibody_seq_a'], r['antibody_seq_b'], r['antigen_seq']) for r in rows),
        'Author seed3 test membership; raw provided H/L roles and full sequence scope', 'ag_pair', 'supplementary')

    # Operational unions avoid summing overlaps across test folds.
    for track in ('cdr3b', 'cdr3ab'):
        name = 'nm2025_union/' + track + '/seen'
        members = [c for c in banks if c.startswith(f'nm2025_official/{track}/seen_')]
        banks[name] = {k: set().union(*(banks[c].get(k, set()) for c in members)) for k in FIELDS}
        cohorts[name] = dict(rows=sum(cohorts[c]['rows'] for c in members),
            selection='Union of all five seen-test and shared seen-independent cohorts; keys deduplicated',
            primary_key='bp' if track == 'cdr3b' else 'abp', category='current', members=members, aliases=[])
    for name in banks:
        banks[name] = {k: sorted(v) for k, v in banks[name].items() if v}
        cohorts[name]['unique_keys'] = {k: len(v) for k, v in banks[name].items()}
    for path in (Path(__file__), ROOT / 'scripts/data/rebuild_v7_from_v5.py',
                 ROOT / 'scripts/data/audit_tcr_exposure.py', ROOT / 'scripts/data/prepare_immune_v7.py',
                 ROOT / 'scripts/data/tcr_native/decontam.py',
                 ROOT / 'downstream/benchmark/tcr_binding/retrained_protocol.py',
                 ROOT / 'downstream/benchmark/ab_antigen/abbibench_scope.py',
                 ROOT / 'dllm/pipelines/immune_llada/data/sources.py'):
        bind(path)
    write(OUT / 'banks.json', banks)
    registry = dict(created_utc=stamp(), inputs=inputs, cohorts=cohorts,
        banks_sha256=sha(OUT / 'banks.json'), scope='All current RESULTS_SUMMARY benchmark families, original-paper T2/T3, 16 AbBiBench assays, retained supplementary benchmarks and explicitly marked retired datasets',
        historical_not_current=[n for n, c in cohorts.items() if c['category'] == 'historical'],
        excluded=['Retired FLAb/FLAb2/NbBench/MINT/PPI tasks', 'Unscored OAS reserve pool',
                  'MAGE WT-RBD dependency/generation smoke: no held-out receptor benchmark',
                  'Internal training/development minibatches: not independent held-out benchmarks'],
        limitations=['Uses local actual released/evaluated test data; unpublished paper row memberships cannot be certified.',
            'Raw and Fv views from the prior probe registry are both retained; key counts are not sample counts.',
            'BioMap long raw sequences are not renumbered or guessed into Fv; zero full-chain exact overlap does not exclude fragment exposure.',
            'T2 CDR2 and T3 six-CDR keys require explicit observed regions in training; missing regions remain unassessed.',
            'Exact sequence membership is distinct from supervision-label exposure and model performance inflation.'])
    write(OUT / 'registry.json', registry)
    print('FROZEN', len(cohorts), 'cohorts', len(inputs), 'bound inputs', flush=True)
    return registry


def verify_banks():
    registry = json.loads((OUT / 'registry.json').read_text())
    assert sha(OUT / 'banks.json') == registry['banks_sha256']
    for path, digest in registry['inputs'].items():
        assert sha(path) == digest, path
    return registry


def init(banks, cohorts):
    global INVERSE, NAMES, COHORTS
    NAMES, COHORTS = sorted(banks), cohorts
    INVERSE = {kind: {} for kind in FIELDS}
    for i, name in enumerate(NAMES):
        bit = 1 << i
        for kind, values in banks[name].items():
            for value in values:
                INVERSE[kind][value] = INVERSE[kind].get(value, 0) | bit


def bit_indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def training_keys(row):
    base, warnings = keys_for_row(row)
    keys = {k: v for k, v in base.items() if k in FIELDS and v}
    keys['fva'], keys['fvb'] = base.get('fv_a'), base.get('fv_b')
    observed, regions = {}, {}
    for i, (role, seq) in enumerate(zip(row['chain_roles'], row['chains'])):
        mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask')
        obs = seq if mask is None else ''.join(a for a, m in zip(seq, mask) if not m)
        if obs:
            observed[role] = obs
            regions[role] = row.get('regions', {}).get(str(i), {})
    for core, full in (('cdr3a', 'fva'), ('cdr3b', 'fvb'), ('h3', 'heavy')):
        if keys.get(core) and keys[core] not in (keys.get(full) or ''):
            keys.pop(core)
            warnings.append('core_not_observed/' + core)
    keys['mhc'] = observed.get('mhc')
    rb = regions.get('tcr_beta', {})
    if keys.get('cdr3b') and rb.get('CDR2') and rb['CDR2'] in observed.get('tcr_beta', ''):
        keys['b2b3'] = rb['CDR2'] + '|' + keys['cdr3b']
    six = []
    for role, core in (('tcr_alpha', 'cdr3a'), ('tcr_beta', 'cdr3b')):
        for region in ('CDR1', 'CDR2'):
            seq = regions.get(role, {}).get(region)
            six.append(seq if seq and seq in observed.get(role, '') else None)
        six.append(keys.get(core))
    if all(six):
        keys['six_cdr'] = '|'.join(six)
    return compound(keys), warnings


def matched(keys):
    return {kind: INVERSE[kind][value] for kind, value in keys.items()
            if value in INVERSE.get(kind, {})}


def scan_shard(spec):
    offsets = np.load(spec['index'], allow_pickle=False)
    assert sha(spec['index']) == spec['index_sha256'] and len(offsets) == spec['records']
    assert len(offsets) < 2 or bool(np.all(offsets[1:] > offsets[:-1]))
    digest, counts, issues, coverage = hashlib.sha256(), Counter(), Counter(), Counter()
    hits = {k: set() for k in FIELDS}
    witnesses = {}
    position = cursor = line = 0
    with open(spec['path'], 'rb') as handle:
        for raw in handle:
            digest.update(raw)
            offset = position
            position += len(raw)
            line += 1
            if cursor == len(offsets) or int(offsets[cursor]) != offset:
                continue
            cursor += 1
            row = json.loads(raw)
            assert row['split'] == spec['split']
            keys, warnings = training_keys(row)
            issues.update(warnings)
            coverage.update(keys.keys())
            relation = row.get('labels', {}).get('relation', 'absent')
            matches = matched(keys)
            any_mask = primary_mask = 0
            for kind, mask in matches.items():
                hits[kind].add(keys[kind])
                any_mask |= mask
                for i in bit_indices(mask):
                    name = NAMES[i]
                    counts[name, kind] += 1
                    if kind == COHORTS[name]['primary_key'] and COHORTS[name]['category'] != 'historical':
                        primary_mask |= 1 << i
                    # One replayable witness per (cohort, kind, source shard).
                    witnesses.setdefault((name, kind), dict(path=spec['path'], byte_offset=offset,
                        line=line, source=spec['source'], split=spec['split'], relation=relation,
                        raw_sha256=hashlib.sha256(raw).hexdigest(), value=keys[kind]))
            for i in bit_indices(any_mask):
                counts[NAMES[i], 'any_component'] += 1
            for i in bit_indices(primary_mask):
                counts[NAMES[i], 'primary/' + relation] += 1
            counts['__union__', 'any_primary_exact'] += bool(primary_mask)
    assert cursor == spec['records'] and line == spec['original_records']
    assert digest.hexdigest() == spec['sha256'], spec['path']
    return dict(counts=counts, issues=issues, coverage=coverage, hits=hits,
                witnesses=witnesses, verified_sha256=digest.hexdigest())


def replay_witnesses(witnesses):
    handles = {}
    try:
        for (split, name, kind, source), witness in witnesses.items():
            path = witness['path']
            if path not in handles:
                handles[path] = open(path, 'rb')
            handle = handles[path]
            handle.seek(witness['byte_offset'])
            raw = handle.readline()
            assert hashlib.sha256(raw).hexdigest() == witness['raw_sha256']
            row = json.loads(raw)
            keys, _ = training_keys(row)
            assert keys.get(kind) == witness['value']
            assert matched(keys)[kind] & (1 << NAMES.index(name))
            assert row['split'] == split
            assert row.get('labels', {}).get('relation', 'absent') == witness['relation']
    finally:
        for handle in handles.values():
            handle.close()


def scan(workers):
    started = time.time()
    registry = verify_banks()
    banks = json.loads((OUT / 'banks.json').read_text())
    init(banks, registry['cohorts'])
    index = json.loads(INDEX.read_text())
    provenance = json.loads((CHECKPOINT / 'run_provenance.json').read_text())
    receipt = json.loads((CHECKPOINT / 'checkpoint_receipt.json').read_text())
    assert Path(provenance['data_index']) == INDEX
    assert sha(INDEX) == provenance['data_index_sha256']
    assert sha(CHECKPOINT / 'model.safetensors') == receipt['files']['model.safetensors']
    assert receipt['step'] == 300000
    for field in ('manifest', 'binding'):
        assert sha(index[field]) == index[field + '_sha256']
    plan = dict(created_utc=stamp(), script_sha256=sha(__file__), registry_sha256=sha(OUT / 'registry.json'),
        index=str(INDEX), index_sha256=sha(INDEX), checkpoint=str(CHECKPOINT), step=receipt['step'],
        model_sha256=receipt['files']['model.safetensors'], records=index['records'],
        workers=workers, matching='Exact observed sequences; normalized CDR3 cores; same-row compound keys; relation-label agnostic.')
    write(OUT / 'plan.json', plan)
    totals, issues, coverage = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    hits = {(s, k): set() for s in ('train', 'valid') for k in FIELDS}
    witnesses, shards = {}, []
    write(OUT / 'status.json', dict(status='running', completed=0, total=len(index['shards'])))
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(banks, registry['cohorts'])) as pool:
        futures = {pool.submit(scan_shard, spec): spec for spec in index['shards']}
        for n, future in enumerate(as_completed(futures), 1):
            spec = futures[future]
            result = future.result()
            split = spec['split']
            totals[split].update(result['counts'])
            totals[split]['__union__', 'indexed_records'] += spec['records']
            issues[split].update(result['issues'])
            coverage[split].update(result['coverage'])
            for kind, values in result['hits'].items():
                hits[split, kind].update(values)
            for (name, kind), witness in result['witnesses'].items():
                witnesses.setdefault((split, name, kind, spec['source']), witness)
            shards.append(dict(spec=spec, verified_sha256=result['verified_sha256']))
            if n % 10 == 0 or n == len(index['shards']):
                status = dict(status='running', completed=n, total=len(index['shards']),
                              elapsed_seconds=round(time.time() - started, 1))
                write(OUT / 'status.json', status)
                print(json.dumps(status), flush=True)
    for split, total in index['records'].items():
        assert totals[split]['__union__', 'indexed_records'] == total
    replay_witnesses(witnesses)
    rendered = {}
    for split in ('train', 'valid', 'train_or_valid'):
        parts = ('train', 'valid') if split == 'train_or_valid' else (split,)
        rendered[split] = {}
        for name, bank in banks.items():
            result = {}
            for kind, refs in bank.items():
                values = set().union(*(hits[s, kind] for s in parts)) & set(refs)
                result[kind] = dict(pretraining_records=sum(totals[s][name, kind] for s in parts),
                    unique_reference=len(refs), unique_overlapping=len(values))
            result['any_component_records'] = sum(totals[s][name, 'any_component'] for s in parts)
            rendered[split][name] = result
    # Reproduce the previously verified others exact record counts without
    # summing folded test intersections. This is an independent full V9 scan.
    prior_path = ROOT / 'output/tcr_seen_exact_cleanup_estimate_v8_v9_20261103/summary.json'
    prior = json.loads(prior_path.read_text())['datasets']['v9']
    for split in rendered:
        for kind, old_kind in (('ap', 'cdr3a_epitope'), ('bp', 'cdr3b_epitope'), ('abp', 'cdr3ab_epitope'), ('fvabp', 'longab_epitope')):
            assert rendered[split]['nm2025_union/cdr3ab/seen'][kind]['pretraining_records'] == prior[split]['scopes']['seen_union'][old_kind]['remove']
    # Scan auxiliary development tables independently; these are derived repeats
    # of corpus rows and must never be added to pretraining record totals.
    auxiliary = {}
    for name, spec in index['files'].items():
        if not spec['path'].endswith('.jsonl'):
            continue
        assert sha(spec['path']) == spec['sha256']
        counts, rows = Counter(), 0
        with open(spec['path']) as handle:
            for line in handle:
                sample = json.loads(line)
                keys, _ = training_keys(sample.get('record', sample))
                for kind, mask in matched(keys).items():
                    for i in bit_indices(mask):
                        counts[NAMES[i], kind] += 1
                rows += 1
        assert rows == spec['records']
        auxiliary[name] = dict(rows=rows, overlapping=[dict(cohort=c, kind=k, records=v) for (c, k), v in sorted(counts.items())])
    summary = dict(status='passed', finished_utc=stamp(), plan=plan, datasets=rendered,
        observed_key_coverage={s: dict(v) for s, v in coverage.items()},
        extraction_issues={s: dict(v) for s, v in issues.items()}, auxiliary=auxiliary,
        primary_union={s: totals[s]['__union__', 'any_primary_exact'] for s in ('train', 'valid')},
        witnesses_replayed=len(witnesses), full_shards_verified=len(shards),
        limitations=registry['limitations'] + ['Primary union uses each cohort registered primary sequence key; it is not a universal leakage definition.',
            'Train/valid membership does not show exact optimizer-step consumption.',
            'No near-identity search; no individual baseline foundation-corpus certification.'])
    write(OUT / 'summary.json', summary)
    write(OUT / 'shard_verification.json', shards)
    write(OUT / 'matched_keys.json', {s: {k: sorted(hits[s, k]) for k in FIELDS} for s in ('train', 'valid')})
    write(OUT / 'witnesses.json', [dict(pretraining_split=s, cohort=n, kind=k, **w)
        for (s, n, k, source), w in sorted(witnesses.items())])
    with (OUT / 'overview.tsv').open('w') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(['cohort', 'category', 'evaluation_rows', 'kind', 'unique_reference',
                         'unique_overlapping', 'pretrain_train_records', 'pretrain_valid_records'])
        for name, meta in sorted(registry['cohorts'].items()):
            for kind in banks[name]:
                r = rendered['train_or_valid'][name][kind]
                writer.writerow([name, meta['category'], meta['rows'], kind, r['unique_reference'],
                    r['unique_overlapping'], rendered['train'][name][kind]['pretraining_records'],
                    rendered['valid'][name][kind]['pretraining_records']])
    verify_banks()
    assert sha(INDEX) == plan['index_sha256']
    assert sha(__file__) == plan['script_sha256']
    write(OUT / 'verification.json', dict(status='passed', finished_utc=stamp(),
        all_data_shard_and_index_offset_hashes_verified=True, all_test_inputs_hashed=True,
        witnesses_independently_replayed=len(witnesses), prior_others_record_counts_reproduced=True,
        auxiliary_separate_from_corpus=True,
        files={p.name: sha(p) for p in OUT.iterdir() if p.is_file()
               and p.name not in ('verification.json', 'status.json')}))
    write(OUT / 'status.json', dict(status='passed', finished_utc=stamp(),
        completed=len(shards), total=len(shards), elapsed_seconds=round(time.time() - started, 1)))
    print('PASSED', len(registry['cohorts']), 'cohorts;', len(shards), 'shards;', len(witnesses), 'witnesses', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'scan'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.stage == 'freeze':
        freeze()
    else:
        scan(args.workers)
