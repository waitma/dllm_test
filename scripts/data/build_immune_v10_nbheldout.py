"""Build V10 data from benchmark-clean V9 and qualified VHH/VNAR candidates.

Activate pllm, then run from the repository:
  USE_TF=0 OMP_NUM_THREADS=2 python -u -m scripts.data.build_immune_v10_nbheldout run --workers 6
Stages are freeze, base, nano, materialize, verify, publish, run.
Existing pointers/checkpoints stay fixed. Writes candidate_release.json; activate LATEST_V10 only after independent audit.
"""
from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
    import orjson
except ImportError:
    class _JSON:
        loads = staticmethod(json.loads)

        @staticmethod
        def dumps(value):
            return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()

    orjson = _JSON()

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
WORK = ROOT / 'output/immune_v10_nbheldout_20261106'
NEW = ROOT / 'data/prepared/immune_v10_nbheldout_20261106'
BASE_POINTER = ROOT / 'data/prepared/LATEST_BENCHMARK_CLEAN.json'
VHH = ROOT / 'output/vhh_indel_full95_20261105/combined95'
VNAR = ROOT / 'output/vnar_clean_nbheldout_20261106'
MMSEQS = Path('/project_c20250601/251105016/conda/envs/flow/bin/mmseqs')
REGIONS = ('FR1', 'CDR1', 'FR2', 'CDR2', 'FR3', 'CDR3', 'FR4')
AA = set('ACDEFGHIKLMNPQRSTVWY')
NB_SEQUENCES, NB_H3 = set(), set()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read(name):
    return json.loads((WORK / name).read_text())


def stop_check():
    if (WORK / 'STOP').exists():
        raise RuntimeError('Existing STOP preserved: ' + str(WORK / 'STOP'))


def emit(stage, **values):
    print(json.dumps(dict(stage=stage, timestamp=stamp(), **values)), flush=True)


def verify_files(files):
    for path, expected in files.items():
        assert Path(path).is_absolute() and sha(path) == expected, path


def done(name):
    if not (WORK / name).exists():
        return False
    receipt = read(name)
    verify_files(receipt.get('inputs', {}))
    verify_files(receipt.get('outputs', {}))
    return True


def receipt(name, inputs, outputs, **values):
    value = dict(status='passed', timestamp=stamp(), **values,
                 inputs={str(p): sha(p) for p in inputs},
                 outputs={str(p): sha(p) for p in outputs})
    write(WORK / name, value)
    return value


def normalize(sequence):
    from scripts.data.collect_negative_expansion import normalized_vhh
    return normalized_vhh(str(sequence).upper().replace('-', '').replace(' ', ''))


def observed_ab(row):
    """Project only actually observed AB chains and observed H3 annotations."""
    from dllm.pipelines.immune_llada.data.sources import _h3_core_from_chain
    result = []
    for i, (role, sequence) in enumerate(zip(row['chain_roles'], row['chains'])):
        if role not in ('antibody_heavy', 'antibody_light', 'nanobody_vhh'):
            continue
        mask = row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask')
        observed = sequence if not mask else ''.join(s for s, flag in zip(sequence, mask) if not flag)
        core = ''
        if role != 'antibody_light':
            ids = row.get('identifiers', {})
            core = (row.get('regions', {}).get(str(i), {}).get('CDR3')
                    or ids.get('heavy_h3_core') or _h3_core_from_chain(observed))
            if not core or core not in observed or not set(core) <= AA:
                core = ''
        result.append((observed, normalize(observed), core, role))
    return result


def init_nb():
    global NB_SEQUENCES, NB_H3
    bank = read('nbbench_bank.json')
    assert all(Path(p).stem in ('val', 'test') for p in bank['files'])
    NB_SEQUENCES, NB_H3 = set(bank['sequences']), set(bank['h3'])


def nb_reasons(row):
    reasons = []
    metadata = row.get('metadata', {})
    for field in ('source_split_file', 'source_file'):
        origin = str(metadata.get(field, ''))
        if '/nbbench/' in origin and Path(origin).stem in ('val', 'test'):
            reasons.append('nbbench_heldout_source')
            break
    chains = observed_ab(row)
    if any(key in NB_SEQUENCES for _, key, _, _ in chains if key):
        reasons.append('nbbench_normalized_receptor_exact')
    if any(h3 in NB_H3 for _, _, h3, _ in chains if h3):
        reasons.append('nbbench_observed_H3_exact')
    return reasons


def restored_infilling(sequence, row):
    gaps = list(re.finditer(r'-{2,}', sequence))
    cdrs = [row.get('CDR' + str(i), '') for i in (1, 2, 3)]
    if len(gaps) != 3 or not all(cdrs):
        return sequence
    pieces, start = [], 0
    for gap, cdr in zip(gaps, cdrs):
        pieces.extend([sequence[start:gap.start()], cdr])
        start = gap.end()
    return ''.join(pieces) + sequence[start:]


def freeze():
    stop_check()
    WORK.mkdir(parents=True, exist_ok=True)
    NEW.mkdir(parents=True, exist_ok=True)
    if done('policy.json'):
        return
    pointer = json.loads(BASE_POINTER.read_text())
    index_path = Path(pointer['index'])
    assert sha(index_path) == pointer['index_sha256']
    parent = json.loads(index_path.read_text())
    inputs = [BASE_POINTER, index_path, Path(parent['manifest']), Path(parent['binding']),
              Path(parent['family_spec']), Path(pointer['release_receipt']),
              VHH / 'candidate_exports.json', VHH / 'final_qualification.json',
              VNAR / 'candidate_exports.json', VNAR / 'final_qualification.json',
              VNAR / 'delivery_verification.json', VNAR / 'protected_sequences.txt',
              VNAR / 'protected_h3.txt', MMSEQS, Path(__file__),
              ROOT / 'scripts/data/finalize_immune_v10_nbheldout.py',
              ROOT / 'scripts/downstream/audit_nbbench_heldout_v10.py',
              ROOT / 'scripts/research/immune_v10_data.py',
              ROOT / 'scripts/tests/immune_llada/test_immune_v10_data.py',
              ROOT / 'scripts/tests/immune_llada/test_nbbench_heldout_policy.py',
              ROOT / 'scripts/data/edit80_filter.cpp',
              ROOT / 'scripts/data/collect_negative_expansion.py',
              ROOT / 'dllm/pipelines/immune_llada/data/sources.py',
              ROOT / 'dllm/pipelines/immune_llada/fixed_chain/v9_bert.py',
              ROOT / 'dllm/pipelines/immune_llada/fixed_chain/v_family.py',
              ROOT / 'dllm/pipelines/immune_llada/fixed_chain/unbinding_vhh.py',
              ROOT / 'dllm/pipelines/immune_llada/fixed_chain/layout.py',
              ROOT / 'scripts/research/bert_mlm_data.py']
    for directory in (VHH, VNAR):
        export = json.loads((directory / 'candidate_exports.json').read_text())
        dataset = export['dataset']
        assert export['status'] == 'passed' and sha(dataset['path']) == dataset['sha256']
        inputs.append(Path(dataset['path']))
    for split in ('train', 'valid'):
        assert sum(s['records'] for s in parent['shards'] if s['split'] == split) == parent['records'][split]
    for field in ('manifest', 'binding', 'family_spec'):
        assert sha(parent[field]) == parent[field + '_sha256']
    sequences, h3, nb_counts = set(), set(), {}
    from dllm.pipelines.immune_llada.data.sources import _h3_core_from_chain
    for path in sorted((ROOT / 'data/nanobody_raw/nbbench/hf_data').glob('*/*.csv')):
        if path.stem not in ('val', 'test'):
            continue
        frame = pd.read_csv(path, keep_default_na=False)
        field = next(c for c in ('VHH_sequence', 'seq_nanobody', 'seq', 'sequence') if c in frame)
        nb_counts[str(path)] = len(frame)
        for row in frame.to_dict('records'):
            sequence = restored_infilling(str(row[field]), row)
            key = normalize(sequence)
            if key:
                sequences.add(key)
            for name in ('CDR3', 'CDR3_nogaps', 'cdr3', 'heavy_cdr3'):
                core = str(row.get(name, ''))
                if 3 <= len(core) <= 80 and set(core) <= AA:
                    h3.add(core)
            core = _h3_core_from_chain(sequence)
            if 3 <= len(core) <= 80 and set(core) <= AA:
                h3.add(core)
        inputs.append(path)
    protected = ROOT / 'output/immune_v9_all_benchmarks_exact_20261103/protected_keys.json'
    inputs.append(protected)
    write(WORK / 'nbbench_bank.json', dict(sequences=sorted(sequences), h3=sorted(h3), files=nb_counts,
        H3_policy='Supplied regions plus established observed junction keys; absent H3 is not filled in.'))
    controls = {str(p): sha(p) for p in [BASE_POINTER, ROOT / 'data/prepared/LATEST_V9.json',
        VHH / 'candidate_exports.json', VHH / 'final_qualification.json',
        VNAR / 'candidate_exports.json', VNAR / 'final_qualification.json']}
    write(WORK / 'original_binding_controls.json', controls)
    receipt('policy.json', inputs, [WORK / 'nbbench_bank.json', WORK / 'original_binding_controls.json'],
        schema='immune.v10.nanobody_mix.policy.v1', release_label='V10',
        parent_index=str(index_path), parent_records=parent['records'],
        parent_policy='Retain the qualified V9 exact-benchmark/TCR exclusions and original splits; remove only NbBench val/test source or normalized receptor/observed H3 exact matches from the base; train is not a protection source.',
        admission='Qualified VHH/VNAR only. Exact copies of base/benchmarks removed; H3 edit80 against frozen benchmark/source-heldout and base-valid H3 banks; joint full95/coverage80 protected clusters exclude base/heldout matches.',
        reduction='Preserve the parent CDR80 representatives; run joint VHH/VNAR internal full95/coverage90 selection before splitting. Full95 is operational clustering, not exhaustive pairwise certification.',
        split='Hash each observed CDR3 with v10-nano-20261105, modulo10000<100 proposes validation. Proposals near base-train H3 move to train; remove added train rows with H3 edit80 to final added valid. Keep original base split membership.',
        identity='Native nanobody_vhh and nanobody_vnar roles; VNAR retains its real regions including empty CDR2. Explicit V10 reader privately reuses existing <nb>/single-domain role tensors without changing historical weights.',
        labels='No binding or V genes inferred; added repertoire has no relation label or supervision. Missing V-family is unknown for the observed single domain.',
        limits='Legacy base keeps inherited exact/split protocol; new H3/full95 isolation is certified for added data versus base and added validation. No claim of new all-pairs near-neighbor isolation within legacy AB/TCR.',
        training_started=False, original_pointers_preserved=True)
    emit('freeze', NbBench_sequences=len(sequences), NbBench_H3=len(h3))


def parent_index():
    return json.loads(Path(read('policy.json')['parent_index']).read_text())


def auxiliary_requests(index):
    physical = {str(Path(s['path']).resolve()): s['path'] for s in index['shards']}
    requests = defaultdict(set)
    for spec in index['files'].values():
        if not spec['path'].endswith('.jsonl'):
            continue
        with open(spec['path'], 'rb') as handle:
            for line in handle:
                row = orjson.loads(line)
                origin = row.get('origin')
                if origin and str(Path(origin['path']).resolve()) in physical:
                    requests[physical[str(Path(origin['path']).resolve())]].add(origin['offset'])
    return requests


def base_shard(job):
    spec, requests = job
    stop_check()
    rel = Path(spec['split']) / Path(spec['path']).name
    ledger = WORK / 'base_ledgers' / (spec['split'] + '__' + Path(spec['path']).stem + '.jsonl.gz')
    ledger.parent.mkdir(parents=True, exist_ok=True)
    report = WORK / 'base_receipts' / (spec['split'] + '__' + Path(spec['path']).stem + '.json')
    if report.exists():
        value = json.loads(report.read_text())
        verify_files(value['inputs']); verify_files(value['outputs'])
        return value
    target = NEW / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp')
    offset_path = WORK / 'data' / (spec['split'] + '__' + target.stem + '.npy')
    offset_path.parent.mkdir(parents=True, exist_ok=True)
    projection_path = WORK / 'base_projection' / (spec['split'] + '__' + target.stem + '.parquet')
    projection_path.parent.mkdir(parents=True, exist_ok=True)
    original_offsets = np.load(spec['index'], mmap_mode='r')
    assert sha(spec['index']) == spec['index_sha256'] and len(original_offsets) == spec['records']
    offsets, remap, keys = array('Q'), {}, set()
    h_parent, h_child = hashlib.sha256(), hashlib.sha256()
    position = kept = removed = 0
    reasons, removed_labels = Counter(), Counter()
    observed = Counter()
    with open(spec['path'], 'rb') as stream, temporary.open('wb') as out, gzip.open(ledger, 'wt') as rejected:
        for n, raw in enumerate(stream):
            if n % 20000 == 0:
                stop_check()
            assert stream.tell() - len(raw) == int(original_offsets[n])
            h_parent.update(raw)
            row = orjson.loads(raw)
            flags = nb_reasons(row)
            if flags:
                removed += 1; reasons.update(flags)
                removed_labels[row.get('labels', {}).get('relation', 'absent')] += 1
                rejected.write(json.dumps(dict(parent_offset=int(original_offsets[n]), parent_row=n,
                    raw_sha256=hashlib.sha256(raw).hexdigest(), reasons=flags)) + '\n')
                if int(original_offsets[n]) in requests:
                    remap[str(int(original_offsets[n]))] = None
                continue
            if int(original_offsets[n]) in requests:
                remap[str(int(original_offsets[n]))] = position
            out.write(raw); h_child.update(raw); offsets.append(position)
            position += len(raw); kept += 1
            for sequence, key, core, role in observed_ab(row):
                keys.add((sequence, key, core, role, spec['split']))
            for i, (role, sequence) in enumerate(zip(row['chain_roles'], row['chains'])):
                if role in ('antibody_heavy', 'antibody_light', 'nanobody_vhh', 'tcr_beta', 'tcr_alpha'):
                    observed[role] += len(sequence) - sum(row.get('chain_metadata', {}).get(str(i), {}).get('synthetic_residue_mask', []))
    assert kept + removed == spec['records'] and h_parent.hexdigest() == spec['sha256']
    temporary.replace(target)
    if removed == 0:
        target.unlink()
        target.symlink_to(Path(spec['path']).resolve(strict=True))
    np.save(offset_path, np.asarray(offsets, dtype=np.uint64))
    pd.DataFrame(sorted(keys), columns=['sequence', 'sequence_key', 'H3', 'role', 'split']).to_parquet(projection_path, index=False)
    new_spec = dict(path=str(target), resolved_path=str(target.resolve()), source=spec['source'],
        split=spec['split'], records=kept, original_records=kept, excluded={},
        sha256=h_child.hexdigest(), index=str(offset_path), index_sha256=sha(offset_path),
        observed_residues=dict(observed))
    value = dict(status='passed', parent_path=spec['path'], parent_records=spec['records'],
        removed=removed, reasons=dict(reasons), removed_labels=dict(removed_labels),
        index=new_spec, remapped_auxiliary=remap, ledger=str(ledger), projection=str(projection_path),
        inputs={spec['path']: spec['sha256'], spec['index']: spec['index_sha256'],
                str(WORK / 'policy.json'): sha(WORK / 'policy.json')},
        outputs={str(p): sha(p) for p in [target, offset_path, ledger, projection_path]})
    write(report, value)
    return value


def base(workers):
    stop_check()
    if done('base.json'):
        return
    assert done('policy.json')
    index = parent_index(); requests = auxiliary_requests(index)
    results = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init_nb) as pool:
        futures = [pool.submit(base_shard, (spec, requests[spec['path']])) for spec in index['shards']]
        for n, future in enumerate(as_completed(futures), 1):
            result = future.result(); results[result['parent_path']] = result
            if n % 10 == 0 or n == len(futures):
                emit('base', completed=n, total=len(futures))
    results = [results[s['path']] for s in index['shards']]
    write(WORK / 'base_shards.json', results)
    projection = pd.concat([pd.read_parquet(r['projection']) for r in results], ignore_index=True).drop_duplicates()
    projection.to_parquet(WORK / 'base_antibody_projection.parquet', index=False)
    totals = {s: sum(r['index']['records'] for r in results if r['index']['split'] == s) for s in ('train', 'valid')}
    receipt('base.json', [WORK / 'policy.json'], [WORK / 'base_shards.json', WORK / 'base_antibody_projection.parquet'],
        parent_records=index['records'], records=totals,
        removed={s: index['records'][s] - totals[s] for s in totals},
        retained_rows_byte_identical=True, antibody_projection_rows=len(projection))
    emit('base_complete', records=totals, projection=len(projection))


def edit_flags(queries, references, name, workers):
    """Return exact edit80 membership for every unique observed query H3."""
    queries, references = sorted(set(queries)), sorted(set(references))
    query_path, reference_path = WORK / (name + '_queries.txt'), WORK / (name + '_references.txt')
    flags_path, binary = WORK / (name + '_flags.u8'), WORK / 'tools/edit80_filter'
    query_path.write_text('\n'.join(queries) + ('\n' if queries else ''))
    reference_path.write_text('\n'.join(references) + ('\n' if references else ''))
    if not binary.exists():
        binary.parent.mkdir(exist_ok=True)
        subprocess.run(['g++', '-O3', '-std=c++17', '-fopenmp',
            str(ROOT / 'scripts/data/edit80_filter.cpp'), '-o', str(binary)], check=True)
    if queries and references:
        with (WORK / (name + '.log')).open('w') as log:
            subprocess.run([str(binary), str(reference_path), str(query_path), str(flags_path), str(workers)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        flags = np.fromfile(flags_path, dtype=np.uint8)
    else:
        flags = np.zeros(len(queries), dtype=np.uint8); flags.tofile(flags_path)
    assert len(flags) == len(queries)
    hits = {value for value, flag in zip(queries, flags) if flag}
    receipt(name + '.json', [query_path, reference_path, binary], [flags_path],
        queries=len(queries), references=len(references), matched=len(hits),
        rule='5*global_Levenshtein<=max(lengths), including unequal lengths')
    emit(name, queries=len(queries), references=len(references), matched=len(hits))
    return hits


def cluster_full(sequences, name, coverage, mode, workers):
    sequences = sorted(set(sequences))
    text, fasta = WORK / (name + '.txt'), WORK / (name + '.fasta')
    text.write_text('\n'.join(sequences) + '\n')
    with fasta.open('w') as out:
        for i, sequence in enumerate(sequences):
            out.write(f'>s{i}\n{sequence}\n')
    command = [str(MMSEQS), 'easy-linclust', str(fasta), str(WORK / name), str(WORK / (name + '_tmp')),
        '--min-seq-id', '0.95', '-c', str(coverage), '--cov-mode', '0', '--cluster-mode', str(mode),
        '--threads', str(workers), '--remove-tmp-files', '1']
    with (WORK / (name + '.log')).open('w') as out:
        subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
    mapping = np.full(len(sequences), -1, dtype=np.int64)
    tsv = WORK / (name + '_cluster.tsv')
    with tsv.open() as handle:
        for line in handle:
            rep, member = line.rstrip().split('\t')
            i, j = int(rep[1:]), int(member[1:])
            assert mapping[j] == -1
            mapping[j] = i
    assert np.all(mapping >= 0) and np.array_equal(mapping[mapping], mapping)
    array_path = WORK / (name + '_mapping.npy')
    np.save(array_path, mapping)
    receipt(name + '.json', [fasta, MMSEQS], [text, tsv, array_path],
        sequences=len(sequences), clusters=len(set(mapping)), command=command,
        scope='Frozen operational clusters; no exhaustive all-pairs identity assertion')
    return dict(zip(sequences, mapping.tolist()))


def candidate_frame():
    frames = []
    for kind, directory in [('VHH', VHH), ('VNAR', VNAR)]:
        export = json.loads((directory / 'candidate_exports.json').read_text())['dataset']
        source = pd.read_parquet(export['path'])
        frame = source[['cleaned_seq', *REGIONS]].copy()
        frame['kind'] = kind
        frame['source'] = source['source'] if kind == 'VHH' else source['project']
        frame['origin_path'] = export['path']
        frame['origin_row'] = np.arange(len(source), dtype=np.int64)
        frame['origin_candidate_id'] = source.candidate_id.astype(str)
        frame['record_id'] = kind.lower() + ':' + frame.origin_candidate_id
        frame['H3'] = frame.CDR3
        frame['sequence_key'] = frame.cleaned_seq.map(normalize)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    assert frame.record_id.is_unique
    joined = frame.FR1.copy()
    for field in REGIONS[1:]:
        joined += frame[field]
    assert joined.eq(frame.cleaned_seq).all()
    assert frame.cleaned_seq.str.len().le(166).all()
    assert frame.loc[frame.kind.eq('VHH'), list(REGIONS)].ne('').all().all()
    return frame


def propose_validation(h3):
    return int.from_bytes(hashlib.sha256(('v10-nano-20261105|' + h3).encode()).digest()[:8], 'big') % 10000 < 100


def nano(workers):
    stop_check()
    if done('nano.json'):
        return
    assert done('base.json')
    init_nb()
    frame = candidate_frame()
    original = len(frame)
    projection = pd.read_parquet(WORK / 'base_antibody_projection.parquet')
    protected_sequences = set((VNAR / 'protected_sequences.txt').read_text().splitlines()) | NB_SEQUENCES
    parent_keys = set(projection.sequence_key)
    removed_frames, counts = [], {}

    def remove(mask, reason):
        nonlocal frame
        removed = frame.loc[mask].copy()
        removed['removal_reason'] = reason
        removed_frames.append(removed)
        counts[reason] = len(removed)
        frame = frame.loc[~mask].copy()
        emit('nano_filter', reason=reason, removed=len(removed), kept=len(frame))

    remove(frame.sequence_key.isin(protected_sequences), 'benchmark_normalized_exact')
    remove(frame.sequence_key.isin(parent_keys), 'base_receptor_normalized_exact')
    remove(frame.sequence_key.duplicated(), 'joint_candidate_normalized_exact')
    h3 = set((VNAR / 'protected_h3.txt').read_text().splitlines()) | NB_H3
    parent_valid_h3 = {s for s in projection.loc[projection.split.eq('valid'), 'H3'] if 3 <= len(s) <= 80 and set(s) <= AA}
    hits = edit_flags(frame.H3, h3 | parent_valid_h3, 'nano_benchmark_and_base_valid_H3', workers)
    remove(frame.H3.isin(hits), 'benchmark_or_base_valid_H3_edit80')
    reference_sequences = protected_sequences | {
        s for s in projection.sequence if 70 <= len(s) <= 220 and set(s) <= AA}
    reference_sequences |= {s for s in parent_keys if 70 <= len(s) <= 220 and set(s) <= AA}
    write(WORK / 'joint_full95_references.json', sorted(reference_sequences))
    mapping = cluster_full(set(frame.cleaned_seq) | reference_sequences,
                           'joint_guard_full95', 0.8, 1, workers)
    protected_groups = {mapping[s] for s in reference_sequences}
    frame['guard_full95_cluster'] = frame.cleaned_seq.map(mapping)
    remove(frame.guard_full95_cluster.isin(protected_groups), 'joint_base_or_benchmark_full95')
    full_mapping = cluster_full(frame.cleaned_seq, 'joint_internal_full95', 0.9, 2, workers)
    frame['joint_full95_cluster'] = frame.cleaned_seq.map(full_mapping)
    frame = frame.sort_values(['kind', 'cleaned_seq', 'record_id'])
    remove(frame.joint_full95_cluster.duplicated(), 'joint_internal_full95')
    frame['proposed_valid'] = frame.H3.map(propose_validation)
    parent_train_h3 = {s for s in projection.loc[projection.split.eq('train'), 'H3'] if 3 <= len(s) <= 80 and set(s) <= AA}
    blocked = edit_flags(frame.loc[frame.proposed_valid, 'H3'], parent_train_h3,
                         'proposed_valid_vs_base_train_H3', workers)
    frame['split'] = np.where(frame.proposed_valid & ~frame.H3.isin(blocked), 'valid', 'train')
    proposed_moved = int((frame.proposed_valid & frame.H3.isin(blocked)).sum())
    valid_h3 = set(frame.loc[frame.split.eq('valid'), 'H3'])
    assert valid_h3, 'No eligible added validation H3'
    hits = edit_flags(frame.loc[frame.split.eq('train'), 'H3'], valid_h3,
                      'added_train_vs_added_valid_H3', workers)
    remove(frame.split.eq('train') & frame.H3.isin(hits), 'added_train_near_added_valid_H3_edit80')
    assert frame.sequence_key.is_unique and frame.joint_full95_cluster.is_unique
    assert len(frame) + sum(counts.values()) == original
    frame = frame.sort_values(['split', 'kind', 'cleaned_seq', 'record_id']).reset_index(drop=True)
    frame.to_parquet(WORK / 'nano_final.parquet', index=False)
    pd.concat(removed_frames, ignore_index=True).to_parquet(WORK / 'nano_removed.parquet', index=False)
    receipt('nano.json', [WORK / 'policy.json', WORK / 'base.json'],
        [WORK / 'nano_final.parquet', WORK / 'nano_removed.parquet', WORK / 'joint_full95_references.json'],
        input_candidates=original, removed=counts, proposed_valid_moved_to_train=proposed_moved,
        final_candidates=len(frame), records={s: int(frame.split.eq(s).sum()) for s in ('train', 'valid')},
        by_type={kind: int(frame.kind.eq(kind).sum()) for kind in ('VHH', 'VNAR')},
        by_type_split={kind: {s: int((frame.kind.eq(kind) & frame.split.eq(s)).sum())
            for s in ('train', 'valid')} for kind in ('VHH', 'VNAR')})
    emit('nano_complete', records=read('nano.json')['records'], by_type=read('nano.json')['by_type'])


def make_record(row, split):
    kind = row.kind
    role = 'nanobody_vhh' if kind == 'VHH' else 'nanobody_vnar'
    regions = {r: getattr(row, r) for r in REGIONS}
    assert ''.join(regions.values()) == row.cleaned_seq
    return dict(schema_version='immune_llada.semantic.v1', chains=[row.cleaned_seq],
        chain_roles=[role], task_type='generic', source=kind.lower() + '_repertoire/' + row.source,
        split=split, weight=1.0, regions={'0': regions},
        metadata=dict(receptor_type=kind, relation_supervised=False, observed_domain=True,
            candidate_path=row.origin_path, candidate_row=int(row.origin_row),
            candidate_id=row.origin_candidate_id, source_dataset=row.source,
            joint_full95_cluster=int(row.joint_full95_cluster)),
        chain_metadata={'0': dict(receptor_type=kind,
            observed_regions=[r for r in REGIONS if regions[r]],
            numbering='ANARCI/IMGT' if kind == 'VHH' else 'ANARCII-shark/IMGT')},
        identifiers=dict(candidate_key=row.record_id, receptor_sequence=row.cleaned_seq,
                         receptor_cdr3=row.CDR3))


def export_nano():
    if done('nano_export.json'):
        return
    frame = pd.read_parquet(WORK / 'nano_final.parquet')
    entries, outputs = [], []
    for (split, kind), group in frame.groupby(['split', 'kind'], sort=True):
        for i in range(0, len(group), 50000):
            target = NEW / split / (f'nano-{kind.lower()}-{i // 50000:05d}.jsonl')
            target.parent.mkdir(parents=True, exist_ok=True)
            offset_path = WORK / 'data' / (split + '__' + target.stem + '.npy')
            offsets, position, residues = array('Q'), 0, 0
            h = hashlib.sha256()
            with target.open('wb') as handle:
                for row in group.iloc[i:i + 50000].itertuples():
                    record = make_record(row, split)
                    raw = orjson.dumps(record) + b'\n'
                    offsets.append(position); handle.write(raw); h.update(raw)
                    position += len(raw); residues += len(row.cleaned_seq)
            np.save(offset_path, np.asarray(offsets, dtype=np.uint64))
            role = 'nanobody_vhh' if kind == 'VHH' else 'nanobody_vnar'
            entries.append(dict(path=str(target), resolved_path=str(target), source=kind.lower() + '_repertoire',
                split=split, records=len(offsets), original_records=len(offsets), excluded={},
                sha256=h.hexdigest(), index=str(offset_path), index_sha256=sha(offset_path),
                observed_residues={role: residues}))
            outputs += [target, offset_path]
            emit('nano_export', kind=kind, split=split, shard=i // 50000, records=len(offsets))
    write(WORK / 'nano_shards.json', entries)
    receipt('nano_export.json', [WORK / 'nano_final.parquet'], outputs + [WORK / 'nano_shards.json'],
        records=len(frame), shards=len(entries))


def auxiliary(index, base_results, nano_entries):
    init_nb()
    physical = {str(Path(r['parent_path']).resolve()): r for r in base_results}
    files, stats = {}, {}
    for name, spec in index['files'].items():
        if not spec['path'].endswith('.jsonl'):
            continue
        target = WORK / 'data' / (name + '.jsonl')
        kept = removed = 0
        with open(spec['path'], 'rb') as handle, target.open('wb') as out:
            for raw in handle:
                sample = orjson.loads(raw)
                if nb_reasons(sample['record']):
                    removed += 1; continue
                origin = sample.get('origin')
                result = physical.get(str(Path(origin['path']).resolve())) if origin else None
                if result:
                    offset = result['remapped_auxiliary'][str(origin['offset'])]
                    if offset is None:
                        removed += 1; continue
                    sample['v10_parent_origin'] = origin
                    sample['origin'] = dict(path=result['index']['path'], offset=offset)
                out.write(orjson.dumps(sample) + b'\n'); kept += 1
        assert kept + removed == spec['records']
        stats[name] = dict(parent=spec['records'], kept=kept, removed=removed)
        if name == 'token_valid':
            from scripts.research.bert_mlm_data import receptor_key, ROLES
            with target.open('ab') as out:
                for entry in nano_entries:
                    if entry['split'] != 'valid':
                        continue
                    offsets = np.load(entry['index'], mmap_mode='r')
                    chosen = np.unique(np.linspace(0, len(offsets) - 1, min(128, len(offsets)), dtype=int))
                    with open(entry['path'], 'rb') as handle:
                        for i in chosen:
                            offset = int(offsets[i]); handle.seek(offset)
                            record = orjson.loads(handle.readline())
                            out.write(orjson.dumps(dict(record=record, source_group=entry['source'],
                                receptor_key=receptor_key(record, ROLES + ('nanobody_vhh', 'nanobody_vnar')),
                                origin=dict(path=entry['path'], offset=offset))) + b'\n')
                            kept += 1
            stats[name]['added_nanobody_valid'] = kept - stats[name]['kept']
        files[name] = dict(path=str(target), sha256=sha(target), records=kept)
    scope = WORK / 'data/probe_scope_audit.json'
    write(scope, dict(status='passed', parent_scope=index['files']['probe_scope_audit'],
        auxiliary=stats, supervised_probe_splits_preserved=True,
        added_repertoire_has_no_binding_probe_labels=True))
    files['probe_scope_audit'] = dict(path=str(scope), sha256=sha(scope))
    write(WORK / 'auxiliary.json', stats)
    return files


def family_scan(job):
    from scripts.research.immune_v10_data import family_targets
    path, split = job
    counts, reasons, n = Counter(), Counter(), 0
    with open(path, 'rb') as handle:
        for raw in handle:
            labels, exclusions = family_targets(orjson.loads(raw))
            counts.update(label for label in labels if label is not None)
            reasons.update(exclusions); n += 1
    return split, n, counts, reasons


def fit_family(entries, workers):
    from dllm.pipelines.immune_llada.fixed_chain.v_family import SCHEMA
    counts, exclusions = {s: Counter() for s in ('train', 'valid')}, {s: Counter() for s in ('train', 'valid')}
    records = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(family_scan, (s['path'], s['split'])) for s in entries]
        for n, future in enumerate(as_completed(futures), 1):
            split, size, c, rejected = future.result()
            counts[split].update(c); exclusions[split].update(rejected); records[split] += size
            if n % 20 == 0 or n == len(futures):
                emit('family_fit', completed=n, total=len(futures))
    digest = sha(NEW / 'dataset_manifest.json')
    spec = dict(schema=SCHEMA, classes=sorted(set(counts['train']) | {'unknown'}), loss_weight=.1,
                fit_split='train', fit_manifest_sha256=digest)
    write(WORK / 'family_labels/family_spec.json', spec)
    write(WORK / 'family_labels/audit.json', dict(records=dict(records), class_counts=counts,
        exclusion_counts=exclusions, unseen_valid_classes=sorted(set(counts['valid']) - set(counts['train'])),
        dataset_manifest_sha256=digest, VNAR_targets='unknown for observed domain; no V genes inferred'))
    return spec


def materialize(workers):
    stop_check()
    if done('materialization.json'):
        return
    assert done('nano.json')
    export_nano()
    index = parent_index(); base_results = read('base_shards.json')
    entries = [r['index'] for r in base_results] + read('nano_shards.json')
    parent_manifest = json.loads(Path(index['manifest']).read_text())
    shutil.copy2(Path(index['data_dir']) / 'immune_config.json', NEW / 'immune_config.json')
    from scripts.research.immune_v10_data import READER
    contract = deepcopy(parent_manifest['reader_contract'])
    contract.update(reader=READER, adapter=READER,
        adapter_sha256=sha(ROOT / 'scripts/research/immune_v10_data.py'),
        source_records='Byte-identical retained base rows plus observed, unlabelled VHH/VNAR domains',
        native_VNAR_role='nanobody_vnar', VNAR_tensor_slot='existing single-domain <nb> / role3',
        receptor_identity='Native role and metadata.receptor_type are preserved on disk')
    manifest = dict(format='jsonl', schema_version='immune_llada.semantic.v1',
        dataset_version=NEW.name, release_label='V10', revision='nbheldout_20261106',
        reader_contract=contract, sources=deepcopy(parent_manifest['sources']), splits={},
        nanobody_mix=dict(parent_index=read('policy.json')['parent_index'],
            parent_manifest_sha256=index['manifest_sha256'], policy_path=str(WORK / 'policy.json'),
            policy_sha256=sha(WORK / 'policy.json'), inherited_cluster_policy=parent_manifest['inherited_cluster_policy']))
    for split in ('train', 'valid'):
        shards = [dict(path=str(Path(s['path']).relative_to(NEW)), **{k: s[k] for k in ('source', 'split', 'records', 'sha256')})
                  for s in entries if s['split'] == split]
        sources = Counter()
        for s in shards:
            sources[s['source']] += s['records']
        manifest['splits'][split] = dict(records=sum(s['records'] for s in shards), shards=shards,
            sources={k: dict(records=v) for k, v in sorted(sources.items())})
    manifest['added_sources'] = dict(vhh_repertoire='Qualified observed VHH domains',
                                     vnar_repertoire='Qualified observed VNAR domains')
    write(NEW / 'dataset_manifest.json', manifest)
    files = auxiliary(index, base_results, read('nano_shards.json'))
    family = fit_family(entries, workers)
    write(WORK / 'prepared_entries.json', dict(shards=entries, files=files,
        records={s: b['records'] for s, b in manifest['splits'].items()}))
    outputs = [NEW / 'dataset_manifest.json', NEW / 'immune_config.json', WORK / 'prepared_entries.json',
        WORK / 'family_labels/family_spec.json', WORK / 'family_labels/audit.json', WORK / 'auxiliary.json']
    outputs += [Path(s['path']) for s in files.values()]
    receipt('materialization.json', [WORK / 'policy.json', WORK / 'nano.json', WORK / 'base.json'], outputs,
        records={s: b['records'] for s, b in manifest['splits'].items()}, family_classes=len(family['classes']))
    emit('materialized', records=read('prepared_entries.json')['records'])


def replay_base(result):
    """Independently pair original retained row bytes with each new byte offset."""
    init_nb()
    removed = {}
    with gzip.open(result['ledger'], 'rt') as handle:
        for line in handle:
            item = json.loads(line); removed[item['parent_offset']] = item
    spec = result['index']; offsets = np.load(spec['index'], mmap_mode='r')
    kept = position = original_position = n = 0
    examples, projected = [], set()
    h = hashlib.sha256()
    with open(result['parent_path'], 'rb') as parent, open(spec['path'], 'rb') as child:
        for raw in parent:
            row = orjson.loads(raw); flags = nb_reasons(row)
            if original_position in removed:
                assert flags and removed[original_position]['raw_sha256'] == hashlib.sha256(raw).hexdigest()
            else:
                assert not flags
                assert position == int(offsets[kept])
                actual = child.readline(); assert actual == raw
                h.update(actual); position += len(actual); kept += 1
                for sequence, key, core, role in observed_ab(row):
                    projected.add((sequence, key, core, role, spec['split']))
                if kept in (1, max(1, spec['records'] // 2), spec['records']):
                    examples.append(row)
            original_position += len(raw); n += 1
        assert not child.read(1)
    assert n == result['parent_records'] and kept == spec['records']
    assert len(removed) == result['removed'] and h.hexdigest() == spec['sha256']
    expected_projection = set(pd.read_parquet(result['projection']).itertuples(index=False, name=None))
    assert projected == expected_projection
    return dict(rows=kept, removed=len(removed), examples=examples)


ORIGINALS = {}


def init_originals():
    global ORIGINALS
    ORIGINALS = {}
    for kind, directory in [('VHH', VHH), ('VNAR', VNAR)]:
        source = json.loads((directory / 'candidate_exports.json').read_text())['dataset']
        frame = pd.read_parquet(source['path'], columns=['candidate_id', 'cleaned_seq', *REGIONS])
        ORIGINALS[kind] = (source['path'], {key: frame[key].tolist() for key in frame.columns})


def replay_nano(spec):
    kind = 'VHH' if spec['source'] == 'vhh_repertoire' else 'VNAR'
    source_path, columns = ORIGINALS[kind]
    offsets = np.load(spec['index'], mmap_mode='r')
    keys, examples = [], []
    position = residues = 0
    with open(spec['path'], 'rb') as handle:
        for n, raw in enumerate(handle):
            assert position == int(offsets[n]); position += len(raw)
            row = orjson.loads(raw)
            meta = row['metadata']; i = meta['candidate_row']
            assert meta['candidate_path'] == source_path and meta['receptor_type'] == kind
            assert meta['relation_supervised'] is False and not row.get('labels')
            assert row['chain_roles'] == ['nanobody_vhh' if kind == 'VHH' else 'nanobody_vnar']
            assert row['chains'] == [columns['cleaned_seq'][i]]
            assert meta['candidate_id'] == str(columns['candidate_id'][i])
            assert row['regions']['0'] == {r: columns[r][i] for r in REGIONS}
            assert ''.join(row['regions']['0'][r] for r in REGIONS) == row['chains'][0]
            assert row['split'] == spec['split'] and row['weight'] == 1.0
            assert len(row['chains'][0]) < 167 and set(row['chains'][0]) <= AA
            key = kind.lower() + ':' + str(columns['candidate_id'][i])
            assert row['identifiers']['candidate_key'] == key
            keys.append(key); residues += len(row['chains'][0])
            if n in (0, spec['records'] // 2, spec['records'] - 1):
                examples.append(row)
    assert len(keys) == spec['records'] and sum(spec['observed_residues'].values()) == residues
    return dict(keys=keys, examples=examples, rows=len(keys))


def accept_reader(examples, family):
    import torch
    from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
    from dllm.pipelines.immune_llada.fixed_chain.v9_bert import V9Collator, corrupt
    from scripts.research.immune_v10_data import V10DataCollator
    torch.set_num_threads(2)
    config = FixedChainConfig(**json.loads((NEW / 'immune_config.json').read_text()))
    collator = V10DataCollator(config, family_spec=family)
    legacy = [row for row in examples if 'nanobody_vnar' not in row['chain_roles']][:16]
    old, new = V9Collator(config, family_spec=family)(legacy), collator(legacy)
    assert old.keys() == new.keys() and all(torch.equal(old[k], new[k]) for k in old)
    types, negatives, maximum = Counter(), 0, 0
    for start in range(0, len(examples), 8):
        rows = examples[start:start + 8]; batch = collator(rows)
        noisy = corrupt(batch, collator.tokenizer, torch.Generator().manual_seed(20261105 + start))
        for i, row in enumerate(rows):
            kind = row.get('metadata', {}).get('receptor_type', 'base')
            types[kind] += 1
            if kind in ('VHH', 'VNAR'):
                assert int(batch['residue_mask'][i].sum()) == len(row['chains'][0])
                assert int(batch['terminal_mask'][i].sum()) == 1
                assert not batch['explicit_relation_mask'][i].any()
                assert int(batch['family_labels'][i, 0]) == collator.class_ids['unknown']
            if row.get('labels', {}).get('relation') == 'nonbinding':
                assert not (noisy['labels'][i].ne(-100) & ~batch['explicit_relation_mask'][i]).any()
                negatives += 1
        maximum = max(maximum, int(batch['attention_mask'].sum(1).max()))
    assert types['VHH'] and types['VNAR']
    return dict(sampled_records=len(examples), by_type=dict(types), max_tokens=maximum,
        legacy_tensors_identical=True, added_domains_all_residues_observed=True,
        checked_negative_relation_only=negatives)


def verify(workers):
    stop_check()
    if done('qualification.json'):
        return
    assert done('materialization.json')
    phases = ['nano_benchmark_and_base_valid_H3', 'proposed_valid_vs_base_train_H3',
              'added_train_vs_added_valid_H3', 'joint_guard_full95', 'joint_internal_full95']
    for name in phases:
        assert done(name + '.json')
    examples, base_checked = [], Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(replay_base, result) for result in read('base_shards.json')]
        for n, future in enumerate(as_completed(futures), 1):
            result = future.result(); examples += result['examples']
            base_checked.update(rows=result['rows'], removed=result['removed'])
            if n % 20 == 0 or n == len(futures):
                emit('verify_base', completed=n, total=len(futures))
    expected = pd.read_parquet(WORK / 'nano_final.parquet')
    actual_ids = set()
    with ProcessPoolExecutor(max_workers=min(workers, 4), initializer=init_originals) as pool:
        futures = [pool.submit(replay_nano, spec) for spec in read('nano_shards.json')]
        for n, future in enumerate(as_completed(futures), 1):
            result = future.result(); examples += result['examples']
            ids = set(result['keys'])
            assert len(ids) == result['rows'] and not actual_ids & ids
            actual_ids.update(ids)
            if n % 10 == 0 or n == len(futures):
                emit('verify_nano', completed=n, total=len(futures))
    assert actual_ids == set(expected.record_id)
    sequences = (WORK / 'joint_guard_full95.txt').read_text().splitlines()
    mapping = np.load(WORK / 'joint_guard_full95_mapping.npy')
    refs = set(read('joint_full95_references.json'))
    protected_groups = {int(mapping[i]) for i, s in enumerate(sequences) if s in refs}
    lookup = dict(zip(sequences, mapping))
    assert all(int(lookup[s]) not in protected_groups for s in expected.cleaned_seq)
    assert expected.joint_full95_cluster.is_unique and expected.sequence_key.is_unique
    for name, group in [('nano_benchmark_and_base_valid_H3', expected),
                        ('proposed_valid_vs_base_train_H3', expected[expected.split.eq('valid')]),
                        ('added_train_vs_added_valid_H3', expected[expected.split.eq('train')])]:
        queries = (WORK / (name + '_queries.txt')).read_text().splitlines()
        flags = np.fromfile(WORK / (name + '_flags.u8'), dtype=np.uint8)
        hits = {q for q, flag in zip(queries, flags) if flag}
        assert not set(group.H3) & hits
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein
    projection = pd.read_parquet(WORK / 'base_antibody_projection.parquet', columns=['H3'])
    reference_h3 = sorted({s for s in projection.H3 if 3 <= len(s) <= 80 and set(s) <= AA}
                          | set(expected.loc[expected.split.eq('train'), 'H3']))
    valid_h3 = sorted(set(expected.loc[expected.split.eq('valid'), 'H3']))
    sample_ids = np.unique(np.linspace(0, len(valid_h3) - 1, min(1024, len(valid_h3)), dtype=int))
    sampled = [valid_h3[i] for i in sample_ids]
    ref_lengths = np.array([len(s) for s in reference_h3], dtype=np.int16)
    cutoff = max(map(len, reference_h3 + sampled)) // 5
    for start in range(0, len(sampled), 16):
        block = sampled[start:start + 16]
        distances = process.cdist(block, reference_h3, scorer=Levenshtein.distance,
            score_cutoff=cutoff, dtype=np.uint8, workers=workers)
        thresholds = np.maximum(np.array([len(s) for s in block])[:, None], ref_lengths[None, :]) // 5
        assert not np.any(distances <= thresholds)
        if start % 128 == 0:
            emit('verify_independent_H3', checked=min(start + 16, len(sampled)), total=len(sampled))
    files = read('prepared_entries.json')['files']
    init_nb()
    for spec in files.values():
        if not spec['path'].endswith('.jsonl'):
            continue
        with open(spec['path'], 'rb') as handle:
            for raw in handle:
                sample = orjson.loads(raw); row = sample['record']
                assert not nb_reasons(row)
                origin = sample.get('origin')
                if origin and Path(origin['path']).is_relative_to(NEW):
                    with open(origin['path'], 'rb') as source:
                        source.seek(origin['offset']); actual = orjson.loads(source.readline())
                    assert {k: v for k, v in actual.items() if k != 'metadata'} == {
                        k: v for k, v in row.items() if k != 'metadata'}
    family = json.loads((WORK / 'family_labels/family_spec.json').read_text())
    reader = accept_reader(examples, family)
    verify_files(read('original_binding_controls.json'))
    assert done('policy.json')
    manifest_digest = sha(NEW / 'dataset_manifest.json')
    value = dict(status='passed', timestamp=stamp(), dataset_manifest_sha256=manifest_digest,
        records=read('prepared_entries.json')['records'], base_rows_independently_replayed=base_checked['rows'],
        base_removed_rows_independently_replayed=base_checked['removed'],
        added_rows_replayed_against_original_candidates=len(actual_ids),
        all_new_H3_guard_decisions_replayed=True, independent_validation_H3_samples=len(sampled),
        independent_H3_references=len(reference_h3), joint_full95_protected_clusters=len(protected_groups),
        reader=reader, train_only_family_classes=len(family['classes']),
        original_bindings_unchanged=True, training_started=False,
        scope='Exact byte inheritance and NbBench val/test exclusion in base; qualified added source/region replay and added-versus-base/new-validation H3/full95 isolation. Legacy internal near-isolation is inherited, not newly certified.')
    write(NEW / 'verification.json', value)
    receipt('qualification.json', [WORK / 'policy.json', WORK / 'materialization.json'],
        [NEW / 'verification.json'], **{k: v for k, v in value.items() if k not in ('status', 'timestamp')})
    emit('qualified', records=value['records'], added=len(actual_ids))


def publish():
    stop_check()
    assert done('qualification.json')
    from scripts.research.immune_v10_data import BINDING_KIND, READER, verify_release
    data = read('prepared_entries.json')
    manifest_sha = sha(NEW / 'dataset_manifest.json')
    family = WORK / 'family_labels/family_spec.json'
    binding = dict(schema=BINDING_KIND, data_dir=str(NEW), manifest=str(NEW / 'dataset_manifest.json'),
        manifest_sha256=manifest_sha, records=data['records'], shards=data['shards'],
        required_collator=READER, adapter_sha256=sha(ROOT / 'scripts/research/immune_v10_data.py'),
        model=json.loads((NEW / 'immune_config.json').read_text()),
        scope='Dataset V10; independent of the existing model architecture V10')
    write(WORK / 'data/binding.json', binding)
    index = dict(schema='immune.bert_mlm.index.v1', binding_kind=BINDING_KIND,
        dataset_version=NEW.name, release_label='V10', revision='nbheldout_20261106',
        data_dir=str(NEW), manifest=str(NEW / 'dataset_manifest.json'), manifest_sha256=manifest_sha,
        binding=str(WORK / 'data/binding.json'), binding_sha256=sha(WORK / 'data/binding.json'),
        shards=data['shards'], files=data['files'], records=data['records'],
        mix_policy=str(WORK / 'policy.json'), mix_policy_sha256=sha(WORK / 'policy.json'),
        verification=str(NEW / 'verification.json'), verification_sha256=sha(NEW / 'verification.json'),
        family_spec=str(family), family_spec_sha256=sha(family),
        parent_index=read('policy.json')['parent_index'], required_collator=READER)
    path = WORK / 'data/index.json'; write(path, index)
    gate = verify_release(path)
    from scripts.research.bert_mlm_data import IndexedPreparedDataset
    for split in ('train', 'valid'):
        dataset = IndexedPreparedDataset(path, split=split)
        assert len(dataset) == data['records'][split]
        for i in (0, len(dataset) // 2, len(dataset) - 1):
            assert dataset[i].split == split
    code = WORK / 'code_snapshot'; code.mkdir(exist_ok=True)
    snapshots = {}
    for source, expected in read('policy.json')['inputs'].items():
        source = Path(source)
        if source.suffix not in ('.py', '.cpp'):
            continue
        target = code / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
        assert sha(target) == expected
        snapshots[str(target)] = expected
    verify_files(read('original_binding_controls.json'))
    result = dict(status='passed', timestamp=stamp(), release_label='V10', revision=index['revision'],
        dataset=str(NEW), index=str(path), index_sha256=sha(path), manifest_sha256=manifest_sha,
        family_spec=str(family), family_spec_sha256=sha(family), records=data['records'],
        base=read('base.json')['records'], base_removed=read('base.json')['removed'],
        added=read('nano.json')['by_type_split'], candidate_filters=read('nano.json')['removed'],
        verification=str(NEW / 'verification.json'), verification_sha256=sha(NEW / 'verification.json'),
        data_gate=gate, source_snapshots=snapshots, training_started=False,
        original_training_bindings_unchanged=True, required_collator=READER)
    write(WORK / 'release_receipt.json', result)
    write(WORK / 'candidate_release.json', dict(**result,
        release_receipt=str(WORK / 'release_receipt.json'), release_receipt_sha256=sha(WORK / 'release_receipt.json')))
    emit('candidate_ready', records=data['records'], added=result['added'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'base', 'nano', 'materialize', 'verify', 'publish', 'run'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    lock = (WORK / '.build.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stages = ('freeze', 'base', 'nano', 'materialize', 'verify', 'publish') if args.stage == 'run' else (args.stage,)
    for stage in stages:
        if stage in ('base', 'nano', 'materialize', 'verify'):
            globals()[stage](args.workers)
        else:
            globals()[stage]()


if __name__ == '__main__':
    main()
