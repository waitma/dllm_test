"""Independently check new recognition rows against raw assays and train origins.

Activate pllm; called by scripts.data.build_negative_expansion before publication.
Reads actual source rows and compares chains, labels, partitions and provenance.
"""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


def selected_rows(requests, csv_format=False):
    """Stream only requested row numbers; never load a whole parent shard."""
    result = {}
    for filename, numbers in requests.items():
        with Path(filename).open() as stream:
            iterator = enumerate(csv.DictReader(stream), 2) if csv_format else enumerate(stream)
            for number, row in iterator:
                if number in numbers:
                    result[filename, number] = row if csv_format else json.loads(row)
        if any((filename, n) not in result for n in numbers):
            raise ValueError('Missing source provenance row')
    return result


def verify_additions(directory, parent, index):
    from scripts.data.build_negative_expansion import rows, positive_guard_key, swap_receptor
    from scripts.data.collect_negative_expansion import (
        ROOT, AA, TRUE, FALSE, cdr3_core, normalized_vhh, audit_keys, receptor_identity, interaction_identity, task_family)
    from scripts.data.export_v7_binding_design import reasons
    from scripts.data.rebuild_v7_from_v5 import sha
    manifest = json.loads((directory / 'dataset_manifest.json').read_text())
    additions = manifest['four_relation_expansion']['added_shards']
    records, requests, originals = [], defaultdict(set), defaultdict(set)
    for spec in additions:
        if sha(directory / spec['path']) != spec['sha256']:
            raise ValueError('New shard digest changed')
        batch = list(rows(directory / spec['path']))
        if len(batch) != spec['records']:
            raise ValueError('New shard row count changed')
        for r in batch:
            if r['split'] != spec['split']:
                raise ValueError('Row split differs from shard')
            m = r['metadata']
            if m['evidence_kind'] == 'inferred_mismatch':
                for name in ('context_origin', 'receptor_origin'):
                    origin = m[name]; originals[origin['path']].add(origin['row'])
            else:
                requests[m['source_file']].add(m['source_row'])
        records.extend(batch)
    sources, origins = selected_rows(requests, True), selected_rows(originals)
    held_vhh = set()
    for target in ('hIL6', 'hTNFa'):
        for split in ('val', 'test'):
            with (ROOT / 'data/nanobody_raw/nbbench/hf_data' / target / (split + '.csv')).open() as stream:
                for r in csv.DictReader(stream):
                    held_vhh.add(('nb', normalized_vhh(r['VHH_sequence']), r['Ag_sequence'].removesuffix('HHHHHH')))
    seen, split_ids, counts = set(), defaultdict(set), Counter()
    for row in records:
        meta, relation = row['metadata'], row['labels']['relation']
        key, _ = audit_keys(row)
        family = task_family(row)
        ident = interaction_identity(row)
        if ident in seen or any((ident, label) in parent['previous'] for label in ('binding', 'nonbinding')):
            raise ValueError('Repeated interaction')
        seen.add(ident); split_ids[receptor_identity(row)].add(row['split'])
        if relation == 'nonbinding' and positive_guard_key(row) in parent['positives']:
            raise ValueError('Known positive relabelled negative')
        if row['split'] == 'train' and receptor_identity(row) in parent['valid']:
            raise ValueError('Parent validation receptor in new training')
        if family == 'antigen_nb' and positive_guard_key(row) in held_vhh:
            raise ValueError('Source heldout VHH pair in training')
        if meta['evidence_kind'] == 'inferred_mismatch':
            a, b = (origins[meta[n]['path'], meta[n]['row']] for n in ('context_origin', 'receptor_origin'))
            if any(x['split'] != 'train' or x['labels']['relation'] != 'binding' for x in (a,b)):
                raise ValueError('Inferred pair did not originate from training positives')
            expected = swap_receptor(a, b, meta['context_origin'], meta['receptor_origin'])
            if expected != row:
                raise ValueError('Inferred pair changed original sequences or annotations')
            if key.get('cdr3b') and key.get('peptide'):
                expected_pair = key['cdr3b'] + '|' + key['peptide']
                if (row['identifiers'].get('epitope') != key['peptide'] or
                        row['identifiers'].get('pair_key') != expected_pair or
                        row['identifiers'].get('cdr3b_core|epitope') != expected_pair):
                    raise ValueError('Inferred interaction identifiers refer to an old pair')
            mhc = lambda r: tuple(s for role,s in zip(r['chain_roles'],r['chains']) if role == 'mhc')
            if mhc(a) != mhc(b) or mhc(a) != mhc(row) or row['split'] != 'train':
                raise ValueError('Inferred pMHC conditioning/split changed')
            if index['t4'].get(key.get('bp'), 0):
                raise ValueError('New protected beta-peptide pair')
        else:
            if reasons(key, index):
                raise ValueError('New source row overlaps active benchmark')
            raw = sources[meta['source_file'], meta['source_row']]
            if row['source'] == 'tenx_panel_expanded':
                value = raw[meta['assay_column']].strip().lower()
                if value not in TRUE | FALSE or (value in TRUE) != (relation == 'binding'):
                    raise ValueError('10x label differs from original explicit assay')
                observed = dict(p.strip().split(':',1) for p in raw['cell_clono_cdr3_aa'].split(';') if ':' in p)
                if (key['cdr3a'] != cdr3_core(observed['TRA'], has_anchors=True) or
                    key['cdr3b'] != cdr3_core(observed['TRB'], has_anchors=True) or
                    key['peptide'] != meta['assay_column'].split('_')[1]):
                    raise ValueError('10x observed pair/context changed')
            elif row['source'].startswith('avida_'):
                if (key['heavy'] not in raw['VHH_sequence'] or raw['Ag_label'] != meta['antigen_label'] or
                    (raw['label'] == '1') != (relation == 'binding')):
                    raise ValueError('VHH sequence/label not present in raw source')
                if row['split'] != 'train':
                    raise ValueError('Supplied VHH training split changed')
            elif row['source'] == 'tdc_weber_expanded':
                if ((raw['label'] == '1') != (relation == 'binding') or key['peptide'] != raw['epitope_aa'] or
                    key['cdr3b'] != cdr3_core(raw['tcr'], has_anchors=True)):
                    raise ValueError('Weber source relation changed')
            else:
                raise ValueError('Unknown source cannot pass independent audit')
        counts[family + '/' + relation + '/' + meta['evidence_kind']] += 1
    if any(len(splits) > 1 for splits in split_ids.values()):
        raise ValueError('New train/validation receptor overlap')
    return dict(independent_provenance_status='passed', independently_checked_records=len(records),
        by_family_label_evidence=dict(counts), original_assay_rows_checked=len(sources),
        original_train_positive_rows_checked=len(origins), source_heldout_pairs=len(held_vhh),
        original_source_files={path: sha(path) for path in requests},
        original_positive_files={path: sha(path) for path in originals})
