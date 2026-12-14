"""Read-only exact-pair feasibility audit; does not publish training records.

Activate pllm, then run this file by absolute path. Output is written under
/project_c20250601/251105016/project/dllm_test/output/tcrdiff_pretrain_v8_audit_20261028.
Counts use anchor-free CDR3 pairs; no homology or complete admission claim.
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
INDEX = ROOT / 'output/bert_unbinding_v8_four_relations_from287000_20261026_r2/data/index.json'
RAW = ROOT / 'downstream/benchmark/baselines/TCRDiff/data/tcr/train_tcrs.csv'
OUT = ROOT / 'output/tcrdiff_pretrain_v8_audit_20261028'
AA = set('ACDEFGHIKLMNPQRSTVWY')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def core(s):
    s = s.strip().upper()
    if len(s) >= 5:
        s = s[1:] if s.startswith('C') else s
        s = s[:-1] if s.endswith(('F', 'W')) else s
    return s


def main():
    counts = Counter()
    pairs = set()
    with RAW.open() as f:
        for row in csv.DictReader(f):
            counts['raw_rows'] += 1
            seqs = [row[k].strip().upper() for k in ('cdr1a','cdr2a','cdr3a','cdr1b','cdr2b','cdr3b')]
            if not all(s and set(s) <= AA for s in seqs):
                counts['invalid_or_missing_six_cdr_rows'] += 1
                continue
            pair = core(row['cdr3a']) + '|' + core(row['cdr3b'])
            pairs.add(pair)
    counts['unique_cdr3_pairs_with_six_valid_cdrs'] = len(pairs)
    print('raw complete', dict(counts), flush=True)
    banks_path = ROOT / 'output/v7_from_v5_scaffold_20261015/test_scope_v2/banks.json'
    banks = json.loads(banks_path.read_text())
    protected = set().union(*(set(b.get('ab', [])) for b in banks.values()))
    protected_hits = pairs & protected
    hits = {'train': set(), 'valid': set()}
    by_source = {}
    index = json.loads(INDEX.read_text())
    for shard in index['shards']:
        if not (shard['source'].startswith('tcr') or shard['source'] in ('ots', 'trait')):
            continue
        matched = set()
        with open(shard['path'], 'rb') as f:
            for offset in np.load(shard['index']):
                f.seek(int(offset))
                row = json.loads(f.readline())
                cdrs = {}
                for i, role in enumerate(row['chain_roles']):
                    if role not in ('tcr_alpha', 'tcr_beta'):
                        continue
                    meta = row.get('chain_metadata', {}).get(str(i), {})
                    if meta.get('synthetic_residue_mask') and all(meta['synthetic_residue_mask']):
                        continue
                    seq = row.get('regions', {}).get(str(i), {}).get('CDR3', '')
                    if seq and set(seq) <= AA:
                        cdrs[role] = seq
                if len(cdrs) == 2:
                    pair = cdrs['tcr_alpha'] + '|' + cdrs['tcr_beta']
                    if pair in pairs:
                        matched.add(pair)
        hits[shard['split']].update(matched)
        key = shard['split'] + '/' + shard['source']
        by_source.setdefault(key, set()).update(matched)
        print(shard['split'], Path(shard['path']).name, len(matched), flush=True)
    counts['protected_test_exact_pair_hits'] = len(protected_hits)
    counts['existing_train_exact_pair_hits'] = len(hits['train'])
    counts['existing_valid_exact_pair_hits'] = len(hits['valid'])
    counts['candidate_pairs_after_exact_pair_exclusions'] = len(pairs - protected_hits - hits['train'] - hits['valid'])
    result = dict(status='feasibility_audit_only', counts=dict(counts),
                  index=str(INDEX), index_sha256=sha(INDEX), raw=str(RAW), raw_sha256=sha(RAW),
                  banks_sha256=sha(banks_path),
                  matched_pairs_by_source={k: len(v) for k,v in by_source.items()},
                  limitations=['Existing pair matching uses explicit canonical CDR3 regions only.',
                               'Scanned sources are ots, trait and tcr-prefixed sources; V8 expansion sources require a separate admission audit.',
                               'No cross-source CDR1/2 conflict resolution, slot/collator or family-label checks yet.',
                               'No single-chain or homology protection applied; candidate count is not admitted count.',
                               'Raw validation and test splits are not added to training.'])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
