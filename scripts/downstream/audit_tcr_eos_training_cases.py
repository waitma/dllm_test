"""Audit indexed training beta lengths and held20 case conditions, read only.

Activate conda pllm; python -B THIS_FILE --run ABSOLUTE_RUN --output ABSOLUTE_JSON.
Streams only training shards with beta supervision; honors their frozen offsets.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
try:
    from orjson import loads
except ImportError:
    loads = json.loads


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    provenance = json.loads((args.run/'checkpoint/run_provenance.json').read_text())
    index_path = Path(provenance['data_index'])
    assert hashlib.sha256(index_path.read_bytes()).hexdigest() == provenance['data_index_sha256']
    index = json.loads(index_path.read_text())
    plan = json.loads((args.run/'plan.json').read_text())
    entries = {k:v for k,v in json.loads(Path(plan['tcr']['data']).read_text()).items()
               if v['category'] == 'held20'}
    epitopes = {e['epitope'] for e in entries.values()}
    sources, cases = defaultdict(Counter), defaultdict(Counter)
    length_hist = defaultdict(Counter)
    samples, verified = {}, []
    for shard in index['shards']:
        if shard['split'] != 'train' or not shard.get('observed_residues', {}).get('tcr_beta'):
            continue
        offsets_path = Path(shard['index'])
        assert hashlib.sha256(offsets_path.read_bytes()).hexdigest() == shard['index_sha256']
        offsets = set(map(int, np.load(offsets_path)))
        before = Path(shard['path']).stat()
        digest = hashlib.sha256(); position = selected = 0
        with open(shard['path'], 'rb') as stream:
            for line in stream:
                digest.update(line)
                keep = position in offsets
                position += len(line)
                if not keep:
                    continue
                selected += 1
                row = loads(line)
                roles, chains = row['chain_roles'], row['chains']
                if 'tcr_beta' not in roles:
                    continue
                i = roles.index('tcr_beta'); seq = chains[i]
                metadata = row.get('chain_metadata', {}).get(str(i), {})
                synthetic = metadata.get('synthetic_residue_mask', [0]*len(seq))
                assert len(synthetic) == len(seq)
                observed = len(seq)-sum(synthetic)
                if not observed:
                    continue
                source = sources[shard['source']]
                source['observed_beta_records'] += 1
                source['length_under_60'] += len(seq) < 60
                source['fully_observed'] += not any(synthetic)
                length_hist[shard['source']][len(seq)] += 1
                for pos in (28,29,47):
                    source[f'pos{pos}_observed_aa'] += len(seq)>=pos and not synthetic[pos-1]
                    source[f'pos{pos}_synthetic'] += len(seq)>=pos and bool(synthetic[pos-1])
                    source[f'pos{pos}_eos'] += len(seq)==pos-1
                peptide = next((chains[j] for j,r in enumerate(roles) if r=='peptide'), None)
                if peptide not in epitopes:
                    continue
                case = cases[peptide]
                case['rows'] += 1
                case[f'beta_length:{len(seq)}'] += 1
                case['fully_observed_beta'] += not any(synthetic)
                case['partial_beta'] += any(synthetic)
                case[f'relation:{row.get("labels",{}).get("relation")}'] += 1
                mhc = [chains[j] for j,r in enumerate(roles) if r=='mhc']
                case['mhc_present'] += bool(mhc)
                case['mhc34_present'] += any(len(s)==34 for s in mhc)
                case['mhc_long_present'] += any(len(s)>100 for s in mhc)
                case['alpha_present'] += 'tcr_alpha' in roles
                for pos in (28,29,47):
                    case[f'pos{pos}_observed_aa'] += len(seq)>=pos and not synthetic[pos-1]
                    case[f'pos{pos}_synthetic'] += len(seq)>=pos and bool(synthetic[pos-1])
                    case[f'pos{pos}_eos'] += len(seq)==pos-1
                sample_key = peptide+('::full' if not any(synthetic) else '::partial')
                if sample_key not in samples:
                    samples[sample_key] = dict(path=shard['path'], offset=position-len(line), record=row)
        assert digest.hexdigest() == shard['sha256'] and selected == shard['records']
        after = Path(shard['path']).stat()
        assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        verified.append(dict(path=shard['path'],sha256=digest.hexdigest(),selected=selected))
        print(shard['source'],selected,flush=True)
    report = dict(index=str(index_path), index_sha256=provenance['data_index_sha256'],
                  shards_verified=verified, sources=dict(sources), beta_length_by_source=dict(length_hist),
                  cases=dict(cases), representative_records=samples,
                  scope='Exact peptide match, not necessarily matched MHC; counts are training rows, not unique receptors.')
    with args.output.open('x') as stream:
        json.dump(report,stream,indent=2)


if __name__ == '__main__':
    main()
