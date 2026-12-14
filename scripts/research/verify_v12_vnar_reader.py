"""Check every native VNAR row against V12 without starting training.

Activate pllm; USE_TF=0 python -B -m scripts.research.verify_v12_vnar_reader --output ABS_REPORT
Checks empty/nonempty IMGT CDR2 bins, exact residue preservation and CDR1/3-only spans.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator
from dllm.pipelines.immune_llada.release_versions import DATA_INDEX
from scripts.research.bert_mlm_data import sha, write_json


def verify_vnar_reader(index_path, config):
    """Full semantic check of the native VNAR population, rather than a source prefix."""
    index_path = Path(index_path)
    index = json.loads(index_path.read_text())
    collator = V12Collator(config)
    counts, sources = Counter(), Counter()
    required_indices = {'train': [], 'valid': []}
    offsets = {'train': 0, 'valid': 0}
    for shard in index['shards']:
        split = shard['split']
        if shard['source'] == 'vnar_repertoire':
            rows = 0
            with Path(shard['path']).open() as handle:
                for i, line in enumerate(handle):
                    record = json.loads(line)
                    raw = collator.row(record)
                    if record['chain_roles'] != ['nanobody_vnar']:
                        raise ValueError('VNAR shard contains a different receptor identity')
                    expected = collator.tokenizer.encode_residues(record['chains'][0])
                    observed = [token for token, mask in zip(raw['input_ids'], raw['residue_mask']) if mask]
                    if observed != expected or set(raw['cdr_region_ids']) != {0, 1, 3}:
                        raise ValueError('VNAR residues or CDR1/3-only span coordinates changed')
                    regions = record['regions']['0']
                    if (raw['cdr_region_ids'].count(1) != len(regions['CDR1'])
                            or raw['cdr_region_ids'].count(3) != len(regions['CDR3'])):
                        raise ValueError('VNAR CDR1/3 offsets disagree with the original annotation')
                    kind = 'nonempty' if regions['CDR2'] else 'empty'
                    counts[split+'/'+kind] += 1
                    sources[record['source']+'/'+kind] += 1
                    if kind == 'nonempty':
                        required_indices[split].append(offsets[split]+i)
                    rows += 1
            if rows != shard['records']:
                raise ValueError('VNAR shard row count differs from the bound index')
        offsets[split] += shard['records']
    if not counts:
        raise ValueError('No native VNAR population was checked')
    return dict(status='passed', scope='all_native_VNAR_rows_train_and_valid',
                index_sha256=sha(index_path), records=sum(counts.values()), counts=dict(counts),
                sources=dict(sources), nonempty_CDR2_indices=required_indices,
                residues_preserved=True, span_regions=[1, 3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, default=DATA_INDEX)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.index.is_absolute() or not args.output.is_absolute():
        raise ValueError('Use absolute paths')
    index = json.loads(args.index.read_text())
    cfg = replace(FixedChainConfig(**json.loads((Path(index['data_dir'])/'immune_config.json').read_text())),
                  d_model=1280, n_layers=3, n_heads=20, mlp_hidden_size=3584)
    report = verify_vnar_reader(args.index, cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
