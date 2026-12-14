"""Audit source V calls and freeze a train-only vocabulary without changing V8.

Activate pllm; run USE_TF=0 python -B THIS_FILE --output ABS_DIRECTORY.
Writes family_spec.json and audit.json; existing outputs are never overwritten.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dllm.pipelines.immune_llada.fixed_chain.v_family import family_targets, SCHEMA


def scan(job):
    path, split = job
    try:
        from orjson import loads
    except ImportError:
        loads = json.loads
    counts, reasons = Counter(), Counter()
    records = 0
    with open(path, 'rb') as stream:
        for line in stream:
            record = loads(line)
            labels, rejected = family_targets(record)
            counts.update(label for label in labels if label is not None)
            reasons.update(rejected)
            records += 1
    return split, records, counts, reasons


def build(data, output, workers):
    output.mkdir(parents=True, exist_ok=False)
    manifest = data / 'dataset_manifest.json'
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    release = json.loads(manifest.read_text())
    jobs = [(str(data / s['path']), split) for split, block in release['splits'].items()
            for s in block['shards']]
    counts = {s: Counter() for s in ('train', 'valid')}
    reasons = {s: Counter() for s in counts}
    records = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (split, n, c, r) in enumerate(pool.map(scan, jobs), 1):
            counts[split].update(c); reasons[split].update(r); records[split] += n
            if i % 20 == 0:
                print(json.dumps(dict(shards=i, total=len(jobs))), flush=True)
    spec = dict(schema=SCHEMA, classes=sorted(set(counts['train']) | {'unknown'}), loss_weight=.1,
                fit_split='train', fit_manifest_sha256=digest)
    audit = dict(records=dict(records), class_counts=counts, exclusion_counts=reasons,
                 unseen_valid_classes=sorted(set(counts['valid']) - set(counts['train'])),
                 scope='All observed receptor chains including nonbinding; missing/filtered annotations are unknown; absent or fully synthetic chains ignored',
                 dataset_manifest_sha256=digest)
    for name, value in [('family_spec.json', spec), ('audit.json', audit)]:
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(classes=len(spec['classes']), eligible_chains={s: sum(c.values()) for s,c in counts.items()},
                          unseen_valid_classes=audit['unseen_valid_classes'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/prepared/immune_v8_four_relations_20261026_r2')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    build(args.data.resolve(), args.output.resolve(), args.workers)
