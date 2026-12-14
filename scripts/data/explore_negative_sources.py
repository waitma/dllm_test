"""Inventory immune recognition sources and preserve evidence categories.

Activate pllm; run USE_TF=0 python -B -m scripts.data.explore_negative_sources.
Counts are source rows, not additive unique training interactions. No sequences
are designed, altered, or scored for enhanced biological properties.
"""
import csv
import io
import json
from collections import Counter
from pathlib import Path
import zipfile

from scripts.data.rebuild_v7_from_v5 import sha, write

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'output/negative_data_exploration_20261026'
RAW = ROOT / 'data/negative_expansion_20261026/raw'


def csv_rows(path):
    """Read one CSV or one CSV member without extracting untrusted archives."""
    path = Path(path)
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith('.csv') and not n.startswith('__MACOSX')]
            if len(names) != 1:
                raise ValueError('Expected exactly one CSV member')
            with archive.open(names[0]) as raw:
                yield from csv.DictReader(io.TextIOWrapper(raw))
    else:
        with path.open(newline='') as stream:
            yield from csv.DictReader(stream)


def inventory():
    paths = sorted(p for p in RAW.rglob('*') if p.suffix in ('.csv', '.zip'))
    for name in ('avida_hil6', 'avida_htnfa'):
        paths.extend((ROOT / 'data/nanobody_raw' / name).glob('AVIDa-*.csv'))
    paths.append(ROOT / 'data/ppi_task_raw/raw/tdc_tcr_epitope/tdc_weber_tcr_epitope.csv')
    for target in ('hIL6', 'hTNFa'):
        paths.extend((ROOT / 'data/nanobody_raw/nbbench/hf_data' / target).glob('*.csv'))
    results = []
    for path in paths:
        labels, groups, fields = Counter(), Counter(), []
        for row in csv_rows(path):
            if not fields:
                fields = list(row)
            label = row.get('binder', row.get('label', 'unlabelled'))
            labels[label] += 1
            for key in ('dataset', 'dataset.tag', 'origin'):
                if key in row:
                    groups[key + ':' + str(row[key])] += 1
        if not labels:
            continue
        results.append(dict(path=str(path), sha256=sha(path), records=sum(labels.values()),
                            labels=dict(labels), columns=fields, provenance_groups=dict(groups)))
    write(WORK / 'source_inventory.json', dict(status='complete', files=results,
        caveat='Overlapping aggregates and hierarchy levels; row counts must not be added as independent data'))
    print(json.dumps(dict(status='complete', files=len(results), output=str(WORK / 'source_inventory.json'))))


if __name__ == '__main__':
    inventory()
