"""Verify completed TCR paper outputs before publication.

Activate pllm/protenix_abtcr; python -B SCRIPT --run ABS. Compares all 4,080
author clustering operating points, including the 50 original noise splits.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from downstream.benchmark.tcr_paper.protocols import TARGETS, SHOTS, sha, write_json


def verify(run):
    data = json.loads((run / 'data/sceptr/manifest.json').read_text())
    episodes = json.loads((run / 'data/sceptr/episodes.json').read_text())
    universe = pd.read_csv(run / 'data/sceptr/universe.csv')
    results = {}
    author_file = run / 'results/tcrvalid/tcrvalid/all_scores.csv'
    if author_file.exists():
        local = pd.read_csv(author_file)
        deltas, discrepancies = [], []
        author = ROOT / 'downstream/benchmark/baselines/TCR-VALID/comparitor_tooling/Spikein_scores'
        for (ref, spike, epsilon), group in local.groupby(['reference', 'spike_x', 'epsilon']):
            path = author / f'tcrvalidreference_{ref}/Spikein{spike}eps_{epsilon:.2f}.csv'
            expected = pd.read_csv(path)
            for row in group.itertuples(index=False):
                selected = expected[(expected.fold == row.fold) & (expected.minsize == row.minsize)]
                if len(selected) != 1:
                    raise ValueError('Missing/ambiguous author operating point: ' + str(row))
                paper = selected.iloc[0]
                for metric in ('well_clustered', 'well_clustered_total'):
                    actual, wanted = getattr(row, metric), paper[metric]
                    if pd.isna(actual) and pd.isna(wanted):
                        continue
                    if not np.isfinite(actual) or not np.isfinite(wanted):
                        raise ValueError('Undefined metric differs from author')
                    delta = abs(actual - wanted)
                    deltas.append(delta)
                    if delta > 1e-6:
                        discrepancies.append({'reference': ref, 'spike_x': spike, 'fold': row.fold,
                            'epsilon': epsilon, 'minsize': row.minsize, 'metric': metric,
                            'local': actual, 'author': wanted, 'absolute_delta_pp': delta})
        if len(local) != 4080:
            raise ValueError('Full author calibration is incomplete')
        pd.DataFrame(discrepancies).to_csv(run / 'results/tcrvalid/tcrvalid/author_discrepancies.csv', index=False)
        results['tcrvalid_full_author_calibration'] = {
            'status': 'exact_match' if not discrepancies else 'audited_with_discrepancies',
            'operating_points': len(local), 'splits': 102,
            'discrepant_metrics_above_1e6': len(discrepancies),
            'maximum_absolute_percentage_point_delta': max(deltas),
            'primary_minsize3_max_delta_pp': max([r['absolute_delta_pp'] for r in discrepancies if r['minsize'] == 3] or [0]),
            'CSI_max_delta_pp': max([r['absolute_delta_pp'] for r in discrepancies if r['metric'] == 'well_clustered_total'] or [0]),
            'interpretation': 'No exact full-reproduction claim if discrepancies remain; released author curves kept as a separate source',
            'scope': 'both references, 0-5x noise, every fold/epsilon, min sizes 2 and 3',
            'scores_sha256': sha(author_file)}
        write_json(run / 'results/tcrvalid/tcrvalid/full_calibration.json', results['tcrvalid_full_author_calibration'])
    paper = pd.read_csv(ROOT / 'downstream/benchmark/outputs/external/paper_reported_baselines.csv')
    aliases = {'sceptr': 'SCEPTR', 'levenshtein': 'CDR3-Levenshtein', 'tcrdist': 'TCRdist'}
    abbreviations = dict(zip(TARGETS, ('GIL', 'NLV', 'SPR', 'TFE', 'TTD', 'YLQ')))
    for folder in sorted((run / 'results').glob('*/sceptr')):
        path = folder / 'metrics.json'
        if not path.exists():
            continue
        meta = json.loads(path.read_text())
        if meta['status'] != 'success' or meta['episode_sha256'] != sha(run / 'data/sceptr/episodes.json'):
            raise ValueError('Incorrect shared episode identity')
        for filename, key in [('query_scores.npy', 'query_scores_sha256'),
                              ('episode_auroc.csv', 'episode_auroc_sha256'),
                              ('distance_manifest.json', 'distance_manifest_sha256')]:
            if sha(folder / filename) != meta[key]:
                raise ValueError('Changed SCEPTR artifact: ' + str(folder / filename))
        table = pd.read_csv(folder / 'episode_auroc.csv')
        if len(table) != 6950 or len(episodes) != len(table):
            raise ValueError('Missing author episodes')
        per_target = table.groupby(['target', 'shot']).auroc.mean()
        macro = per_target.groupby('shot').mean()
        if set(macro.index) != set(SHOTS) or any(abs(meta['auroc_by_shot'][str(k)] - macro[k]) > 1e-12 for k in SHOTS):
            raise ValueError('Incorrect macro aggregation')
        check = {'status': 'passed', 'episodes': len(table), 'metrics_sha256': sha(path)}
        if folder.parent.name in aliases:
            reference = paper[(paper.task == 'sceptr_six_pmhc_k200') &
                             (paper.method == aliases[folder.parent.name])]
            target_deltas = {}
            for target, short in abbreviations.items():
                selected = reference[reference['split'] == short]
                if len(selected) == 1:
                    target_deltas[target] = float(per_target.loc[target, 200] - selected.iloc[0].value)
            check['paper_printed_k200_target_deltas'] = target_deltas
            check['printed_rounding_tolerance'] = 0.0005
            check['paper_rounding_match'] = bool(target_deltas) and max(map(abs, target_deltas.values())) <= 0.0005
        results[folder.parent.name + '_sceptr'] = check
    for folder in sorted((run / 'results').glob('*/tcrvalid')):
        path = folder / 'manifest.json'
        if not path.exists():
            continue
        meta = json.loads(path.read_text())
        if meta['status'] != 'success' or meta['splits_complete'] != 102 or sha(folder / 'all_scores.csv') != meta['scores_sha256']:
            raise ValueError('Incomplete/changed clustering output')
        results[folder.parent.name + '_tcrvalid'] = {'status': 'passed', 'manifest_sha256': sha(path), 'splits': 102}
    write_json(run / 'verification.json', {'status': 'passed', 'checks': results,
        'sceptr_records': len(universe), 'sceptr_data_manifest_sha256': sha(run / 'data/sceptr/manifest.json'),
        'duplicate_policy': 'original author row-level exclusion, no extra clone deduplication',
        'verified_utc': datetime.now(timezone.utc).isoformat()})
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    verify(parser.parse_args().run.resolve())
