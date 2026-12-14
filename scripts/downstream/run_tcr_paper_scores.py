"""Score immutable TCR-VALID splits or shared SCEPTR episodes, with predictions.

Activate pllm/protenix_abtcr; python -B SCRIPT --run ABS --task tcrvalid|sceptr
--method NAME [--zero-only]. Features must be complete before scoring a model.
CPU distance/cluster computations retain per-row assignments and query scores.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
RESEARCH = ROOT / 'output/research/tcr_paper_alignment_20261029'
AUTHOR = ROOT / 'downstream/benchmark/baselines/TCR-VALID'
sys.path[:0] = [str(ROOT), str(RESEARCH / 'paperdeps')]

import numpy as np
import pandas as pd
from downstream.benchmark.tcr_paper.protocols import (
    TARGETS, SHOTS, sha, write_json, distance_tree, clusters_at_radius,
    clustering_scores, unlabelled_radius_grid, score_episode_distances,
)


def features(run, method, task):
    folder = run / 'features' / method / task
    meta = json.loads((folder / 'manifest.json').read_text())
    path = folder / 'vectors.npy'
    if sha(path) != meta['vectors_sha256']:
        raise ValueError('Feature cache changed')
    return np.load(path, mmap_mode='r'), meta


def cluster(run, method, zero_only=False):
    folder = run / 'results' / method / 'tcrvalid'
    folder.mkdir(parents=True, exist_ok=True)
    vectors, meta = features(run, method, 'tcrvalid')
    data = run / 'data/tcrvalid'
    manifest = json.loads((data / 'manifest.json').read_text())
    if meta['input_sha256'] != manifest['inputs_sha256']:
        raise ValueError('Features are not aligned to these splits')
    metric = 'manhattan' if method == 'tcrvalid' else 'euclidean'
    grids = {}
    for reference in ('tcrvalid', 'gliph'):
        spec = next(s for s in manifest['splits'] if s['reference'] == reference and s['spike_x'] == 0)
        rows = pd.read_parquet(spec['path'])
        grids[reference] = (manifest['paper_grid'] if method == 'tcrvalid' else
                            unlabelled_radius_grid(vectors[rows.vector_id], metric=metric).tolist())
    recipe = {'metric': metric, 'normalization': 'none', 'grids': grids,
              'grid_policy': 'author exact linspace' if method == 'tcrvalid' else
                  '20 logarithmic radii from unlabeled reference third-neighbor scale; fixed before spike-in scoring',
              'features': meta, 'scorer_sha256': sha(Path(__file__)),
              'protocols_sha256': sha(ROOT / 'downstream/benchmark/tcr_paper/protocols.py')}
    recipe_path = folder / 'recipe.json'
    if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError('Scoring recipe changed after outputs were created')
    write_json(recipe_path, recipe)
    completed = []
    for spec in manifest['splits']:
        if zero_only and spec['spike_x']:
            continue
        target = folder / 'splits' / spec['name']
        target.mkdir(parents=True, exist_ok=True)
        score_file = target / 'scores.csv'
        if score_file.exists():
            completed.append(pd.read_csv(score_file))
            continue
        if sha(spec['path']) != spec['sha256']:
            raise ValueError('Split data changed')
        rows = pd.read_parquet(spec['path'])
        tree = distance_tree(vectors[rows.vector_id], metric=metric)
        curves, assignments = [], []
        for epsilon in grids[spec['reference']]:
            for minimum in (2, 3):
                labels = clusters_at_radius(tree, epsilon, minimum)
                scores = clustering_scores(rows, labels)
                curves.append({**{k: spec[k] for k in ('reference', 'spike_x', 'fold')},
                               'epsilon': epsilon, 'epsilon_display': f'{epsilon:.2f}',
                               'minsize': minimum, **scores})
                if minimum == 3:
                    assignments.append(labels)
        np.savez_compressed(target / 'clusters.npz', labels=np.asarray(assignments, dtype=np.int32),
                            epsilon=np.asarray(grids[spec['reference']]), vector_id=rows.vector_id.to_numpy())
        table = pd.DataFrame(curves)
        table.to_csv(score_file, index=False)
        completed.append(table)
        write_json(target / 'verification.json', {'status': 'passed', 'rows': len(rows),
            'split_sha256': spec['sha256'], 'clusters_sha256': sha(target / 'clusters.npz'),
            'scores_sha256': sha(score_file), 'metric': metric,
            'equivalence': 'min_samples=2 DBSCAN connectivity; tested against sklearn',
            'scoring': '>90% pure clusters, original clono/sequence identity counting'})
        print(json.dumps({'method': method, 'split': spec['name'], 'rows': len(rows)}), flush=True)
        write_json(folder / 'progress.json', {'status': 'running', 'splits_complete': len(completed),
                                             'total_splits': 2 if zero_only else 102})
    all_scores = pd.concat(completed, ignore_index=True)
    all_scores.to_csv(folder / ('zero_scores.csv' if zero_only else 'all_scores.csv'), index=False)
    if not zero_only:
        summary = all_scores.groupby(['reference', 'spike_x', 'minsize', 'epsilon'], as_index=False).agg(
            precision_mean=('well_clustered', 'mean'), precision_sd=('well_clustered', 'std'),
            csi_mean=('well_clustered_total', 'mean'), csi_sd=('well_clustered_total', 'std'),
            folds=('fold', 'size'))
        summary.to_csv(folder / 'curve_summary.csv', index=False)
    calibration = None
    if method == 'tcrvalid':
        deltas = []
        for spec in manifest['splits']:
            if spec['spike_x'] != 0:
                continue
            local = all_scores[(all_scores.reference == spec['reference']) & (all_scores.spike_x == 0)]
            for row in local.itertuples(index=False):
                path = AUTHOR / f'comparitor_tooling/Spikein_scores/tcrvalidreference_{spec["reference"]}/Spikein0eps_{row.epsilon:.2f}.csv'
                paper = pd.read_csv(path)
                expected = paper[paper.minsize == row.minsize].iloc[0]
                deltas.append(max(abs(row.well_clustered - expected.well_clustered),
                                  abs(row.well_clustered_total - expected.well_clustered_total)))
        calibration = {'status': 'passed' if max(deltas) < 1e-5 else 'mismatch',
                       'checked_operating_points': len(deltas), 'maximum_absolute_percentage_point_delta': max(deltas),
                       'reference': 'original released per-epsilon author CSVs, both references, min sizes 2/3'}
        write_json(folder / 'calibration.json', calibration)
        if calibration['status'] != 'passed':
            raise ValueError('Author TCR-VALID calibration mismatch: ' + str(calibration))
    write_json(folder / ('zero_manifest.json' if zero_only else 'manifest.json'), {
        'status': 'success', 'splits_complete': len(completed), 'method': method,
        'recipe_sha256': sha(recipe_path), 'calibration': calibration,
        'scores_sha256': sha(folder / ('zero_scores.csv' if zero_only else 'all_scores.csv')),
        'completed_utc': datetime.now(timezone.utc).isoformat()})


def sceptr_distances(run, method, out):
    universe = pd.read_csv(run / 'data/sceptr/universe.csv')
    matrix_path = out / 'distances.npy'
    if matrix_path.exists() and (out / 'distance_manifest.json').exists():
        meta = json.loads((out / 'distance_manifest.json').read_text())
        if sha(matrix_path) != meta['sha256']:
            raise ValueError('Distance cache changed')
        return np.load(matrix_path, mmap_mode='r')
    if method in ('levenshtein', 'tcrdist'):
        from pyrepseq.metric.tcr_metric import Cdr3Levenshtein, Tcrdist
        model = Cdr3Levenshtein() if method == 'levenshtein' else Tcrdist()
        # Epitope/MHC/source fields are deliberately not passed to the metric.
        inputs = universe[['TRAV', 'TRAJ', 'CDR3A', 'TRBV', 'TRBJ', 'CDR3B']]
        value = model.calc_cdist_matrix(inputs, inputs)
        meta = {'model': model.name, 'distance': 'original pyrepseq metric', 'version': '1.4.3'}
    else:
        import torch
        torch.set_num_threads(4)
        vector, feature_meta = features(run, method, 'sceptr')
        # Match the author's raw-vector torch.cdist(p=2), not legacy cosine.
        value = torch.cdist(torch.from_numpy(np.array(vector)), torch.from_numpy(np.array(vector)), p=2).numpy()
        meta = {'model': method, 'distance': 'torch.cdist p=2; raw frozen vectors', 'features': feature_meta}
    if value.shape != (len(universe), len(universe)) or not np.isfinite(value).all():
        raise ValueError('Invalid distance matrix')
    np.save(matrix_path, np.asarray(value, dtype=np.float32))
    write_json(out / 'distance_manifest.json', {**meta, 'sha256': sha(matrix_path),
        'universe_sha256': sha(run / 'data/sceptr/universe.csv')})
    return np.load(matrix_path, mmap_mode='r')


def fewshot(run, method):
    out = run / 'results' / method / 'sceptr'
    out.mkdir(parents=True, exist_ok=True)
    universe = pd.read_csv(run / 'data/sceptr/universe.csv')
    labels = universe.Epitope.to_numpy()
    episode_file = run / 'data/sceptr/episodes.json'
    episodes = json.loads(episode_file.read_text())
    matrix = sceptr_distances(run, method, out)
    score_path = out / 'query_scores.npy'
    scores = np.lib.format.open_memmap(score_path, mode='w+', dtype=np.float32,
                                      shape=(len(episodes), len(universe)))
    rows = []
    for index, episode in enumerate(episodes):
        auc, query, predictions, _ = score_episode_distances(matrix[:, episode['support']], labels, episode)
        scores[index] = np.nan  # only excluded support rows are NaN
        scores[index, query] = predictions
        rows.append({'target': episode['target'], 'shot': episode['shot'], 'repeat': episode['repeat'],
                     'auroc': auc, 'query_count': len(query)})
        if index % 250 == 0:
            scores.flush()
            write_json(out / 'progress.json', {'status': 'running', 'episodes_complete': index + 1,
                                                'total_episodes': len(episodes)})
            print(json.dumps({'method': method, 'episodes': index + 1, 'total': len(episodes)}), flush=True)
    scores.flush()
    # Independent metric call on saved row scores, for ALL episodes.
    from sklearn.metrics import roc_auc_score
    for index, episode in enumerate(episodes):
        keep = np.isfinite(scores[index])
        if int((~keep).sum()) != episode['shot']:
            raise ValueError('Query/support mask was not persisted correctly')
        auc = float(roc_auc_score(labels[keep] == episode['target'], scores[index, keep]))
        if abs(auc - rows[index]['auroc']) > 1e-12:
            raise ValueError('Saved-prediction AUC disagrees')
    del scores
    table = pd.DataFrame(rows)
    table.to_csv(out / 'episode_auroc.csv', index=False)
    per_target = table.groupby(['target', 'shot'], as_index=False).agg(auroc=('auroc', 'mean'),
                            episode_sd=('auroc', 'std'), episodes=('repeat', 'size'))
    per_target.to_csv(out / 'per_target.csv', index=False)
    macro = per_target.groupby('shot').auroc.mean()
    write_json(out / 'metrics.json', {'status': 'success', 'method': method,
        'auroc_by_shot': {str(k): float(macro.loc[k]) for k in SHOTS}, 'fixed_targets': list(TARGETS),
        'episodes': len(episodes), 'episode_sha256': sha(episode_file),
        'query_scores_sha256': sha(score_path), 'episode_auroc_sha256': sha(out / 'episode_auroc.csv'),
        'distance_manifest_sha256': sha(out / 'distance_manifest.json'),
        'verification': 'all saved query scores independently recomputed; support rows excluded',
        'clone_overlap': 'original author records retained; see data/sceptr/manifest.json',
        'completed_utc': datetime.now(timezone.utc).isoformat()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--task', choices=('tcrvalid', 'sceptr'), required=True)
    parser.add_argument('--method', required=True)
    parser.add_argument('--zero-only', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    if args.task == 'tcrvalid':
        cluster(run, args.method, args.zero_only)
    else:
        fewshot(run, args.method)


if __name__ == '__main__':
    main()
