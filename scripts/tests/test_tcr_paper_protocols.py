"""Independent paper-scorer and connectivity checks.

Activate pllm/protenix_abtcr; python -m pytest scripts/tests/test_tcr_paper_protocols.py -q.
"""
import importlib.util
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import DBSCAN

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from downstream.benchmark.tcr_paper.protocols import (
    clustering_scores, clusters_at_radius, distance_tree, episodes, score_episode_distances,
)


@pytest.fixture
def author_scorer():
    path = ROOT / 'downstream/benchmark/baselines/TCR-VALID/tcrvalid/metrics.py'
    spec = importlib.util.spec_from_file_location('tcrvalid_original_metrics', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clustering_scoring


@pytest.mark.parametrize('duplicate', [False, True])
def test_counts_against_original_author_code(author_scorer, duplicate):
    frame = pd.DataFrame({'clono_id': [f'c{i}' for i in range(16)],
                          'sequence_id': [f's{i}' for i in range(16)],
                          'peptide': ['a'] * 9 + ['b', 'c', 'c', 'c', 'noise1', 'noise2', 'noise3'],
                          'cluster': [0] * 10 + [1] * 3 + [-1, -1, -1]})
    if duplicate:
        frame = pd.concat([frame, frame.iloc[[0]].assign(peptide='noise_duplicate')], ignore_index=True)
    expected = author_scorer(frame, frame, epitope_col='peptide', cluster_col='cluster')[0]
    actual = clustering_scores(frame, frame.cluster)
    for key in ['n_clusters', 'percent_clustered', 'percent_clustered_in_largest',
                'percent_labeled_clustered', 'mean_purity', 'well_clustered', 'well_clustered_total']:
        assert actual[key] == pytest.approx(expected[key]), key
    # Exactly 90% purity is NOT a successful cluster in the original scorer.
    assert actual['successful_clustered_sequences'] == 3


def test_noise_hashes_do_not_form_one_shared_specificity(author_scorer):
    frame = pd.DataFrame({'clono_id': ['a', 'b', 'c', 'd', 'e', 'f'],
                          'sequence_id': range(6), 'peptide': ['ep'] * 3 + ['h1', 'h2', 'h3']})
    values = clustering_scores(frame, [0, 0, 0, 1, 1, 1])
    assert values['well_clustered'] == 50
    assert values['well_clustered_total'] == 50


def test_no_clusters_has_undefined_precision_and_zero_csi():
    frame = pd.DataFrame({'clono_id': ['a', 'b'], 'sequence_id': [0, 1], 'peptide': ['ep', 'other']})
    score = clustering_scores(frame, [-1, -1])
    assert score['well_clustered'] is None
    assert score['well_clustered_total'] == 0


@pytest.mark.parametrize('metric', ['manhattan', 'euclidean'])
@pytest.mark.parametrize('epsilon', [0.0001, 0.4, 1.0, 3.0, 100.0])
@pytest.mark.parametrize('minimum', [2, 3])
def test_reused_distance_tree_matches_actual_dbscan(metric, epsilon, minimum):
    rng = np.random.default_rng(12)
    vectors = np.concatenate([rng.normal(size=(27, 3)), np.zeros((3, 3))])
    expected = DBSCAN(eps=epsilon, min_samples=2, metric=metric).fit_predict(vectors)
    for cluster in np.unique(expected):
        if cluster >= 0 and np.count_nonzero(expected == cluster) < minimum:
            expected[expected == cluster] = -1
    actual = clusters_at_radius(distance_tree(vectors, metric), epsilon, minimum)
    assert np.array_equal(actual < 0, expected < 0)
    grouped_actual = actual[:, None] == actual[None, :]
    grouped_expected = expected[:, None] == expected[None, :]
    assert np.array_equal(grouped_actual, grouped_expected)


def test_sampling_matches_author_seed_reset_and_exhaustive_one_shot():
    labels = ['a'] * 320 + ['b'] * 320
    result = episodes(labels, targets=['a', 'b'], shots=[1, 2, 200])
    one = [e for e in result if e['shot'] == 1 and e['target'] == 'a']
    assert [e['support'] for e in one] == [[i] for i in range(320)]
    rng = random.Random('tcrsarecool')
    expected = [rng.sample(list(range(320)), k=2) for _ in range(100)]
    two = [e for e in result if e['shot'] == 2 and e['target'] == 'a']
    assert [e['support'] for e in two] == expected
    assert len([e for e in result if e['shot'] == 200]) == 200


def test_support_self_similarity_is_excluded_from_auc():
    labels = ['a', 'a', 'b', 'b']
    episode = {'target': 'a', 'support': [0]}
    score, query, _, truth = score_episode_distances(np.array([[0], [1], [1], [1]]), labels, episode)
    assert score == 0.5
    assert query.tolist() == [1, 2, 3]
    assert truth.tolist() == [1, 0, 0]
