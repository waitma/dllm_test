"""Score GDPa1 features with AirGen. Run in protenix_abtcr: python -m scripts.research.gdpa1_reference CACHE OUT."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/downstream/dev/GDPa1_v1.2_20250814.csv'
PROBE_PYTHON = Path('/project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python')
MAIN4 = ('AC-SINS_pH7.4', 'HIC', 'PR_CHO', 'Titer')


def score_reference_cache(cache, out):
    """Use the project's sklearn environment while the frozen encoder runs in pllm."""
    env = dict(os.environ, OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    subprocess.run([str(PROBE_PYTHON), '-B', '-m', 'scripts.research.gdpa1_reference',
                    str(cache.resolve()), str(out.resolve())], check=True, cwd=ROOT, env=env)
    return json.loads((out / 'metrics.json').read_text())


def score(cache_path, out):
    import pandas as pd
    import torch
    from downstream.grammar.ab_probes import run_gdp
    from downstream.ophiuchus_eval.developability import ALL_COLS, FOLD_COL

    frame = pd.read_csv(DATA).set_index('antibody_id', verify_integrity=True)
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    with np.load(cache_path, allow_pickle=False) as cache:
        ids = cache['ids']
        if 'features' in cache:
            x = cache['features']
            pooling = 'mean over observed residues of the antibody pair'
        else:
            x = np.concatenate([cache['vh'], cache['vl']], axis=1)
            pooling = 'concatenated VH and VL residue means'
            if not np.array_equal(ids, frame.index):
                raise ValueError('Teacher feature IDs must match the full GDPa1 dataset in order')
        if 'data_sha256' in cache:
            feature_digest = cache['data_sha256'].item()
        else:
            # The first generation of chain caches stored dataset provenance in this sidecar.
            feature_digest = json.loads((cache_path.parent / 'opd.json').read_text())['data_sha256']
    if feature_digest != digest:
        raise ValueError(f'GDPa1 source changed since feature extraction: {cache_path}')
    if len(set(ids)) != len(ids) or x.ndim != 2 or len(x) != len(ids) or not np.isfinite(x).all():
        raise ValueError(f'Invalid GDPa1 feature matrix or IDs: {cache_path}')
    frame = frame.loc[ids].reset_index()
    if any(set(frame.loc[frame[prop].notna(), FOLD_COL]) != set(range(5)) for prop in ALL_COLS):
        raise ValueError('Each GDPa1 property requires all five reference folds')
    out.mkdir(parents=True, exist_ok=True)
    metrics = run_gdp(frame, torch.from_numpy(x), SimpleNamespace(out_dir=out))
    scores = {p: v['legacy_reference']['cv_mean_spearman'] for p, v in metrics['properties'].items()}
    scores['main4'] = float(np.mean([scores[p] for p in MAIN4]))
    metrics.update(scores=scores, pooling=pooling, data_sha256=digest, n_pairs=len(frame), fold_column=FOLD_COL)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    score(args.cache, args.out)
