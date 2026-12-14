"""Prepare the two author-defined TCR evaluation datasets and shared episodes.

Activate pllm then protenix_abtcr; python -B SCRIPT --run ABSOLUTE_RUN.
Author source/dependencies must be downloaded to RESEARCH first. New outputs
are immutable; the script refuses to overwrite a completed data manifest.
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
sys.path[:0] = [str(ROOT), str(RESEARCH / 'paperdeps'), str(AUTHOR)]

import numpy as np
import pandas as pd
from downstream.benchmark.tcr_paper.protocols import TARGETS, episodes, sha, write_json


def gliph_frame(path, reference=False):
    """Reviewed author's prep_gliph_data with literal data locations replaced.

    Retains their merge, feature identity, full-row dedup and length filters.
    No project mount alias or modification to the baseline checkout is used.
    """
    frame = pd.read_csv(path)
    if reference:
        frame['new_meta_vcall'] = frame.v_call.str.split('*').str[0]
        frame['j_gene_TRB'] = frame.j_call.str.split('*').str[0]
        frame.reset_index(inplace=True)
    else:
        frame = frame.rename(columns={'TRBV': 'new_meta_vcall', 'CDR3': 'junction_aa'})
        frame['peptide'] = np.nan
    genes = pd.read_csv(AUTHOR / 'comparitor_tooling/distance_based_tools/data/reference/cdr12_labelled/TRBV_gene_ref.csv')
    frame = frame.merge(genes, on='new_meta_vcall', how='left', indicator=True)
    frame['clono_id'] = frame.cdr2_no_gaps + '-' + frame.junction_aa.str[1:-1]
    frame = frame.rename(columns={'new_meta_vcall': 'v_gene_TRB', 'CDR3': 'cdr3_TRB',
                                  'TRBJ': 'j_gene_TRB', 'index': 'sequence_id',
                                  'junction_aa': 'cdr3_TRB', 'meta_v_call': 'v_gene_TRB',
                                  'meta_j_call': 'j_gene_TRB'})
    frame = frame.drop_duplicates()
    frame = frame.loc[frame.clono_id.str.len() <= 28]
    frame = frame[~frame.clono_id.str.contains(r'\*')].reset_index(drop=True)
    for col, value in [('v_gene_TRA', 'TRAV1-1'), ('j_gene_TRA', 'TRAJ1'), ('cdr3_TRA', 'CAAAAAAAF')]:
        frame[col] = value
    return frame


def tcrvalid_reference():
    from tcrvalid.data_subsetting import make_subset
    raw = pd.read_csv(AUTHOR / 'tcrvalid/data/antigen_reference_tcrs.csv')
    frame = make_subset(raw, sources=None, chains=['TRB'], feature='CDR23', noflu=False)
    frame = frame.rename(columns={'junction_aa': 'cdr3_TRB', 'meta_v_call': 'v_gene_TRB',
                                  'meta_j_call': 'j_gene_TRB'})
    for col, value in [('v_gene_TRA', 'TRAV1-1'), ('j_gene_TRA', 'TRAJ1'), ('cdr3_TRA', 'CAAAAAAAF')]:
        frame[col] = value
    return frame


def prepare_tcrvalid(out):
    dest = out / 'tcrvalid'
    dest.mkdir(parents=True, exist_ok=True)
    refs = {'tcrvalid': tcrvalid_reference(),
            'gliph': gliph_frame(AUTHOR / 'tcrvalid/data/GLIPH_Antigen_ref/Antigen_ref.csv', reference=True)}
    splits = []
    registry = {}
    inputs = []

    def register(frame):
        ids = []
        for row in frame.itertuples(index=False):
            identity = (str(row.cdr3_TRB), str(row.cdr2_no_gaps))
            if identity not in registry:
                registry[identity] = len(inputs)
                inputs.append({'cdr3b': identity[0], 'cdr2b': identity[1], 'cdr1b': '',
                               'cdr3a': '', 'cdr2a': '', 'cdr1a': ''})
            ids.append(registry[identity])
        return ids

    noises = {}
    for multiple in range(1, 6):
        for fold in range(1, 11):
            raw = AUTHOR / f'tcrvalid/data/Spike_splits/S{multiple}_{fold}.csv'
            noise = gliph_frame(raw)
            # Exact wrapper operation: unique hash labels, NOT one shared class.
            noise['peptide'] = pd.util.hash_pandas_object(noise).astype(str)
            noise['spike_fold'] = fold
            noises[multiple, fold] = noise

    for reference, ref in refs.items():
        for multiple in range(6):
            folds = [0] if multiple == 0 else range(1, 11)
            for fold in folds:
                frame = ref.copy() if not multiple else pd.concat([ref, noises[multiple, fold]], join='inner', ignore_index=True)
                frame['vector_id'] = register(frame)
                name = f'{reference}_spike{multiple}_fold{fold}'
                path = dest / f'{name}.parquet'
                # Keep original row/clone/sequence identities; no new dedup.
                frame[['clono_id', 'sequence_id', 'peptide', 'vector_id']].assign(
                    sequence_id=frame.sequence_id.astype(str)).to_parquet(path, index=False)
                splits.append({'name': name, 'reference': reference, 'spike_x': multiple,
                               'fold': fold, 'path': str(path), 'sha256': sha(path),
                               'rows': len(frame), 'unique_clonotypes': frame.clono_id.nunique()})
    pd.DataFrame(inputs).to_csv(dest / 'inputs.csv', index=False)
    manifest = {'splits': splits, 'reference_rows': {k: len(v) for k, v in refs.items()},
                'inputs': str(dest / 'inputs.csv'), 'inputs_sha256': sha(dest / 'inputs.csv'),
                'input_count': len(inputs), 'primary_input': 'TRB CDR2 + full CDR3 junction; alpha absent',
                'paper_grid': np.linspace(0.6, 6, 20).tolist(),
                'metric': 'manhattan', 'DBSCAN_min_samples': 2, 'reported_min_sizes': [2, 3],
                'successful_cluster': 'purity > 90 percent', 'noise_labels': 'author per-row hash',
                'preparation_sources': {str(p): sha(p) for p in [AUTHOR / 'tcrvalid/data_subsetting.py',
                     AUTHOR / 'comparitor_tooling/distance_based_tools/tcrclustering/cluster/prep_gliph_data.py',
                     AUTHOR / 'comparitor_tooling/Spikein_scores/Wrapper.ipynb']}}
    write_json(dest / 'manifest.json', manifest)
    return manifest


def prepare_sceptr(out):
    import tidytcells as tt
    from libtcrlm import schema
    dest = out / 'sceptr'
    dest.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RESEARCH / 'vdjdb.txt', sep='\t').rename(columns={
        'gene': 'Gene', 'cdr3': 'CDR3', 'v.segm': 'V', 'j.segm': 'J', 'species': 'Species',
        'mhc.a': 'MHC A', 'mhc.b': 'MHC B', 'antigen.epitope': 'Epitope', 'reference.id': 'Reference'})
    notebook = RESEARCH / 'sceptr_analyses/notebooks/data_preprocessing_labelled.ipynb'
    functions = next(''.join(c['source']) for c in json.loads(notebook.read_text())['cells']
                     if ''.join(c['source']).startswith('def preprocess(df:'))
    # Execute only the inspected pure preprocessing function definitions.
    namespace = {'pd': pd, 'DataFrame': pd.DataFrame, 'tt': tt, 'tqdm': lambda values: values}
    exec(compile(functions, str(notebook), 'exec'), namespace)
    frame = namespace['preprocess'](raw)
    if len(frame) != 7168 or frame.Epitope.nunique() != 864:
        raise ValueError('Historical release does not match the original paper data counts')
    frame.to_csv(dest / 'universe.csv', index=False)
    eps = episodes(frame.Epitope.to_numpy())
    write_json(dest / 'episodes.json', eps)
    tcrs = schema.generate_tcr_series(frame)
    inputs = pd.DataFrame({'cdr3b': frame.CDR3B, 'cdr3a': frame.CDR3A,
        'cdr1a': [t.cdr1a_sequence for t in tcrs], 'cdr2a': [t.cdr2a_sequence for t in tcrs],
        'cdr1b': [t.cdr1b_sequence for t in tcrs], 'cdr2b': [t.cdr2b_sequence for t in tcrs]})
    if inputs.isna().any().any():
        raise ValueError('Unresolved germline CDR input; no silent fallback permitted')
    inputs.to_csv(dest / 'inputs.csv', index=False)
    # The author deduplicates complete annotation rows, retaining some repeated
    # biological receptors. Audit them; do not silently alter the paper universe.
    pair = frame[['TRAV', 'CDR3A', 'TRBV', 'CDR3B']].astype(str).agg('|'.join, axis=1)
    cdr_pair = frame[['CDR3A', 'CDR3B']].astype(str).agg('|'.join, axis=1)
    overlap = []
    for episode in eps:
        support = episode['support']
        keep = np.ones(len(frame), dtype=bool)
        keep[support] = False
        overlap.append(int(pair[keep].isin(set(pair.iloc[support])).sum()))
    manifest = {'rows': len(frame), 'epitopes': frame.Epitope.nunique(),
                'targets': {target: int((frame.Epitope == target).sum()) for target in TARGETS},
                'episodes': len(eps), 'episode_sha256': sha(dest / 'episodes.json'),
                'universe_sha256': sha(dest / 'universe.csv'), 'inputs_sha256': sha(dest / 'inputs.csv'),
                'author_seed': 'tcrsarecool', 'one_shot': 'exhaustive', 'few_shot_repeats': 100,
                'query_exclusion': 'exact support rows, matching author code',
                'repeated_full_pair_rows': int(pair.duplicated().sum()),
                'repeated_cdr3_pair_rows': int(cdr_pair.duplicated().sum()),
                'episodes_with_clone_overlap': int(np.count_nonzero(overlap)),
                'max_query_rows_sharing_support_clone': int(max(overlap)),
                'raw_source': 'VDJdb 2023-06-01, explicitly listed in the formal paper key-resources table',
                'raw_sha256': sha(RESEARCH / 'vdjdb.txt'), 'preprocessing_notebook_sha256': sha(notebook),
                'primary_ours_input': 'six CDR loops; V-derived CDR1/CDR2 from author libtcrlm schema',
                'metric': 'euclidean on raw vectors; no post-hoc normalization'}
    write_json(dest / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    out = args.run.resolve() / 'data'
    if (out / 'manifest.json').exists():
        raise FileExistsError('Prepared data are immutable; use a distinct run')
    t2 = prepare_tcrvalid(out)
    t3 = prepare_sceptr(out)
    write_json(out / 'manifest.json', {'prepared_utc': datetime.now(timezone.utc).isoformat(),
        'tcrvalid_manifest_sha256': sha(out / 'tcrvalid/manifest.json'),
        'sceptr_manifest_sha256': sha(out / 'sceptr/manifest.json'),
        'preparer_sha256': sha(Path(__file__)), 'tcrvalid_inputs': t2['input_count'], 'sceptr_rows': t3['rows']})
    print(json.dumps({'tcrvalid_inputs': t2['input_count'], 'tcrvalid_splits': len(t2['splits']),
                      'sceptr_rows': t3['rows'], 'episodes': t3['episodes']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
