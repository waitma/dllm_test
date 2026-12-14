"""Extract frozen paper-protocol features with resumable row-aligned output.

Activate pllm and the model's environment; python -B SCRIPT --run ABS --model
{tcrvalid,sceptr,bert287000,diffusion_cdr57500} --task {tcrvalid,sceptr}
[--device cpu|cuda] [--check]. TCR-VALID uses the dedicated tcrvalid CPU env.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
RESEARCH = ROOT / 'output/research/tcr_paper_alignment_20261029'
AUTHOR = ROOT / 'downstream/benchmark/baselines/TCR-VALID'
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def record_from_cdrs(row, protocols):
    """Extend the source-bound CDR3 completion using provided observed CDR1/2.

    Completion follows the existing renderer. Synthetic framework positions
    remain synthetic; replacing a CDR marks exactly those residues observed.
    No V-family/pMHC/epitope/binding label is passed into the model.
    """
    from dataclasses import replace
    from dllm.pipelines.immune_llada.data.records import BioSeqChain, REGION_ORDER
    paired = bool(row.get('cdr3a', ''))
    record = protocols['cdr3ab' if paired else 'cdr3b'].record(
        row['cdr3b'], row['cdr3a'] if paired else None)
    chains = []
    for chain, suffix in zip(record.chains, ('b', 'a')):
        extras = {region: row.get(region.lower() + suffix, '') for region in ('CDR1', 'CDR2')}
        extras = {region: value for region, value in extras.items() if value}
        if not extras:
            chains.append(chain)
            continue
        regions = dict(chain.regions)
        mask = []
        cursor = 0
        old_mask = chain.metadata['synthetic_residue_mask']
        for region in REGION_ORDER:
            old = regions[region]
            if region in extras:
                regions[region] = extras[region]
                mask.extend([0] * len(extras[region]))
            else:
                mask.extend(old_mask[cursor:cursor + len(old)])
            cursor += len(old)
        metadata = {**chain.metadata, 'synthetic_residue_mask': mask,
                    'observed_regions': [name for name in REGION_ORDER
                        if name in set(chain.metadata['observed_regions']) | set(extras)],
                    'synthetic_regions': [name for name in chain.metadata['synthetic_regions'] if name not in extras]}
        chains.append(BioSeqChain(''.join(regions[name] for name in REGION_ORDER), chain.role, regions, metadata))
    return replace(record, chains=chains)


def load_ours(run, name, device, batch_size):
    # Model loader MUST run before importing model data/renderer modules.
    status = json.loads((run / 'status.json').read_text())
    checkpoint = Path(status['models'][name])
    if name.startswith('diffusion'):
        from downstream.diffusion_edit_eval import load, DiffusionBackbone as Backbone
        import types
        provenance = json.loads((checkpoint / 'run_provenance.json').read_text())
        # Same explicit package binding used by the already verified step57500
        # pairing loader. The snapshot's research modules must precede the live
        # scripts package; no training file or checkpoint provenance is changed.
        for package, folder in [('scripts', ROOT / 'scripts'),
                                ('scripts.research', Path(provenance['source_root']) / 'scripts/research')]:
            if package in sys.modules:
                raise ValueError('Fresh model process required: ' + package)
            module = types.ModuleType(package)
            module.__path__ = [str(folder)]
            sys.modules[package] = module
    else:
        from downstream.bert_full_token_eval import load, BertBackbone as Backbone
    model, identity = load(checkpoint, device=device)
    backbone = Backbone(model, identity, batch_size=batch_size)
    from downstream.grammar.tcr_features import TCRRepresentationProtocol
    protocols = {name: TCRRepresentationProtocol(input_mode=name) for name in ('cdr3b', 'cdr3ab')}
    return backbone, protocols, identity


def check_ours(backbone, protocols, frame):
    import torch
    from dataclasses import replace
    candidates = [frame.iloc[0].to_dict(), frame.iloc[frame.apply(lambda row: sum(len(str(v)) for v in row), axis=1).argmax()].to_dict()]
    records = [record_from_cdrs(row, protocols) for row in candidates]
    expected = [sum(len(row.get('cdr' + str(i) + chain, '')) for i in (1, 2, 3) for chain in ('a', 'b')) for row in candidates]
    batch = backbone.collator(records)
    assert batch['residue_mask'].sum(1).tolist() == expected, (batch['residue_mask'].sum(1).tolist(), expected)
    assert all(not record.labels and 'peptide' not in record.chain_roles for record in records)
    vectors = backbone.vectors(records)
    singles = np.concatenate([backbone.vectors([record]) for record in records])
    tolerance = 0.08 if backbone.device.type == 'cuda' else 1e-4
    assert np.allclose(vectors, singles, atol=tolerance, rtol=tolerance)
    variants = [replace(records[0], labels={'relation': label}) for label in ('binding', 'nonbinding')]
    variant_batch = backbone.collator(variants)
    assert all(torch.equal(value[0], value[1]) for value in backbone.model.feature_args(variant_batch).values())
    assert not any(p.requires_grad for p in backbone.model.parameters())
    assert np.isfinite(vectors).all()
    return {'status': 'passed', 'expected_observed_residues': expected,
            'observed_mask_exact': True, 'batch_single_consistent': True,
            'binding_label_invariant': True, 'backbone_frozen': True,
            'input': 'observed CDRs in source-bound completed beta/alpha record; no antigen',
            'readout': 'final-layer observed-residue mean', 'shape': list(vectors.shape)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--model', choices=('tcrvalid', 'sceptr', 'bert287000', 'diffusion_cdr57500'), required=True)
    parser.add_argument('--task', choices=('tcrvalid', 'sceptr'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--chunk', type=int, default=2048)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    path = run / 'data' / args.task / 'inputs.csv'
    frame = pd.read_csv(path).fillna('')
    out = run / 'features' / args.model / args.task
    out.mkdir(parents=True, exist_ok=True)
    identity = {'model': args.model, 'task': args.task, 'input_sha256': sha(path), 'rows': len(frame),
                'extractor_sha256': sha(Path(__file__))}
    if (out / 'manifest.json').exists() and not args.check:
        previous = json.loads((out / 'manifest.json').read_text())
        if previous['input_sha256'] != identity['input_sha256'] or sha(out / 'vectors.npy') != previous['vectors_sha256']:
            raise ValueError('Completed feature cache changed')
        print('Features already complete:', out)
        return
    if args.model == 'tcrvalid':
        if args.task != 'tcrvalid' or args.device != 'cpu':
            parser.error('Author TCR-VALID extraction uses its TRB paper data on CPU')
        sys.path.insert(0, str(AUTHOR))
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        from tcrvalid.load_models import load_named_models
        from tcrvalid.physio_embedding import SeqArrayDictConverter
        model = load_named_models('1_2_full_40', chain='TRB', as_keras=True)['1_2_full_40']
        mapping = SeqArrayDictConverter()
        def predict(chunk):
            strings = (chunk.cdr2b + '-' + chunk.cdr3b.str[1:-1]).values
            value, _, _ = model.predict(mapping.seqs_to_array(strings, maxlen=28), batch_size=512, verbose=0)
            return np.asarray(value, dtype=np.float32)
        dim = 16
        model_dir = AUTHOR / 'tcrvalid/logged_models/TRB/1_2_full_40/encoder_kr'
        identity['model_files_sha256'] = {str(p): sha(p) for p in model_dir.rglob('*') if p.is_file()}
        if not identity['model_files_sha256']:
            raise ValueError('Missing author model files')
        identity['tensorflow_version'] = tf.__version__
    elif args.model == 'sceptr':
        if args.task != 'sceptr':
            parser.error('SCEPTR baseline is for its original paired-chain dataset')
        sys.path.insert(0, str(RESEARCH / 'paperdeps'))
        import torch
        torch.set_num_threads(4)
        import sceptr
        model = sceptr.variant.default()
        # The paper's 1.1.0 release predates the public device/batch setters.
        # These are the reviewed constructor fields of that pinned release.
        model._device = torch.device('cpu')
        model._bert.to(model._device)
        if hasattr(model, 'set_batch_size'):
            model.set_batch_size(256)
        universe = pd.read_csv(run / 'data/sceptr/universe.csv')
        model_inputs = universe[['TRAV', 'TRAJ', 'CDR3A', 'TRBV', 'TRBJ', 'CDR3B']]
        def predict(chunk):
            return model.calc_vector_representations(model_inputs.iloc[chunk.index])
        dim = 64
        weights = next((RESEARCH / 'paperdeps/sceptr/_model_saves/SCEPTR').glob('*dict*'))
        identity['model_weights_sha256'] = sha(weights)
    else:
        import torch
        torch.set_num_threads(4)
        backbone, protocols, native_identity = load_ours(run, args.model, args.device, args.batch_size)
        identity['checkpoint_identity'] = native_identity
        gate = check_ours(backbone, protocols, frame.iloc[:1] if args.check else frame)
        write(out / (args.device + '_checks.json'), gate)
        if args.check:
            print(json.dumps(gate))
            return
        def predict(chunk):
            return backbone.vectors([record_from_cdrs(row, protocols) for row in chunk.to_dict('records')])
        dim = backbone.dim
    if args.check:
        vector = predict(frame.iloc[:2])
        assert vector.shape == (2, dim) and np.isfinite(vector).all()
        print(json.dumps({'status': 'passed', 'shape': list(vector.shape)}))
        return
    progress = out / 'progress.json'
    start = 0
    if progress.exists():
        previous = json.loads(progress.read_text())
        if previous['identity'] != identity:
            raise ValueError('Partial feature cache has different data/model/code')
        start = previous['rows_done']
    array = np.lib.format.open_memmap(out / 'vectors.npy', mode='r+' if start else 'w+',
                                    dtype=np.float32, shape=(len(frame), dim))
    for left in range(start, len(frame), args.chunk):
        right = min(left + args.chunk, len(frame))
        values = np.asarray(predict(frame.iloc[left:right]), dtype=np.float32)
        if values.shape != (right - left, dim) or not np.isfinite(values).all():
            raise ValueError('Invalid extracted features')
        array[left:right] = values
        array.flush()
        write(progress, {'identity': identity, 'rows_done': right, 'total_rows': len(frame),
                         'updated_utc': datetime.now(timezone.utc).isoformat()})
        print(json.dumps({'model': args.model, 'task': args.task, 'done': right, 'total': len(frame)}), flush=True)
    del array
    write(out / 'manifest.json', {**identity, 'dim': dim, 'vectors_sha256': sha(out / 'vectors.npy'),
                                  'completed_utc': datetime.now(timezone.utc).isoformat()})


if __name__ == '__main__':
    main()
