"""Evaluate half-step transfer of existing V12 CADD OPD updates. In pllm, run
PYTHONPATH=. USE_TF=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -m scripts.research.eval_opd_cadd_delta_transfer --out /absolute/new_directory
from the dllm_test project root. The output contains three inference checkpoints and all controls.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file
from scripts.research.eval_ab_opd_multi import (
    eval_cadd_native_sab23h2_cdrh3, eval_gdpa1_main4, load_any_opd_checkpoint,
)

OUTPUT = Path(__file__).resolve().parents[2] / 'output'
DONOR_RUNS = {
    '25637': OUTPUT / 'ab_opd_v12_cadd_25637_wave11_low_ophi_ablang_purepkl060_20261202',
    '104000': OUTPUT / 'ab_opd_v12_cadd_104k_wave11_low_ophi_ablang_purepkl060_20261202',
}
CONFIG_FILES = ('immune_config.json', 'research_config.json', 'vocabulary.json')


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def score(checkpoint, device):
    model, meta = load_any_opd_checkpoint(checkpoint, device)
    gdpa1 = eval_gdpa1_main4(model, device)
    native = eval_cadd_native_sab23h2_cdrh3(model, device)
    if native is None:
        raise ValueError(f'Missing native CADD evaluation for {checkpoint}')
    return dict(model=meta, gdpa1=gdpa1, native=native)


def run(out):
    device = torch.device('cuda')
    parents = {'10000': OUTPUT / 'v12_diffusion_cadd_from82688_hwguard_20261116/train/checkpoint-10000'}
    donors = {}
    for label, run_dir in DONOR_RUNS.items():
        donor = run_dir / 'train/checkpoint-200'
        parent = Path(json.loads((run_dir / 'train/run_config.json').read_text())['parent_dir'])
        state = json.loads((donor / 'state.json').read_text())
        if state['step'] != 200 or Path(state['parent_dir']) != parent:
            raise ValueError(f'Donor checkpoint provenance mismatch for {label}')
        parents[label], donors[label] = parent, donor

    coefficients = {'parent': [0, 0], 'half_25637': [.5, 0], 'half_104000': [0, .5], 'half_mean': [.25, .25]}
    sources = {}
    for checkpoint in [*parents.values(), *donors.values()]:
        for name in CONFIG_FILES:
            if (parents['10000'] / name).read_bytes() != (checkpoint / name).read_bytes():
                raise ValueError(f'Different {name} at {checkpoint}')
        with (checkpoint / 'model.safetensors').open('rb') as handle:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
                digest.update(chunk)
            sources[str(checkpoint)] = digest.hexdigest()
    plan = dict(donor_order=list(donors), parents={k: str(v) for k,v in parents.items()},
                donors={k: str(v) for k,v in donors.items()}, weights_sha256=sources,
                variants=coefficients, primary='half_mean', source_step=200, donor_ema=True,
                metric='GDPa1 AirGen five-fold mean Spearman (main4) and native 32-step CDR-H3 AAR',
                controls='original target parent, individual half-updates, actual full OPD on both donor parents')
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}')
    write_json(out / 'plan.json', plan)

    updates = {}
    for label, donor in donors.items():
        base = load_file(str(parents[label]/'model.safetensors'))
        tuned = load_file(str(donor/'model.safetensors'))
        if base.keys() != tuned.keys():
            raise ValueError(f'Donor key mismatch for {label}')
        update = {}
        for key, tensor in tuned.items():
            if tensor.shape != base[key].shape or tensor.dtype != base[key].dtype or tensor.dtype != torch.float32:
                raise ValueError(f'Donor parameter mismatch for {label}: {key}')
            update[key] = tensor - base[key]
        updates[label] = update
    del base, tuned
    results = []
    for target, parent in parents.items():
        base = load_file(str(parent/'model.safetensors'))
        for delta in updates.values():
            if delta.keys() != base.keys() or any(delta[k].shape != v.shape for k,v in base.items()):
                raise ValueError(f'Incompatible target {target}')
        variants = [*coefficients]
        if target in donors:
            variants.append('full_opd')
        for variant in variants:
            with TemporaryDirectory(dir=out) as tmp:
                checkpoint = parent
                if variant == 'full_opd':
                    checkpoint = donors[target]
                elif variant != 'parent':
                    persist = variant == 'half_mean'
                    checkpoint = (out / f'cadd_{target}_half_mean') if persist else Path(tmp)
                    checkpoint.mkdir(exist_ok=not persist)
                    a,b = coefficients[variant]
                    merged = {k: w + (a * updates['25637'][k] + b * updates['104000'][k]) for k,w in base.items()}
                    if not all(torch.isfinite(v).all() for v in merged.values()):
                        raise ValueError('Non-finite merged weights')
                    save_file(merged, str(checkpoint/'model.safetensors'))
                    del merged
                    for name in CONFIG_FILES:
                        shutil.copyfile(parent/name, checkpoint/name)
                    if persist:
                        write_json(checkpoint/'merge_provenance.json', dict(target=target, variant=variant, **plan))
                row = dict(parent=target, variant=variant, **score(checkpoint, device))
                results.append(row)
                write_json(out/'scores.json', results)
                print(target, variant, row['gdpa1']['paper_main4'], row['native']['cadd_sample_sab23h2_cdrh3_aar'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out.resolve())
