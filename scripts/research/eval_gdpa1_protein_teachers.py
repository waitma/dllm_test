"""Evaluate frozen teachers on GDPa1. In pllm run python -m scripts.research.eval_gdpa1_protein_teachers --out OUT.
Pass --models ESM-2-8M ESM-2-650M for ESM-2, or --reference to rescore existing chain features.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.research.gdpa1_reference import DATA, MAIN4, ROOT, score_reference_cache

MODELS = {
    'DPLM-650M': ROOT / 'model_weights/gen_teachers_20261125/dplm_650m',
    'ESMC-600M': ROOT / 'model_weights/esmc/ESMC-600M',
    'ESM-2-650M': ROOT / 'model_weights/esm2/esm2_t33_650M_UR50D',
    'ESM-2-8M': ROOT / 'model_weights/esm2/esm2_t6_8M_UR50D',
}
DEFAULT_MODELS = ('DPLM-650M', 'ESMC-600M')


def write_teacher_table(out, models=DEFAULT_MODELS):
    """Summarize the same four properties using AirGen five-fold mean Spearman."""
    with (out / 'five_fold_means.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=('protocol', 'model', *MAIN4, 'main4'))
        writer.writeheader()
        for name in models:
            folder = out / name
            airgen = json.loads((folder / 'reference/metrics.json').read_text())['scores']
            writer.writerow({'model': name, 'protocol': 'AirGen',
                             **{key: f'{airgen[key]:.4f}' for key in (*MAIN4, 'main4')}})


def load_encoder(name, path):
    if name == 'DPLM-650M' or name.startswith('ESM-2-'):
        from transformers import EsmConfig, EsmModel

        model = EsmModel(EsmConfig.from_pretrained(path), add_pooling_layer=False)
        if name.startswith('ESM-2-'):
            from safetensors.torch import load_file
            weights = load_file(path / 'model.safetensors')
        else:
            weights = torch.load(path / 'pytorch_model.bin', mmap=True, weights_only=True, map_location='cpu')
        encoder = {key.removeprefix('esm.'): value for key, value in weights.items() if key.startswith('esm.')}
        # The checkpoint also stores an absolute embedding table. Its encoder uses RoPE.
        assert model.config.position_embedding_type == 'rotary'
        if 'embeddings.position_embeddings.weight' not in model.state_dict():
            encoder.pop('embeddings.position_embeddings.weight')
        if 'embeddings.position_ids' not in model.state_dict():
            encoder.pop('embeddings.position_ids', None)
        model.load_state_dict(encoder, strict=True)
        return model
    from scripts.research.ab_vesm_teachers import NativeESMCForMaskedLM
    return NativeESMCForMaskedLM.from_pretrained(path)


@torch.inference_mode()
def chain_vectors(name, path, chains, device, batch_size):
    from dllm.pipelines.immune_llada.data.esm_encoding import HuggingFaceEsmTokenizerAdapter

    tokenizer = HuggingFaceEsmTokenizerAdapter.from_pretrained(path)
    model = load_encoder(name, path).eval().requires_grad_(False).to(device)
    vectors = {}
    unique = sorted(set(chains), key=lambda seq: (len(seq), seq))
    for start in range(0, len(unique), batch_size):
        batch = unique[start:start + batch_size]
        tokens = [tokenizer.encode_chain(seq)[0] for seq in batch]
        for seq, ids in zip(batch, tokens):
            assert ids[1:-1] == [tokenizer.token_id(aa) for aa in seq]
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x) for x in tokens], batch_first=True, padding_value=tokenizer.pad_token_id
        ).to(device)
        valid = ids.ne(tokenizer.pad_token_id)
        if name == 'DPLM-650M' or name.startswith('ESM-2-'):
            hidden = model(input_ids=ids, attention_mask=valid).last_hidden_state
        else:
            hidden = model.embed(ids)
            for block in model.blocks:
                hidden = block(hidden, valid)
            hidden = model.norm(hidden)
        for i, seq in enumerate(batch):
            vectors[seq] = hidden[i, 1:1 + len(seq)].float().mean(0).cpu().numpy()
    assert all(np.isfinite(vec).all() for vec in vectors.values())
    return vectors


def extract_chain_features(args, name, path, cache):
    with DATA.open() as handle:
        rows = list(csv.DictReader(handle))
    ids = np.array([r['antibody_id'] for r in rows])
    assert len(ids) == len(set(ids))
    heavy = [r['vh_protein_sequence'] for r in rows]
    light = [r['vl_protein_sequence'] for r in rows]
    features = chain_vectors(name, path, heavy + light, args.device, args.batch_size)
    vh, vl = (np.stack([features[s] for s in chain]) for chain in (heavy, light))
    np.savez_compressed(cache, ids=ids, vh=vh, vl=vl, data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=DEFAULT_MODELS)
    args = parser.parse_args()
    for name in args.models:
        path = MODELS[name]
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        cache = folder / 'chain_features.npz'
        if not args.reference:
            extract_chain_features(args, name, path, cache)
        metrics = score_reference_cache(cache, folder / 'reference')
        print(name, 'AirGen', metrics['scores'], flush=True)
    write_teacher_table(args.out, args.models)


if __name__ == '__main__':
    main()
