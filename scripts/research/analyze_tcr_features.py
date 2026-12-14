"""Deep layer, geometry, centering/whitening, and chain-role diagnostic on SCEPTR-paper (6,950 episodes).

Compares V12-82688 (base) vs TCR-v2 (single-round 24k) vs VESM-MR-TCR R1 (9k).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
RESEARCH = ROOT / 'output/research/tcr_paper_alignment_20261029'
sys.path[:0] = [str(ROOT), str(RESEARCH / 'paperdeps')]

from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Model
from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import V12VESMModel
from downstream.benchmark.tcr_paper.protocols import score_episode_distances
from downstream.grammar.tcr_features import TCRRepresentationProtocol
from downstream.v12_airgen_eval import V12Backbone
from scripts.downstream import extract_tcr_paper_features as extractor

DATA_DIR = ROOT / 'output/downstream_generation/bert_v9_step220000_repr_4gpu_20261031/paper/data/sceptr'

MODELS = [
    ('V12-82688', 'v12', ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'),
    ('TCR-v2-24k', 'vesm', ROOT / 'output/v12_vesm_tcr_fullpool5_v2_from82688_8gpu_20261125/train/checkpoint-24000'),
    ('VESM-MR-TCR-R1-9k', 'vesm', ROOT / 'output/vesm_multiround_20261126/tcr/r1/train/checkpoint-9000'),
]


def geometry_stats(X: np.ndarray) -> dict:
    Xc = X - X.mean(0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    var = s ** 2
    p = var / np.sum(var)
    eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12)))))
    norms = np.linalg.norm(X, axis=1)
    Xn = X / np.maximum(norms[:, None], 1e-8)
    idx = np.linspace(0, len(X) - 1, min(500, len(X)), dtype=int)
    cos = Xn[idx] @ Xn[idx].T
    off = cos[~np.eye(len(idx), dtype=bool)]
    return {
        'eff_rank': round(eff_rank, 2),
        'top1_var': round(float(p[0]), 4),
        'top5_var': round(float(p[:5].sum()), 4),
        'mean_cos_anisotropy': round(float(off.mean()), 4),
        'mean_l2_norm': round(float(norms.mean()), 3),
    }


def score_vectors_sceptr(X: np.ndarray, labels: np.ndarray, episodes: list[dict], mode: str = 'raw_l2') -> dict:
    V = X.astype(np.float32, copy=True)
    if mode == 'l2_norm':
        V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)
    elif mode == 'center_l2':
        V = V - V.mean(0, keepdims=True)
        V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)
    elif mode == 'zscore_l2':
        V = (V - V.mean(0, keepdims=True)) / np.maximum(V.std(0, keepdims=True), 1e-6)
        V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)
    elif mode.startswith('whiten_'):
        k = int(mode.split('_')[1])
        Vc = V - V.mean(0, keepdims=True)
        u, s, _ = np.linalg.svd(Vc, full_matrices=False)
        V = u[:, :k]
        V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)

    vt = torch.from_numpy(V).cuda()
    dist = torch.cdist(vt, vt, p=2).cpu().numpy()

    by_shot: dict[int, list[float]] = {}
    for ep in episodes:
        auc, _, _, _ = score_episode_distances(dist[:, ep['support']], labels, ep)
        by_shot.setdefault(int(ep['shot']), []).append(float(auc))
    shots = {str(k): round(float(np.mean(by_shot[k])), 6) for k in (1, 2, 5, 10, 20, 50, 100, 200)}
    mean8 = round(float(np.mean(list(shots.values()))), 6)
    return {'mean8': mean8, 'k200': shots['200'], 'k1': shots['1']}


def extract_tcr_bundle(kind: str, ckpt: Path, records: list, batch_size: int = 128) -> dict:
    if kind == 'v12':
        model = V12Model.from_pretrained(ckpt).to('cuda').eval().requires_grad_(False)
    else:
        model = V12VESMModel.from_pretrained(ckpt).to('cuda').eval().requires_grad_(False)
    backbone = V12Backbone(model, {'model': ckpt.name, 'step': 0, 'schema': 'diag'}, batch_size=batch_size)

    blocks = list(model.backbone.transformer.blocks)
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def pre_hook_0(_mod, args):
        captured['emb'] = args[0].detach()

    handles.append(blocks[0].register_forward_pre_hook(pre_hook_0))
    for i, blk in enumerate(blocks):
        def make_hook(idx):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[f'block{idx}'] = h.detach()
            return _hook
        handles.append(blk.register_forward_hook(make_hook(i)))

    layer_names = ('emb', 'block0', 'block1', 'final')
    layer_means = {k: [] for k in layer_names}
    alpha_means, beta_means = [], []

    with torch.inference_mode():
        for st in range(0, len(records), batch_size):
            batch = backbone.collator(records[st:st + batch_size])
            batch = {k: v.to('cuda') if torch.is_tensor(v) else v for k, v in batch.items()}
            captured.clear()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _, final_h = model.denoise(**model.feature_args(batch), output_hidden_states=True)
            captured['final'] = final_h.detach()

            mask = batch['residue_mask'] & batch['attention_mask']
            role_ids = batch['role_ids']
            # In FixedChain/V12: tcr_alpha=4, tcr_beta=5 (check dynamically by unique non-zero role_ids)
            for b_idx in range(mask.shape[0]):
                m = mask[b_idx]
                pos = torch.nonzero(m, as_tuple=False).squeeze(-1)
                for lname in layer_names:
                    layer_means[lname].append(captured[lname][b_idx, pos].float().mean(0).cpu().numpy())
                fh = captured['final'][b_idx]
                r_b = role_ids[b_idx]
                # Split by role_id values present in observed residues
                obs_roles = r_b[pos]
                uniq = torch.unique(obs_roles).tolist()
                if len(uniq) >= 2:
                    m_a = m & (r_b == uniq[0])
                    m_b = m & (r_b == uniq[1])
                    alpha_means.append(fh[m_a].float().mean(0).cpu().numpy())
                    beta_means.append(fh[m_b].float().mean(0).cpu().numpy())
                else:
                    v = fh[pos].float().mean(0).cpu().numpy()
                    alpha_means.append(v)
                    beta_means.append(v)

    for h in handles:
        h.remove()
    del model, backbone
    torch.cuda.empty_cache()

    return {
        'layers': {k: np.stack(v, axis=0) for k, v in layer_means.items()},
        'chain0_final': np.stack(alpha_means, axis=0),
        'chain1_final': np.stack(beta_means, axis=0),
    }


def main():
    frame = pd.read_csv(DATA_DIR / 'inputs.csv').fillna('')
    universe = pd.read_csv(DATA_DIR / 'universe.csv')
    labels = universe.Epitope.to_numpy()
    episodes = json.loads((DATA_DIR / 'episodes.json').read_text())
    protocols = {n: TCRRepresentationProtocol(input_mode=n) for n in ('cdr3b', 'cdr3ab')}
    records = [extractor.record_from_cdrs(row, protocols) for row in frame.to_dict('records')]
    print(f'SCEPTR-paper TCR sequences: {len(records)} | episodes: {len(episodes)}', flush=True)

    report = {'n_seqs': len(records), 'n_episodes': len(episodes), 'models': {}, 'drift': {}}
    bundles = {}
    for mname, kind, ckpt in MODELS:
        print(f'\n=== {mname} ===', flush=True)
        b = extract_tcr_bundle(kind, ckpt, records)
        bundles[mname] = b
        mrep = {'geometry': {}, 'sceptr_auroc': {}}
        for lname in ('emb', 'block0', 'block1', 'final'):
            mrep['geometry'][lname] = geometry_stats(b['layers'][lname])
            mrep['sceptr_auroc'][f'{lname}_raw_l2'] = score_vectors_sceptr(b['layers'][lname], labels, episodes, 'raw_l2')

        # Geometry normalizations on final, block1, block0
        for lname in ('block0', 'block1', 'final'):
            mrep['sceptr_auroc'][f'{lname}_center_l2'] = score_vectors_sceptr(b['layers'][lname], labels, episodes, 'center_l2')
        for mode in ('l2_norm', 'zscore_l2', 'whiten_64', 'whiten_128'):
            mrep['sceptr_auroc'][f'final_{mode}'] = score_vectors_sceptr(b['layers']['final'], labels, episodes, mode)

        # Chain split
        mrep['sceptr_auroc']['chain0_raw_l2'] = score_vectors_sceptr(b['chain0_final'], labels, episodes, 'raw_l2')
        mrep['sceptr_auroc']['chain1_raw_l2'] = score_vectors_sceptr(b['chain1_final'], labels, episodes, 'raw_l2')
        concat_ab = np.concatenate([b['chain0_final'], b['chain1_final']], axis=1)
        mrep['sceptr_auroc']['chain01_concat_center_l2'] = score_vectors_sceptr(concat_ab, labels, episodes, 'center_l2')

        report['models'][mname] = mrep
        print(f'  Geometry final:  {mrep["geometry"]["final"]}', flush=True)
        print(f'  Geometry block1: {mrep["geometry"]["block1"]}', flush=True)
        for k, v in mrep['sceptr_auroc'].items():
            print(f'    {k:28s}: mean8={v["mean8"]:.4f} | k1={v["k1"]:.4f} | k200={v["k200"]:.4f}', flush=True)

    # Cosine drift vs V12-82688
    for mname in ('TCR-v2-24k', 'VESM-MR-TCR-R1-9k'):
        d = {}
        for lname in ('block0', 'block1', 'final'):
            X0 = bundles['V12-82688']['layers'][lname]
            Xm = bundles[mname]['layers'][lname]
            cos = np.sum(X0 * Xm, axis=1) / (
                np.maximum(np.linalg.norm(X0, axis=1), 1e-8) * np.maximum(np.linalg.norm(Xm, axis=1), 1e-8)
            )
            d[lname] = round(float(cos.mean()), 4)
        report['drift'][mname] = d
        print(f'\nDrift [{mname} vs 82688]: {d}', flush=True)

    out_path = ROOT / 'output/vesm_multiround_20261126/tcr/tcr_feature_attribution_analysis.json'
    out_path.write_text(json.dumps(report, indent=2) + '\n')
    print(f'\nSaved to {out_path}', flush=True)


if __name__ == '__main__':
    main()
