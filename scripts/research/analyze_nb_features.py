"""Deep feature correlation & attribution analysis for NbBench sequence-intrinsic tasks.

Answers: For Nb (`thermo-seq`, `thermo-tm`, `polyreaction`), which parts/aspects of V12's
extracted features correlate most strongly with each metric, and what shifted during
VESM distillation (`V12-82688` -> `VESM-MR-Nb R1 12k` -> `VESM-MR-Nb R2 24k`)?

Analyses:
  1. Sequence-intrinsic baselines (AA composition 20d + length + hydro/charge/aromatic/cysteine)
     vs V12 full features vs V12 residual features (after projecting out AA composition + length).
  2. Layer-by-layer probing (`emb`, `block0`, `block1`, `final_hidden`).
  3. Zero-shot intrinsic model signals (mean unmasked log-prob, token entropy, L2 norm of hidden).
  4. Sequence region probing (N-term/FR1, CDR1-FR2, CDR2-FR3, CDR3-FR4 approx by conserved Cys/Trp
     anchors, plus residue-level linear-head attribution).
  5. Feature geometry & drift across checkpoints (effective rank, anisotropy cosine, top-PC
     variance, top correlated feature dims, and how much the task-aligned subspace of 82688
     is preserved in R1 and R2).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Model
from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import V12VESMModel
from downstream.v12_airgen_eval import V12Backbone
from scripts.downstream import run_v12_nbbench as nb

TASKS = ('thermo-seq', 'thermo-tm', 'polyreaction')
AA_LIST = 'ACDEFGHIKLMNPQRSTVWY'
AA_IDX = {a: i for i, a in enumerate(AA_LIST)}
KD_HYDRO = {
    'I': 4.5, 'V': 4.2, 'L': 3.8, 'F': 2.8, 'C': 2.5, 'M': 1.9, 'A': 1.8,
    'G': -0.4, 'T': -0.7, 'S': -0.8, 'W': -0.9, 'Y': -1.3, 'P': -1.6,
    'H': -3.2, 'E': -3.5, 'Q': -3.5, 'D': -3.5, 'N': -3.5, 'K': -3.9, 'R': -4.5,
}
POS_AA = set('KRH')
NEG_AA = set('DE')
AROM_AA = set('FWY')

MODELS = [
    ('V12-82688', 'v12', ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'),
    ('VESM-MR-Nb-R1-12k', 'vesm', ROOT / 'output/vesm_multiround_20261126/nb/r1/train/checkpoint-12000'),
    ('VESM-MR-Nb-R2-24k', 'vesm', ROOT / 'output/vesm_multiround_20261126/nb/r2/train/checkpoint-24000'),
]


def aa_phys_features(seq: str) -> np.ndarray:
    n = max(1, len(seq))
    counts = np.zeros(20, dtype=np.float32)
    for ch in seq:
        if ch in AA_IDX:
            counts[AA_IDX[ch]] += 1.0
    freq = counts / n
    hydro = np.mean([KD_HYDRO.get(c, 0.0) for c in seq])
    pos = sum(c in POS_AA for c in seq) / n
    neg = sum(c in NEG_AA for c in seq) / n
    net_charge = pos - neg
    arom = sum(c in AROM_AA for c in seq) / n
    cys = seq.count('C')
    pro = seq.count('P') / n
    gly = seq.count('G') / n
    extra = np.array([n / 130.0, hydro, pos, neg, net_charge, arom, float(cys), pro, gly], dtype=np.float32)
    return np.concatenate([freq, extra], axis=0)


def locate_vhh_regions(seq: str) -> dict[str, tuple[int, int]]:
    """Heuristic VHH region split using conserved Cys23/Trp41/Cys104/WGxG anchors."""
    n = len(seq)
    # Conserved second Cys (start of CDR3) usually around pos 88-105
    c2 = None
    for m in re.finditer(r'C[A-Z]{1,3}', seq[75:min(n, 112)]):
        c2 = 75 + m.start()
    # Conserved WGxG (end of CDR3 / start of FR4)
    wg = seq.find('WG', (c2 + 4) if c2 is not None else max(80, n - 25))
    if c2 is not None and wg != -1 and wg > c2 + 2:
        cdr3_s, cdr3_e = c2 + 2, wg
        fr4_s, fr4_e = wg, n
    else:
        cdr3_s, cdr3_e = int(0.74 * n), int(0.90 * n)
        fr4_s, fr4_e = cdr3_e, n
    # Approximate FR1/CDR1/FR2/CDR2/FR3 before cdr3_s
    c1 = seq.find('C', 15, min(32, cdr3_s))
    fr1_e = (c1 + 3) if c1 != -1 else min(25, cdr3_s)
    cdr1_e = min(fr1_e + 10, cdr3_s)
    fr2_e = min(cdr1_e + 15, cdr3_s)
    cdr2_e = min(fr2_e + 10, cdr3_s)
    return {
        'FR1': (0, fr1_e),
        'CDR1': (fr1_e, cdr1_e),
        'FR2': (cdr1_e, fr2_e),
        'CDR2': (fr2_e, cdr2_e),
        'FR3': (cdr2_e, cdr3_s),
        'CDR3': (cdr3_s, cdr3_e),
        'FR4': (fr4_s, fr4_e),
    }


def extract_model_bundle(kind: str, ckpt: Path, seqs: list[str], batch_size: int = 128) -> dict:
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

    layer_names = ['emb', 'block0', 'block1', 'final']
    layer_means = {k: [] for k in layer_names}
    region_means = {r: [] for r in ('FR_all', 'CDR_all', 'CDR3', 'FR3', 'FR1_FR2', 'FR4')}
    scalars = []  # [mean_logp, mean_entropy, hidden_l2_norm, final_std]

    records = [
        BioSeqRecord([BioSeqChain(s, 'nanobody_vhh')], 'antibody', 'nbbench_v12')
        for s in seqs
    ]

    with torch.inference_mode():
        for st in range(0, len(records), batch_size):
            batch_recs = records[st:st + batch_size]
            batch_seqs = seqs[st:st + batch_size]
            batch = backbone.collator(batch_recs)
            batch = {k: v.to('cuda') if torch.is_tensor(v) else v for k, v in batch.items()}
            captured.clear()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits, final_h = model.denoise(**model.feature_args(batch), output_hidden_states=True)
            captured['final'] = final_h.detach()

            mask = batch['residue_mask'] & batch['attention_mask']
            input_ids = batch['input_ids']
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            probs = log_probs.exp()
            ent = -(probs * log_probs.clamp(min=-100.0)).sum(dim=-1)
            tok_lp = log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)

            for b_idx, seq in enumerate(batch_seqs):
                m = mask[b_idx]
                pos_idx = torch.nonzero(m, as_tuple=False).squeeze(-1)
                L = int(pos_idx.numel())
                for lname in layer_names:
                    h_seq = captured[lname][b_idx, pos_idx].float()
                    layer_means[lname].append(h_seq.mean(0).cpu().numpy())

                fh = captured['final'][b_idx, pos_idx].float()  # [L, D]
                regs = locate_vhh_regions(seq)
                def pool_ranges(ranges):
                    chunks = []
                    for a, b in ranges:
                        a2, b2 = max(0, min(L, a)), max(0, min(L, b))
                        if b2 > a2:
                            chunks.append(fh[a2:b2])
                    if not chunks:
                        return fh.mean(0).cpu().numpy()
                    return torch.cat(chunks, dim=0).mean(0).cpu().numpy()

                region_means['FR_all'].append(pool_ranges([regs['FR1'], regs['FR2'], regs['FR3'], regs['FR4']]))
                region_means['CDR_all'].append(pool_ranges([regs['CDR1'], regs['CDR2'], regs['CDR3']]))
                region_means['CDR3'].append(pool_ranges([regs['CDR3']]))
                region_means['FR3'].append(pool_ranges([regs['FR3']]))
                region_means['FR1_FR2'].append(pool_ranges([regs['FR1'], regs['FR2']]))
                region_means['FR4'].append(pool_ranges([regs['FR4']]))

                sc = [
                    float(tok_lp[b_idx, pos_idx].mean().item()),
                    float(ent[b_idx, pos_idx].mean().item()),
                    float(fh.norm(dim=-1).mean().item()),
                    float(fh.std(dim=0).mean().item()),
                ]
                scalars.append(sc)

    for h in handles:
        h.remove()
    del model, backbone
    torch.cuda.empty_cache()

    return {
        'layers': {k: np.stack(v, axis=0) for k, v in layer_means.items()},
        'regions': {k: np.stack(v, axis=0) for k, v in region_means.items()},
        'scalars': np.array(scalars, dtype=np.float32),
    }


def eval_linear_probe(task: str, X_tr: np.ndarray, y_tr: np.ndarray,
                      X_va: np.ndarray, y_va: np.ndarray,
                      X_te: np.ndarray, y_te: np.ndarray) -> tuple[float, np.ndarray]:
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xva = scaler.transform(X_va)
    Xte = scaler.transform(X_te)
    if task.startswith('thermo'):
        best_score, best_model = -1e9, None
        for alpha in (1e-1, 1.0, 10.0, 100.0, 1000.0, 5000.0):
            clf = Ridge(alpha=alpha)
            clf.fit(Xtr, y_tr)
            p_va = clf.predict(Xva)
            rmse = float(np.sqrt(np.mean((p_va - y_va) ** 2)))
            if -rmse > best_score:
                best_score, best_model = -rmse, clf
        p_te = best_model.predict(Xte)
        score = float(spearmanr(y_te, p_te).statistic)
        w = best_model.coef_ / np.maximum(scaler.scale_, 1e-8)
        return score, w
    else:
        # Fast exact GPU L2-regularized logistic regression via L-BFGS (<0.3s on 100k x 1280)
        xtr_t = torch.from_numpy(Xtr.astype(np.float32)).cuda()
        ytr_t = torch.from_numpy(y_tr.astype(np.float32)).cuda()
        xva_t = torch.from_numpy(Xva.astype(np.float32)).cuda()
        xte_t = torch.from_numpy(Xte.astype(np.float32)).cuda()
        D = xtr_t.shape[1]
        best_score, best_w, best_b = -1e9, None, None
        for lam in (1e-4, 1e-3, 1e-2, 1e-1):
            w_t = torch.zeros(D, device='cuda', requires_grad=True)
            b_t = torch.zeros(1, device='cuda', requires_grad=True)
            opt = torch.optim.LBFGS([w_t, b_t], lr=1.0, max_iter=40, line_search_fn='strong_wolfe')
            def closure():
                opt.zero_grad()
                logits = xtr_t @ w_t + b_t
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, ytr_t) + 0.5 * lam * (w_t * w_t).sum()
                loss.backward()
                return loss
            opt.step(closure)
            with torch.no_grad():
                p_va = torch.sigmoid(xva_t @ w_t + b_t).cpu().numpy()
                auc = float(roc_auc_score(y_va, p_va))
                if auc > best_score:
                    best_score = auc
                    best_w = w_t.detach().clone()
                    best_b = b_t.detach().clone()
        with torch.no_grad():
            p_te = torch.sigmoid(xte_t @ best_w + best_b).cpu().numpy()
            score = float(roc_auc_score(y_te, p_te))
            w = best_w.cpu().numpy() / np.maximum(scaler.scale_, 1e-8)
        return score, w


def residualize(X: np.ndarray, Z_tr: np.ndarray, Z: np.ndarray, X_tr: np.ndarray) -> np.ndarray:
    """Remove linear projection of Z (AA composition + phys) from X using train fit."""
    reg = Ridge(alpha=1.0).fit(Z_tr, X_tr)
    return X - reg.predict(Z)


def geometry_stats(X: np.ndarray) -> dict:
    Xc = X - X.mean(0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    var = (s ** 2)
    p = var / np.sum(var)
    eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12)))))
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    idx = np.linspace(0, len(X) - 1, min(400, len(X)), dtype=int)
    cos = Xn[idx] @ Xn[idx].T
    off = cos[~np.eye(len(idx), dtype=bool)]
    return {
        'eff_rank': round(eff_rank, 2),
        'top1_var': round(float(p[0]), 4),
        'top5_var': round(float(p[:5].sum()), 4),
        'top20_var': round(float(p[:20].sum()), 4),
        'mean_cos_anisotropy': round(float(off.mean()), 4),
    }


def main():
    # Collect unique sequences across the 3 NbBench tasks
    # (cap polyreaction train to 25k stratified for fast 3-model analysis; keep 100% of val/test & thermo)
    rng = np.random.default_rng(42)
    task_data = {}
    all_seqs = set()
    for t in TASKS:
        task_data[t] = {sp: nb.frame(t, sp) for sp in nb.SPLITS}
        if t == 'polyreaction' and len(task_data[t]['train']['sequences']) > 25000:
            tr = task_data[t]['train']
            y_arr = np.asarray(tr['targets'])
            idx0 = np.where(y_arr == 0)[0]
            idx1 = np.where(y_arr == 1)[0]
            k0 = int(25000 * len(idx0) / len(y_arr))
            k1 = 25000 - k0
            sel = np.concatenate([rng.choice(idx0, k0, replace=False), rng.choice(idx1, k1, replace=False)])
            sel.sort()
            task_data[t]['train'] = {
                'sequences': [tr['sequences'][i] for i in sel],
                'antigens': [tr['antigens'][i] for i in sel],
                'targets': y_arr[sel],
            }
        for sp in nb.SPLITS:
            all_seqs.update(task_data[t][sp]['sequences'])
    ordered = sorted(all_seqs)
    seq2idx = {s: i for i, s in enumerate(ordered)}
    print(f'Total unique Nb sequences across 3 tasks: {len(ordered)}', flush=True)

    # 1. Pure AA + physicochemical features
    Z_all = np.stack([aa_phys_features(s) for s in ordered], axis=0)
    phys_names = [f'AA_{a}' for a in AA_LIST] + [
        'length', 'hydropathy', 'pos_frac', 'neg_frac', 'net_charge',
        'aromatic_frac', 'cys_count', 'pro_frac', 'gly_frac',
    ]

    report = {'n_unique_seqs': len(ordered), 'aa_phys_baseline': {}, 'models': {}, 'subspace_drift': {}}

    print('\n=== 1. Pure Sequence AA/Physicochemical Baseline (NO neural net) ===')
    for t in TASKS:
        ids = {sp: [seq2idx[s] for s in task_data[t][sp]['sequences']] for sp in nb.SPLITS}
        ys = {sp: np.asarray(task_data[t][sp]['targets']) for sp in nb.SPLITS}
        sc_aa, _ = eval_linear_probe(t, Z_all[ids['train'], :20], ys['train'],
                                     Z_all[ids['val'], :20], ys['val'],
                                     Z_all[ids['test'], :20], ys['test'])
        sc_all, _ = eval_linear_probe(t, Z_all[ids['train']], ys['train'],
                                      Z_all[ids['val']], ys['val'],
                                      Z_all[ids['test']], ys['test'])
        # Top single physicochemical univariate correlations on train+val+test
        X_full = Z_all[ids['test']]
        y_full = ys['test']
        corrs = []
        for j, nm in enumerate(phys_names):
            v = X_full[:, j]
            if np.std(v) < 1e-8:
                continue
            r = float(spearmanr(v, y_full).statistic) if t.startswith('thermo') else float(roc_auc_score(y_full, v) - 0.5) * 2
            corrs.append((nm, round(r, 4)))
        corrs.sort(key=lambda x: abs(x[1]), reverse=True)
        report['aa_phys_baseline'][t] = {
            'aa20_only': round(sc_aa, 4),
            'aa20_plus_phys9': round(sc_all, 4),
            'top_univariate': corrs[:8],
        }
        print(f'  [{t:12s}] AA20={sc_aa:.4f} | AA20+Phys9={sc_all:.4f} | top={corrs[:5]}')

    # 2. Extract and probe all 3 models
    bundles = {}
    base_weights = {}
    for mname, kind, ckpt in MODELS:
        print(f'\n=== Extracting {mname} ===', flush=True)
        b = extract_model_bundle(kind, ckpt, ordered)
        bundles[mname] = b
        mrep = {'geometry': {}, 'tasks': {}}
        for lname, arr in b['layers'].items():
            mrep['geometry'][lname] = geometry_stats(arr)
        print(f'  Geometry (final): {mrep["geometry"]["final"]}')

        for t in TASKS:
            ids = {sp: [seq2idx[s] for s in task_data[t][sp]['sequences']] for sp in nb.SPLITS}
            ys = {sp: np.asarray(task_data[t][sp]['targets']) for sp in nb.SPLITS}
            trep = {'layers': {}, 'regions': {}, 'zero_shot_scalars': {}, 'residual_after_aa_phys': None}

            for lname in ('emb', 'block0', 'block1', 'final'):
                X = b['layers'][lname]
                sc, w = eval_linear_probe(t, X[ids['train']], ys['train'],
                                          X[ids['val']], ys['val'],
                                          X[ids['test']], ys['test'])
                trep['layers'][lname] = round(sc, 4)
                if mname == 'V12-82688' and lname == 'final':
                    base_weights[t] = w

            # Residual after removing AA20+Phys9
            Xf = b['layers']['final']
            Xtr_r = residualize(Xf[ids['train']], Z_all[ids['train']], Z_all[ids['train']], Xf[ids['train']])
            Xva_r = residualize(Xf[ids['val']], Z_all[ids['train']], Z_all[ids['val']], Xf[ids['train']])
            Xte_r = residualize(Xf[ids['test']], Z_all[ids['train']], Z_all[ids['test']], Xf[ids['train']])
            sc_res, _ = eval_linear_probe(t, Xtr_r, ys['train'], Xva_r, ys['val'], Xte_r, ys['test'])
            trep['residual_after_aa_phys'] = round(sc_res, 4)

            # Region probing (final layer)
            for rname, Xr in b['regions'].items():
                sc_r, _ = eval_linear_probe(t, Xr[ids['train']], ys['train'],
                                            Xr[ids['val']], ys['val'],
                                            Xr[ids['test']], ys['test'])
                trep['regions'][rname] = round(sc_r, 4)

            # Zero-shot scalar correlations on test set
            S_te = np.nan_to_num(b['scalars'][ids['test']], nan=0.0, posinf=0.0, neginf=0.0)
            for j, sname in enumerate(('mean_logp', 'mean_entropy', 'hidden_l2', 'hidden_std')):
                if t.startswith('thermo'):
                    val = float(spearmanr(S_te[:, j], ys['test']).statistic)
                else:
                    val = float(roc_auc_score(ys['test'], S_te[:, j]))
                trep['zero_shot_scalars'][sname] = round(val, 4)

            mrep['tasks'][t] = trep
            print(
                f'  [{mname} | {t:12s}] layers={trep["layers"]} | '
                f'resid_noAA={trep["residual_after_aa_phys"]} | '
                f'FR={trep["regions"]["FR_all"]} CDR={trep["regions"]["CDR_all"]} CDR3={trep["regions"]["CDR3"]} | '
                f'logp={trep["zero_shot_scalars"]["mean_logp"]}',
                flush=True,
            )
        report['models'][mname] = mrep

    # 3. Direct feature drift between V12-82688 and R1 / R2 on task-aligned projection
    X_base = bundles['V12-82688']['layers']['final']
    for mname in ('VESM-MR-Nb-R1-12k', 'VESM-MR-Nb-R2-24k'):
        X_m = bundles[mname]['layers']['final']
        # Cosine similarity of sequence embeddings (mean across all Nb sequences)
        cos_seq = np.sum(X_base * X_m, axis=1) / (
            np.maximum(np.linalg.norm(X_base, axis=1), 1e-8) * np.maximum(np.linalg.norm(X_m, axis=1), 1e-8)
        )
        # How well does V12-82688's linear readout direction transfer / correlate?
        task_corr = {}
        for t in TASKS:
            ids_te = [seq2idx[s] for s in task_data[t]['test']['sequences']]
            w = base_weights[t]
            proj_base = X_base[ids_te] @ w
            proj_m = X_m[ids_te] @ w
            task_corr[t] = round(float(spearmanr(proj_base, proj_m).statistic), 4)
        report['subspace_drift'][mname] = {
            'mean_seq_cos_vs_82688': round(float(cos_seq.mean()), 4),
            'base_head_proj_spearman': task_corr,
        }
        print(f'\nDrift [{mname} vs 82688]: seq_cos={cos_seq.mean():.4f} | base_head_proj_spearman={task_corr}')

    out_path = ROOT / 'output/vesm_multiround_20261126/nb/nb_feature_attribution_analysis.json'
    out_path.write_text(json.dumps(report, indent=2) + '\n')
    print(f'\nSaved full analysis to {out_path}', flush=True)


if __name__ == '__main__':
    main()
