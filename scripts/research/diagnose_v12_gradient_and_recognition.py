"""Read-only diagnostic suite for V12-82688:
  1. Experiment 1: AdamW-preconditioned Virtual-Update Cross-Domain Harm Matrix
     across parameter groups (Full, Embeddings wte+role, Early Blocks 0-1, Top+Head)
     and matched-supervision domains (AB/oas, TCR-Full/ots, Nb/vhh, TCR-Short/tcr_rep).
  2. Experiment 2: Source-Controlled & Pair-Shuffled Recognition AUROC Audit
     comparing Real Pair vs Within-Stratum Pair-Shuffled vs Metadata-Only Group-CV
     baseline across Pooled and mixed-label V10 valid sources (Raw & Role+Length Matched).

Activate pllm, then run:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/diagnose_v12_gradient_and_recognition.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
import torch

from dllm.pipelines.immune_llada.fixed_chain.mlm import selected_loss
from dllm.pipelines.immune_llada.fixed_chain.region_mlm import corrupt as region_corrupt
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator, V12Model

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
CKPT_DIR = ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'
V10_INDEX = ROOT / 'output/immune_v10_nbheldout_20261106/data/index.json'
OUT_DIR = ROOT / 'output/diagnostics/v12_gradient_recognition_audit_20261128'

RECEPTOR_ROLES = {'antibody_heavy', 'antibody_light', 'nanobody_vhh', 'nanobody_vnar', 'tcr_alpha', 'tcr_beta'}
LIGAND_ROLES = {'antigen', 'peptide', 'mhc'}


def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = rankdata(y_score)
    pos_rank_sum = float(np.sum(ranks[y_true == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_auroc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    point = binary_auroc(y_true, y_score)
    if not math.isfinite(point):
        return point, float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        vals.append(binary_auroc(yb, y_score[idx]))
    if not vals:
        return point, float('nan'), float('nan')
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def bootstrap_mean_ci(arr: list[float] | np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    a = np.asarray(arr, dtype=np.float64)
    mean = float(np.mean(a))
    if len(a) <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = np.mean(a[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def load_valid_source_records(v10_idx: dict, source: str, limit: int | None = None, seed: int = 20261128) -> list[dict]:
    paths = [Path(s['path']) for s in v10_idx['shards'] if s['split'] == 'valid' and s['source'] == source]
    rows = []
    for p in sorted(paths):
        with p.open('r') as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    rng = np.random.default_rng(seed)
    if limit is not None and len(rows) > limit:
        chosen = rng.choice(len(rows), size=limit, replace=False)
        rows = [rows[int(i)] for i in sorted(chosen)]
    else:
        perm = rng.permutation(len(rows))
        rows = [rows[int(i)] for i in perm]
    return rows


def load_adam_preconditioner(model: V12Model, ckpt_dir: Path, device: torch.device) -> tuple[dict[str, torch.Tensor], float, dict]:
    opt = torch.load(ckpt_dir / 'optimizer.pt', map_location='cpu', weights_only=False)
    pg = opt['param_groups'][0]
    lr = float(pg['lr'])
    beta1, beta2 = pg['betas']
    eps = float(pg['eps'])
    named = list(model.named_parameters())
    if len(opt['state']) != len(named):
        raise ValueError(f"optimizer state count {len(opt['state'])} != param count {len(named)}")
    precond = {}
    steps_seen = set()
    for i, (name, param) in enumerate(named):
        st = opt['state'][i]
        v = st['exp_avg_sq'].float()
        if tuple(v.shape) != tuple(param.shape):
            raise ValueError(f"Shape mismatch for {name}: {tuple(v.shape)} vs {tuple(param.shape)}")
        step = int(st['step'].item() if torch.is_tensor(st['step']) else st['step'])
        steps_seen.add(step)
        bc2 = 1.0 - (beta2 ** step)
        denom = torch.sqrt(v / bc2) + eps
        precond[name] = (1.0 / denom).to(device=device, dtype=torch.float32)
    meta = dict(lr=lr, beta1=beta1, beta2=beta2, eps=eps, steps=sorted(steps_seen))
    return precond, lr, meta


def build_parameter_groups(model: V12Model) -> dict[str, list[str]]:
    all_names = [n for n, _ in model.named_parameters()]
    emb = [n for n in all_names if n in ('backbone.transformer.wte.weight', 'role_embeddings.weight')]
    early = [n for n in all_names if n.startswith('backbone.transformer.blocks.0.') or n.startswith('backbone.transformer.blocks.1.')]
    top_head = [
        n for n in all_names
        if (n.startswith('backbone.transformer.blocks.2.')
            or n.startswith('backbone.transformer.ln_f.')
            or n.startswith('backbone.lm_dense.')
            or n.startswith('backbone.lm_norm.')
            or n == 'backbone.lm_bias')
    ]
    union = set(emb) | set(early) | set(top_head)
    if union != set(all_names) or len(emb) + len(early) + len(top_head) != len(all_names):
        missing = set(all_names) - union
        raise ValueError(f"Parameter partition mismatch! missing={missing}")
    return {
        'Full Model': all_names,
        'Embeddings (wte+role)': emb,
        'Early Blocks (0-1)': early,
        'Top & Head (Blk2+Head)': top_head,
    }


def materialize_mlm_batches(records: list[dict], collator: V12Collator, tokenizer,
                            batch_size: int, n_batches: int, seed: int, mode: str | None = 'mlm') -> list[dict]:
    gen = torch.Generator(device='cpu').manual_seed(seed)
    out = []
    for b in range(n_batches):
        chunk = records[b * batch_size:(b + 1) * batch_size]
        raw = collator(chunk)
        corrupted = region_corrupt(raw, tokenizer, gen, mode=mode)
        out.append(corrupted)
    return out


@torch.no_grad()
def eval_batches_ce(model: V12Model, batches: list[dict], device: torch.device, micro: int = 32) -> tuple[float, int]:
    loss_sum = 0.0
    tok_sum = 0
    for batch in batches:
        n = batch['input_ids'].shape[0]
        for st in range(0, n, micro):
            part = {k: v[st:st + micro].to(device) for k, v in batch.items()}
            logits, _ = model.denoise(**model.feature_args(part))
            ls = selected_loss(logits, part['labels'])
            nt = int(part['labels'].ne(-100).sum().item())
            loss_sum += float(ls.item())
            tok_sum += nt
    return loss_sum / max(1, tok_sum), tok_sum


def compute_batch_gradient(model: V12Model, batch: dict, device: torch.device, micro: int = 32) -> tuple[dict[str, torch.Tensor], float, int]:
    model.zero_grad(set_to_none=True)
    n = batch['input_ids'].shape[0]
    total_tok = int(batch['labels'].ne(-100).sum().item())
    loss_sum_val = 0.0
    for st in range(0, n, micro):
        part = {k: v[st:st + micro].to(device) for k, v in batch.items()}
        logits, _ = model.denoise(**model.feature_args(part))
        ls = selected_loss(logits, part['labels'])
        loss_sum_val += float(ls.detach().item())
        (ls / max(1, total_tok)).backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return grads, loss_sum_val / max(1, total_tok), total_tok


def precond_dot(g1: dict[str, torch.Tensor], g2: dict[str, torch.Tensor],
                precond: dict[str, torch.Tensor], names: list[str]) -> float:
    acc = 0.0
    for n in names:
        acc += float((g1[n] * precond[n] * g2[n]).sum().item())
    return acc


def raw_dot(g1: dict[str, torch.Tensor], g2: dict[str, torch.Tensor], names: list[str]) -> float:
    acc = 0.0
    for n in names:
        acc += float((g1[n] * g2[n]).sum().item())
    return acc


def run_experiment_1(model: V12Model, precond: dict[str, torch.Tensor], lr: float,
                     v10_idx: dict, device: torch.device) -> dict:
    print('\n=== Running Experiment 1: Virtual-Update Cross-Domain Harm Matrix ===', flush=True)
    t0 = time.time()
    model.eval()  # deterministic (no dropout in V12 anyway)
    collator = V12Collator(model.config)
    groups = build_parameter_groups(model)

    # Match supervised tokens (~1,600-2,000 tokens per update batch) across all 4 domains
    domain_specs = [
        ('AB (oas)', 'oas', 48, 256),
        ('TCR-Full (ots)', 'ots', 48, 256),
        ('Nb (vhh)', 'vhh_repertoire', 96, 256),
        ('TCR-Short (rep)', 'tcr_repertoire', 512, 256),
    ]
    n_trials = 8

    update_batches = {}
    eval_batches = {}
    domain_stats = {}

    for d_idx, (label, src, upd_bs, eval_n) in enumerate(domain_specs):
        need = upd_bs * n_trials + eval_n
        recs = load_valid_source_records(v10_idx, src, limit=need, seed=20261128 + d_idx * 101)
        if len(recs) < need:
            raise ValueError(f"Insufficient valid records for {src}: {len(recs)} < {need}")
        eval_recs = recs[:eval_n]
        upd_recs = recs[eval_n:eval_n + upd_bs * n_trials]

        eval_batches[label] = materialize_mlm_batches(
            eval_recs, collator, model.tokenizer, batch_size=128, n_batches=eval_n // 128,
            seed=9000 + d_idx * 100, mode='mlm',
        )
        # Keep eval batches on GPU for ultra-fast repeated virtual-update evaluations
        eval_batches[label] = [{k: v.to(device) for k, v in b.items()} for b in eval_batches[label]]
        update_batches[label] = materialize_mlm_batches(
            upd_recs, collator, model.tokenizer, batch_size=upd_bs, n_batches=n_trials,
            seed=5000 + d_idx * 100, mode='mlm',
        )
        upd_toks = [int(b['labels'].ne(-100).sum().item()) for b in update_batches[label]]
        eval_toks = sum(int(b['labels'].ne(-100).sum().item()) for b in eval_batches[label])
        base_loss, _ = eval_batches_ce(model, eval_batches[label], device, micro=128)
        domain_stats[label] = dict(
            source=src,
            update_batch_records=upd_bs,
            n_trials=n_trials,
            update_tokens_mean=round(float(np.mean(upd_toks)), 1),
            update_tokens_std=round(float(np.std(upd_toks)), 1),
            eval_records=eval_n,
            eval_tokens=eval_toks,
            base_eval_ce=round(base_loss, 6),
        )
        print(f"  Domain {label:16s}: base_ce={base_loss:.5f}, upd_tok={np.mean(upd_toks):.0f}±{np.std(upd_toks):.0f}, eval_tok={eval_toks}", flush=True)

    # Save exact FP32 base weights on GPU for zero-overhead reset
    base_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    param_map = dict(model.named_parameters())

    # Compute held-out eval gradients once (for exact first-order linearity check & cosine comparison)
    eval_grads = {}
    for label, _, _, _ in domain_specs:
        model.zero_grad(set_to_none=True)
        tot_tok = sum(int(b['labels'].ne(-100).sum().item()) for b in eval_batches[label])
        for batch in eval_batches[label]:
            n = batch['input_ids'].shape[0]
            for st in range(0, n, 64):
                part = {k: v[st:st + 64] for k, v in batch.items()}
                logits, _ = model.denoise(**model.feature_args(part))
                ls = selected_loss(logits, part['labels'])
                (ls / max(1, tot_tok)).backward()
        eval_grads[label] = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)

    # Keep all 32 update grads directly on A100-80GB (~10 GiB total) — zero CPU<->GPU copy overhead!
    domain_names = [x[0] for x in domain_specs]
    upd_grads_gpu = {d: [] for d in domain_names}
    for d in domain_names:
        for k in range(n_trials):
            g, _, _ = compute_batch_gradient(model, update_batches[d][k], device, micro=64)
            upd_grads_gpu[d].append(g)
        print(f"  Computed {n_trials} update grads for {d}", flush=True)

    # 1A. Preconditioned & raw gradient cosine matrix (including within-domain split baseline on diagonal!)
    cosine_results = {}
    grad_norms = {gname: {} for gname in groups}
    for gname, pnames in groups.items():
        pcos_mat = {}
        rcos_mat = {}
        for d in domain_names:
            norms_p = []
            norms_r = []
            for k in range(n_trials):
                gk = upd_grads_gpu[d][k]
                norms_p.append(math.sqrt(max(0.0, precond_dot(gk, gk, precond, pnames))))
                norms_r.append(math.sqrt(max(0.0, raw_dot(gk, gk, pnames))))
            grad_norms[gname][d] = dict(
                p_norm_mean=round(float(np.mean(norms_p)), 5),
                raw_norm_mean=round(float(np.mean(norms_r)), 5),
            )
        for u in domain_names:
            pcos_mat[u] = {}
            rcos_mat[u] = {}
            for v in domain_names:
                p_vals, r_vals = [], []
                if u == v:
                    for k in range(0, n_trials, 2):
                        g1 = upd_grads_gpu[u][k]
                        g2 = upd_grads_gpu[u][k + 1]
                        d11 = precond_dot(g1, g1, precond, pnames)
                        d22 = precond_dot(g2, g2, precond, pnames)
                        d12 = precond_dot(g1, g2, precond, pnames)
                        p_vals.append(d12 / max(1e-12, math.sqrt(d11 * d22)))
                        r11 = raw_dot(g1, g1, pnames)
                        r22 = raw_dot(g2, g2, pnames)
                        r12 = raw_dot(g1, g2, pnames)
                        r_vals.append(r12 / max(1e-12, math.sqrt(r11 * r22)))
                else:
                    for k in range(n_trials):
                        g1 = upd_grads_gpu[u][k]
                        g2 = upd_grads_gpu[v][k]
                        d11 = precond_dot(g1, g1, precond, pnames)
                        d22 = precond_dot(g2, g2, precond, pnames)
                        d12 = precond_dot(g1, g2, precond, pnames)
                        p_vals.append(d12 / max(1e-12, math.sqrt(d11 * d22)))
                        r11 = raw_dot(g1, g1, pnames)
                        r22 = raw_dot(g2, g2, pnames)
                        r12 = raw_dot(g1, g2, pnames)
                        r_vals.append(r12 / max(1e-12, math.sqrt(r11 * r22)))
                pm, plo, phi = bootstrap_mean_ci(p_vals, seed=42)
                rm, rlo, rhi = bootstrap_mean_ci(r_vals, seed=42)
                pcos_mat[u][v] = dict(mean=round(pm, 4), ci_lo=round(plo, 4), ci_hi=round(phi, 4))
                rcos_mat[u][v] = dict(mean=round(rm, 4), ci_lo=round(rlo, 4), ci_hi=round(rhi, 4))
        cosine_results[gname] = dict(preconditioned=pcos_mat, raw=rcos_mat)

    # 1B. Exact Virtual-Update Cross-Domain Harm Matrix (using saved lr and AdamW preconditioner)
    step_lr = lr * 0.25
    virtual_results = {}
    linearity_pairs = []

    for gname, pnames in groups.items():
        print(f"  Virtual updates for group: {gname} ({len(pnames)} tensors)...", flush=True)
        delta_l = {u: {v: [] for v in domain_names} for u in domain_names}
        pred_dl = {u: {v: [] for v in domain_names} for u in domain_names}
        harm_ratio = {u: {v: [] for v in domain_names} for u in domain_names}

        for u in domain_names:
            for k in range(n_trials):
                gu = upd_grads_gpu[u][k]
                with torch.no_grad():
                    for n in pnames:
                        param_map[n].copy_(base_params[n] - step_lr * precond[n] * gu[n])
                dl_row = {}
                for v in domain_names:
                    new_ce, _ = eval_batches_ce(model, eval_batches[v], device, micro=128)
                    dl = new_ce - domain_stats[v]['base_eval_ce']
                    fo_pred = -step_lr * precond_dot(eval_grads[v], gu, precond, pnames)
                    dl_row[v] = dl
                    delta_l[u][v].append(dl)
                    pred_dl[u][v].append(fo_pred)
                    linearity_pairs.append((dl, fo_pred))
                with torch.no_grad():
                    for n in pnames:
                        param_map[n].copy_(base_params[n])

                self_drop = abs(dl_row[u])
                for v in domain_names:
                    harm_ratio[u][v].append(dl_row[v] / max(1e-12, self_drop))

        group_summary = {}
        for u in domain_names:
            group_summary[u] = {}
            for v in domain_names:
                dm, dlo, dhi = bootstrap_mean_ci(delta_l[u][v], seed=42)
                rm, rlo, rhi = bootstrap_mean_ci(harm_ratio[u][v], seed=42)
                pm = float(np.mean(pred_dl[u][v]))
                mean_ratio = dm / max(1e-12, abs(float(np.mean(delta_l[u][u]))))
                group_summary[u][v] = dict(
                    delta_loss_mean=round(dm, 7),
                    delta_loss_ci=[round(dlo, 7), round(dhi, 7)],
                    first_order_pred_mean=round(pm, 7),
                    harm_ratio_per_trial_mean=round(rm, 4),
                    harm_ratio_per_trial_ci=[round(rlo, 4), round(rhi, 4)],
                    harm_ratio_of_means=round(mean_ratio, 4),
                    frac_harmful=round(float(np.mean(np.array(delta_l[u][v]) > 0.0)), 3),
                )
        virtual_results[gname] = group_summary

    lp = np.asarray(linearity_pairs, dtype=np.float64)
    lin_corr = float(np.corrcoef(lp[:, 0], lp[:, 1])[0, 1])

    # 1C. Fine-grained module-level preconditioned cosine for AB vs TCR-Full & AB vs Nb & AB vs TCR-Short
    fine_modules = {
        'wte': ['backbone.transformer.wte.weight'],
        'role_emb': ['role_embeddings.weight'],
        'blk0_intra': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.0.intra_')],
        'blk0_inter': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.0.inter_')],
        'blk0_bias': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.0.') and ('score_bias' in n or 'type_feature_gate' in n)],
        'blk0_ffn': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.0.fc')],
        'blk1_intra': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.1.intra_')],
        'blk1_inter': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.1.inter_')],
        'blk1_bias': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.1.') and ('score_bias' in n or 'type_feature_gate' in n)],
        'blk1_ffn': [n for n in groups['Early Blocks (0-1)'] if n.startswith('backbone.transformer.blocks.1.fc')],
        'blk2_intra': [n for n in groups['Top & Head (Blk2+Head)'] if n.startswith('backbone.transformer.blocks.2.intra_')],
        'blk2_inter': [n for n in groups['Top & Head (Blk2+Head)'] if n.startswith('backbone.transformer.blocks.2.inter_')],
        'blk2_bias': [n for n in groups['Top & Head (Blk2+Head)'] if n.startswith('backbone.transformer.blocks.2.') and ('score_bias' in n or 'type_feature_gate' in n)],
        'blk2_ffn': [n for n in groups['Top & Head (Blk2+Head)'] if n.startswith('backbone.transformer.blocks.2.fc')],
        'lm_head': [n for n in groups['Top & Head (Blk2+Head)'] if n.startswith('backbone.lm_')],
    }
    pair_specs = [
        ('AB↔AB (null)', 'AB (oas)', 'AB (oas)'),
        ('TCRf↔TCRf (null)', 'TCR-Full (ots)', 'TCR-Full (ots)'),
        ('AB↔TCR-Full', 'AB (oas)', 'TCR-Full (ots)'),
        ('AB↔Nb', 'AB (oas)', 'Nb (vhh)'),
        ('AB↔TCR-Short', 'AB (oas)', 'TCR-Short (rep)'),
        ('TCR-Full↔TCR-Short', 'TCR-Full (ots)', 'TCR-Short (rep)'),
    ]
    fine_cos = {}
    for mname, mparams in fine_modules.items():
        fine_cos[mname] = {}
        for plabel, u, v in pair_specs:
            vals = []
            if u == v:
                for k in range(0, n_trials, 2):
                    g1 = upd_grads_gpu[u][k]
                    g2 = upd_grads_gpu[u][k + 1]
                    d11 = precond_dot(g1, g1, precond, mparams)
                    d22 = precond_dot(g2, g2, precond, mparams)
                    d12 = precond_dot(g1, g2, precond, mparams)
                    vals.append(d12 / max(1e-12, math.sqrt(d11 * d22)) if d11 > 0 and d22 > 0 else 0.0)
            else:
                for k in range(n_trials):
                    g1 = upd_grads_gpu[u][k]
                    g2 = upd_grads_gpu[v][k]
                    d11 = precond_dot(g1, g1, precond, mparams)
                    d22 = precond_dot(g2, g2, precond, mparams)
                    d12 = precond_dot(g1, g2, precond, mparams)
                    vals.append(d12 / max(1e-12, math.sqrt(d11 * d22)) if d11 > 0 and d22 > 0 else 0.0)
            mval, mlo, mhi = bootstrap_mean_ci(vals, seed=42)
            fine_cos[mname][plabel] = dict(mean=round(mval, 4), ci_lo=round(mlo, 4), ci_hi=round(mhi, 4))

    # Free cached GPU grads before Experiment 2
    del upd_grads_gpu, eval_grads, eval_batches
    torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 1)
    print(f"=== Experiment 1 finished in {elapsed}s (linearity corr={lin_corr:.5f}) ===", flush=True)
    return dict(
        step_lr=step_lr,
        saved_lr=lr,
        n_trials=n_trials,
        corruption_mode='mlm',
        linearity_corr=round(lin_corr, 6),
        domain_stats=domain_stats,
        grad_norms=grad_norms,
        cosine_by_group=cosine_results,
        virtual_update_by_group=virtual_results,
        fine_module_cosine=fine_cos,
        elapsed_s=elapsed,
    )


def extract_meta_features(records: list[dict], include_source: bool = False) -> tuple[np.ndarray, list[str]]:
    role_tuples = sorted({tuple(r.get('chain_roles', [])) for r in records})
    sources = sorted({r['_source'] for r in records})
    feats = []
    for r in records:
        roles = r.get('chain_roles', [])
        chains = r.get('chains', [])
        cmeta = r.get('chain_metadata', {})
        rec_len, lig_len, syn_tot, tot_len = 0, 0, 0, 0
        for i, (role, seq) in enumerate(zip(roles, chains)):
            L = len(seq)
            syn = sum(cmeta.get(str(i), {}).get('synthetic_residue_mask', []))
            obs = L - syn
            tot_len += L
            syn_tot += syn
            if role in RECEPTOR_ROLES:
                rec_len += obs
            else:
                lig_len += obs
        row = [
            float(rec_len),
            float(lig_len),
            float(tot_len),
            float(len(chains)),
            float(syn_tot) / max(1.0, float(tot_len)),
        ]
        rt = tuple(roles)
        for cand in role_tuples:
            row.append(1.0 if rt == cand else 0.0)
        if include_source:
            for s in sources:
                row.append(1.0 if r['_source'] == s else 0.0)
        feats.append(row)
    X = np.asarray(feats, dtype=np.float64)
    col_names = ['rec_len', 'lig_len', 'tot_len', 'n_chains', 'syn_frac'] + [f'role:{rt}' for rt in role_tuples]
    if include_source:
        col_names += [f'src:{s}' for s in sources]
    return X, col_names


def sequence_component_groups(records: list[dict]) -> np.ndarray:
    """Group records by connected components sharing either exact receptor OR exact ligand sequence
    so no receptor or ligand leaks across metadata-baseline CV folds."""
    n = len(records)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    seen_key = {}
    for i, r in enumerate(records):
        roles = r.get('chain_roles', [])
        chains = r.get('chains', [])
        cmeta = r.get('chain_metadata', {})
        rec_parts, lig_parts = [], []
        for ci, (role, seq) in enumerate(zip(roles, chains)):
            syn = cmeta.get(str(ci), {}).get('synthetic_residue_mask', [])
            obs = ''.join(aa for j, aa in enumerate(seq) if not syn or not syn[j])
            if role in RECEPTOR_ROLES:
                rec_parts.append((role, obs))
            else:
                lig_parts.append((role, obs))
        for k in (('R', tuple(sorted(rec_parts))), ('L', tuple(sorted(lig_parts)))):
            if k in seen_key:
                union(i, seen_key[k])
            else:
                seen_key[k] = i
    roots = [find(i) for i in range(n)]
    uniq = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    return np.asarray([uniq[r] for r in roots], dtype=np.int64)


def group_kfold_logreg_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                             n_splits: int = 5, l2: float = 1.0, seed: int = 42) -> tuple[float, float, float, int]:
    uniq_g = np.unique(groups)
    rng = np.random.default_rng(seed)
    # Assign groups to folds stratified by group positive count
    g_stats = []
    for g in uniq_g:
        mask = (groups == g)
        g_stats.append((int(np.sum(y[mask] == 1)), int(np.sum(mask)), int(g)))
    rng.shuffle(g_stats)
    g_stats.sort(key=lambda x: (-x[0], -x[1]))

    k = min(n_splits, len(uniq_g))
    if k < 2:
        return float('nan'), float('nan'), float('nan'), len(uniq_g)
    fold_pos = [0] * k
    fold_tot = [0] * k
    g_to_fold = {}
    for npos, ntot, g in g_stats:
        f_idx = min(range(k), key=lambda f: (fold_pos[f], fold_tot[f]))
        g_to_fold[g] = f_idx
        fold_pos[f_idx] += npos
        fold_tot[f_idx] += ntot
    fold_ids = np.asarray([g_to_fold[int(g)] for g in groups], dtype=np.int64)

    oof = np.zeros(len(y), dtype=np.float64)
    valid_oof = np.zeros(len(y), dtype=bool)
    for f in range(k):
        tr = (fold_ids != f)
        te = (fold_ids == f)
        if not te.any() or y[tr].min() == y[tr].max():
            continue
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        ytr = y[tr].astype(np.float64)
        # Class-balanced weights
        p1 = max(1e-6, float(ytr.mean()))
        sw = np.where(ytr > 0.5, 0.5 / p1, 0.5 / max(1e-6, 1.0 - p1))
        d = Xtr.shape[1]

        def obj_and_grad(w):
            coef, bias = w[:-1], w[-1]
            z = np.clip(Xtr @ coef + bias, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = float(np.mean(sw * (np.logaddexp(0.0, z) - ytr * z)) + 0.5 * l2 * np.sum(coef ** 2) / len(ytr))
            err = sw * (p - ytr) / len(ytr)
            g_coef = Xtr.T @ err + (l2 / len(ytr)) * coef
            g_bias = float(np.sum(err))
            return loss, np.concatenate([g_coef, [g_bias]])

        res = minimize(obj_and_grad, np.zeros(d + 1), jac=True, method='L-BFGS-B', options={'maxiter': 200})
        w = res.x
        oof[te] = Xte @ w[:-1] + w[-1]
        valid_oof[te] = True

    if not valid_oof.any() or y[valid_oof].min() == y[valid_oof].max():
        return float('nan'), float('nan'), float('nan'), len(uniq_g)
    pt, lo, hi = bootstrap_auroc_ci(y[valid_oof], oof[valid_oof], n_boot=500, seed=seed)
    return pt, lo, hi, len(uniq_g)


@torch.no_grad()
def score_recognition_records(model: V12Model, collator: V12Collator, records: list[dict],
                              device: torch.device, batch_size: int = 32) -> np.ndarray:
    bind_id = model.tokenizer.special_id('<binding>')
    nonbind_id = model.tokenizer.special_id('<nonbinding>')
    mask_id = model.tokenizer.mask_token_id
    scores = np.full(len(records), np.nan, dtype=np.float64)
    for st in range(0, len(records), batch_size):
        chunk = records[st:st + batch_size]
        raw = collator(chunk)
        rel_m = raw['explicit_relation_mask'].bool()
        raw['input_ids'] = raw['input_ids'].masked_fill(rel_m, mask_id)
        dev = {k: v.to(device) for k, v in raw.items()}
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model.denoise(**model.feature_args(dev))
        logits = logits.float().cpu()
        for i in range(len(chunk)):
            pos = rel_m[i].nonzero(as_tuple=False).flatten()
            if len(pos) == 1:
                p_i = int(pos[0])
                scores[st + i] = float(logits[i, p_i, bind_id] - logits[i, p_i, nonbind_id])
    return scores


def shuffle_ligands_within_strata(records: list[dict], seed: int) -> tuple[list[dict], float]:
    """Within each (source, chain_roles, length-quartile) stratum, permute ligand chains
    across records while preserving receptor chains and ground-truth labels."""
    rng = np.random.default_rng(seed)
    by_stratum = defaultdict(list)
    for idx, r in enumerate(records):
        roles = tuple(r.get('chain_roles', []))
        lig_len = sum(len(c) for role, c in zip(roles, r['chains']) if role in LIGAND_ROLES)
        by_stratum[(r['_source'], roles)].append((idx, lig_len))

    shuffled = [copy.deepcopy(r) for r in records]
    changed = 0
    total = 0
    for key, items in by_stratum.items():
        if len(items) < 2:
            continue
        # Sub-bin by ligand length into quartiles (min 8 per bin) so shuffling preserves length distribution!
        items.sort(key=lambda x: x[1])
        n = len(items)
        n_bins = max(1, min(4, n // 8))
        bins = [items[i * n // n_bins:(i + 1) * n // n_bins] for i in range(n_bins)]
        for b_items in bins:
            idxs = [x[0] for x in b_items]
            m = len(idxs)
            if m < 2:
                continue
            # Derangement attempt (prefer different ligand sequence)
            perm = np.arange(m)
            for _ in range(20):
                perm = rng.permutation(m)
                if not np.any(perm == np.arange(m)):
                    break
            if np.any(perm == np.arange(m)):
                perm = np.roll(np.arange(m), 1)
            for pos_i, dst_idx in enumerate(idxs):
                src_idx = idxs[int(perm[pos_i])]
                src_r = records[src_idx]
                dst_r = shuffled[dst_idx]
                orig_lig = [dst_r['chains'][ci] for ci, role in enumerate(dst_r['chain_roles']) if role in LIGAND_ROLES]
                new_lig = [src_r['chains'][ci] for ci, role in enumerate(src_r['chain_roles']) if role in LIGAND_ROLES]
                # Copy ligand chains and their chain_metadata
                dst_cmeta = dst_r.get('chain_metadata', {})
                src_cmeta = src_r.get('chain_metadata', {})
                for ci, role in enumerate(dst_r['chain_roles']):
                    if role in LIGAND_ROLES:
                        dst_r['chains'][ci] = src_r['chains'][ci]
                        if str(ci) in src_cmeta:
                            dst_cmeta[str(ci)] = copy.deepcopy(src_cmeta[str(ci)])
                        elif str(ci) in dst_cmeta:
                            del dst_cmeta[str(ci)]
                total += 1
                if new_lig != orig_lig:
                    changed += 1
    return shuffled, changed / max(1, total)


def match_role_and_length(records: list[dict], max_len_diff: int = 30, seed: int = 42) -> list[dict]:
    """1:1 greedy nearest-length matching within identical chain_roles tuple."""
    rng = np.random.default_rng(seed)
    by_role = defaultdict(lambda: {'binding': [], 'nonbinding': []})
    for r in records:
        rel = (r.get('labels') or {}).get('relation')
        if rel in ('binding', 'nonbinding'):
            by_role[tuple(r.get('chain_roles', []))][rel].append(r)

    matched = []
    for role_t, buckets in sorted(by_role.items()):
        pos = buckets['binding']
        neg = buckets['nonbinding']
        if not pos or not neg:
            continue
        minor, major = (pos, neg) if len(pos) <= len(neg) else (neg, pos)
        # Shuffle minor to remove ordering artifacts
        m_perm = rng.permutation(len(minor))
        minor = [minor[int(i)] for i in m_perm]
        major_lens = [sum(len(c) for c in r['chains']) for r in major]
        used = [False] * len(major)
        for mr in minor:
            ml = sum(len(c) for c in mr['chains'])
            best_j, best_diff = -1, max_len_diff + 1
            for j, jl in enumerate(major_lens):
                if used[j]:
                    continue
                diff = abs(jl - ml)
                if diff < best_diff:
                    best_diff = diff
                    best_j = j
            if best_j >= 0:
                used[best_j] = True
                matched.append(mr)
                matched.append(major[best_j])
    return matched


def run_experiment_2(model: V12Model, v10_idx: dict, device: torch.device) -> dict:
    print('\n=== Running Experiment 2: Source-Controlled & Pair-Shuffled Recognition Audit ===', flush=True)
    t0 = time.time()
    model.eval()
    collator = V12Collator(model.config)

    # Load ALL valid recognition records across all valid shards
    recog_by_source = defaultdict(list)
    for s in v10_idx['shards']:
        if s['split'] != 'valid':
            continue
        src = s['source']
        with Path(s['path']).open('r') as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rel = (r.get('labels') or {}).get('relation')
                if rel in ('binding', 'nonbinding'):
                    r['_source'] = src
                    recog_by_source[src].append(r)

    # Build evaluation cohorts:
    # 1) Pooled (cap asd_antibody positives at 2000 stratified so asd_antibody doesn't make pooled 90% single source;
    #    also evaluate full-valid proportions? Let's cap asd_antibody binding to 2000 stratified + keep ALL other valid recog!)
    rng = np.random.default_rng(20261128)
    asd_all = recog_by_source['asd_antibody']
    asd_pos = [r for r in asd_all if r['labels']['relation'] == 'binding']
    asd_neg = [r for r in asd_all if r['labels']['relation'] == 'nonbinding']
    # Stratified sample 2000 positives from asd_antibody
    chosen_pos = rng.choice(len(asd_pos), size=min(2000, len(asd_pos)), replace=False)
    asd_raw_sample = [asd_pos[int(i)] for i in sorted(chosen_pos)] + asd_neg

    # Build exact 1:1 role+length matched set for asd_antibody using ALL 21,508 positives!
    asd_matched = match_role_and_length(asd_all, max_len_diff=30, seed=42)
    tcr_papers_all = recog_by_source['tcr_papers']
    tcr_papers_matched = match_role_and_length(tcr_papers_all, max_len_diff=30, seed=42)
    trait_all = recog_by_source['trait']
    trait_matched = match_role_and_length(trait_all, max_len_diff=30, seed=42)

    pooled = list(asd_raw_sample)
    for src, recs in sorted(recog_by_source.items()):
        if src != 'asd_antibody':
            pooled.extend(recs)

    cohorts = [
        ('Pooled (all valid)', pooled, True),
        ('asd_antibody (raw)', asd_raw_sample, False),
        ('asd_antibody (matched)', asd_matched, False),
        ('tcr_papers (raw)', tcr_papers_all, False),
        ('tcr_papers (matched)', tcr_papers_matched, False),
        ('trait (raw)', trait_all, False),
        ('trait (matched)', trait_matched, False),
    ]

    results = {}
    n_shuffles = 5
    for cname, recs, inc_src in cohorts:
        y = np.asarray([1 if r['labels']['relation'] == 'binding' else 0 for r in recs], dtype=np.int64)
        pos_lens = [sum(len(c) for c in r['chains']) for r, yi in zip(recs, y) if yi == 1]
        neg_lens = [sum(len(c) for c in r['chains']) for r, yi in zip(recs, y) if yi == 0]

        # 1. Real Pair AUROC
        real_scores = score_recognition_records(model, collator, recs, device, batch_size=32)
        valid_mask = np.isfinite(real_scores)
        real_pt, real_lo, real_hi = bootstrap_auroc_ci(y[valid_mask], real_scores[valid_mask], n_boot=500, seed=42)

        # 2. Within-Stratum Pair-Shuffled AUROC (5 seeds)
        shuf_aurocs = []
        shuf_changed = []
        for s_i in range(n_shuffles):
            shuf_recs, ch_rate = shuffle_ligands_within_strata(recs, seed=1000 + s_i)
            shuf_scores = score_recognition_records(model, collator, shuf_recs, device, batch_size=32)
            vm = np.isfinite(shuf_scores)
            shuf_aurocs.append(binary_auroc(y[vm], shuf_scores[vm]))
            shuf_changed.append(ch_rate)
        shuf_mean = float(np.mean(shuf_aurocs))
        shuf_std = float(np.std(shuf_aurocs))

        # 3. Metadata-Only Baseline (5-fold Group CV)
        X_meta, feat_names = extract_meta_features(recs, include_source=inc_src)
        grp = sequence_component_groups(recs)
        meta_pt, meta_lo, meta_hi, n_groups = group_kfold_logreg_auroc(X_meta, y, grp, n_splits=5, l2=1.0, seed=42)

        # Also check score distributions for pos vs neg
        pos_sc = float(np.mean(real_scores[valid_mask & (y == 1)]))
        neg_sc = float(np.mean(real_scores[valid_mask & (y == 0)]))

        results[cname] = dict(
            n_total=len(recs),
            n_pos=int(np.sum(y == 1)),
            n_neg=int(np.sum(y == 0)),
            n_seq_groups=int(n_groups),
            pos_len_med=float(np.median(pos_lens)) if pos_lens else float('nan'),
            neg_len_med=float(np.median(neg_lens)) if neg_lens else float('nan'),
            real_auroc=round(real_pt, 4),
            real_ci=[round(real_lo, 4), round(real_hi, 4)],
            shuffled_auroc_mean=round(shuf_mean, 4),
            shuffled_auroc_std=round(shuf_std, 4),
            shuffled_auroc_runs=[round(x, 4) for x in shuf_aurocs],
            shuffled_ligand_changed_frac=round(float(np.mean(shuf_changed)), 4),
            pair_shuffle_drop=round(real_pt - shuf_mean, 4),
            meta_auroc=round(meta_pt, 4) if math.isfinite(meta_pt) else None,
            meta_ci=[round(meta_lo, 4), round(meta_hi, 4)] if math.isfinite(meta_pt) else None,
            mean_logit_diff_pos=round(pos_sc, 4),
            mean_logit_diff_neg=round(neg_sc, 4),
        )
        print(
            f"  {cname:24s} (n={len(recs):4d}, +{int(np.sum(y==1))}/-{int(np.sum(y==0))}, medL={np.median(pos_lens):.0f}/{np.median(neg_lens):.0f}): "
            f"Real={real_pt:.4f} | Shuf={shuf_mean:.4f}±{shuf_std:.4f} (drop={real_pt-shuf_mean:+.4f}) | Meta={meta_pt:.4f}",
            flush=True,
        )

    elapsed = round(time.time() - t0, 1)
    print(f"=== Experiment 2 finished in {elapsed}s ===", flush=True)
    return dict(cohorts=results, n_shuffles=n_shuffles, elapsed_s=elapsed)


def plot_experiment_1(exp1: dict, out_dir: Path):
    domains = list(exp1['domain_stats'].keys())
    groups = list(exp1['virtual_update_by_group'].keys())

    # Figure 1A: 2x2 Faceted Virtual-Update Cross-Domain Harm Matrix
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0), dpi=200)
    axes = axes.flatten()
    vmax = 0.65
    for ax, gname in zip(axes, groups):
        mat = np.zeros((len(domains), len(domains)))
        ann = [['' for _ in domains] for _ in domains]
        for i, u in enumerate(domains):
            for j, v in enumerate(domains):
                cell = exp1['virtual_update_by_group'][gname][u][v]
                val = cell['harm_ratio_of_means']
                lo, hi = cell['harm_ratio_per_trial_ci']
                mat[i, j] = val
                sign = '+' if val > 0 else ''
                if i == j:
                    ann[i][j] = f"{val:.2f}\n(self)"
                else:
                    ann[i][j] = f"{sign}{val:.2f}\n[{lo:+.2f},{hi:+.2f}]"
        im = ax.imshow(mat, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
        ax.set_xticks(range(len(domains)))
        ax.set_yticks(range(len(domains)))
        ax.set_xticklabels([d.split(' ')[0] for d in domains], fontsize=9.5, fontweight='bold')
        ax.set_yticklabels([d.split(' ')[0] for d in domains], fontsize=9.5, fontweight='bold')
        ax.set_xlabel('Evaluated Held-Out Domain', fontsize=9.5)
        ax.set_ylabel('Virtual Update Domain', fontsize=9.5)
        ax.set_title(gname, fontsize=11, fontweight='bold', pad=8)
        for i in range(len(domains)):
            for j in range(len(domains)):
                color = 'white' if abs(mat[i, j]) > 0.38 else '#111111'
                ax.text(j, i, ann[i][j], ha='center', va='center', fontsize=8.2, color=color, fontweight='bold' if i != j else 'normal')

    cbar_ax = fig.add_axes([0.92, 0.14, 0.02, 0.72])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label(r'Cross-Domain Interference Ratio $\Delta L_{v\leftarrow u} / |\Delta L_{u\leftarrow u}|$' + '\n(Blue < 0: Synergy | Red > 0: Harm)', fontsize=10)
    fig.suptitle(
        'Experiment 1: V12-82688 AdamW-Preconditioned Virtual-Update Cross-Domain Harm\n'
        f'(Matched MLM task & token scale, K={exp1["n_trials"]} disjoint batches, linearity r={exp1["linearity_corr"]:.4f})',
        fontsize=12.5, fontweight='bold', y=0.97,
    )
    plt.subplots_adjust(left=0.09, right=0.89, top=0.88, bottom=0.08, wspace=0.28, hspace=0.34)
    fig.savefig(out_dir / 'exp1_virtual_update_harm_heatmap.png', dpi=200)
    fig.savefig(out_dir / 'exp1_virtual_update_harm_heatmap.pdf')
    plt.close(fig)

    # Figure 1B: Fine-grained Module-level Adam-Preconditioned Gradient Cosine Heatmap
    mod_names = list(exp1['fine_module_cosine'].keys())
    pair_names = list(exp1['fine_module_cosine'][mod_names[0]].keys())
    cmat = np.zeros((len(mod_names), len(pair_names)))
    for i, m in enumerate(mod_names):
        for j, p in enumerate(pair_names):
            cmat[i, j] = exp1['fine_module_cosine'][m][p]['mean']

    fig, ax = plt.subplots(figsize=(10.5, 7.5), dpi=200)
    im = ax.imshow(cmat, cmap='RdBu', vmin=-0.5, vmax=0.8, aspect='auto')
    ax.set_xticks(range(len(pair_names)))
    ax.set_yticks(range(len(mod_names)))
    ax.set_xticklabels(pair_names, rotation=22, ha='right', fontsize=9.5, fontweight='bold')
    ax.set_yticklabels(mod_names, fontsize=9.5, fontweight='bold')
    for i in range(len(mod_names)):
        for j in range(len(pair_names)):
            val = cmat[i, j]
            color = 'white' if (val > 0.45 or val < -0.25) else '#111111'
            ax.text(j, i, f"{val:+.3f}", ha='center', va='center', fontsize=8.2, color=color, fontweight='bold')
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cb.set_label(r'AdamW-Preconditioned Gradient Cosine $\cos_P(g_u, g_v)$', fontsize=10)
    ax.set_title(
        'Experiment 1b: Module-Level Preconditioned Gradient Cosine (Within-Domain Null vs Cross-Domain)\n'
        'V12-82688 (Matched MLM task; Negative = Directional Conflict, Positive = Alignment)',
        fontsize=11.5, fontweight='bold', pad=10,
    )
    plt.tight_layout()
    fig.savefig(out_dir / 'exp1b_module_gradient_cosine.png', dpi=200)
    fig.savefig(out_dir / 'exp1b_module_gradient_cosine.pdf')
    plt.close(fig)


def plot_experiment_2(exp2: dict, out_dir: Path):
    cohorts = list(exp2['cohorts'].keys())
    x = np.arange(len(cohorts))

    real_y, real_lo, real_hi = [], [], []
    shuf_y, shuf_sd = [], []
    meta_y, meta_lo, meta_hi = [], [], []
    labels = []

    for c in cohorts:
        d = exp2['cohorts'][c]
        real_y.append(d['real_auroc'])
        real_lo.append(d['real_auroc'] - d['real_ci'][0])
        real_hi.append(d['real_ci'][1] - d['real_auroc'])
        shuf_y.append(d['shuffled_auroc_mean'])
        shuf_sd.append(d['shuffled_auroc_std'])
        if d['meta_auroc'] is not None:
            meta_y.append(d['meta_auroc'])
            meta_lo.append(d['meta_auroc'] - d['meta_ci'][0])
            meta_hi.append(d['meta_ci'][1] - d['meta_auroc'])
        else:
            meta_y.append(np.nan)
            meta_lo.append(0.0)
            meta_hi.append(0.0)
        labels.append(f"{c}\n(n={d['n_total']}, +{d['n_pos']}/-{d['n_neg']})")

    fig, ax = plt.subplots(figsize=(12.2, 5.8), dpi=200)
    ax.axhline(0.5, color='#888888', linestyle='--', linewidth=1.1, label='Random (0.50)')

    dx = 0.22
    ax.errorbar(x - dx, real_y, yerr=[real_lo, real_hi], fmt='o', markersize=8, capsize=4,
                color='#1f77b4', elinewidth=1.8, label='V12-82688 Real Pair (95% CI)')
    ax.errorbar(x, shuf_y, yerr=shuf_sd, fmt='s', markersize=7.5, capsize=4,
                color='#d62728', elinewidth=1.8, label='V12-82688 Within-Stratum Pair-Shuffled (mean±SD, 5x)')
    ax.errorbar(x + dx, meta_y, yerr=[meta_lo, meta_hi], fmt='^', markersize=8, capsize=4,
                color='#2ca02c', elinewidth=1.8, label='Metadata-Only Baseline (5-fold Group CV, 95% CI)')

    for i in range(len(cohorts)):
        ax.text(x[i] - dx, real_y[i] + 0.025, f"{real_y[i]:.3f}", ha='center', va='bottom', fontsize=8.0, color='#1f77b4', fontweight='bold')
        ax.text(x[i], shuf_y[i] - 0.032, f"{shuf_y[i]:.3f}", ha='center', va='top', fontsize=8.0, color='#d62728', fontweight='bold')
        if math.isfinite(meta_y[i]):
            ax.text(x[i] + dx, meta_y[i] + 0.025, f"{meta_y[i]:.3f}", ha='center', va='bottom', fontsize=8.0, color='#2ca02c', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha='right', fontsize=8.8)
    ax.set_ylim(0.35, 1.07)
    ax.set_ylabel('Binding vs Nonbinding AUROC', fontsize=10.5, fontweight='bold')
    ax.set_title(
        'Experiment 2: Source-Controlled & Pair-Shuffled Recognition Audit (V12-82688 on V10 Valid)\n'
        'Separating True Receptor-Ligand Pairing Signal from Source / Layout / Length Shortcuts',
        fontsize=11.5, fontweight='bold', pad=10,
    )
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.legend(loc='lower left', fontsize=8.8, frameon=True)
    plt.tight_layout()
    fig.savefig(out_dir / 'exp2_recognition_source_controlled_auroc.png', dpi=200)
    fig.savefig(out_dir / 'exp2_recognition_source_controlled_auroc.pdf')
    plt.close(fig)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}, Loading V12-82688 from {CKPT_DIR}', flush=True)
    v10_idx = json.loads(V10_INDEX.read_text())
    model = V12Model.from_pretrained(CKPT_DIR).to(device=device, dtype=torch.float32)
    precond, lr, opt_meta = load_adam_preconditioner(model, CKPT_DIR, device)
    print(f'Loaded optimizer.pt preconditioner: {opt_meta}', flush=True)

    exp1 = run_experiment_1(model, precond, lr, v10_idx, device)
    exp2 = run_experiment_2(model, v10_idx, device)

    plot_experiment_1(exp1, OUT_DIR)
    plot_experiment_2(exp2, OUT_DIR)

    report = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint=str(CKPT_DIR),
        v10_index=str(V10_INDEX),
        optimizer_meta=opt_meta,
        experiment_1=exp1,
        experiment_2=exp2,
        figures=[
            str(OUT_DIR / 'exp1_virtual_update_harm_heatmap.png'),
            str(OUT_DIR / 'exp1b_module_gradient_cosine.png'),
            str(OUT_DIR / 'exp2_recognition_source_controlled_auroc.png'),
        ],
    )
    (OUT_DIR / 'diagnostic_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'\nAll results and figures saved to {OUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
