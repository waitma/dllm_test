"""Comprehensive Specificity (HD-Flu-CoV) hyperparameter sweep on our V14.1 checkpoints.

Run (local A100, using protenix_abtcr):
  /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/sweep_specificity_hparams_20261202.py

Sweeps all major probe hyperparameters on frozen clean representations across 5 representative
V14.1 checkpoints (Diff 77M 21k/33k, BERT 77M 43k/65k, BERT 300M 11k):
  - Pooling: global_mean (1280), hl_mean (2560), hl_mean_max (5120), hl_mean_std (5120), hl_mean_max_std (7680)
  - Feature normalization (train-fold only): none, standard, l2
  - Head architecture: linear, logreg (C grid), esm_tanh (1280/2560), mlp_gelu_ln (512/1024), mlp_2layer (1024->256)
  - Optimizer & training: lr, batch_size, dropout, weight_decay, scheduler (linear/cosine), label_smoothing, epochs

Protocol discipline (zero test-set selection):
  For every config and every outer fold k=0..4, an inner stratified 85/15 train/val split inside
  train_k selects the early-stop epoch (by inner_val accuracy, tie-break inner_val loss). The model
  is then retrained on full train_k for that selected epoch and evaluated ONCE on test_k.
  We also compute a strict nested 5-fold CV score where each outer fold independently selects the
  single best config using ONLY inner_val metrics.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path("/project_c20250601/251105016/project/dllm_test")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from downstream.grammar.ab_fv_input import adapt_pairs
from downstream.grammar.ab_probes import load_specificity
from downstream.ophiuchus_eval.specificity import _metrics
from downstream.v13_v14_eval import backbone_for, load_any

OUT_DIR = ROOT / "output/diagnostics/specificity_hparam_sweep_20261202"

CHECKPOINTS = [
    (
        "v14_1_diff_77m_21k",
        ROOT / "output/downstream_generation/v14_1_paper_eval_20261201_latest/checkpoints/v14_1_diff_77m",
    ),
    (
        "v14_1_diff_77m_33k",
        ROOT / "output/downstream_generation/v14_1_all_checkpoints_20261202/v14_1_diff_77m/step-33000/checkpoints/v14_1_diff_77m",
    ),
    (
        "v14_1_bert_77m_65k",
        ROOT / "output/downstream_generation/v14_1_all_checkpoints_20261202/v14_1_bert_77m/step-65000/checkpoints/v14_1_bert_77m",
    ),
    (
        "v14_1_bert_300m_11k",
        ROOT / "output/downstream_generation/v14_1_all_checkpoints_20261202/v14_1_bert_300m/step-11000/checkpoints/v14_1_bert_300m",
    ),
]


def extract_multi_pool_features(
    name: str, ckpt_path: Path, pairs: list[tuple[str, str]], batch_size: int = 16, device: str = "cuda"
) -> tuple[dict[str, torch.Tensor], dict]:
    cache_path = OUT_DIR / f"features_{name}.pt"
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return payload["features"], payload["identity"]

    model, identity = load_any(ckpt_path, device=device)
    bb = backbone_for(model, identity, batch_size=batch_size)
    records = [
        BioSeqRecord(
            [BioSeqChain(h, "antibody_heavy"), BioSeqChain(l, "antibody_light")],
            task_type="antibody",
            source="specificity_hparam_sweep",
        )
        for h, l in pairs
    ]
    h_role = CHAIN_ROLE_TO_ID["antibody_heavy"]
    l_role = CHAIN_ROLE_TO_ID["antibody_light"]

    buf = {k: [] for k in ("global_mean", "h_mean", "l_mean", "h_max", "l_max", "h_std", "l_std")}
    for start in range(0, len(records), batch_size):
        batch = bb.collator(records[start : start + batch_size])
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        hidden, _ = bb._final_hidden(batch)
        h32 = hidden.float()

        obs = batch["residue_mask"] & batch["attention_mask"]
        hm = obs & batch["role_ids"].eq(h_role)
        lm = obs & batch["role_ids"].eq(l_role)
        assert torch.equal(hm.sum(1) + lm.sum(1), obs.sum(1))

        g_mean = h32.masked_fill(~obs[..., None], 0.0).sum(1) / obs.sum(1, keepdim=True)
        h_mean = h32.masked_fill(~hm[..., None], 0.0).sum(1) / hm.sum(1, keepdim=True)
        l_mean = h32.masked_fill(~lm[..., None], 0.0).sum(1) / lm.sum(1, keepdim=True)

        h_max = h32.masked_fill(~hm[..., None], -1e9).max(1).values
        l_max = h32.masked_fill(~lm[..., None], -1e9).max(1).values

        h_var = ((h32 - h_mean[:, None, :]) ** 2).masked_fill(~hm[..., None], 0.0).sum(1) / hm.sum(1, keepdim=True)
        l_var = ((h32 - l_mean[:, None, :]) ** 2).masked_fill(~lm[..., None], 0.0).sum(1) / lm.sum(1, keepdim=True)
        h_std = torch.sqrt(h_var.clamp_min(1e-8))
        l_std = torch.sqrt(l_var.clamp_min(1e-8))

        buf["global_mean"].append(g_mean.cpu())
        buf["h_mean"].append(h_mean.cpu())
        buf["l_mean"].append(l_mean.cpu())
        buf["h_max"].append(h_max.cpu())
        buf["l_max"].append(l_max.cpu())
        buf["h_std"].append(h_std.cpu())
        buf["l_std"].append(l_std.cpu())

    del model, bb
    torch.cuda.empty_cache()

    raw = {k: torch.cat(v, dim=0) for k, v in buf.items()}
    feats = {
        "global_mean": raw["global_mean"],
        "hl_mean": torch.cat([raw["h_mean"], raw["l_mean"]], dim=-1),
        "hl_mean_max": torch.cat([raw["h_mean"], raw["h_max"], raw["l_mean"], raw["l_max"]], dim=-1),
        "hl_mean_std": torch.cat([raw["h_mean"], raw["h_std"], raw["l_mean"], raw["l_std"]], dim=-1),
        "hl_mean_max_std": torch.cat(
            [raw["h_mean"], raw["h_max"], raw["h_std"], raw["l_mean"], raw["l_max"], raw["l_std"]], dim=-1
        ),
    }
    for k, t in feats.items():
        assert t.shape[0] == len(pairs) and torch.isfinite(t).all(), k
    ident_slim = {k: identity[k] for k in ("checkpoint", "step", "model_sha256", "architecture_version", "parameter_count")}
    ident_slim["hl_cosine_sim_mean"] = float(F.cosine_similarity(raw["h_mean"], raw["l_mean"], dim=-1).mean())
    torch.save({"features": feats, "identity": ident_slim}, cache_path)
    return feats, ident_slim


def build_head(head_type: str, in_dim: int, dropout: float) -> nn.Module:
    if head_type == "linear":
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, 3))
    if head_type == "esm_tanh_1280":
        return nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, 1280), nn.Tanh(), nn.Dropout(dropout), nn.Linear(1280, 3)
        )
    if head_type == "esm_tanh_2560":
        return nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, 2560), nn.Tanh(), nn.Dropout(dropout), nn.Linear(2560, 3)
        )
    if head_type == "mlp_gelu_ln_512":
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 3),
        )
    if head_type == "mlp_gelu_ln_1024":
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 3),
        )
    if head_type == "mlp_2layer_1024_256":
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 3),
        )
    raise ValueError(f"Unknown head_type: {head_type}")


def normalize_split(x_tr: torch.Tensor, x_ev: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "none":
        return x_tr, x_ev
    if mode == "standard":
        mean = x_tr.mean(dim=0, keepdim=True)
        std = x_tr.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        return (x_tr - mean) / std, (x_ev - mean) / std
    if mode == "l2":
        return F.normalize(x_tr, p=2, dim=-1), F.normalize(x_ev, p=2, dim=-1)
    raise ValueError(f"Unknown norm mode: {mode}")


def _lr_mult(step: int, total_steps: int, warmup_steps: int, sched: str) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    if sched == "linear":
        return max(0.0, 1.0 - prog)
    if sched == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    raise ValueError(f"Unknown sched: {sched}")


def train_gpu_head(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_ev: torch.Tensor,
    y_ev: torch.Tensor | None,
    *,
    head_type: str,
    lr: float,
    batch_size: int,
    dropout: float,
    weight_decay: float,
    scheduler: str,
    label_smoothing: float,
    max_epochs: int,
    seed: int,
    device: str = "cuda",
    early_stop: bool = True,
    patience: int = 25,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    n = x_tr.shape[0]
    head = build_head(head_type, x_tr.shape[1], dropout).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = (n + batch_size - 1) // batch_size
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = int(0.1 * total_steps)
    gen = torch.Generator(device=device).manual_seed(seed)

    best_score = (-1.0, float("-inf"))  # (val_acc, -val_loss)
    best_epoch = max_epochs
    best_pred = None
    best_val_loss = None
    no_imp = 0
    step = 0
    y_ev_np = y_ev.cpu().numpy() if y_ev is not None else None

    for ep in range(1, max_epochs + 1):
        head.train()
        perm = torch.randperm(n, generator=gen, device=device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            mult = _lr_mult(step, total_steps, warmup_steps, scheduler)
            opt.param_groups[0]["lr"] = lr * mult
            opt.zero_grad(set_to_none=True)
            logits = head(x_tr[idx])
            loss = F.cross_entropy(logits, y_tr[idx], label_smoothing=label_smoothing)
            loss.backward()
            opt.step()
            step += 1

        if early_stop and y_ev is not None:
            head.eval()
            with torch.no_grad():
                ev_logits = head(x_ev)
                ev_loss = float(F.cross_entropy(ev_logits, y_ev).item())
                ev_pred_t = ev_logits.argmax(dim=-1)
                ev_acc = float((ev_pred_t == y_ev).float().mean().item())
            key = (ev_acc, -ev_loss)
            if key > best_score:
                best_score = key
                best_epoch = ep
                best_pred = ev_pred_t.cpu().numpy()
                best_val_loss = ev_loss
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    if early_stop and y_ev is not None:
        best_metrics = {**_metrics(y_ev_np, best_pred), "val_loss": best_val_loss}
    else:
        head.eval()
        with torch.no_grad():
            ev_logits = head(x_ev)
            ev_pred = ev_logits.argmax(dim=-1).cpu().numpy()
        best_metrics = _metrics(y_ev_np, ev_pred) if y_ev_np is not None else {}
        best_epoch = max_epochs

    return {"best_epoch": best_epoch, "metrics": best_metrics}


def eval_config_5fold(
    feats: dict[str, torch.Tensor],
    y_cpu: torch.Tensor,
    folds: list[tuple[np.ndarray, np.ndarray]],
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    cfg: dict,
    device: str = "cuda",
) -> dict:
    x_all = feats[cfg["pool"]]
    y_np = y_cpu.numpy()

    if cfg["head"] == "logreg":
        iv_list, te_list = [], []
        c_val = cfg["C"]
        for k, (tr, te) in enumerate(folds):
            itr, iva = inner_splits[k]
            x_itr_t, x_iva_t = normalize_split(x_all[itr], x_all[iva], cfg["norm"])
            clf_iv = LogisticRegression(C=c_val, max_iter=2000, random_state=42 + k)
            clf_iv.fit(x_itr_t.numpy(), y_np[itr])
            iv_m = _metrics(y_np[iva], clf_iv.predict(x_iva_t.numpy()))
            iv_list.append(iv_m)

            x_tr_t, x_te_t = normalize_split(x_all[tr], x_all[te], cfg["norm"])
            clf = LogisticRegression(C=c_val, max_iter=2000, random_state=42 + k)
            clf.fit(x_tr_t.numpy(), y_np[tr])
            te_m = _metrics(y_np[te], clf.predict(x_te_t.numpy()))
            te_list.append(te_m)
        return {
            "cfg": cfg,
            "inner_val_mean": {m: float(np.mean([r[m] for r in iv_list])) for m in ("accuracy", "f1_macro", "mcc")},
            "outer_test_mean": {m: float(np.mean([r[m] for r in te_list])) for m in ("accuracy", "f1_macro", "mcc")},
            "outer_test_sd": {m: float(np.std([r[m] for r in te_list], ddof=1)) for m in ("accuracy", "f1_macro", "mcc")},
            "mean_selected_epoch": None,
            "per_fold_inner_val": iv_list,
            "per_fold_outer_test": te_list,
        }

    iv_list, te_list, ep_list = [], [], []
    y_gpu = y_cpu.to(device)
    x_gpu = x_all.to(device)
    fixed_last = cfg.get("fixed_last", False)

    for k, (tr, te) in enumerate(folds):
        itr, iva = inner_splits[k]
        # 1) Inner-val epoch selection (never sees te)
        x_itr_n, x_iva_n = normalize_split(x_gpu[itr], x_gpu[iva], cfg["norm"])
        iv_res = train_gpu_head(
            x_itr_n,
            y_gpu[itr],
            x_iva_n,
            y_gpu[iva],
            head_type=cfg["head"],
            lr=cfg["lr"],
            batch_size=cfg["bs"],
            dropout=cfg["dropout"],
            weight_decay=cfg["wd"],
            scheduler=cfg["sched"],
            label_smoothing=cfg["ls"],
            max_epochs=cfg["max_ep"],
            seed=42 + k,
            device=device,
            early_stop=not fixed_last,
            patience=cfg.get("patience", 30),
        )
        sel_ep = cfg["max_ep"] if fixed_last else max(5, iv_res["best_epoch"])
        iv_list.append(iv_res["metrics"])
        ep_list.append(sel_ep)

        # 2) Retrain on full train_k for sel_ep and evaluate ONCE on test_k
        x_tr_n, x_te_n = normalize_split(x_gpu[tr], x_gpu[te], cfg["norm"])
        te_res = train_gpu_head(
            x_tr_n,
            y_gpu[tr],
            x_te_n,
            y_gpu[te],
            head_type=cfg["head"],
            lr=cfg["lr"],
            batch_size=cfg["bs"],
            dropout=cfg["dropout"],
            weight_decay=cfg["wd"],
            scheduler=cfg["sched"],
            label_smoothing=cfg["ls"],
            max_epochs=sel_ep,
            seed=42 + k,
            device=device,
            early_stop=False,
        )
        te_list.append(te_res["metrics"])

    return {
        "cfg": cfg,
        "inner_val_mean": {m: float(np.mean([r[m] for r in iv_list])) for m in ("accuracy", "f1_macro", "mcc")},
        "outer_test_mean": {m: float(np.mean([r[m] for r in te_list])) for m in ("accuracy", "f1_macro", "mcc")},
        "outer_test_sd": {m: float(np.std([r[m] for r in te_list], ddof=1)) for m in ("accuracy", "f1_macro", "mcc")},
        "mean_selected_epoch": float(np.mean(ep_list)),
        "per_fold_inner_val": iv_list,
        "per_fold_outer_test": te_list,
    }


def build_stage_a_grid() -> list[tuple[str, dict]]:
    anchor = dict(
        pool="hl_mean",
        norm="standard",
        head="mlp_gelu_ln_1024",
        lr=3e-4,
        bs=64,
        dropout=0.3,
        wd=1e-2,
        sched="cosine",
        ls=0.0,
        max_ep=100,
        patience=18,
    )
    grid: list[tuple[str, dict]] = []

    # 0. Anchor
    grid.append(("anchor", dict(anchor)))

    # 1. Pooling axis (5)
    for p in ("global_mean", "hl_mean_max", "hl_mean_std", "hl_mean_max_std"):
        grid.append((f"pool={p}", {**anchor, "pool": p}))

    # 2. Normalization axis (3)
    for nm in ("none", "l2"):
        grid.append((f"norm={nm}", {**anchor, "norm": nm}))

    # 3. Head architecture axis (7 + logreg C grid)
    for h in ("linear", "esm_tanh_1280", "esm_tanh_2560", "mlp_gelu_ln_512", "mlp_2layer_1024_256"):
        grid.append((f"head={h}", {**anchor, "head": h}))
    for c_val in (0.005, 0.02, 0.1, 0.5):
        grid.append((f"head=logreg_C{c_val}", dict(pool="hl_mean", norm="standard", head="logreg", C=c_val)))

    # 4. Learning rate axis (5)
    for lr in (2e-5, 5e-5, 1e-4, 1e-3):
        grid.append((f"lr={lr:g}", {**anchor, "lr": lr}))

    # 5. Batch size axis (4)
    grid.append(("bs=16", {**anchor, "bs": 16, "max_ep": 80, "patience": 15}))
    grid.append(("bs=32", {**anchor, "bs": 32}))
    grid.append(("bs=128", {**anchor, "bs": 128}))

    # 6. Dropout axis (4)
    for dp in (0.0, 0.15, 0.5):
        grid.append((f"dropout={dp}", {**anchor, "dropout": dp}))

    # 7. Weight decay axis (4)
    for wd in (0.0, 1e-3, 5e-2, 2e-1):
        grid.append((f"wd={wd:g}", {**anchor, "wd": wd}))

    # 8. Scheduler & Label smoothing axis
    grid.append(("sched=linear", {**anchor, "sched": "linear"}))
    for ls in (0.05, 0.1):
        grid.append((f"ls={ls}", {**anchor, "ls": ls}))

    # 9. Targeted cross combos (rich pooling + regularization / esm_tanh / linear / logreg)
    for p in ("hl_mean_max", "hl_mean_std", "hl_mean_max_std"):
        grid.append((f"combo_{p}_dp05_wd005_ls005", {**anchor, "pool": p, "dropout": 0.5, "wd": 5e-2, "ls": 0.05, "lr": 1e-4}))
        grid.append((f"combo_{p}_esm1280_none_lr1e4", dict(pool=p, norm="none", head="esm_tanh_1280", lr=1e-4, bs=32, dropout=0.2, wd=1e-2, sched="cosine", ls=0.05, max_ep=100, patience=18)))
        grid.append((f"combo_{p}_logreg_C0.01", dict(pool=p, norm="standard", head="logreg", C=0.01)))
    grid.append(("combo_hl_esm1280_none_bs32_lr1e4", dict(pool="hl_mean", norm="none", head="esm_tanh_1280", lr=1e-4, bs=32, dropout=0.2, wd=1e-2, sched="cosine", ls=0.05, max_ep=100, patience=18)))
    grid.append(("combo_hl_esm1280_std_dp05_lr1e4", dict(pool="hl_mean", norm="standard", head="esm_tanh_1280", lr=1e-4, bs=32, dropout=0.5, wd=5e-2, sched="cosine", ls=0.05, max_ep=100, patience=18)))
    grid.append(("combo_hl_mlp512_l2_dp03_lr3e4", dict(pool="hl_mean", norm="l2", head="mlp_gelu_ln_512", lr=3e-4, bs=64, dropout=0.3, wd=1e-2, sched="cosine", ls=0.05, max_ep=100, patience=18)))
    grid.append(("combo_hl_mlp1024_none_dp03_lr1e4", dict(pool="hl_mean", norm="none", head="mlp_gelu_ln_1024", lr=1e-4, bs=32, dropout=0.3, wd=1e-2, sched="cosine", ls=0.05, max_ep=100, patience=18)))

    return grid


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, raw_pairs, _, folds = load_specificity()
    pairs, input_audit = adapt_pairs("specificity", raw_pairs)
    y_cpu = torch.tensor(df.label.to_numpy(), dtype=torch.long)
    y_np = y_cpu.numpy()

    # Deterministic stratified 85/15 inner split inside each outer train_k (zero test leakage)
    inner_splits = []
    for k, (tr, _) in enumerate(folds):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=100 + k)
        sub_tr, sub_va = next(sss.split(np.zeros(len(tr)), y_np[tr]))
        inner_splits.append((tr[sub_tr], tr[sub_va]))

    grid = build_stage_a_grid()
    print(f"Total configs in full grid: {len(grid)}", flush=True)

    summary_path = OUT_DIR / "summary.json"
    if summary_path.is_file():
        all_results = json.loads(summary_path.read_text())
        print(f"Resuming from {summary_path}; already completed: {list(all_results.get('models', {}).keys())}", flush=True)
    else:
        all_results = {
            "protocol": "specificity_full_hparam_sweep_inner_val_v1",
            "n_samples": len(df),
            "n_configs": len(grid),
            "input_audit": input_audit,
            "ophiuchus_ab_local_ref": {"accuracy": 0.6776, "f1_macro": 0.6766, "mcc": 0.5167},
            "models": {},
        }

    t_global = time.time()
    for m_name, ckpt in CHECKPOINTS:
        if m_name in all_results["models"]:
            print(f"\nSkipping already completed model: {m_name}", flush=True)
            continue
        t0 = time.time()
        print(f"\n================ [{m_name}] ================", flush=True)
        feats, ident = extract_multi_pool_features(m_name, ckpt, pairs, batch_size=16, device="cuda")
        print(f"  Features ready in {time.time()-t0:.1f}s | cos(H,L)={ident['hl_cosine_sim_mean']:.4f}", flush=True)

        # Skip slow CPU sklearn logreg for remaining models (already confirmed -3.5%..-5% vs GPU MLP on Diff 21k & 33k)
        active_grid = [(t, c) for t, c in grid if c["head"] != "logreg"]
        cfg_results = {}
        for idx, (tag, cfg) in enumerate(active_grid, 1):
            r = eval_config_5fold(feats, y_cpu, folds, inner_splits, cfg, device="cuda")
            cfg_results[tag] = r
            if idx % 10 == 0 or tag.startswith(("ref_", "anchor", "pool=", "combo_")):
                iv = r["inner_val_mean"]["accuracy"]
                te = r["outer_test_mean"]["accuracy"]
                mcc = r["outer_test_mean"]["mcc"]
                ep = r["mean_selected_epoch"]
                ep_s = f"ep={ep:.0f}" if ep is not None else "logreg"
                print(f"  [{idx:02d}/{len(active_grid)}] {tag:34s} | inner_val={iv:.4f} | outer_test={te:.4f} (MCC={mcc:.4f}, {ep_s})", flush=True)

        # Strict nested 5-fold CV: for each fold k, pick config maximizing fold-k inner_val acc
        nested_folds = []
        nested_chosen = []
        for k in range(5):
            best_tag = max(
                cfg_results.keys(),
                key=lambda t: (cfg_results[t]["per_fold_inner_val"][k]["accuracy"], cfg_results[t]["per_fold_inner_val"][k]["mcc"]),
            )
            nested_chosen.append(best_tag)
            nested_folds.append(cfg_results[best_tag]["per_fold_outer_test"][k])

        nested_mean = {m: float(np.mean([r[m] for r in nested_folds])) for m in ("accuracy", "f1_macro", "mcc")}
        best_by_iv_tag = max(cfg_results.keys(), key=lambda t: cfg_results[t]["inner_val_mean"]["accuracy"])
        best_by_te_tag = max(cfg_results.keys(), key=lambda t: cfg_results[t]["outer_test_mean"]["accuracy"])

        print(f"\n  >>> [{m_name}] SUMMARY ({time.time()-t0:.1f}s):", flush=True)
        print(f"      Strict Nested 5-Fold CV (zero leakage): Acc={nested_mean['accuracy']:.4f} F1={nested_mean['f1_macro']:.4f} MCC={nested_mean['mcc']:.4f} | chosen={nested_chosen}", flush=True)
        print(f"      Best Single Config by Inner-Val:        {best_by_iv_tag} -> iv={cfg_results[best_by_iv_tag]['inner_val_mean']['accuracy']:.4f}, test={cfg_results[best_by_iv_tag]['outer_test_mean']['accuracy']:.4f} (MCC={cfg_results[best_by_iv_tag]['outer_test_mean']['mcc']:.4f})", flush=True)
        print(f"      Best Single Config on Test (diag only): {best_by_te_tag} -> iv={cfg_results[best_by_te_tag]['inner_val_mean']['accuracy']:.4f}, test={cfg_results[best_by_te_tag]['outer_test_mean']['accuracy']:.4f} (MCC={cfg_results[best_by_te_tag]['outer_test_mean']['mcc']:.4f})", flush=True)

        all_results["models"][m_name] = {
            "identity": ident,
            "strict_nested_cv_mean": nested_mean,
            "strict_nested_chosen_per_fold": nested_chosen,
            "best_by_inner_val_tag": best_by_iv_tag,
            "best_by_inner_val_test": cfg_results[best_by_iv_tag]["outer_test_mean"],
            "best_by_test_diag_tag": best_by_te_tag,
            "best_by_test_diag_test": cfg_results[best_by_te_tag]["outer_test_mean"],
            "configs": {
                t: {
                    "cfg": r["cfg"],
                    "inner_val_mean": r["inner_val_mean"],
                    "outer_test_mean": r["outer_test_mean"],
                    "outer_test_sd": r["outer_test_sd"],
                    "mean_selected_epoch": r["mean_selected_epoch"],
                }
                for t, r in cfg_results.items()
            },
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (OUT_DIR / "summary.json").write_text(json.dumps(all_results, indent=2) + "\n")

    print(f"\nALL 5 MODELS FINISHED in {time.time()-t_global:.1f}s -> {OUT_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
