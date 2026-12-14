"""Evaluate V12 dllm checkpoints on the first four ALM-benchmark tasks.

Tasks (from storynq/ALM-benchmark, Hong et al. Genome Biology 2026):
  1. paratope      : Per-residue paratope prediction (SAbDab clustered, metric=AUPR/AUC/F1/MCC)
  2. her2          : HER2 paired VH+VL binary binding classification (metric=Acc/F1/AUC/AUPR)
  3. covid         : SARS-CoV-2 paired VH+VL 10-class multi-label classification (metric=micro PR-AUC/F1/Acc)
  4. affinity_vh   : Heavy-chain binding affinity regression (metric=RMSE/MAE/R2/Pearson/Spearman)
     affinity_vl   : Light-chain binding affinity regression (metric=RMSE/MAE/R2/Pearson/Spearman)

How to run:
  source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
  conda activate /project_c20250601/251105016/conda/envs/pllm
  USE_TF=0 /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/eval_alm_benchmark_v12.py \
    --models v12_diff_103k v12_bert_82688 --mode both \
    --out-dir /project_c20250601/251105016/project/dllm_test/output/downstream_generation/alm_benchmark_v12_20261128
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path("/project_c20250601/251105016/project/dllm_test")
DATA_ROOT = ROOT / "downstream/benchmark/baselines/alm_benchmark/datasets"
sys.path.insert(0, str(ROOT))

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Collator

CHECKPOINTS = {
    "v12_diff_103k": {
        "kind": "v12_diffusion",
        "path": ROOT / "output/downstream_generation/v12_diffusion103000_eval_20261124/checkpoint",
    },
    "v12_bert_82688": {
        "kind": "v12_bert",
        "path": ROOT / "output/v12_checkpoint_transfer_20261111/train/checkpoint-82688",
    },
    "v12_bert_182000": {
        "kind": "v12_bert",
        "path": ROOT / "output/v12_checkpoint_transfer_20261112/train/checkpoint-182000",
    },
}

COVID_LABELS = [
    "SARS-CoV1",
    "SARS-CoV2_WT",
    "SARS-CoV2_Alpha",
    "SARS-CoV2_Beta",
    "SARS-CoV2_Gamma",
    "SARS-CoV2_Delta",
    "SARS-CoV2_Omicron-BA1",
    "SARS-CoV2_Omicron-BA2",
    "SARS-CoV2_Omicron-BA3",
    "SARS-CoV2_Omicron-XBB",
]
COVID_DICT = {k: i for i, k in enumerate(COVID_LABELS)}

ALL_TASKS = ("paratope", "her2", "covid", "affinity_vh", "affinity_vl")
FEATURE_KEYS = (
    "input_ids",
    "attention_mask",
    "role_ids",
    "chain_ids",
    "position_ids",
    "target_slot_mask",
    "type_token_indices",
    "residue_mask",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_v12_model(model_key: str, device: str = "cuda"):
    spec = CHECKPOINTS[model_key]
    ck = Path(spec["path"]).resolve(strict=True)
    if spec["kind"] == "v12_diffusion":
        from downstream import v12_diffusion_eval as mod
        model, ident = mod.load(ck, device=device, mode="clean")
    else:
        from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Model
        from downstream.v12_airgen_eval import INFERENCE_FILES, sha
        receipt = json.loads((ck / "checkpoint_receipt.json").read_text())
        for name in INFERENCE_FILES:
            if sha(ck / name) != receipt["files"][name]:
                raise ValueError("Changed V12 checkpoint file: " + name)
        model = V12Model.from_pretrained(ck).to(device).eval().requires_grad_(False)
        state = json.loads((ck / "state.json").read_text())
        ident = dict(
            checkpoint=str(ck),
            step=int(state["step"]),
            model_sha256=receipt["files"]["model.safetensors"],
            model_class="V12Model",
            architecture="airgen_mint_v12",
            parameter_count=sum(p.numel() for p in model.parameters()),
            hidden_dimension=int(model.config.d_model),
        )
    return model, ident


def make_collator(model):
    return V12Collator(model.config, hide_relation=True)


def load_task_splits(task: str):
    """Return dict[split] -> (records, targets, meta).

    Note: V12 fixed_chain slot capacity reserves 1 token for EOS (`len(encoded) + 1 <= cap`),
    so max residue lengths are `first_chain_capacity - 1 = 166` and `second_chain_capacity - 1 = 134`.
    """
    splits = {}
    if task == "paratope":
        for sp, fn in [("train", "sabdab_train_clustered.parquet"),
                       ("val", "sabdab_val_clustered.parquet"),
                       ("test", "sabdab_test_clustered.parquet")]:
            df = pd.read_parquet(DATA_ROOT / "paratope" / fn)
            records, targets = [], []
            for seq, lab in zip(df["sequence"].tolist(), df["paratope_labels"].tolist()):
                seq = str(seq).strip()
                y = np.array([1 if c == "P" else 0 for c in lab], dtype=np.int64)
                assert len(seq) == len(y) and len(seq) <= 166
                records.append(BioSeqRecord([BioSeqChain(seq, "antibody_heavy")],
                                            task_type="antibody", source=f"alm_paratope_{sp}"))
                targets.append(y)
            splits[sp] = (records, targets, {"n": len(records)})
    elif task == "her2":
        for sp, fn in [("train", "her2_train.csv"),
                       ("val", "her2_val.csv"),
                       ("test", "her2_test.csv")]:
            df = pd.read_csv(DATA_ROOT / "HER2" / fn)
            records = []
            for vh, vl in zip(df["VH"].astype(str), df["VL"].astype(str)):
                vh_c = vh.replace(" ", "").strip()
                vl_c = vl.replace(" ", "").strip()
                records.append(BioSeqRecord([
                    BioSeqChain(vh_c, "antibody_heavy"),
                    BioSeqChain(vl_c, "antibody_light"),
                ], task_type="antibody", source=f"alm_her2_{sp}"))
            targets = df["labels"].to_numpy(dtype=np.int64)
            splits[sp] = (records, targets, {"n": len(records)})
    elif task == "covid":
        for sp, fn in [("train", "covid_train.csv"),
                       ("val", "covid_val.csv"),
                       ("test", "covid_test.csv")]:
            df = pd.read_csv(DATA_ROOT / "Covid" / fn)
            df = df.query("VL != 'ND'").reset_index(drop=True)
            records, targets = [], []
            n_trunc_h, n_trunc_l, n_empty_l = 0, 0, 0
            for _, row in df.iterrows():
                vh = str(row["VHorVHH"]).strip()
                vl_raw = row["VL"]
                vl = "" if pd.isna(vl_raw) else str(vl_raw).strip()
                if len(vh) > 166:
                    vh = vh[:166]
                    n_trunc_h += 1
                if len(vl) > 134:
                    vl = vl[:134]
                    n_trunc_l += 1
                chains = [BioSeqChain(vh, "antibody_heavy")]
                if vl:
                    chains.append(BioSeqChain(vl, "antibody_light"))
                else:
                    n_empty_l += 1
                records.append(BioSeqRecord(chains, task_type="antibody", source=f"alm_covid_{sp}"))
                oh = np.zeros(len(COVID_LABELS), dtype=np.float32)
                b = row["Binds to"]
                if pd.notna(b) and str(b).strip():
                    for item in str(b).split(","):
                        if item in COVID_DICT:
                            oh[COVID_DICT[item]] = 1.0
                targets.append(oh)
            splits[sp] = (records, np.stack(targets, axis=0), {
                "n": len(records), "trunc_h": n_trunc_h, "trunc_l": n_trunc_l, "empty_l": n_empty_l
            })
    elif task == "affinity_vh":
        for sp, fn in [("train", "VH_train.csv"),
                       ("val", "VH_val.csv"),
                       ("test", "VH_test.csv")]:
            df = pd.read_csv(DATA_ROOT / "VH" / fn)
            records = [
                BioSeqRecord([BioSeqChain(str(s).strip(), "antibody_heavy")],
                             task_type="antibody", source=f"alm_vh_{sp}")
                for s in df["heavy"]
            ]
            targets = df["affinity"].to_numpy(dtype=np.float32)
            splits[sp] = (records, targets, {"n": len(records)})
    elif task == "affinity_vl":
        for sp, fn in [("train", "VL_train.csv"),
                       ("val", "VL_val.csv"),
                       ("test", "VL_test.csv")]:
            df = pd.read_csv(DATA_ROOT / "VL" / fn)
            records = [
                BioSeqRecord([BioSeqChain(str(s).strip(), "antibody_light")],
                             task_type="antibody", source=f"alm_vl_{sp}")
                for s in df["light"]
            ]
            targets = df["affinity"].to_numpy(dtype=np.float32)
            splits[sp] = (records, targets, {"n": len(records)})
    else:
        raise ValueError(f"Unknown task: {task}")
    return splits


def precollate_records(collator, records):
    """Collate all records into a single contiguous dict of CPU tensors once."""
    batch = collator(records)
    return {k: batch[k].contiguous() for k in FEATURE_KEYS}


def slice_batch(tensor_dict, indices, device):
    return {k: v[indices].to(device, non_blocking=True) for k, v in tensor_dict.items()}


def extract_features_clean(model, collated, token_level: bool = False, batch_size: int = 256, device: str = "cuda"):
    """Extract clean single-forward frozen V12 hidden states from pre-collated tensors."""
    model.eval()
    n = collated["input_ids"].shape[0]
    out_list = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            idx = slice(start, end)
            b_dev = {k: v[idx].to(device, non_blocking=True) for k, v in collated.items()}
            _, hidden = model.denoise(**model.feature_args(b_dev), output_hidden_states=True)
            mask = b_dev["residue_mask"] & b_dev["attention_mask"]
            if token_level:
                out_list.append(hidden[mask].float().cpu().numpy())
            else:
                pooled = (hidden.float().masked_fill(~mask[..., None], 0.0).sum(1)
                          / mask.sum(1, keepdim=True).clamp(min=1))
                out_list.append(pooled.cpu().numpy())
    return np.concatenate(out_list, axis=0)


def compute_task_metrics(task: str, logits: np.ndarray, targets):
    if task == "paratope":
        probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()[:, 1]
        preds = np.argmax(logits, axis=-1)
        y = np.asarray(targets, dtype=np.int64)
        return {
            "aupr": float(average_precision_score(y, probs)),
            "auc": float(roc_auc_score(y, probs)),
            "f1": float(f1_score(y, preds, zero_division=0)),
            "precision": float(precision_score(y, preds, zero_division=0)),
            "recall": float(recall_score(y, preds, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, preds)),
        }
    elif task == "her2":
        probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()[:, 1]
        preds = np.argmax(logits, axis=-1)
        y = np.asarray(targets, dtype=np.int64)
        return {
            "acc": float(accuracy_score(y, preds)),
            "f1": float(f1_score(y, preds, zero_division=0)),
            "precision": float(precision_score(y, preds, zero_division=0)),
            "recall": float(recall_score(y, preds, zero_division=0)),
            "auc": float(roc_auc_score(y, probs)),
            "aupr": float(average_precision_score(y, probs)),
            "mcc": float(matthews_corrcoef(y, preds)),
        }
    elif task == "covid":
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
        preds = (probs > 0.5).astype(np.int64)
        y = np.asarray(targets, dtype=np.int64)
        return {
            "pr_auc": float(average_precision_score(y, probs, average="micro")),
            "f1": float(f1_score(y, preds, average="micro", zero_division=0)),
            "precision": float(precision_score(y, preds, average="micro", zero_division=0)),
            "recall": float(recall_score(y, preds, average="micro", zero_division=0)),
            "acc": float(accuracy_score(y.reshape(-1), preds.reshape(-1))),
            "macro_pr_auc": float(average_precision_score(y, probs, average="macro")),
            "macro_auc": float(roc_auc_score(y, probs, average="macro")),
        }
    elif task in ("affinity_vh", "affinity_vl"):
        preds = logits.reshape(-1).astype(np.float64)
        y = np.asarray(targets, dtype=np.float64).reshape(-1)
        rmse = float(np.sqrt(mean_squared_error(y, preds)))
        mae = float(mean_absolute_error(y, preds))
        r2 = float(r2_score(y, preds))
        rp = float(pearsonr(y, preds)[0]) if np.std(preds) > 1e-12 else 0.0
        sp = float(spearmanr(y, preds)[0]) if np.std(preds) > 1e-12 else 0.0
        return {
            "RMSE": rmse,
            "MAE": mae,
            "r2": r2,
            "pearson_r": rp,
            "spearman_r": sp,
        }
    raise ValueError(task)


TASK_META = {
    "paratope": {"num_labels": 2, "primary": "aupr", "higher_better": True, "token_level": True},
    "her2": {"num_labels": 2, "primary": "acc", "higher_better": True, "token_level": False},
    "covid": {"num_labels": 10, "primary": "pr_auc", "higher_better": True, "token_level": False},
    "affinity_vh": {"num_labels": 1, "primary": "RMSE", "higher_better": False, "token_level": False},
    "affinity_vl": {"num_labels": 1, "primary": "RMSE", "higher_better": False, "token_level": False},
}


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class RoBERTaSeqHead(nn.Module):
    """Exact RoBERTa/AbLang2 sequence head used in ALM-benchmark."""
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(in_dim, in_dim)
        self.out_proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        x = self.dropout(x)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


def run_frozen_task(model, task: str, collated_splits, raw_splits, seed: int = 42, device: str = "cuda"):
    """Frozen clean backbone + MLP head selected on val split."""
    t0 = time.time()
    set_seed(seed)
    meta = TASK_META[task]
    token_level = meta["token_level"]

    feats, ys = {}, {}
    for sp in ("train", "val", "test"):
        feats[sp] = extract_features_clean(
            model, collated_splits[sp], token_level=token_level, batch_size=256, device=device
        ).astype(np.float32)
        if token_level:
            ys[sp] = np.concatenate(raw_splits[sp][1], axis=0)
            assert feats[sp].shape[0] == ys[sp].shape[0]
        else:
            ys[sp] = raw_splits[sp][1]
    t_feat = time.time() - t0

    dim = feats["train"].shape[1]
    out_dim = meta["num_labels"]
    head = MLPHead(dim, out_dim, hidden_dim=512, dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)

    if task in ("paratope", "her2"):
        loss_fn = nn.CrossEntropyLoss()
    elif task == "covid":
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        loss_fn = nn.MSELoss()

    X_tr = torch.from_numpy(feats["train"]).to(device)
    y_tr = torch.from_numpy(ys["train"]).to(device)
    X_va = torch.from_numpy(feats["val"]).to(device)
    X_te = torch.from_numpy(feats["test"]).to(device)

    bs = 256 if token_level else 128
    max_epochs = 120
    patience = 20
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    primary = meta["primary"]
    higher = meta["higher_better"]
    best_score = -1e18 if higher else 1e18
    best_state = None
    best_val_metrics = None
    best_epoch = 0
    bad_epochs = 0

    n_tr = len(X_tr)
    for epoch in range(1, max_epochs + 1):
        head.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            idx = perm[i:i + bs]
            xb = X_tr[idx]
            yb = y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = head(xb)
            if task in ("affinity_vh", "affinity_vl"):
                loss = loss_fn(logits.squeeze(-1), yb)
            else:
                loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        head.eval()
        with torch.inference_mode():
            val_logits = head(X_va).cpu().numpy()
        val_m = compute_task_metrics(task, val_logits, ys["val"])
        score = val_m[primary]
        improved = (score > best_score + 1e-6) if higher else (score < best_score - 1e-6)
        if improved:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_m
            best_state = copy.deepcopy(head.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    head.load_state_dict(best_state)
    head.eval()
    with torch.inference_mode():
        test_logits = head(X_te).cpu().numpy()
    test_m = compute_task_metrics(task, test_logits, ys["test"])
    elapsed = time.time() - t0
    return {
        "mode": "frozen_clean_mlp",
        "task": task,
        "seed": seed,
        "best_epoch": best_epoch,
        "primary_metric": primary,
        "val_metrics": best_val_metrics,
        "test_metrics": test_m,
        "feature_time_s": round(t_feat, 2),
        "total_time_s": round(elapsed, 2),
    }


def run_finetune_task(model_key: str, task: str, collated_splits, raw_splits, seed: int = 42, device: str = "cuda"):
    """Full-parameter fine-tuning aligned with ALM-benchmark task heads, splits, losses & metrics."""
    t0 = time.time()
    set_seed(seed)
    meta = TASK_META[task]
    token_level = meta["token_level"]

    backbone, _ = load_v12_model(model_key, device=device)
    for p in backbone.parameters():
        p.requires_grad_(True)
    dim = backbone.config.d_model
    out_dim = meta["num_labels"]

    if token_level:
        head = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim, out_dim)).to(device)
    else:
        head = RoBERTaSeqHead(dim, out_dim, dropout=0.1).to(device)

    if task in ("paratope", "her2"):
        loss_fn = nn.CrossEntropyLoss()
    elif task == "covid":
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        loss_fn = nn.MSELoss()

    if task == "paratope":
        bs, lr_bb, lr_head, max_epochs, patience = 32, 3e-5, 3e-4, 80, 15
    elif task == "her2":
        bs, lr_bb, lr_head, max_epochs, patience = 64, 2e-5, 1e-4, 25, 6
    elif task == "covid":
        bs, lr_bb, lr_head, max_epochs, patience = 32, 2e-5, 1e-4, 40, 10
    else:  # affinity_vh / affinity_vl
        bs, lr_bb, lr_head, max_epochs, patience = 64, 3e-5, 3e-4, 40, 10

    # Prepare targets per split
    y_splits = {}
    for sp in ("train", "val", "test"):
        targs = raw_splits[sp][1]
        if token_level:
            y_splits[sp] = targs  # list of 1D int64 arrays
        elif task == "her2":
            y_splits[sp] = torch.from_numpy(targs).long()
        else:
            y_splits[sp] = torch.from_numpy(np.asarray(targs, dtype=np.float32))

    n_tr = collated_splits["train"]["input_ids"].shape[0]
    steps_per_ep = (n_tr + bs - 1) // bs

    optimizer = torch.optim.AdamW([
        {"params": backbone.parameters(), "lr": lr_bb, "weight_decay": 0.01},
        {"params": head.parameters(), "lr": lr_head, "weight_decay": 0.01},
    ])
    total_steps = max(1, steps_per_ep * max_epochs)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        rem = max(0, total_steps - step)
        return max(0.0, float(rem) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def forward_indices(sp: str, idx_tensor: torch.Tensor):
        b_dev = slice_batch(collated_splits[sp], idx_tensor, device)
        _, hidden = backbone.denoise(**backbone.feature_args(b_dev), output_hidden_states=True)
        mask = b_dev["residue_mask"] & b_dev["attention_mask"]
        if token_level:
            tok_h = hidden[mask]
            logits = head(tok_h.float())
            idx_list = idx_tensor.tolist()
            y = torch.from_numpy(np.concatenate([y_splits[sp][i] for i in idx_list], axis=0)).to(device)
            return logits, y
        else:
            pooled = (hidden.float().masked_fill(~mask[..., None], 0.0).sum(1)
                      / mask.sum(1, keepdim=True).clamp(min=1))
            logits = head(pooled)
            y = y_splits[sp][idx_tensor].to(device, non_blocking=True)
            return logits, y

    @torch.inference_mode()
    def eval_split(sp: str):
        backbone.eval()
        head.eval()
        n_sp = collated_splits[sp]["input_ids"].shape[0]
        all_logits, all_y = [], []
        eval_bs = 128
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for start in range(0, n_sp, eval_bs):
                idx = torch.arange(start, min(n_sp, start + eval_bs))
                logits, y = forward_indices(sp, idx)
                all_logits.append(logits.float().cpu().numpy())
                all_y.append(y.cpu().numpy())
        return compute_task_metrics(task, np.concatenate(all_logits, axis=0), np.concatenate(all_y, axis=0))

    primary = meta["primary"]
    higher = meta["higher_better"]
    best_score = -1e18 if higher else 1e18
    best_bb_state = None
    best_head_state = None
    best_val_metrics = None
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, max_epochs + 1):
        backbone.train()
        head.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, bs):
            idx = perm[start:start + bs]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, y = forward_indices("train", idx)
                if task in ("affinity_vh", "affinity_vl"):
                    loss = loss_fn(logits.float().squeeze(-1), y.float())
                else:
                    loss = loss_fn(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(head.parameters()), 1.0
            )
            optimizer.step()
            scheduler.step()

        val_m = eval_split("val")
        score = val_m[primary]
        improved = (score > best_score + 1e-6) if higher else (score < best_score - 1e-6)
        if improved:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_m
            best_bb_state = {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}
            best_head_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    backbone.load_state_dict(best_bb_state)
    head.load_state_dict(best_head_state)
    test_m = eval_split("test")
    elapsed = time.time() - t0
    del backbone, head, best_bb_state, best_head_state
    torch.cuda.empty_cache()

    return {
        "mode": "full_finetune",
        "task": task,
        "seed": seed,
        "best_epoch": best_epoch,
        "primary_metric": primary,
        "lr_backbone": lr_bb,
        "lr_head": lr_head,
        "batch_size": bs,
        "val_metrics": best_val_metrics,
        "test_metrics": test_m,
        "total_time_s": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["v12_diff_103k", "v12_bert_82688"],
                        choices=list(CHECKPOINTS.keys()))
    parser.add_argument("--tasks", nargs="+", default=list(ALL_TASKS), choices=list(ALL_TASKS))
    parser.add_argument("--mode", choices=["frozen", "finetune", "both"], default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "output/downstream_generation/alm_benchmark_v12_20261128")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "results.json"
    if out_file.exists():
        summary = json.loads(out_file.read_text())
    else:
        summary = {"models": {}, "dataset_meta": {}}

    all_splits = {t: load_task_splits(t) for t in args.tasks}
    for t in args.tasks:
        summary["dataset_meta"][t] = {sp: all_splits[t][sp][2] for sp in ("train", "val", "test")}

    # Pre-collate ALL tasks once (V12Collator is identical across V12 checkpoints)
    t_col = time.time()
    tmp_model, _ = load_v12_model(args.models[0], device="cpu")
    collator = make_collator(tmp_model)
    del tmp_model
    collated_all = {}
    for t in args.tasks:
        collated_all[t] = {sp: precollate_records(collator, all_splits[t][sp][0]) for sp in ("train", "val", "test")}
    print(f"Pre-collated all {len(args.tasks)} tasks in {time.time() - t_col:.1f}s", flush=True)

    for model_key in args.models:
        print(f"\n==================== MODEL: {model_key} ====================", flush=True)
        model_res = summary["models"].setdefault(model_key, {"frozen": {}, "finetune": {}})

        if args.mode in ("frozen", "both"):
            pending_frozen = [t for t in args.tasks if t not in model_res["frozen"]]
            if pending_frozen:
                model, ident = load_v12_model(model_key, device="cuda")
                model_res["identity"] = ident
                for task in pending_frozen:
                    res = run_frozen_task(model, task, collated_all[task], all_splits[task], seed=args.seed, device="cuda")
                    model_res["frozen"][task] = res
                    pm = res["primary_metric"]
                    print(f"[FROZEN  ] {model_key} | {task:12s} | best_ep={res['best_epoch']:3d} | "
                          f"val {pm}={res['val_metrics'][pm]:.4f} | test={json.dumps({k: round(v, 4) for k, v in res['test_metrics'].items()})} "
                          f"(feat={res['feature_time_s']:.1f}s, tot={res['total_time_s']:.1f}s)", flush=True)
                    out_file.write_text(json.dumps(summary, indent=2))
                del model
                torch.cuda.empty_cache()

        if args.mode in ("finetune", "both"):
            pending_ft = [t for t in args.tasks if t not in model_res["finetune"]]
            for task in pending_ft:
                res = run_finetune_task(model_key, task, collated_all[task], all_splits[task], seed=args.seed, device="cuda")
                model_res["finetune"][task] = res
                pm = res["primary_metric"]
                print(f"[FINETUNE] {model_key} | {task:12s} | best_ep={res['best_epoch']:3d} | "
                      f"val {pm}={res['val_metrics'][pm]:.4f} | test={json.dumps({k: round(v, 4) for k, v in res['test_metrics'].items()})} "
                      f"(tot={res['total_time_s']:.1f}s)", flush=True)
                out_file.write_text(json.dumps(summary, indent=2))

    print(f"\nSaved all results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
