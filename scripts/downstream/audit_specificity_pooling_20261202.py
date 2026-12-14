"""Controlled Specificity (HD-Flu-CoV) pooling ablation: global 1280d vs VH+VL concat 2560d.

Run (local A100, using protenix_abtcr which has torch + sklearn + pandas + transformers):
  /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/audit_specificity_pooling_20261202.py

Compares three readouts under the exact official Specificity 5-fold fixed-last-100 protocol
(CurrAb TTE 5 folds, fixed-v2-fv input policy, AdamW lr=5e-5, bs=8, 100 epochs, seed=42+fold):
  1. global_1280:       observed VH+VL residue mean -> EsmClassificationHead(1280, 1280, 3) [official Ours]
  2. hl_concat_2560:    [mean(VH), mean(VL)] concat -> EsmClassificationHead(2560, 2560, 3) [Ophiuchus-Ab head]
  3. hl_concat_h1280:   [mean(VH), mean(VL)] concat -> Linear(2560,1280)->tanh->Linear(1280,3) [width control]

All results are written as standalone diagnostics; no frozen evaluation scripts or official
leaderboards are modified.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers.optimization import get_linear_schedule_with_warmup

ROOT = Path("/project_c20250601/251105016/project/dllm_test")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from downstream.grammar.ab_fv_input import adapt_pairs
from downstream.grammar.ab_probes import load_specificity
from downstream.ophiuchus_eval.specificity import EsmClassificationHead, _metrics
from downstream.v13_v14_eval import backbone_for, load_any

OUT_DIR = ROOT / "output/diagnostics/specificity_pooling_ablation_20261202"

CHECKPOINTS = [
    (
        "v14_1_bert_77m_43k",
        ROOT / "output/downstream_generation/v14_1_paper_eval_20261201_latest/checkpoints/v14_1_bert_77m",
        ROOT / "output/downstream_generation/v14_1_paper_eval_20261201_latest/v14_1_bert_77m/repr/specificity/metrics.json",
    ),
    (
        "v14_1_diff_77m_21k",
        ROOT / "output/downstream_generation/v14_1_paper_eval_20261201_latest/checkpoints/v14_1_diff_77m",
        ROOT / "output/downstream_generation/v14_1_paper_eval_20261201_latest/v14_1_diff_77m/repr/specificity/metrics.json",
    ),
    (
        "v14_1_bert_300m_7k",
        ROOT / "output/downstream_generation/v14_1_paper_eval_20261201_latest/checkpoints/v14_1_bert_300m",
        ROOT / "output/downstream_generation/v14_1_paper_eval_20261201_latest/v14_1_bert_300m/repr/specificity/metrics.json",
    ),
]


class WidthControlledHead(nn.Module):
    """Linear(in_dim, hidden_dim) -> tanh -> Linear(hidden_dim, num_classes), Dropout=0."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int = 3):
        super().__init__()
        self.dense = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(0.0)
        self.out_proj = nn.Linear(hidden_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


def extract_both_readouts(ckpt_path: Path, pairs: list[tuple[str, str]], batch_size: int = 8, device: str = "cuda"):
    """Extract global_1280 and hl_concat_2560 in a single clean forward pass per batch."""
    model, identity = load_any(ckpt_path, device=device)
    bb = backbone_for(model, identity, batch_size=batch_size)
    records = [
        BioSeqRecord(
            [BioSeqChain(h, "antibody_heavy"), BioSeqChain(l, "antibody_light")],
            task_type="antibody",
            source="specificity_pooling_ablation",
        )
        for h, l in pairs
    ]
    h_role = CHAIN_ROLE_TO_ID["antibody_heavy"]
    l_role = CHAIN_ROLE_TO_ID["antibody_light"]

    glob_chunks, concat_chunks = [], []
    for start in range(0, len(records), batch_size):
        batch = bb.collator(records[start : start + batch_size])
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        hidden, _ = bb._final_hidden(batch)
        h_fp32 = hidden.float()

        obs = batch["residue_mask"] & batch["attention_mask"]
        h_mask = obs & batch["role_ids"].eq(h_role)
        l_mask = obs & batch["role_ids"].eq(l_role)
        if not torch.equal(h_mask.sum(1) + l_mask.sum(1), obs.sum(1)):
            raise ValueError("Heavy + Light observed residue count mismatch vs global observed mask")
        if not (h_mask.any(1).all() and l_mask.any(1).all()):
            raise ValueError("Empty heavy or light observed residue mask")

        g_vec = h_fp32.masked_fill(~obs[..., None], 0.0).sum(1) / obs.sum(1, keepdim=True)
        h_vec = h_fp32.masked_fill(~h_mask[..., None], 0.0).sum(1) / h_mask.sum(1, keepdim=True)
        l_vec = h_fp32.masked_fill(~l_mask[..., None], 0.0).sum(1) / l_mask.sum(1, keepdim=True)
        c_vec = torch.cat([h_vec, l_vec], dim=-1)

        glob_chunks.append(g_vec.cpu())
        concat_chunks.append(c_vec.cpu())

    del model, bb
    torch.cuda.empty_cache()
    x_glob = torch.cat(glob_chunks, dim=0)
    x_concat = torch.cat(concat_chunks, dim=0)
    assert x_glob.shape == (len(pairs), 1280) and torch.isfinite(x_glob).all()
    assert x_concat.shape == (len(pairs), 2560) and torch.isfinite(x_concat).all()
    return x_glob, x_concat, identity


def eval_5fold(
    x: torch.Tensor,
    y: torch.Tensor,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    head_mode: str,
    epochs: int = 100,
    batch_size: int = 8,
    lr: float = 5e-5,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    fold_metrics = []
    final_train_losses = []
    for k, (tr, te) in enumerate(folds):
        fold_seed = seed + k
        random.seed(fold_seed)
        np.random.seed(fold_seed)
        torch.manual_seed(fold_seed)
        torch.cuda.manual_seed_all(fold_seed)

        in_dim = x.shape[1]
        if head_mode == "esm":
            head = EsmClassificationHead(in_dim, 3).to(device)
        elif head_mode == "h1280":
            head = WidthControlledHead(in_dim, 1280, 3).to(device)
        else:
            raise ValueError(f"Unknown head_mode: {head_mode}")

        loader = DataLoader(TensorDataset(x[tr], y[tr]), batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
        steps = epochs * len(loader)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

        last_loss = 0.0
        for _ in range(epochs):
            head.train()
            total = 0.0
            for xb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(head(xb.to(device)), yb.to(device))
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += loss.item() * len(xb)
            last_loss = total / len(tr)

        head.eval()
        with torch.no_grad():
            logits = head(x[te].to(device)).cpu()
        pred = logits.argmax(-1).numpy()
        scores = _metrics(y[te].numpy(), pred)
        fold_metrics.append({"fold": k, "n_train": int(len(tr)), "n_test": int(len(te)), "final_train_loss": last_loss, **scores})
        final_train_losses.append(last_loss)

    keys = ("accuracy", "f1_macro", "mcc")
    return {
        "in_dim": int(x.shape[1]),
        "head_mode": head_mode,
        "head_params": int(sum(p.numel() for p in head.parameters())),
        "mean": {k: float(np.mean([r[k] for r in fold_metrics])) for k in keys},
        "sample_sd_ddof1": {k: float(np.std([r[k] for r in fold_metrics], ddof=1)) for k in keys},
        "mean_final_train_loss": float(np.mean(final_train_losses)),
        "folds": fold_metrics,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, raw_pairs, _, folds = load_specificity()
    pairs, input_audit = adapt_pairs("specificity", raw_pairs)
    y = torch.tensor(df.label.to_numpy(), dtype=torch.long)

    summary = {
        "protocol": "specificity_pooling_ablation_fixed_last_100_v1",
        "epochs": 100,
        "batch_size": 8,
        "lr": 5e-5,
        "seed_base": 42,
        "input_audit": input_audit,
        "n_samples": len(df),
        "ophiuchus_ab_local_ref": {"accuracy": 0.6776, "f1_macro": 0.6766, "mcc": 0.5167, "dim": 2560},
        "models": {},
    }

    for name, ckpt, ref_metrics_path in CHECKPOINTS:
        t0 = time.time()
        print(f"\n=== [{name}] Extracting features from {ckpt} ===", flush=True)
        x_glob, x_concat, identity = extract_both_readouts(ckpt, pairs, batch_size=8, device="cuda")
        t_feat = time.time() - t0
        feat_stats = {
            "global_l2_norm_mean": float(x_glob.norm(dim=-1).mean()),
            "heavy_l2_norm_mean": float(x_concat[:, :1280].norm(dim=-1).mean()),
            "light_l2_norm_mean": float(x_concat[:, 1280:].norm(dim=-1).mean()),
            "hl_concat_l2_norm_mean": float(x_concat.norm(dim=-1).mean()),
            "hl_cosine_sim_mean": float(torch.nn.functional.cosine_similarity(x_concat[:, :1280], x_concat[:, 1280:], dim=-1).mean()),
        }
        print(f"  Feature extraction done in {t_feat:.1f}s | stats={feat_stats}", flush=True)

        ref_official = json.loads(ref_metrics_path.read_text())["mean"] if ref_metrics_path.is_file() else None

        res_glob = eval_5fold(x_glob, y, folds, head_mode="esm")
        print(f"  global_1280     (1.64M head): Acc={res_glob['mean']['accuracy']:.4f} F1={res_glob['mean']['f1_macro']:.4f} MCC={res_glob['mean']['mcc']:.4f} (official ref Acc={ref_official['accuracy']:.4f})", flush=True)

        res_cat = eval_5fold(x_concat, y, folds, head_mode="esm")
        print(f"  hl_concat_2560  (6.56M head): Acc={res_cat['mean']['accuracy']:.4f} F1={res_cat['mean']['f1_macro']:.4f} MCC={res_cat['mean']['mcc']:.4f} (delta Acc={res_cat['mean']['accuracy']-res_glob['mean']['accuracy']:+.4f})", flush=True)

        res_w = eval_5fold(x_concat, y, folds, head_mode="h1280")
        print(f"  hl_concat_h1280 (3.28M head): Acc={res_w['mean']['accuracy']:.4f} F1={res_w['mean']['f1_macro']:.4f} MCC={res_w['mean']['mcc']:.4f} (delta Acc={res_w['mean']['accuracy']-res_glob['mean']['accuracy']:+.4f})", flush=True)

        summary["models"][name] = {
            "identity": {k: identity[k] for k in ("checkpoint", "step", "model_sha256", "architecture_version", "parameter_count")},
            "feature_stats": feat_stats,
            "official_ref_mean": ref_official,
            "global_1280": res_glob,
            "hl_concat_2560": res_cat,
            "hl_concat_h1280": res_w,
            "delta_hl2560_vs_global1280": {
                k: res_cat["mean"][k] - res_glob["mean"][k] for k in ("accuracy", "f1_macro", "mcc")
            },
            "delta_hl1280_vs_global1280": {
                k: res_w["mean"][k] - res_glob["mean"][k] for k in ("accuracy", "f1_macro", "mcc")
            },
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\nALL DONE. Saved to {OUT_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
