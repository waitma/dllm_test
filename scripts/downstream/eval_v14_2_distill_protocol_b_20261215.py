"""Run V14.2 E4 distilled (step-5000) & parent (32200) on exact Protocol B
(global_1280 vs hl_concat_2560 vs hl_concat_h1280, AirGen EsmClassificationHead 100ep fixed-last).

Uses GPU-resident batching (mathematically identical to audit_specificity_pooling_20261202.py:
AdamW lr=5e-5, wd=0.01, bs=8, 100 epochs, 10% linear warmup + linear decay, seed=42+fold,
no feature normalization, fixed-last epoch 100) while avoiding DataLoader CPU-to-GPU overhead.

Run:
  USE_TF=0 /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -Bu \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/eval_v14_2_distill_protocol_b_20261215.py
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
from transformers.optimization import get_linear_schedule_with_warmup

ROOT = Path("/project_c20250601/251105016/project/dllm_test")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from downstream.grammar.ab_probes import load_specificity
from downstream.ophiuchus_eval.specificity import EsmClassificationHead, _metrics
from scripts.downstream.audit_specificity_pooling_20261202 import WidthControlledHead

FEAT_DIR = ROOT / "output/diagnostics/specificity_hparam_sweep_20261202"
OUT_PATH = ROOT / "output/diagnostics/specificity_pooling_ablation_20261202/v14_2_distill_protocol_b.json"

TARGETS = [
    ("v14_2_distill_e4_5000", FEAT_DIR / "features_v14_2_distill_e4_5000.pt"),
    ("v14_2_parent_32200", FEAT_DIR / "features_v14_2_parent_32200.pt"),
]


def eval_5fold_fast(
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
    x_gpu = x.to(device)
    y_gpu = y.to(device)
    y_np = y.numpy()
    fold_metrics = []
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
            raise ValueError(head_mode)

        x_tr = x_gpu[tr]
        y_tr = y_gpu[tr]
        n = len(tr)
        steps_per_ep = math.ceil(n / batch_size)
        total_steps = epochs * steps_per_ep
        warmup_steps = int(0.1 * total_steps)
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        gen = torch.Generator(device=device).manual_seed(fold_seed)

        head.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen, device=device)
            for s in range(0, n, batch_size):
                idx = perm[s : s + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(head(x_tr[idx]), y_tr[idx])
                loss.backward()
                optimizer.step()
                scheduler.step()

        head.eval()
        with torch.no_grad():
            pred = head(x_gpu[te]).argmax(dim=-1).cpu().numpy()
        fold_metrics.append({"fold": k, **_metrics(y_np[te], pred)})

    keys = ("accuracy", "f1_macro", "mcc")
    return {
        "mean": {m: float(np.mean([r[m] for r in fold_metrics])) for m in keys},
        "sample_sd_ddof1": {m: float(np.std([r[m] for r in fold_metrics], ddof=1)) for m in keys},
        "folds": fold_metrics,
    }


def main():
    df, _, _, folds = load_specificity()
    y = torch.tensor(df.label.to_numpy(), dtype=torch.long)

    out = {"protocol": "exact_airgen_fixed_last_100ep_bs8_lr5e5", "models": {}}
    for name, fpath in TARGETS:
        t0 = time.time()
        payload = torch.load(fpath, map_location="cpu", weights_only=False)
        feats = payload["features"]
        ident = payload["identity"]
        x_glob = feats["global_mean"]
        x_hl = feats["hl_mean"]

        print(f"\n================ [{name}] (cos={ident['hl_cosine_sim_mean']:.4f}) ================", flush=True)
        r_glob = eval_5fold_fast(x_glob, y, folds, head_mode="esm")
        print(
            f"  global_1280     : Acc={r_glob['mean']['accuracy']:.4f}+/-{r_glob['sample_sd_ddof1']['accuracy']:.4f} "
            f"F1={r_glob['mean']['f1_macro']:.4f} MCC={r_glob['mean']['mcc']:.4f}",
            flush=True,
        )
        r_hl2560 = eval_5fold_fast(x_hl, y, folds, head_mode="esm")
        print(
            f"  hl_concat_2560  : Acc={r_hl2560['mean']['accuracy']:.4f}+/-{r_hl2560['sample_sd_ddof1']['accuracy']:.4f} "
            f"F1={r_hl2560['mean']['f1_macro']:.4f} MCC={r_hl2560['mean']['mcc']:.4f}",
            flush=True,
        )
        r_hl1280 = eval_5fold_fast(x_hl, y, folds, head_mode="h1280")
        print(
            f"  hl_concat_h1280 : Acc={r_hl1280['mean']['accuracy']:.4f}+/-{r_hl1280['sample_sd_ddof1']['accuracy']:.4f} "
            f"F1={r_hl1280['mean']['f1_macro']:.4f} MCC={r_hl1280['mean']['mcc']:.4f}",
            flush=True,
        )
        out["models"][name] = {
            "identity": ident,
            "global_1280": r_glob,
            "hl_concat_2560": r_hl2560,
            "hl_concat_h1280": r_hl1280,
            "elapsed_sec": round(time.time() - t0, 1),
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
