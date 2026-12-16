"""Run Ophiuchus-Ab (813M) on the exact same Specificity multi-pooling + hparam sweep protocol.

Run (local A100, protenix_abtcr):
  USE_TF=0 /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/eval_ophiuchus_specificity_sweep_20261215.py

Reuses the exact grid, inner splits, seeds, normalization, head architectures, and strict nested
5-fold CV evaluator from scripts/downstream/sweep_specificity_hparams_20261202.py for a 100%
apples-to-apples comparison against our V14.1 checkpoints.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path("/project_c20250601/251105016/project/dllm_test")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dllm.pipelines.bioseq import Esm2ProteinTokenizer
from downstream.common import ChainPaddingCollator
from downstream.grammar.ab_fv_input import adapt_pairs
from downstream.grammar.ab_probes import load_specificity
from downstream.ophiuchus_eval.probe_common import load_embedder, resolve_checkpoint
from scripts.downstream.sweep_specificity_hparams_20261202 import (
    OUT_DIR,
    build_stage_a_grid,
    eval_config_5fold,
)


def extract_ophiuchus_multi_pool_features(
    pairs: list[tuple[str, str]],
    *,
    batch_size: int = 16,
    device: str = "cuda",
) -> tuple[dict[str, torch.Tensor], dict]:
    cache_path = OUT_DIR / "features_ophiuchus_ab_813m.pt"
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return payload["features"], payload["identity"]

    ckpt_path = resolve_checkpoint(None)
    model = load_embedder(ckpt_path, torch.device(device), sep_chains=True)
    model.eval().requires_grad_(False)
    collator = ChainPaddingCollator(tokenizer=Esm2ProteinTokenizer())
    layer_idx = model.config.num_hidden_layers

    buf = {k: [] for k in ("global_mean", "h_mean", "l_mean", "h_max", "l_max", "h_std", "l_std")}
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch_pairs = pairs[start : start + batch_size]
            h_seqs = [h for h, _ in batch_pairs]
            l_seqs = [l for _, l in batch_pairs]
            input_ids, chain_ids, _ = collator.stack_chains(h_seqs, l_seqs)
            input_ids = input_ids.to(device)
            chain_ids = chain_ids.to(device)

            hidden = model.model(input_ids, chain_ids, repr_layers=[layer_idx])["representations"][layer_idx]
            h32 = hidden.float()

            obs = model._mask(input_ids)
            hm = obs & chain_ids.eq(0)
            lm = obs & chain_ids.eq(1)
            assert torch.equal(hm.sum(1) + lm.sum(1), obs.sum(1))

            g_mean = h32.masked_fill(~obs[..., None], 0.0).sum(1) / obs.sum(1, keepdim=True).clamp_min(1)
            h_mean = h32.masked_fill(~hm[..., None], 0.0).sum(1) / hm.sum(1, keepdim=True).clamp_min(1)
            l_mean = h32.masked_fill(~lm[..., None], 0.0).sum(1) / lm.sum(1, keepdim=True).clamp_min(1)

            h_max = h32.masked_fill(~hm[..., None], -1e9).max(1).values
            l_max = h32.masked_fill(~lm[..., None], -1e9).max(1).values

            h_var = ((h32 - h_mean[:, None, :]) ** 2).masked_fill(~hm[..., None], 0.0).sum(1) / hm.sum(1, keepdim=True).clamp_min(1)
            l_var = ((h32 - l_mean[:, None, :]) ** 2).masked_fill(~lm[..., None], 0.0).sum(1) / lm.sum(1, keepdim=True).clamp_min(1)
            h_std = torch.sqrt(h_var.clamp_min(1e-8))
            l_std = torch.sqrt(l_var.clamp_min(1e-8))

            buf["global_mean"].append(g_mean.cpu())
            buf["h_mean"].append(h_mean.cpu())
            buf["l_mean"].append(l_mean.cpu())
            buf["h_max"].append(h_max.cpu())
            buf["l_max"].append(l_max.cpu())
            buf["h_std"].append(h_std.cpu())
            buf["l_std"].append(l_std.cpu())

    cat = {k: torch.cat(v, dim=0) for k, v in buf.items()}
    feats = {
        "global_mean": cat["global_mean"],
        "hl_mean": torch.cat([cat["h_mean"], cat["l_mean"]], dim=-1),
        "hl_mean_max": torch.cat([cat["h_mean"], cat["l_mean"], cat["h_max"], cat["l_max"]], dim=-1),
        "hl_mean_std": torch.cat([cat["h_mean"], cat["l_mean"], cat["h_std"], cat["l_std"]], dim=-1),
        "hl_mean_max_std": torch.cat(
            [cat["h_mean"], cat["l_mean"], cat["h_max"], cat["l_max"], cat["h_std"], cat["l_std"]], dim=-1
        ),
    }
    hl_cos = float(torch.nn.functional.cosine_similarity(cat["h_mean"], cat["l_mean"], dim=-1).mean().item())
    n_params = sum(p.numel() for p in model.parameters())
    ident = {
        "model": "Ophiuchus-Ab",
        "checkpoint": str(ckpt_path),
        "parameter_count": int(n_params),
        "hidden_dimension": int(cat["global_mean"].shape[-1]),
        "num_hidden_layers": int(layer_idx),
        "token_dropout": True,
        "use_multimer": True,
        "hl_cosine_sim_mean": hl_cos,
    }
    del model
    torch.cuda.empty_cache()
    torch.save({"features": feats, "identity": ident}, cache_path)
    return feats, ident


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, raw_pairs, _, folds = load_specificity()
    pairs, input_audit = adapt_pairs("specificity", raw_pairs)
    y_cpu = torch.tensor(df.label.to_numpy(), dtype=torch.long)
    y_np = y_cpu.numpy()

    # Exact same inner splits as sweep_specificity_hparams_20261202.py
    inner_splits = []
    for k, (tr, _) in enumerate(folds):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=100 + k)
        sub_tr, sub_va = next(sss.split(np.zeros(len(tr)), y_np[tr]))
        inner_splits.append((tr[sub_tr], tr[sub_va]))

    t0 = time.time()
    print("================ [ophiuchus_ab_813m] ================", flush=True)
    feats, ident = extract_ophiuchus_multi_pool_features(pairs, batch_size=16, device="cuda")
    print(
        f"  Features ready in {time.time()-t0:.1f}s | params={ident['parameter_count']:,} | cos(H,L)={ident['hl_cosine_sim_mean']:.4f}",
        flush=True,
    )

    grid = build_stage_a_grid()
    active_grid = [(t, c) for t, c in grid if c["head"] != "logreg"]
    print(f"Running {len(active_grid)} GPU configs (exact match to V14.1 sweep)...", flush=True)

    cfg_results = {}
    for idx, (tag, cfg) in enumerate(active_grid, 1):
        r = eval_config_5fold(feats, y_cpu, folds, inner_splits, cfg, device="cuda")
        cfg_results[tag] = r
        if idx % 10 == 0 or tag.startswith(("anchor", "pool=", "combo_")):
            iv = r["inner_val_mean"]["accuracy"]
            te = r["outer_test_mean"]["accuracy"]
            mcc = r["outer_test_mean"]["mcc"]
            ep = r["mean_selected_epoch"]
            print(
                f"  [{idx:02d}/{len(active_grid)}] {tag:34s} | inner_val={iv:.4f} | outer_test={te:.4f} (MCC={mcc:.4f}, ep={ep:.0f})",
                flush=True,
            )

    # Strict nested 5-fold CV (identical selection rule)
    nested_folds = []
    nested_chosen = []
    for k in range(5):
        best_tag = max(
            cfg_results.keys(),
            key=lambda t: (
                cfg_results[t]["per_fold_inner_val"][k]["accuracy"],
                cfg_results[t]["per_fold_inner_val"][k]["mcc"],
            ),
        )
        nested_chosen.append(best_tag)
        nested_folds.append(cfg_results[best_tag]["per_fold_outer_test"][k])

    nested_mean = {m: float(np.mean([r[m] for r in nested_folds])) for m in ("accuracy", "f1_macro", "mcc")}
    best_by_iv_tag = max(cfg_results.keys(), key=lambda t: cfg_results[t]["inner_val_mean"]["accuracy"])
    best_by_te_tag = max(cfg_results.keys(), key=lambda t: cfg_results[t]["outer_test_mean"]["accuracy"])

    # Also run exact legacy AirGen fixed-last sanity check (separate from nested CV grid)
    legacy_cfg = dict(
        pool="hl_mean",
        norm="none",
        head="esm_tanh_2560",
        lr=5e-5,
        bs=8,
        dropout=0.0,
        wd=1e-2,
        sched="linear",
        ls=0.0,
        max_ep=100,
        fixed_last=True,
    )
    legacy_res = eval_config_5fold(feats, y_cpu, folds, inner_splits, legacy_cfg, device="cuda")
    print(
        f"  [SANITY legacy_airgen_fixed100] outer_test={legacy_res['outer_test_mean']['accuracy']:.4f} "
        f"(F1={legacy_res['outer_test_mean']['f1_macro']:.4f}, MCC={legacy_res['outer_test_mean']['mcc']:.4f})",
        flush=True,
    )

    print(f"\n  >>> [ophiuchus_ab_813m] SUMMARY ({time.time()-t0:.1f}s):", flush=True)
    print(
        f"      Strict Nested 5-Fold CV (zero leakage): Acc={nested_mean['accuracy']:.4f} "
        f"F1={nested_mean['f1_macro']:.4f} MCC={nested_mean['mcc']:.4f} | chosen={nested_chosen}",
        flush=True,
    )
    print(
        f"      Best Single Config by Inner-Val:        {best_by_iv_tag} -> "
        f"iv={cfg_results[best_by_iv_tag]['inner_val_mean']['accuracy']:.4f}, "
        f"test={cfg_results[best_by_iv_tag]['outer_test_mean']['accuracy']:.4f} "
        f"(MCC={cfg_results[best_by_iv_tag]['outer_test_mean']['mcc']:.4f})",
        flush=True,
    )
    print(
        f"      Best Single Config on Test (diag only): {best_by_te_tag} -> "
        f"iv={cfg_results[best_by_te_tag]['inner_val_mean']['accuracy']:.4f}, "
        f"test={cfg_results[best_by_te_tag]['outer_test_mean']['accuracy']:.4f} "
        f"(MCC={cfg_results[best_by_te_tag]['outer_test_mean']['mcc']:.4f})",
        flush=True,
    )

    out_payload = {
        "protocol": "specificity_full_hparam_sweep_inner_val_v1",
        "n_samples": len(df),
        "n_configs": len(active_grid),
        "input_audit": input_audit,
        "identity": ident,
        "legacy_airgen_fixed100_sanity": {
            "cfg": legacy_cfg,
            "outer_test_mean": legacy_res["outer_test_mean"],
            "outer_test_sd": legacy_res["outer_test_sd"],
        },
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
    out_path = OUT_DIR / "ophiuchus_ab_summary.json"
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

