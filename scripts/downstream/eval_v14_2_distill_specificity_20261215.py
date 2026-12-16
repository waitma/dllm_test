"""Evaluate latest V14.2 multi-teacher distilled checkpoint (step-5000) & parent (32200)
on the exact same Specificity multi-pooling probe protocol as Ophiuchus-Ab (813M).

Run:
  USE_TF=0 /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -Bu \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/eval_v14_2_distill_specificity_20261215.py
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

from downstream.grammar.ab_fv_input import adapt_pairs
from downstream.grammar.ab_probes import load_specificity
from scripts.downstream.sweep_specificity_hparams_20261202 import (
    OUT_DIR,
    build_stage_a_grid,
    eval_config_5fold,
    extract_multi_pool_features,
)

TARGETS = [
    (
        "v14_2_distill_e4_5000",
        ROOT / "output/v14_2_distill_20261215/e4_multi_teacher_8gpu_low/saved_milestones/checkpoint-5000",
    ),
    (
        "v14_2_parent_32200",
        ROOT / "output/v14_2_distill_20261215/parent_ckpt",
    ),
]

KEY_TAGS = [
    "pool=global_mean",
    "anchor",
    "pool=hl_mean_max",
    "pool=hl_mean_std",
    "pool=hl_mean_max_std",
    "combo_hl_mean_max_dp05_wd005_ls005",
    "combo_hl_mean_std_dp05_wd005_ls005",
    "combo_hl_mean_max_std_dp05_wd005_ls005",
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, raw_pairs, _, folds = load_specificity()
    pairs, input_audit = adapt_pairs("specificity", raw_pairs)
    y_cpu = torch.tensor(df.label.to_numpy(), dtype=torch.long)
    y_np = y_cpu.numpy()

    inner_splits = []
    for k, (tr, _) in enumerate(folds):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=100 + k)
        sub_tr, sub_va = next(sss.split(np.zeros(len(tr)), y_np[tr]))
        inner_splits.append((tr[sub_tr], tr[sub_va]))

    grid_map = dict(build_stage_a_grid())
    out_all = {
        "protocol": "specificity_full_hparam_sweep_inner_val_v1",
        "key_tags": KEY_TAGS,
        "input_audit": input_audit,
        "models": {},
    }

    for name, ckpt in TARGETS:
        t0 = time.time()
        print(f"\n================ [{name}] ================", flush=True)
        feats, ident = extract_multi_pool_features(name, ckpt, pairs, batch_size=16, device="cuda")
        print(
            f"  Features ready in {time.time()-t0:.1f}s | step={ident.get('step')} | cos(H,L)={ident['hl_cosine_sim_mean']:.4f}",
            flush=True,
        )
        cfg_results = {}
        for tag in KEY_TAGS:
            r = eval_config_5fold(feats, y_cpu, folds, inner_splits, grid_map[tag], device="cuda")
            cfg_results[tag] = r
            iv = r["inner_val_mean"]["accuracy"]
            om = r["outer_test_mean"]
            osd = r["outer_test_sd"]
            print(
                f"  {tag:38s} | iv={iv:.4f} | test={om['accuracy']:.4f}+/-{osd['accuracy']:.4f} "
                f"F1={om['f1_macro']:.4f} MCC={om['mcc']:.4f} ep={r['mean_selected_epoch']:.1f}",
                flush=True,
            )

        # Strict nested CV over the key configs
        nested_folds, nested_chosen = [], []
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
        print(
            f"  >>> Nested CV (8 key configs): Acc={nested_mean['accuracy']:.4f} F1={nested_mean['f1_macro']:.4f} "
            f"MCC={nested_mean['mcc']:.4f} | chosen={nested_chosen}",
            flush=True,
        )
        out_all["models"][name] = {
            "identity": ident,
            "nested_key8_mean": nested_mean,
            "nested_key8_chosen": nested_chosen,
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

    out_path = OUT_DIR / "v14_2_distill_summary.json"
    out_path.write_text(json.dumps(out_all, indent=2) + "\n")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
