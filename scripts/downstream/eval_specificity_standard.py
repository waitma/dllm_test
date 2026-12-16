"""Canonical standard evaluation script for Antibody Bench #1: Specificity (HD-Flu-CoV).

Protocol ID: specificity_hl_concat_esm_100ep_v1
Spec: /project_c20250601/251105016/project/dllm_test/downstream/BENCHMARK_EVAL_STANDARD.md

How to run:
  # 1) Data & hash preflight (no weights required):
  USE_TF=0 PYTHONPATH=/project_c20250601/251105016/project/dllm_test \
    /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/eval_specificity_standard.py \
    --validate-only

  # 2) Evaluate any Ours checkpoint (V12 / V13 / V14 / V14.1 / V14.2):
  USE_TF=0 PYTHONPATH=/project_c20250601/251105016/project/dllm_test \
    /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -Bu \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/eval_specificity_standard.py \
    --checkpoint /abs/path/to/checkpoint \
    --out-dir /abs/path/to/fresh_out_dir

  # 3) Evaluate a local external baseline under the exact same protocol:
  USE_TF=0 PYTHONPATH=/project_c20250601/251105016/project/dllm_test \
    /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -Bu \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/eval_specificity_standard.py \
    --baseline ophiuchus_ab \
    --out-dir /abs/path/to/fresh_out_dir
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from transformers.optimization import get_linear_schedule_with_warmup

ROOT = Path("/project_c20250601/251105016/project/dllm_test")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from downstream.grammar.ab_features import file_sha256, write_json
from downstream.grammar.ab_fv_input import MANIFEST as FV_MANIFEST, adapt_pairs
from downstream.grammar.ab_probes import load_specificity
from downstream.ophiuchus_eval.specificity import EsmClassificationHead, _metrics

PROTOCOL_ID = "specificity_hl_concat_esm_100ep_v1"
EXPECTED_DATA_SHA256 = {
    str(ROOT / "data/downstream/specificity/hd-0_flu-1_cov-2.csv"): "768650fd2c481c4fde856ff372c17f14028701e316bb3671c1a855828368e4fd",
    str(ROOT / "data/downstream/specificity/TTE/hd-0_flu-1_cov-2_train0.csv"): "6c3e9b00fc22b0c14d0fc904f27de0b820e4362106953b7969eb8030e4798bfd",
    str(ROOT / "data/downstream/specificity/TTE/hd-0_flu-1_cov-2_test0.csv"): "5c9ad3e9983515355764b6579ce7af800bc1174742f1e3ad4c2fd0955b3f0123",
    str(ROOT / "data/downstream/specificity/TTE/hd-0_flu-1_cov-2_train1.csv"): "b0aebe51f83000a388070144a4f25f73fdba47cbe8c37c26940fa1bb08065ce2",
    str(ROOT / "data/downstream/specificity/TTE/hd-0_flu-1_cov-2_test1.csv"): "226384f80699dcc310ae893ae8206e9a69f843725d4e1b94932c234c059b32dc",
    str(ROOT / "data/downstream/specificity/TTE/hd-0_flu-1_cov-2_train2.csv"): "b60745a22b80eeb51991bf6bd7442f93ecf992444cede664286a08d71aa95d3f",
    str(ROOT / "data/downstream/specificity/TTE/hd-0_flu-1_cov-2_test2.csv"): "65cae5a56a3fc07a60f54a46b644ae5fd7bdca9a0008c1b12fd069bca5dca28e",
    str(ROOT / "data/downstream/specificity/TTE/hd-0_flu-1_cov-2_train3.csv"): "ffea897b042f71d797eab4a824146e8f2be890b7838f63d0bc604a9af82289b2",
    str(ROOT / "data/downstream/specificity/TTE/hd-0_flu-1_cov-2_test3.csv"): "d2b910d2a22dc6526ddde680b68f46742228aaa127a08625f4f5134e6416dbac",
    str(ROOT / "data/downstream/specificity/TTE/hd-0_flu-1_cov-2_train4.csv"): "49c5145b3a15117110d7f50c9ce757f1b5543eda19320ba3078557cf7bad2ce7",
    str(ROOT / "data/downstream/specificity/TTE/hd-0_flu-1_cov-2_test4.csv"): "3db59144956a1b42688662bbea55e11fc20e02771a4598bd9a95df38c9426cce",
    str(ROOT / "data/downstream/ab_fixed_v2_fv_manifest.json"): "4ed2d1c965282cf48908f4fac7526dca4cb7a437b4066f2df281d490148b1183",
}

SUPPORTED_BASELINES = (
    "ophiuchus_ab",
    "currab",
    "igbert",
    "ablang2",
    "antiberta2",
    "balm_paired",
    "esm2_650m",
    "esmc_300m",
    "esmc_600m",
    "dplm2_650m",
)

# Locked standard probe hyperparameters (specificity_hl_concat_esm_100ep_v1)
LOCKED_EPOCHS = 100
LOCKED_BATCH_SIZE = 8
LOCKED_LR = 5e-5
LOCKED_WEIGHT_DECAY = 0.01
LOCKED_WARMUP_RATIO = 0.1
LOCKED_SEED = 42


def load_and_verify_data():
    """Load Specificity data + official 5 TTE folds, apply fixed-v2-fv, and verify all SHA-256 locks."""
    df, raw_pairs, paths, folds = load_specificity()
    pairs, input_audit = adapt_pairs("specificity", raw_pairs)
    paths.append(FV_MANIFEST)
    for train, test in folds:
        if {pairs[i] for i in train} & {pairs[i] for i in test}:
            raise ValueError("Fv extraction introduced identical sequence pairs across folds")

    actual_sha = {str(Path(p).resolve()): file_sha256(Path(p)) for p in paths}
    for exp_path, exp_hash in EXPECTED_DATA_SHA256.items():
        got = actual_sha.get(exp_path)
        if got != exp_hash:
            raise ValueError(f"Data integrity SHA-256 mismatch for {exp_path}: expected {exp_hash}, got {got}")
    return df, pairs, folds, input_audit, actual_sha


@torch.inference_mode()
def extract_ours_hl_concat(
    checkpoint: Path,
    pairs: list[tuple[str, str]],
    *,
    batch_size: int = 16,
    device: str = "cuda",
) -> tuple[torch.Tensor, dict]:
    """Extract clean frozen [VH_mean || VL_mean] (2560d FP32) from any Ours V12/V13/V14/V14.1/V14.2 ckpt."""
    from downstream.v13_v14_eval import backbone_for, load_any

    model, identity = load_any(checkpoint, device=device)
    assert not any(p.requires_grad for p in model.parameters()), "Backbone must be frozen"
    bb = backbone_for(model, identity, batch_size=batch_size)
    records = [
        BioSeqRecord(
            [BioSeqChain(h, "antibody_heavy"), BioSeqChain(l, "antibody_light")],
            task_type="antibody",
            source=PROTOCOL_ID,
        )
        for h, l in pairs
    ]
    h_role = CHAIN_ROLE_TO_ID["antibody_heavy"]
    l_role = CHAIN_ROLE_TO_ID["antibody_light"]

    h_chunks, l_chunks = [], []
    for start in range(0, len(records), batch_size):
        batch = bb.collator(records[start : start + batch_size])
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        hidden, _ = bb._final_hidden(batch)
        h32 = hidden.float()

        obs = batch["residue_mask"] & batch["attention_mask"]
        hm = obs & batch["role_ids"].eq(h_role)
        lm = obs & batch["role_ids"].eq(l_role)
        if not torch.equal(hm.sum(1) + lm.sum(1), obs.sum(1)):
            raise ValueError("Heavy + Light observed residue mask mismatch vs global observed mask")
        if not (hm.any(1).all() and lm.any(1).all()):
            raise ValueError("Empty heavy or light observed residue mask")

        h_mean = h32.masked_fill(~hm[..., None], 0.0).sum(1) / hm.sum(1, keepdim=True)
        l_mean = h32.masked_fill(~lm[..., None], 0.0).sum(1) / lm.sum(1, keepdim=True)
        h_chunks.append(h_mean.cpu())
        l_chunks.append(l_mean.cpu())

    del model, bb
    torch.cuda.empty_cache()

    h_all = torch.cat(h_chunks, dim=0)
    l_all = torch.cat(l_chunks, dim=0)
    x_hl = torch.cat([h_all, l_all], dim=-1)
    assert x_hl.shape == (len(pairs), 2 * h_all.shape[-1]) and torch.isfinite(x_hl).all()
    hl_cos = float(torch.nn.functional.cosine_similarity(h_all, l_all, dim=-1).mean().item())
    manifest = {
        **identity,
        "pool": "hl_concat_mean",
        "feature_dim": int(x_hl.shape[-1]),
        "n": int(len(pairs)),
        "hl_cosine_sim_mean": hl_cos,
    }
    return x_hl, manifest


def extract_baseline_hl_concat(
    baseline: str,
    pairs: list[tuple[str, str]],
    *,
    batch_size: int = 32,
    device: str = "cuda",
) -> tuple[torch.Tensor, dict]:
    """Extract clean frozen [VH_mean || VL_mean] for a supported local external baseline."""
    if baseline == "ophiuchus_ab":
        from scripts.downstream.eval_ophiuchus_specificity_sweep_20261215 import extract_ophiuchus_multi_pool_features

        feats, ident = extract_ophiuchus_multi_pool_features(pairs, batch_size=min(batch_size, 16), device=device)
    else:
        from scripts.downstream.eval_all_ab_baselines_specificity_20261215 import extract_baseline_features

        feats, ident = extract_baseline_features(baseline, pairs, batch_size=batch_size, device=device)
    x_hl = feats["hl_mean"].float().cpu()
    assert x_hl.shape[0] == len(pairs) and torch.isfinite(x_hl).all()
    manifest = {
        **ident,
        "pool": "hl_concat_mean",
        "feature_dim": int(x_hl.shape[-1]),
        "n": int(len(pairs)),
    }
    return x_hl, manifest


def run_standard_5fold(df: pd.DataFrame, x: torch.Tensor, folds, out_dir: Path, device: str) -> dict:
    """Locked 5-fold fixed-last-100 training with save/reload parity check and zero test selection."""
    y = torch.tensor(df.label.to_numpy(), dtype=torch.long)
    x_gpu = x.to(device)
    y_gpu = y.to(device)
    y_np = y.numpy()

    in_dim = int(x.shape[1])
    predictions = []
    fold_metrics = []

    for k, (tr, te) in enumerate(folds):
        folder = out_dir / f"fold_{k}"
        folder.mkdir(parents=True, exist_ok=True)

        fold_seed = LOCKED_SEED + k
        random.seed(fold_seed)
        np.random.seed(fold_seed)
        torch.manual_seed(fold_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(fold_seed)

        head = EsmClassificationHead(in_dim, 3).to(device)
        x_tr = x_gpu[tr]
        y_tr = y_gpu[tr]
        n = len(tr)
        steps_per_ep = math.ceil(n / LOCKED_BATCH_SIZE)
        total_steps = LOCKED_EPOCHS * steps_per_ep
        warmup_steps = int(LOCKED_WARMUP_RATIO * total_steps)
        optimizer = torch.optim.AdamW(head.parameters(), lr=LOCKED_LR, weight_decay=LOCKED_WEIGHT_DECAY)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        gen = torch.Generator(device=device).manual_seed(fold_seed)

        history = []
        for ep in range(1, LOCKED_EPOCHS + 1):
            head.train()
            total_loss = 0.0
            perm = torch.randperm(n, generator=gen, device=device)
            for s in range(0, n, LOCKED_BATCH_SIZE):
                idx = perm[s : s + LOCKED_BATCH_SIZE]
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(head(x_tr[idx]), y_tr[idx])
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += float(loss.item()) * len(idx)
            history.append({"epoch": ep, "train_loss": total_loss / n})

        head.eval()
        head_path = folder / "selected_head.pt"
        torch.save(
            {
                "state_dict": {name: val.detach().cpu() for name, val in head.state_dict().items()},
                "hidden_dim": in_dim,
                "num_classes": 3,
                "selected_epoch": LOCKED_EPOCHS,
                "selection_rule": "fixed_last_no_test_selection",
                "seed": fold_seed,
            },
            head_path,
        )

        # Evaluate from reloaded persisted head and verify exact parity
        restored = EsmClassificationHead(in_dim, 3).to(device).eval()
        restored.load_state_dict(torch.load(head_path, map_location="cpu", weights_only=False)["state_dict"])
        with torch.no_grad():
            logits = restored(x_gpu[te]).cpu()
            orig_logits = head(x_gpu[te]).cpu()
            if not torch.allclose(logits, orig_logits, rtol=1e-6, atol=1e-6) or not torch.equal(
                logits.argmax(-1), orig_logits.argmax(-1)
            ):
                raise ValueError(f"Fold {k}: selected-head save/reload changed predictions")

        pred = logits.argmax(-1).numpy()
        probs = logits.softmax(-1).numpy()
        scores = _metrics(y_np[te], pred)
        fold_metrics.append({"fold": k, "n_train": int(len(tr)), "n_test": int(len(te)), **scores})

        write_json(
            folder / "selection.json",
            {
                "selected_epoch": LOCKED_EPOCHS,
                "rule": "fixed_last_no_test_selection",
                "seed": fold_seed,
                "train_ids": df.name.iloc[tr].tolist(),
                "test_ids": df.name.iloc[te].tolist(),
            },
        )
        write_json(folder / "train_history.json", history)
        frame = pd.DataFrame(
            {
                "sample_id": df.name.iloc[te].to_numpy(),
                "fold": k,
                "y_true": y_np[te],
                "y_pred": pred,
                "logit_0": logits[:, 0].numpy(),
                "logit_1": logits[:, 1].numpy(),
                "logit_2": logits[:, 2].numpy(),
                "prob_0": probs[:, 0],
                "prob_1": probs[:, 1],
                "prob_2": probs[:, 2],
            }
        )
        frame.to_csv(folder / "predictions.csv", index=False)
        predictions.append(frame)
        print(f"specificity fold {k}: Acc={scores['accuracy']:.4f} F1={scores['f1_macro']:.4f} MCC={scores['mcc']:.4f}", flush=True)

    pd.concat(predictions, ignore_index=True).to_csv(out_dir / "oof_predictions.csv", index=False)
    keys = ("accuracy", "f1_macro", "mcc")
    return {
        "protocol": PROTOCOL_ID,
        "folds": fold_metrics,
        "mean": {m: float(np.mean([r[m] for r in fold_metrics])) for m in keys},
        "sample_sd_ddof1": {m: float(np.std([r[m] for r in fold_metrics], ddof=1)) for m in keys},
        "selected_epoch": LOCKED_EPOCHS,
        "aggregation": "mean_of_selected_fold_metrics",
        "hyperparameters": {
            "pool": "hl_concat_mean",
            "normalization": "none",
            "head": f"EsmClassificationHead({in_dim}, 3)",
            "epochs": LOCKED_EPOCHS,
            "batch_size": LOCKED_BATCH_SIZE,
            "lr": LOCKED_LR,
            "weight_decay": LOCKED_WEIGHT_DECAY,
            "warmup_ratio": LOCKED_WARMUP_RATIO,
            "seed_base": LOCKED_SEED,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Absolute path to Ours checkpoint directory")
    parser.add_argument("--baseline", choices=SUPPORTED_BASELINES, help="Evaluate a local external baseline")
    parser.add_argument("--out-dir", type=Path, help="Fresh output directory for results")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--validate-only", action="store_true", help="Verify dataset integrity hashes only")
    args = parser.parse_args()

    df, pairs, folds, input_audit, data_sha = load_and_verify_data()
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "protocol": PROTOCOL_ID,
                    "n_samples": len(df),
                    "max_H_L_lengths": [max(len(h) for h, _ in pairs), max(len(l) for _, l in pairs)],
                    "input_audit": input_audit,
                    "verified_files": len(data_sha),
                },
                indent=2,
            )
        )
        return

    if bool(args.checkpoint) == bool(args.baseline):
        parser.error("Provide exactly one of --checkpoint or --baseline")
    if args.out_dir is None:
        parser.error("--out-dir is required")
    if (args.out_dir / "metrics.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing metrics: {args.out_dir / 'metrics.json'}")

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target_name = f"baseline:{args.baseline}" if args.baseline else str(args.checkpoint.resolve())

    manifest = {
        "task": "specificity",
        "protocol": PROTOCOL_ID,
        "target": target_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_audit": input_audit,
        "runtime_versions": {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "cuda": torch.version.cuda,
        },
        "data_sha256": data_sha,
        "runner_sha256": file_sha256(Path(__file__)),
        "sample_ids": df.name.tolist(),
    }
    manifest_path = args.out_dir / "run_manifest.json"
    write_json(manifest_path, manifest)

    if args.baseline:
        x_hl, feature_manifest = extract_baseline_hl_concat(
            args.baseline, pairs, batch_size=args.embedding_batch_size, device=args.device
        )
    else:
        x_hl, feature_manifest = extract_ours_hl_concat(
            args.checkpoint, pairs, batch_size=args.embedding_batch_size, device=args.device
        )
    write_json(args.out_dir / "feature_manifest.json", feature_manifest)

    result = run_standard_5fold(df, x_hl, folds, args.out_dir, device=args.device)
    elapsed = round(time.time() - t0, 1)
    payload = {
        "task": "specificity",
        "target": target_name,
        "feature_manifest": feature_manifest,
        "run_manifest_sha256": file_sha256(manifest_path),
        "elapsed_sec": elapsed,
        **result,
    }
    write_json(args.out_dir / "metrics.json", payload)
    m = result["mean"]
    sd = result["sample_sd_ddof1"]
    print(
        f"\nDONE [{PROTOCOL_ID}] ({elapsed}s) -> "
        f"Acc={m['accuracy']:.4f}+/-{sd['accuracy']:.4f} | "
        f"F1={m['f1_macro']:.4f}+/-{sd['f1_macro']:.4f} | "
        f"MCC={m['mcc']:.4f}+/-{sd['mcc']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
