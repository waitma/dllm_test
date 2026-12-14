"""Evaluate local ALM baselines on the first four ALM-benchmark tasks (same protocol as V12).

Models supported (all local weights, zero network download):
  - ablang2      : oxpig/AbLang2 paired (45M, d=480)       [Paper Top-3 baseline]
  - antiberta2   : alchemab/antiberta2 (202M, d=1024)      [Paper Top-3 baseline]
  - antiberty    : AntiBERTy_md_smooth (26M, d=512)        [Exact Paper baseline]
  - igbert       : Exscientia/IgBert (420M, d=1024)        [Strong paired ALM]
  - balm_paired  : brineylab/BALM-paired (304M, d=1024)    [Strong paired ALM]
  - ophiuchus_ab : Ophiuchus-Ab (813M MINT ESM2 multimer, d=1280; native [cls]VH[eos][cls]VL[eos] + chain ids)

Ophiuchus-Ab frozen-only backfill (same splits/MLP head/seed; global true-residue mean of the last layer):
  USE_TF=0 /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/eval_alm_benchmark_baselines.py \
    --frozen-models ophiuchus_ab --finetune-models \
    --out-dir /project_c20250601/251105016/project/dllm_test/output/downstream_generation/alm_benchmark_v12_20261128

How to run:
  source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
  conda activate /project_c20250601/251105016/conda/envs/pllm
  USE_TF=0 /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/eval_alm_benchmark_baselines.py \
    --frozen-models ablang2 antiberta2 antiberty igbert balm_paired \
    --finetune-models ablang2 antiberty antiberta2 \
    --out-dir /project_c20250601/251105016/project/dllm_test/output/downstream_generation/alm_benchmark_v12_20261128
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path("/project_c20250601/251105016/project/dllm_test")
TEACHERS = ROOT / "model_weights/ab_teachers_20261124"
DATA_ROOT = ROOT / "downstream/benchmark/baselines/alm_benchmark/datasets"
ALM_CODE = ROOT / "downstream/benchmark/baselines/alm_benchmark/codes"
sys.path[:0] = [str(ROOT), str(ALM_CODE)]

from scripts.downstream.eval_alm_benchmark_v12 import (
    ALL_TASKS,
    COVID_DICT,
    COVID_LABELS,
    MLPHead,
    RoBERTaSeqHead,
    TASK_META,
    compute_task_metrics,
    set_seed,
)

ALL_BASELINES = ("ablang2", "antiberta2", "antiberty", "igbert", "balm_paired", "ophiuchus_ab")


def load_raw_task_data(task: str):
    """Return dict[split] -> (items, targets) where items are dicts with vh/vl/seq."""
    splits = {}
    if task == "paratope":
        for sp, fn in [("train", "sabdab_train_clustered.parquet"),
                       ("val", "sabdab_val_clustered.parquet"),
                       ("test", "sabdab_test_clustered.parquet")]:
            df = pd.read_parquet(DATA_ROOT / "paratope" / fn)
            items, targets = [], []
            for seq, lab in zip(df["sequence"].tolist(), df["paratope_labels"].tolist()):
                seq = str(seq).strip()
                y = np.array([1 if c == "P" else 0 for c in lab], dtype=np.int64)
                assert len(seq) == len(y)
                items.append({"seq": seq, "vh": seq, "vl": ""})
                targets.append(y)
            splits[sp] = (items, targets)
    elif task == "her2":
        for sp, fn in [("train", "her2_train.csv"),
                       ("val", "her2_val.csv"),
                       ("test", "her2_test.csv")]:
            df = pd.read_csv(DATA_ROOT / "HER2" / fn)
            items = [
                {"vh": vh.replace(" ", "").strip(), "vl": vl.replace(" ", "").strip()}
                for vh, vl in zip(df["VH"].astype(str), df["VL"].astype(str))
            ]
            targets = df["labels"].to_numpy(dtype=np.int64)
            splits[sp] = (items, targets)
    elif task == "covid":
        for sp, fn in [("train", "covid_train.csv"),
                       ("val", "covid_val.csv"),
                       ("test", "covid_test.csv")]:
            df = pd.read_csv(DATA_ROOT / "Covid" / fn)
            df = df.query("VL != 'ND'").reset_index(drop=True)
            items, targets = [], []
            for _, row in df.iterrows():
                vh = str(row["VHorVHH"]).strip()[:166]
                vl_raw = row["VL"]
                vl = "" if pd.isna(vl_raw) else str(vl_raw).strip()[:134]
                items.append({"vh": vh, "vl": vl})
                oh = np.zeros(len(COVID_LABELS), dtype=np.float32)
                b = row["Binds to"]
                if pd.notna(b) and str(b).strip():
                    for it in str(b).split(","):
                        if it in COVID_DICT:
                            oh[COVID_DICT[it]] = 1.0
                targets.append(oh)
            splits[sp] = (items, np.stack(targets, axis=0))
    elif task == "affinity_vh":
        for sp, fn in [("train", "VH_train.csv"),
                       ("val", "VH_val.csv"),
                       ("test", "VH_test.csv")]:
            df = pd.read_csv(DATA_ROOT / "VH" / fn)
            items = [{"vh": str(s).strip(), "vl": ""} for s in df["heavy"]]
            targets = df["affinity"].to_numpy(dtype=np.float32)
            splits[sp] = (items, targets)
    elif task == "affinity_vl":
        for sp, fn in [("train", "VL_train.csv"),
                       ("val", "VL_val.csv"),
                       ("test", "VL_test.csv")]:
            df = pd.read_csv(DATA_ROOT / "VL" / fn)
            items = [{"vh": "", "vl": str(s).strip()} for s in df["light"]]
            targets = df["affinity"].to_numpy(dtype=np.float32)
            splits[sp] = (items, targets)
    else:
        raise ValueError(task)
    return splits


class _DefaultMap(dict):
    """aa -> token id map that sends non-canonical residues to X (Ophiuchus-Ab/ESM alphabet)."""

    def __init__(self, base: dict, default: int):
        super().__init__(base)
        self.default = default

    def __missing__(self, key):
        return self.default


class BaselineAdapter:
    """Unified wrapper producing (hidden_states, residue_mask) for any local ALM."""

    def __init__(self, name: str, device: str = "cuda"):
        self.name = name
        self.device = device
        self.model, self.tokenizer, self.dim, self.params = self._load(name, device)

    @staticmethod
    def _load(name: str, device: str):
        if name == "ablang2":
            from models.Ablang2.Ablang2_tokenizers import AB2tokenizer
            from models.Ablang2.Model_ablang2 import AbRep
            tok = AB2tokenizer()
            wt = TEACHERS / "ablang2_pkg/ablang2/model-weights-ablang2-paired/model.pt"
            mod = AbRep(
                vocab_size=26, hidden_embed_size=480, n_attn_heads=20,
                n_encoder_blocks=12, padding_tkn=21, mask_tkn=23,
                layer_norm_eps=1e-12, a_fn="swiglu", dropout=0.0,
            )
            sd = torch.load(wt, map_location="cpu", weights_only=False)
            rep_sd = {k.replace("AbRep.", ""): v for k, v in sd.items() if k.startswith("AbRep.")}
            mod.load_state_dict(rep_sd, strict=True)
            mod = mod.to(device).eval()
            return mod, tok, 480, sum(p.numel() for p in mod.parameters())
        elif name == "antiberta2":
            from transformers import RoFormerModel, RoFormerTokenizer
            p = str(TEACHERS / "antiberta2")
            tok = RoFormerTokenizer.from_pretrained(p)
            mod = RoFormerModel.from_pretrained(p).to(device).eval()
            return mod, tok, int(mod.config.hidden_size), sum(p.numel() for p in mod.parameters())
        elif name == "antiberty":
            import antiberty
            from transformers import BertModel, BertTokenizer
            p = Path(antiberty.__file__).parent / "trained_models"
            tok = BertTokenizer(vocab_file=str(p / "vocab.txt"), do_lower_case=False)
            mod = BertModel.from_pretrained(str(p / "AntiBERTy_md_smooth")).to(device).eval()
            return mod, tok, int(mod.config.hidden_size), sum(p.numel() for p in mod.parameters())
        elif name == "igbert":
            from transformers import AutoModel, AutoTokenizer
            p = str(TEACHERS / "IgBert")
            tok = AutoTokenizer.from_pretrained(p)
            mod = AutoModel.from_pretrained(p).to(device).eval()
            return mod, tok, int(mod.config.hidden_size), sum(p.numel() for p in mod.parameters())
        elif name == "balm_paired":
            from transformers import AutoModel, AutoTokenizer
            p = str(TEACHERS / "BALM-paired")
            tok = AutoTokenizer.from_pretrained(p)
            mod = AutoModel.from_pretrained(p).to(device).eval()
            return mod, tok, int(mod.config.hidden_size), sum(p.numel() for p in mod.parameters())
        elif name == "ophiuchus_ab":
            from scripts.research.ab_vesm_teachers import OphiuchusAbTeacher
            teacher = OphiuchusAbTeacher(device=device, bf16=False)
            mod = teacher.model
            return mod, teacher, 1280, sum(p.numel() for p in mod.parameters())
        raise ValueError(f"Unknown baseline: {name}")

    def tokenize_all(self, task: str, items: list[dict]) -> dict[str, torch.Tensor]:
        """Pre-tokenize an entire split into contiguous CPU tensors + residue_mask."""
        if self.name == "ablang2":
            seqs = []
            for it in items:
                vh, vl = it["vh"], it["vl"]
                if task == "paratope":
                    seqs.append(f"<{vh}>|")
                elif task == "affinity_vh":
                    seqs.append(f"<{vh}>|<>")
                elif task == "affinity_vl":
                    seqs.append(f"<>|<{vl}>")
                else:
                    seqs.append(f"<{vh}>|<{vl}>" if vl else f"<{vh}>|")
            ids = self.tokenizer(seqs, pad=True, w_extra_tkns=False)
            if not torch.is_tensor(ids):
                ids = torch.tensor(ids, dtype=torch.long)
            else:
                ids = ids.long()
            # Special tokens in AbLang2: 0='<', 21=PAD, 22='>', 25='|'
            res_mask = (ids != 0) & (ids != 21) & (ids != 22) & (ids != 25)
            # Sanity check residue count matches sequence length
            for i in range(min(5, len(items))):
                exp = len(items[i]["vh"]) + len(items[i]["vl"])
                got = int(res_mask[i].sum().item())
                assert got == exp, f"AbLang2 mask mismatch row {i}: {got} vs {exp}"
            return {"input_ids": ids.contiguous(), "residue_mask": res_mask.contiguous()}

        elif self.name in ("antiberta2", "antiberty"):
            # Exact ALM-benchmark input formatting: space-separated single-AA tokens
            max_len = 256 if self.name == "antiberta2" else 320
            seqs = [" ".join((it["vh"] + it["vl"])) for it in items]
            enc = self.tokenizer(seqs, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            ids = enc["input_ids"]
            attn = enc["attention_mask"]
            res_mask = attn.bool().clone()
            for sid in self.tokenizer.all_special_ids:
                res_mask &= (ids != sid)
            for i in range(min(5, len(items))):
                exp = len(items[i]["vh"]) + len(items[i]["vl"])
                got = int(res_mask[i].sum().item())
                if task == "paratope" or exp + 2 <= max_len:
                    assert got == exp, f"{self.name} mask mismatch row {i}: {got} vs {exp}"
            return {
                "input_ids": ids.contiguous(),
                "attention_mask": attn.contiguous(),
                "residue_mask": res_mask.contiguous(),
            }

        elif self.name == "igbert":
            # IgBert supports native paired (" ".join(vh), " ".join(vl)) and single-chain
            if task in ("her2", "covid"):
                s1 = [" ".join(it["vh"]) for it in items]
                s2 = [" ".join(it["vl"]) if it["vl"] else "" for it in items]
                enc = self.tokenizer(s1, s2, padding=True, truncation=True, max_length=320, return_tensors="pt")
            else:
                seqs = [" ".join(it["vh"] or it["vl"]) for it in items]
                enc = self.tokenizer(seqs, padding=True, truncation=True, max_length=320, return_tensors="pt")
            ids = enc["input_ids"]
            attn = enc["attention_mask"]
            res_mask = attn.bool().clone()
            for sid in self.tokenizer.all_special_ids:
                res_mask &= (ids != sid)
            for i in range(min(5, len(items))):
                exp = len(items[i]["vh"]) + len(items[i]["vl"])
                got = int(res_mask[i].sum().item())
                assert got == exp, f"IgBert mask mismatch row {i}: {got} vs {exp}"
            out = {
                "input_ids": ids.contiguous(),
                "attention_mask": attn.contiguous(),
                "residue_mask": res_mask.contiguous(),
            }
            if "token_type_ids" in enc:
                out["token_type_ids"] = enc["token_type_ids"].contiguous()
            return out

        elif self.name == "balm_paired":
            if task in ("her2", "covid"):
                s1 = [it["vh"] for it in items]
                s2 = [it["vl"] for it in items]
                enc = self.tokenizer(s1, s2, padding=True, truncation=True, max_length=320, return_tensors="pt")
            else:
                seqs = [it["vh"] or it["vl"] for it in items]
                enc = self.tokenizer(seqs, padding=True, truncation=True, max_length=320, return_tensors="pt")
            ids = enc["input_ids"]
            attn = enc["attention_mask"]
            res_mask = attn.bool().clone()
            for sid in self.tokenizer.all_special_ids:
                res_mask &= (ids != sid)
            for i in range(min(5, len(items))):
                exp = len(items[i]["vh"]) + len(items[i]["vl"])
                got = int(res_mask[i].sum().item())
                assert got == exp, f"BALM-paired mask mismatch row {i}: {got} vs {exp}"
            return {
                "input_ids": ids.contiguous(),
                "attention_mask": attn.contiguous(),
                "residue_mask": res_mask.contiguous(),
            }
        elif self.name == "ophiuchus_ab":
            # Native Ophiuchus-Ab layout via the audited teacher encoder: [cls]VH[eos][cls]VL[eos],
            # chain ids 0/1; single-chain tasks use [cls]chain[eos] with chain id 0.
            teacher = self.tokenizer
            aa_map = dict(teacher.aa_tok_map)
            x_id = int(teacher.tokenizer.token_to_id["X"])
            enc_rows, cid_rows, masks = [], [], []
            for it in items:
                vh, vl = it["vh"], it["vl"]
                if task in ("paratope", "affinity_vh"):
                    vl = ""
                elif task == "affinity_vl":
                    vh = ""
                saved = teacher.aa_tok_map
                teacher.aa_tok_map = _DefaultMap(aa_map, x_id)
                try:
                    ids, cids, h_sl, l_sl = teacher._encode_pair(vh or None, vl or None)
                finally:
                    teacher.aa_tok_map = saved
                m = [False] * len(ids)
                for sl in (h_sl, l_sl):
                    if sl is not None:
                        for j in range(sl.start, sl.stop):
                            m[j] = True
                enc_rows.append(ids)
                cid_rows.append(cids)
                masks.append(m)
            max_l = max(len(r) for r in enc_rows)
            ids_t = torch.full((len(items), max_l), teacher.pad_id, dtype=torch.long)
            cid_t = torch.zeros((len(items), max_l), dtype=torch.long)
            res_mask = torch.zeros((len(items), max_l), dtype=torch.bool)
            for i, (r, c, m) in enumerate(zip(enc_rows, cid_rows, masks)):
                ids_t[i, :len(r)] = torch.tensor(r)
                cid_t[i, :len(c)] = torch.tensor(c)
                res_mask[i, :len(m)] = torch.tensor(m)
            for i in range(len(items)):
                vh, vl = items[i]["vh"], items[i]["vl"]
                exp = len(vh) if task in ("paratope", "affinity_vh") else (
                    len(vl) if task == "affinity_vl" else len(vh) + len(vl))
                got = int(res_mask[i].sum().item())
                assert got == exp, f"Ophiuchus-Ab mask mismatch row {i}: {got} vs {exp}"
            return {"input_ids": ids_t.contiguous(), "chain_ids": cid_t.contiguous(),
                    "residue_mask": res_mask.contiguous()}
        raise ValueError(self.name)

    def forward_hidden(self, batch_dev: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.name == "ablang2":
            return self.model(batch_dev["input_ids"]).last_hidden_states
        elif self.name == "ophiuchus_ab":
            layer = self.model.num_layers
            return self.model(batch_dev["input_ids"], batch_dev["chain_ids"], repr_layers=[layer])["representations"][layer]
        elif self.name == "igbert" and "token_type_ids" in batch_dev:
            return self.model(
                input_ids=batch_dev["input_ids"],
                attention_mask=batch_dev["attention_mask"],
                token_type_ids=batch_dev["token_type_ids"],
            ).last_hidden_state
        else:
            return self.model(
                input_ids=batch_dev["input_ids"],
                attention_mask=batch_dev["attention_mask"],
            ).last_hidden_state


def extract_baseline_features(adapter: BaselineAdapter, tok_dict, token_level: bool, batch_size: int = 256):
    adapter.model.eval()
    n = tok_dict["input_ids"].shape[0]
    out_list = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            b_dev = {k: v[start:end].to(adapter.device, non_blocking=True) for k, v in tok_dict.items()}
            hidden = adapter.forward_hidden(b_dev)
            mask = b_dev["residue_mask"]
            if token_level:
                out_list.append(hidden[mask].float().cpu().numpy())
            else:
                pooled = (hidden.float().masked_fill(~mask[..., None], 0.0).sum(1)
                          / mask.sum(1, keepdim=True).clamp(min=1))
                out_list.append(pooled.cpu().numpy())
    return np.concatenate(out_list, axis=0)


def run_frozen_baseline(adapter: BaselineAdapter, task: str, tok_splits, raw_splits, seed: int = 42):
    t0 = time.time()
    set_seed(seed)
    meta = TASK_META[task]
    token_level = meta["token_level"]

    feats, ys = {}, {}
    for sp in ("train", "val", "test"):
        feats[sp] = extract_baseline_features(adapter, tok_splits[sp], token_level=token_level, batch_size=256).astype(np.float32)
        if token_level:
            ys[sp] = np.concatenate(raw_splits[sp][1], axis=0)
            assert feats[sp].shape[0] == ys[sp].shape[0], f"{feats[sp].shape[0]} vs {ys[sp].shape[0]}"
        else:
            ys[sp] = raw_splits[sp][1]
    t_feat = time.time() - t0

    dim = feats["train"].shape[1]
    out_dim = meta["num_labels"]
    device = adapter.device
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
            optimizer.zero_grad(set_to_none=True)
            logits = head(X_tr[idx])
            if task in ("affinity_vh", "affinity_vl"):
                loss = loss_fn(logits.squeeze(-1), y_tr[idx])
            else:
                loss = loss_fn(logits, y_tr[idx])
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
    return {
        "mode": "frozen_clean_mlp",
        "task": task,
        "seed": seed,
        "best_epoch": best_epoch,
        "primary_metric": primary,
        "val_metrics": best_val_metrics,
        "test_metrics": test_m,
        "feature_time_s": round(t_feat, 2),
        "total_time_s": round(time.time() - t0, 2),
    }


def run_finetune_baseline(name: str, task: str, tok_splits, raw_splits, seed: int = 42, device: str = "cuda"):
    """Full-parameter fine-tuning with identical heads, splits, losses & budgets as V12."""
    t0 = time.time()
    set_seed(seed)
    meta = TASK_META[task]
    token_level = meta["token_level"]

    adapter = BaselineAdapter(name, device=device)
    backbone = adapter.model
    for p in backbone.parameters():
        p.requires_grad_(True)
    dim = adapter.dim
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
    else:
        bs, lr_bb, lr_head, max_epochs, patience = 64, 3e-5, 3e-4, 40, 10

    y_splits = {}
    for sp in ("train", "val", "test"):
        targs = raw_splits[sp][1]
        if token_level:
            y_splits[sp] = targs
        elif task == "her2":
            y_splits[sp] = torch.from_numpy(targs).long()
        else:
            y_splits[sp] = torch.from_numpy(np.asarray(targs, dtype=np.float32))

    n_tr = tok_splits["train"]["input_ids"].shape[0]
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
        b_dev = {k: v[idx_tensor].to(device, non_blocking=True) for k, v in tok_splits[sp].items()}
        hidden = adapter.forward_hidden(b_dev)
        mask = b_dev["residue_mask"]
        if token_level:
            tok_h = hidden[mask]
            logits = head(tok_h.float())
            y = torch.from_numpy(np.concatenate([y_splits[sp][i] for i in idx_tensor.tolist()], axis=0)).to(device)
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
        n_sp = tok_splits[sp]["input_ids"].shape[0]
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
    del adapter, backbone, head, best_bb_state, best_head_state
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
    parser.add_argument("--frozen-models", nargs="*", default=list(ALL_BASELINES), choices=list(ALL_BASELINES))
    parser.add_argument("--finetune-models", nargs="*", default=["ablang2", "antiberty", "antiberta2"],
                        choices=list(ALL_BASELINES))
    parser.add_argument("--tasks", nargs="+", default=list(ALL_TASKS), choices=list(ALL_TASKS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "output/downstream_generation/alm_benchmark_v12_20261128")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "baselines_results.json"
    summary = json.loads(out_file.read_text()) if out_file.exists() else {"models": {}}

    raw_all = {t: load_raw_task_data(t) for t in args.tasks}
    ordered_models = list(dict.fromkeys(list(args.frozen_models) + list(args.finetune_models)))

    for name in ordered_models:
        print(f"\n==================== BASELINE: {name} ====================", flush=True)
        mres = summary["models"].setdefault(name, {"frozen": {}, "finetune": {}})
        do_frozen = name in args.frozen_models and any(t not in mres["frozen"] for t in args.tasks)
        do_ft = name in args.finetune_models and any(t not in mres["finetune"] for t in args.tasks)
        if not do_frozen and not do_ft:
            continue

        # Load adapter once to tokenize & run frozen
        adapter = BaselineAdapter(name, device="cuda")
        mres["identity"] = {"name": name, "dim": adapter.dim, "parameter_count": adapter.params}
        tok_all = {
            t: {sp: adapter.tokenize_all(t, raw_all[t][sp][0]) for sp in ("train", "val", "test")}
            for t in args.tasks
        }

        if do_frozen:
            for t in args.tasks:
                if t in mres["frozen"]:
                    continue
                res = run_frozen_baseline(adapter, t, tok_all[t], raw_all[t], seed=args.seed)
                mres["frozen"][t] = res
                pm = res["primary_metric"]
                print(f"[FROZEN  ] {name:12s} | {t:12s} | ep={res['best_epoch']:3d} | "
                      f"val {pm}={res['val_metrics'][pm]:.4f} | test={json.dumps({k: round(v, 4) for k, v in res['test_metrics'].items()})} "
                      f"({res['total_time_s']:.1f}s)", flush=True)
                out_file.write_text(json.dumps(summary, indent=2))

        del adapter
        torch.cuda.empty_cache()

        if do_ft:
            for t in args.tasks:
                if t in mres["finetune"]:
                    continue
                res = run_finetune_baseline(name, t, tok_all[t], raw_all[t], seed=args.seed, device="cuda")
                mres["finetune"][t] = res
                pm = res["primary_metric"]
                print(f"[FINETUNE] {name:12s} | {t:12s} | ep={res['best_epoch']:3d} | "
                      f"val {pm}={res['val_metrics'][pm]:.4f} | test={json.dumps({k: round(v, 4) for k, v in res['test_metrics'].items()})} "
                      f"({res['total_time_s']:.1f}s)", flush=True)
                out_file.write_text(json.dumps(summary, indent=2))

    print(f"\nSaved all baseline results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
