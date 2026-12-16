"""Evaluate ALL local external antibody baselines on the exact same Specificity probe standard.

Models evaluated (joining already-completed Ophiuchus-Ab 813M):
  1. currab      : brineylab/CurrAb (650M, ESM-2, d=1280, native [cls]VH[cls]VL[eos])
  2. igbert      : Exscientia/IgBert (420M, BERT, d=1024, native [CLS] VH [SEP] VL [SEP], tids=0)
  3. ablang2     : oxpig/AbLang2-paired (45M, d=480, native <VH>|<VL>)
  4. antiberta2  : alchemab/antiberta2 (202M, RoFormer, d=1024, native [CLS] Ḣ VH [SEP] Ḷ VL [SEP])
  5. balm_paired : brineylab/BALM-paired (304M, ESM-2, d=1024, native <s>VH</s>VL</s>)
  6. esm2_650m   : facebook/esm2_t33_650M_UR50D (650M, general PLM, d=1280, native single-chain VH & VL)

Run (local A100, protenix_abtcr):
  USE_TF=0 /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -Bu \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/eval_all_ab_baselines_specificity_20261215.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from transformers import AutoModel, AutoTokenizer, RoFormerModel, RoFormerTokenizer

ROOT = Path("/project_c20250601/251105016/project/dllm_test")
TEACHERS = ROOT / "model_weights/ab_teachers_20261124"
ALM_CODE = ROOT / "downstream/benchmark/baselines/alm_benchmark/codes"
for p in (str(ROOT), str(ALM_CODE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from downstream.grammar.ab_fv_input import adapt_pairs
from downstream.grammar.ab_probes import load_specificity
from scripts.downstream.sweep_specificity_hparams_20261202 import (
    OUT_DIR,
    build_stage_a_grid,
    eval_config_5fold,
)

BASELINES = ("currab", "igbert", "ablang2", "antiberta2", "balm_paired", "esm2_650m", "esmc_300m", "esmc_600m", "dplm2_650m")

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


def _pool_from_slices(h_list: list[torch.Tensor], l_list: list[torch.Tensor]) -> tuple[dict[str, torch.Tensor], float]:
    """Compute the exact 5 pooled views from per-sample VH (Lh, D) and VL (Ll, D) float32 tensors."""
    g_mean_l, h_mean_l, l_mean_l = [], [], []
    h_max_l, l_max_l, h_std_l, l_std_l = [], [], [], []
    for hh, ll in zip(h_list, l_list):
        both = torch.cat([hh, ll], dim=0)
        g_mean_l.append(both.mean(dim=0))
        hm = hh.mean(dim=0)
        lm = ll.mean(dim=0)
        h_mean_l.append(hm)
        l_mean_l.append(lm)
        h_max_l.append(hh.max(dim=0).values)
        l_max_l.append(ll.max(dim=0).values)
        h_var = ((hh - hm) ** 2).mean(dim=0)
        l_var = ((ll - lm) ** 2).mean(dim=0)
        h_std_l.append(torch.sqrt(h_var.clamp_min(1e-8)))
        l_std_l.append(torch.sqrt(l_var.clamp_min(1e-8)))

    g_mean = torch.stack(g_mean_l, dim=0)
    h_mean = torch.stack(h_mean_l, dim=0)
    l_mean = torch.stack(l_mean_l, dim=0)
    h_max = torch.stack(h_max_l, dim=0)
    l_max = torch.stack(l_max_l, dim=0)
    h_std = torch.stack(h_std_l, dim=0)
    l_std = torch.stack(l_std_l, dim=0)

    feats = {
        "global_mean": g_mean,
        "hl_mean": torch.cat([h_mean, l_mean], dim=-1),
        "hl_mean_max": torch.cat([h_mean, l_mean, h_max, l_max], dim=-1),
        "hl_mean_std": torch.cat([h_mean, l_mean, h_std, l_std], dim=-1),
        "hl_mean_max_std": torch.cat([h_mean, l_mean, h_max, l_max, h_std, l_std], dim=-1),
    }
    hl_cos = float(torch.nn.functional.cosine_similarity(h_mean, l_mean, dim=-1).mean().item())
    return feats, hl_cos


@torch.inference_mode()
def extract_baseline_features(
    name: str, pairs: list[tuple[str, str]], *, batch_size: int = 32, device: str = "cuda"
) -> tuple[dict[str, torch.Tensor], dict]:
    cache_path = OUT_DIR / f"features_baseline_{name}.pt"
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return payload["features"], payload["identity"]

    h_list: list[torch.Tensor] = []
    l_list: list[torch.Tensor] = []

    if name in ("currab", "balm_paired"):
        model_dir = TEACHERS / ("CurrAb" if name == "currab" else "BALM-paired")
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        mod = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval().requires_grad_(False)
        n_params = sum(p.numel() for p in mod.parameters())
        dim = int(mod.config.hidden_size)
        pad_id = int(tok.pad_token_id)
        cls_id = int(tok.cls_token_id)
        eos_id = int(tok.eos_token_id)
        bos_id = int(tok.bos_token_id if tok.bos_token_id is not None else cls_id)
        unk_id = int(tok.unk_token_id if tok.unk_token_id is not None else tok.convert_tokens_to_ids("X"))
        mid_id = cls_id if name == "currab" else eos_id
        start_id = cls_id if name == "currab" else bos_id

        encoded = []
        for vh, vl in pairs:
            h_ids = [tok.convert_tokens_to_ids(c) if c in tok.get_vocab() else unk_id for c in vh]
            l_ids = [tok.convert_tokens_to_ids(c) if c in tok.get_vocab() else unk_id for c in vl]
            ids = [start_id] + h_ids + [mid_id] + l_ids + [eos_id]
            h_sl = slice(1, 1 + len(h_ids))
            l_sl = slice(2 + len(h_ids), 2 + len(h_ids) + len(l_ids))
            encoded.append((ids, h_sl, l_sl, len(vh), len(vl)))

        for s in range(0, len(encoded), batch_size):
            chunk = encoded[s : s + batch_size]
            max_l = max(len(x[0]) for x in chunk)
            inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
            for i, (ids, _, _, _, _) in enumerate(chunk):
                inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                attn[i, : len(ids)] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = mod(input_ids=inp, attention_mask=attn).last_hidden_state
            h32 = out.float().cpu()
            for i, (_, h_sl, l_sl, lh, ll) in enumerate(chunk):
                hh = h32[i, h_sl]
                lll = h32[i, l_sl]
                assert hh.shape[0] == lh and lll.shape[0] == ll
                h_list.append(hh)
                l_list.append(lll)
        del mod
        encoding_note = "[cls]VH[cls]VL[eos]" if name == "currab" else "<s>VH</s>VL</s>"

    elif name in ("igbert", "antiberta2"):
        model_dir = TEACHERS / ("IgBert" if name == "igbert" else "antiberta2")
        if name == "antiberta2":
            tok = RoFormerTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            mod = RoFormerModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval().requires_grad_(False)
            hp, lp, h_off, l_off = "Ḣ ", "Ḷ ", 1, 1
            encoding_note = "[CLS] Ḣ VH [SEP] Ḷ VL [SEP]"
        else:
            tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            mod = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval().requires_grad_(False)
            hp, lp, h_off, l_off = "", "", 0, 0
            encoding_note = "[CLS] VH [SEP] VL [SEP] (token_type_ids=0)"
        n_params = sum(p.numel() for p in mod.parameters())
        dim = int(mod.config.hidden_size)
        pad_id = int(tok.pad_token_id)

        encoded = []
        for vh, vl in pairs:
            if name == "igbert":
                text = " ".join(vh) + f" {tok.sep_token} " + " ".join(vl)
                enc = tok(text, add_special_tokens=True)
                ids = list(enc["input_ids"])
                tids = [0] * len(ids)
            else:
                enc = tok(hp + " ".join(vh), text_pair=lp + " ".join(vl), add_special_tokens=True)
                ids = list(enc["input_ids"])
                tids = list(enc.get("token_type_ids", [0] * len(ids)))
            h_start = 1 + h_off
            h_sl = slice(h_start, h_start + len(vh))
            after_h = h_start + len(vh)
            sep_gap = 2 if ids[after_h : after_h + 2] == [tok.sep_token_id] * 2 else 1
            l_start = after_h + sep_gap + l_off
            l_sl = slice(l_start, l_start + len(vl))
            assert len(ids) <= int(getattr(mod.config, "max_position_embeddings", 512)), f"{name} len {len(ids)} overflow"
            assert l_sl.stop < len(ids), f"{name} slice overflow"
            encoded.append((ids, tids, h_sl, l_sl, len(vh), len(vl)))

        for s in range(0, len(encoded), batch_size):
            chunk = encoded[s : s + batch_size]
            max_l = max(len(x[0]) for x in chunk)
            inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
            tt = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
            for i, (ids, tids, _, _, _, _) in enumerate(chunk):
                inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                attn[i, : len(ids)] = 1
                tt[i, : len(tids)] = torch.tensor(tids, dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = mod(input_ids=inp, attention_mask=attn, token_type_ids=tt).last_hidden_state
            h32 = out.float().cpu()
            for i, (_, _, h_sl, l_sl, lh, ll) in enumerate(chunk):
                hh = h32[i, h_sl]
                lll = h32[i, l_sl]
                assert hh.shape[0] == lh and lll.shape[0] == ll
                h_list.append(hh)
                l_list.append(lll)
        del mod

    elif name == "ablang2":
        from models.Ablang2.Ablang2_tokenizers import AB2tokenizer
        from models.Ablang2.Model_ablang2 import AbRep

        tok = AB2tokenizer()
        wt = TEACHERS / "ablang2_pkg/ablang2/model-weights-ablang2-paired/model.pt"
        mod = AbRep(
            vocab_size=26,
            hidden_embed_size=480,
            n_attn_heads=20,
            n_encoder_blocks=12,
            padding_tkn=21,
            mask_tkn=23,
            layer_norm_eps=1e-12,
            a_fn="swiglu",
            dropout=0.0,
        )
        sd = torch.load(wt, map_location="cpu", weights_only=False)
        rep_sd = {k.replace("AbRep.", ""): v for k, v in sd.items() if k.startswith("AbRep.")}
        mod.load_state_dict(rep_sd, strict=True)
        mod = mod.to(device).eval().requires_grad_(False)
        n_params = sum(p.numel() for p in mod.parameters())
        dim = 480
        encoding_note = "<VH>|<VL>"

        for s in range(0, len(pairs), batch_size):
            chunk = pairs[s : s + batch_size]
            seqs = [f"<{vh}>|<{vl}>" for vh, vl in chunk]
            ids = tok(seqs, pad=True, w_extra_tkns=False)
            ids = ids.long() if torch.is_tensor(ids) else torch.tensor(ids, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = mod(ids.to(device)).last_hidden_states
            h32 = out.float().cpu()
            for i, (vh, vl) in enumerate(chunk):
                # '<' at 0, VH at 1..1+len(vh), '>' '|' '<' (3 tokens), VL at 4+len(vh)..
                h_sl = slice(1, 1 + len(vh))
                l_sl = slice(4 + len(vh), 4 + len(vh) + len(vl))
                # Verify special tokens sit right at boundaries
                assert int(ids[i, 0]) == 0 and int(ids[i, 1 + len(vh)]) == 22 and int(ids[i, 2 + len(vh)]) == 25 and int(ids[i, 3 + len(vh)]) == 0
                h_list.append(h32[i, h_sl])
                l_list.append(h32[i, l_sl])
        del mod

    elif name == "esm2_650m":
        model_dir = ROOT / "model_weights/esm2/esm2_t33_650M_UR50D"
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        mod = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval().requires_grad_(False)
        n_params = sum(p.numel() for p in mod.parameters())
        dim = int(mod.config.hidden_size)
        encoding_note = "single-chain native [cls]VH[eos] and [cls]VL[eos]"

        def _encode_single(seqs: list[str]) -> list[torch.Tensor]:
            res = []
            for s in range(0, len(seqs), batch_size):
                chunk = seqs[s : s + batch_size]
                enc = tok(chunk, padding=True, add_special_tokens=True, return_tensors="pt")
                inp = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = mod(input_ids=inp, attention_mask=attn).last_hidden_state
                h32 = out.float().cpu()
                for i, seq in enumerate(chunk):
                    hh = h32[i, 1 : 1 + len(seq)]
                    assert hh.shape[0] == len(seq)
                    res.append(hh)
            return res

        h_list = _encode_single([vh for vh, _ in pairs])
        l_list = _encode_single([vl for _, vl in pairs])
        del mod

    elif name in ("esmc_300m", "esmc_600m"):
        from dllm.pipelines.immune_llada.data.esm_encoding import HuggingFaceEsmTokenizerAdapter
        from scripts.research.ab_vesm_teachers import NativeESMCForMaskedLM

        model_dir = ROOT / "model_weights/esmc" / ("ESMC-300M" if name == "esmc_300m" else "ESMC-600M")
        tok = HuggingFaceEsmTokenizerAdapter.from_pretrained(model_dir)
        mod = NativeESMCForMaskedLM.from_pretrained(model_dir).to(device).eval().requires_grad_(False)
        n_params = sum(p.numel() for p in mod.parameters())
        dim = int(mod.embed.embedding_dim)
        pad_id = int(tok.pad_token_id)
        encoding_note = "single-chain native ESMC <cls>VH<eos> and <cls>VL<eos>"

        def _encode_esmc(seqs: list[str]) -> list[torch.Tensor]:
            res = []
            for s in range(0, len(seqs), batch_size):
                chunk = seqs[s : s + batch_size]
                enc_ids = [tok.encode_chain(seq)[0] for seq in chunk]
                max_l = max(len(x) for x in enc_ids)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
                valid = torch.zeros((len(chunk), max_l), dtype=torch.bool, device=device)
                for i, ids in enumerate(enc_ids):
                    inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    valid[i, : len(ids)] = True
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = mod.embed(inp)
                    for blk in mod.blocks:
                        x = blk(x, valid)
                    out = mod.norm(x)
                h32 = out.float().cpu()
                for i, seq in enumerate(chunk):
                    hh = h32[i, 1 : 1 + len(seq)]
                    assert hh.shape[0] == len(seq)
                    res.append(hh)
            return res

        h_list = _encode_esmc([vh for vh, _ in pairs])
        l_list = _encode_esmc([vl for _, vl in pairs])
        del mod

    elif name == "dplm2_650m":
        from transformers import EsmModel

        model_dir = ROOT / "model_weights/gen_teachers_20261125/dplm2_650m"
        vocab = {t.strip(): i for i, t in enumerate((model_dir / "vocab.txt").read_text().splitlines()) if t.strip()}
        mod = EsmModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval().requires_grad_(False)
        n_params = sum(p.numel() for p in mod.parameters())
        dim = int(mod.config.hidden_size)
        cls_id = int(vocab["<cls_aa>"])
        eos_id = int(vocab["<eos_aa>"])
        pad_id = int(vocab["<pad>"])
        unk_id = int(vocab["<unk_aa>"])
        encoding_note = "single-chain native DPLM-2 AA-only <cls_aa>VH<eos_aa> and <cls_aa>VL<eos_aa>"

        def _encode_dplm2(seqs: list[str]) -> list[torch.Tensor]:
            res = []
            for s in range(0, len(seqs), batch_size):
                chunk = seqs[s : s + batch_size]
                enc_ids = [[cls_id] + [vocab.get(ch, unk_id) for ch in seq] + [eos_id] for seq in chunk]
                max_l = max(len(x) for x in enc_ids)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
                for i, ids in enumerate(enc_ids):
                    inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    attn[i, : len(ids)] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = mod(input_ids=inp, attention_mask=attn).last_hidden_state
                h32 = out.float().cpu()
                for i, seq in enumerate(chunk):
                    hh = h32[i, 1 : 1 + len(seq)]
                    assert hh.shape[0] == len(seq)
                    res.append(hh)
            return res

        h_list = _encode_dplm2([vh for vh, _ in pairs])
        l_list = _encode_dplm2([vl for _, vl in pairs])
        del mod
    else:
        raise ValueError(name)

    torch.cuda.empty_cache()
    feats, hl_cos = _pool_from_slices(h_list, l_list)
    ident = {
        "model": name,
        "parameter_count": int(n_params),
        "hidden_dimension": int(dim),
        "encoding": encoding_note,
        "hl_cosine_sim_mean": hl_cos,
    }
    torch.save({"features": feats, "identity": ident}, cache_path)
    return feats, ident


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
    out_path = OUT_DIR / "all_ab_baselines_summary.json"
    if out_path.is_file():
        all_out = json.loads(out_path.read_text())
    else:
        all_out = {
            "protocol": "specificity_full_hparam_sweep_inner_val_v1",
            "key_tags": KEY_TAGS,
            "input_audit": input_audit,
            "models": {},
        }

    t_all = time.time()
    for name in BASELINES:
        if name in all_out["models"]:
            print(f"Skipping already completed baseline: {name}", flush=True)
            continue
        t0 = time.time()
        print(f"\n================ [baseline: {name}] ================", flush=True)
        feats, ident = extract_baseline_features(name, pairs, batch_size=32, device="cuda")
        print(
            f"  Features ready in {time.time()-t0:.1f}s | params={ident['parameter_count']:,} | d={ident['hidden_dimension']} | cos(H,L)={ident['hl_cosine_sim_mean']:.4f}",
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
            f"  >>> [{name}] Nested CV (8 key configs): Acc={nested_mean['accuracy']:.4f} "
            f"F1={nested_mean['f1_macro']:.4f} MCC={nested_mean['mcc']:.4f} | elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

        all_out["models"][name] = {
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
        out_path.write_text(json.dumps(all_out, indent=2) + "\n")

    print(f"\nALL 6 BASELINES FINISHED in {time.time()-t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
