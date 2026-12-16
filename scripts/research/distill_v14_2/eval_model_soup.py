"""Evaluate zero-training Weight-Space Model Soups across V14.2 distilled & BERT checkpoints.

Strictly read-only on source checkpoints; writes synthesized pure `V142FixedContextDiffusionModel`
checkpoints into `--out-dir/soups/<name>` and runs exact official benchmarks:
  - GDPa1 (official 5-fold legacy_reference)
  - Official V142DiffusionBackbone (FP32) 3-seed NbBench thermo-tm & thermo-seq
  - Official abag-ridge (Fixed-Ab + Pooled Binding/SPR)
  - Official v14_cadd_32step (Ab H3, 6-CDR, H<->L, TCR b3/a3)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

from downstream import v13_v14_eval as adapter
from scripts.downstream import run_v12_nbbench as nb
from scripts.research.distill_v14_2.eval_full_downstream import run_eval as run_repr_eval
from scripts.research.v14_diffusion_gen_eval import generative_validation

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
BASE_CKPTS = {
    'M4.3-600': ROOT / 'output/v14_2_distill_20261215/m4_3_ortho_procrustes_8gpu_low/saved_milestones/checkpoint-600',
    'M4.3-1600': ROOT / 'output/v14_2_distill_20261215/m4_3_ortho_procrustes_8gpu_low/saved_milestones/checkpoint-1600',
    'M4.3-2000': ROOT / 'output/v14_2_distill_20261215/m4_3_ortho_procrustes_8gpu_low/saved_milestones/checkpoint-2000',
    'M4.3-2500': ROOT / 'output/v14_2_distill_20261215/m4_3_ortho_procrustes_8gpu_low/saved_milestones/checkpoint-2500',
    'M4.2-2500': ROOT / 'output/v14_2_distill_20261215/m4_2_cka_balanced_8gpu_low/saved_milestones/checkpoint-2500',
    'M4.1-3000': ROOT / 'output/v14_2_distill_20261215/m4_1_centered_repkd_8gpu_std/saved_milestones/checkpoint-3000',
    'BERT-67550': ROOT / 'output/bert_v14_2_77m_v11_gb1024_low_20261209/auto_eval_snapshots/checkpoint-67550',
}

SOUPS: list[tuple[str, dict[str, float], str | None]] = [
    ('soup_m4_balanced', {'M4.3-600': 0.35, 'M4.3-1600': 0.20, 'M4.2-2500': 0.20, 'M4.1-3000': 0.25}, None),
    ('soup_m43_600_m41_3000', {'M4.3-600': 0.60, 'M4.1-3000': 0.40}, None),
    ('soup_m43_600_m42_2500', {'M4.3-600': 0.50, 'M4.2-2500': 0.50}, None),
    ('soup_m43_traj', {'M4.3-600': 0.40, 'M4.3-1600': 0.30, 'M4.3-2500': 0.30}, None),
    ('soup_all4_equal', {'M4.3-600': 0.25, 'M4.3-2500': 0.25, 'M4.2-2500': 0.25, 'M4.1-3000': 0.25}, None),
    ('soup_m43_bert_015', {'M4.3-600': 0.85, 'BERT-67550': 0.15}, 'shared'),
    ('soup_m43_bert_030', {'M4.3-600': 0.70, 'BERT-67550': 0.30}, 'shared'),
    ('soup_m43_bert_050', {'M4.3-600': 0.50, 'BERT-67550': 0.50}, 'shared'),
    ('soup_m43_bert_blk01_030', {'M4.3-600': 0.70, 'BERT-67550': 0.30}, 'blk01'),
]


def build_soup_checkpoint(
    name: str,
    weights: dict[str, float],
    key_filter: str | None,
    out_dir: Path,
    loaded_sds: dict[str, dict[str, torch.Tensor]],
) -> Path:
    ckpt_dir = out_dir / 'soups' / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Copy metadata from M4.3-600 (pure V142FixedContextDiffusionModel template)
    tpl = BASE_CKPTS['M4.3-600']
    for fname in ('immune_config.json', 'research_config.json', 'vocabulary.json'):
        shutil.copy2(tpl / fname, ckpt_dir / fname)
    (ckpt_dir / 'state.json').write_text(json.dumps({
        'step': 9000,
        'soup_name': name,
        'weights': weights,
        'key_filter': key_filter,
    }, indent=2))

    base_sd = loaded_sds['M4.3-600']
    out_sd: dict[str, torch.Tensor] = {}
    n_merged = 0
    for k, ref_t in base_sd.items():
        if not ref_t.is_floating_point():
            out_sd[k] = ref_t.clone()
            continue
        use_key = True
        if key_filter == 'blk01':
            use_key = any(tag in k for tag in ('wte', 'blocks.0.', 'blocks.1.', 'role_embed', 'chain_embed', 'pos_embed'))
        acc = torch.zeros_like(ref_t, dtype=torch.float32)
        w_sum = 0.0
        matched_other = False
        for src_name, w in weights.items():
            src_sd = loaded_sds[src_name]
            if (src_name == 'M4.3-600') or (use_key and k in src_sd and src_sd[k].shape == ref_t.shape):
                acc += float(w) * src_sd[k].float()
                w_sum += float(w)
                if src_name != 'M4.3-600':
                    matched_other = True
        if w_sum < 0.9999:
            acc += (1.0 - w_sum) * ref_t.float()
        if matched_other:
            n_merged += 1
        out_sd[k] = acc.to(dtype=ref_t.dtype)

    save_file(out_sd, str(ckpt_dir / 'model.safetensors'))
    assert len(out_sd) == 93 and sum(t.numel() for t in out_sd.values()) == 77541354
    print(f'[SOUP] built {name}: merged_keys={n_merged}/93 weights={weights} filter={key_filter}', flush=True)
    return ckpt_dir


def eval_nbbench_official_v142(ckpt: Path, splits_all: dict, uniq_all: list[str]) -> dict:
    model, ident = adapter.load_any(ckpt, device='cuda')
    base_cls = adapter.backbone_cls_for(ident)

    class _FP32NbBackbone(base_cls):
        def _final_hidden(self, batch):
            with torch.inference_mode(), torch.amp.autocast('cuda', enabled=False):
                logits, hidden = self.model.denoise(**self.model.feature_args(batch), output_hidden_states=True)
            return hidden, logits

    bb = _FP32NbBackbone(model, ident, batch_size=32)
    vecs = {}
    for i in range(0, len(uniq_all), 32):
        grp = uniq_all[i:i + 32]
        for s, f in zip(grp, nb.residue_features(bb, grp)):
            vecs[s] = f.mean(0).astype(np.float32)
    U = np.stack([vecs[s] for s in uniq_all])
    norms = np.linalg.norm(U, axis=1)
    Un = U / np.maximum(norms[:, None], 1e-8)
    C = Un @ Un.T
    cos_off = float((C.sum() - len(uniq_all)) / max(1, len(uniq_all) * (len(uniq_all) - 1)))

    out = {'norm': float(norms.mean()), 'cos_off': cos_off}
    torch.backends.cuda.matmul.allow_tf32 = False
    for task in ('thermo-tm', 'thermo-seq'):
        X = {sp: np.stack([vecs[s] for s in splits_all[task][sp]['sequences']]) for sp in ('train', 'val', 'test')}
        Y = {sp: np.asarray(splits_all[task][sp]['targets'], dtype=np.float32) for sp in ('train', 'val', 'test')}
        Xt = {sp: torch.from_numpy(X[sp]).cuda() for sp in ('train', 'val', 'test')}
        Yt = {sp: torch.from_numpy(Y[sp]).cuda() for sp in ('train', 'val', 'test')}
        n = len(X['train'])
        scores = []
        for seed in nb.SEEDS:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            head = nb.make_head(task).cuda()
            groups = [
                dict(params=[p for nm, p in head.named_parameters() if nm.endswith('weight')], weight_decay=0.01),
                dict(params=[p for nm, p in head.named_parameters() if nm.endswith('bias')], weight_decay=0.0),
            ]
            opt = torch.optim.AdamW(groups, lr=0.005, eps=1e-8)
            total = math.ceil(n / 64) * 50
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: s / 50 if s < 50 else max(0.0, (total - s) / max(1, total - 50)),
            )
            upd, best, bad, best_state = 0, None, 0, None
            for _ in range(50):
                order = np.random.permutation(n)
                for st in range(0, n, 64):
                    head.train()
                    opt.zero_grad(set_to_none=True)
                    ids = order[st:st + 64]
                    for m_i in range(0, len(ids), 32):
                        idx = torch.as_tensor(ids[m_i:m_i + 32], device='cuda')
                        loss = torch.nn.functional.mse_loss(head(Xt['train'][idx]).flatten(), Yt['train'][idx])
                        (loss * (len(idx) / len(ids))).backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
                    sched.step()
                    upd += 1
                    if upd % 200 == 0 or upd == total:
                        head.eval()
                        with torch.inference_mode():
                            vpred = head(Xt['val']).flatten().cpu().numpy()
                        val_score = -float(np.sqrt(np.mean((Y['val'] - vpred) ** 2)))
                        if best is None or val_score > best:
                            best, bad = val_score, 0
                            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                        else:
                            bad += 1
                        if bad >= 20:
                            break
                if bad >= 20:
                    break
            head.load_state_dict(best_state)
            head.eval()
            with torch.inference_mode():
                tpred = head(Xt['test']).flatten().cpu().numpy()
            scores.append(float(spearmanr(Y['test'], tpred).statistic))
        ridge = RidgeCV(alphas=np.logspace(-2, 5, 29)).fit(X['train'], Y['train'])
        out[task] = {
            'mean': float(np.mean(scores)),
            'sd': float(np.std(scores)),
            'ridge': float(spearmanr(Y['test'], ridge.predict(X['test'])).statistic),
        }

    # Also run 32-step CADD generative validation while model is on CUDA
    cadd = generative_validation(model, torch.device('cuda'), rank=0, world=1, steps=32)['flat']
    out['cadd32'] = {
        'ab_h3': float(cadd['gen/ab_cdrh3_aar']),
        'ab_6cdr': float(cadd['gen/ab_6cdr_macro_aar']),
        'h2l_eos': float(cadd['gen/ab_h2l_eos_rate']),
        'h2l_aar': float(cadd['gen/ab_h2l_aar']),
        'tcr_b3': float(cadd['gen/tcr_cdr_beta3_aar']),
        'tcr_a3': float(cadd['gen/tcr_cdr_alpha3_aar']),
    }
    del model
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loaded_sds = {name: load_file(str(path / 'model.safetensors')) for name, path in BASE_CKPTS.items()}
    bert_keys = set(loaded_sds['BERT-67550'].keys())
    diff_keys = set(loaded_sds['M4.3-600'].keys())
    shared_shape = [k for k in sorted(diff_keys & bert_keys) if loaded_sds['M4.3-600'][k].shape == loaded_sds['BERT-67550'][k].shape]
    print(f'[INIT] BERT vs Diff shared matching-shape keys: {len(shared_shape)} / {len(diff_keys)} (diff_only={sorted(diff_keys - set(shared_shape))})', flush=True)

    splits_all = {t: {sp: nb.frame(t, sp) for sp in ('train', 'val', 'test')} for t in ('thermo-tm', 'thermo-seq')}
    uniq_all = sorted({s for t in splits_all.values() for sp in t.values() for s in sp['sequences']})

    summary = {}
    for name, w, kf in SOUPS:
        t0 = time.monotonic()
        ckpt = build_soup_checkpoint(name, w, kf, args.out_dir, loaded_sds)
        eval_dir = args.out_dir / 'eval' / name
        run_repr_eval(ckpt, eval_dir, f'v14_2_{name}', ['gdp_a1', 'abag-ridge'])
        g = json.loads((eval_dir / 'gdp_a1_verified.json').read_text())
        ab = json.loads((eval_dir / 'repr/abag-ridge/metrics.json').read_text())
        abf = json.loads((eval_dir / 'repr/abag-ridge/fixed_ab_metrics.json').read_text())
        nb_cadd = eval_nbbench_official_v142(ckpt, splits_all, uniq_all)
        row = {
            'weights': w,
            'key_filter': kf,
            'gdp_a1_mean4': g['mean4'],
            'gdp_a1_titer': g['Titer'],
            'gdp_a1_ac': g['AC-SINS_pH7.4'],
            'gdp_a1_hic': g['HIC'],
            'gdp_a1_pr': g['PR_CHO'],
            'gdp_a1_tm2': g['Tm2'],
            'abag_fix_bind': abf['binding']['mean'],
            'abag_fix_spr': abf['spr']['mean'],
            'abag_pool_bind': ab['tasks']['binding']['pooled']['pooled']['auroc'],
            'abag_pool_spr': ab['tasks']['spr']['pooled']['pooled']['spearman'],
            'nb_norm': nb_cadd['norm'],
            'nb_cos': nb_cadd['cos_off'],
            'nb_tm': nb_cadd['thermo-tm']['mean'],
            'nb_tm_ridge': nb_cadd['thermo-tm']['ridge'],
            'nb_seq': nb_cadd['thermo-seq']['mean'],
            'nb_seq_ridge': nb_cadd['thermo-seq']['ridge'],
            'cadd32': nb_cadd['cadd32'],
            'elapsed_s': round(time.monotonic() - t0, 1),
        }
        summary[name] = row
        (args.out_dir / 'soup_summary.json').write_text(json.dumps(summary, indent=2))
        print(
            f"RESULT {name:24s} | GDPa1={row['gdp_a1_mean4']:.4f}(T={row['gdp_a1_titer']:.4f}) "
            f"| FixAb={row['abag_fix_bind']:.4f}/{row['abag_fix_spr']:.4f} Pool={row['abag_pool_bind']:.4f}/{row['abag_pool_spr']:.4f} "
            f"| NbTM={row['nb_tm']:.4f}(cos={row['nb_cos']:.3f}) NbSeq={row['nb_seq']:.4f} "
            f"| CADD H3={row['cadd32']['ab_h3']*100:.2f}% 6CDR={row['cadd32']['ab_6cdr']*100:.2f}% EOS={row['cadd32']['h2l_eos']*100:.0f}% b3={row['cadd32']['tcr_b3']*100:.2f}%",
            flush=True,
        )
    print('SOUP_SWEEP_COMPLETE', flush=True)


if __name__ == '__main__':
    main()

