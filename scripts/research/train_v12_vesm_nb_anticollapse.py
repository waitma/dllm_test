"""Anti-Collapse Subspace-Preserving VESM Distillation for V12 Nanobody (Local A100 / DDP).

Reuses the existing Round-2 MEAN Jagged Memmap LLR cache (`vesm_multiround_20261126/nb/r2/llr_cache`)
and preserves 100% of V12VESMModel (`airgen_mint_v12`, 77,476,073 params, `v12_vesm_distill.v1` schema).

Directly fixes the Nb final-layer anisotropic collapse diagnosed in `nb_feature_attribution_analysis.json`
(`mean_cos_anisotropy: 0.8774 -> 0.9714`, `cos_vs_82688: 0.585`, `thermo-tm: 0.6707 -> 0.5744`):
  1. Orthogonal-Subspace Parent Anchor (L_perp): projects `h_final` onto the 1260-dim orthogonal
     complement of `span(wte[aa20])` (`W_aa @ P_perp = 0`, zero gradient conflict with LLR) and
     anchors it to frozen `V12-82688` clean `h_final`.
  2. Gentle Full-Hidden Cosine Anchor (L_cos): prevents global subspace drift away from `V12-82688`.
  3. Sequence-Level Anti-Anisotropy Regularizer (L_iso): penalizes off-diagonal pairwise cosine
     similarity of mean-pooled sequence representations above `iso_tau` (default 0.82 < 82688's 0.877).
  4. Constant V12 anchor (`lambda_v12=1.0`, no Phase-B over-squeeze).

Activate pllm, then run:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/train_v12_vesm_nb_anticollapse.py \
    --out-dir /project_c20250601/251105016/project/dllm_test/output/v12_vesm_nb_anticollapse_20261128/arm1
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file as save_safetensors
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import INPUT_FEATURES, V12Collator, V12Model
from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import (
    OBJECTIVE,
    SCHEMA,
    V12VESMModel,
    VESMRecipe,
    compute_aa20_llrs,
    vesm_llr_huber_loss,
)
from dllm.pipelines.immune_llada.fixed_chain.mlm import selected_loss
from scripts.research.ab_vesm_teachers import (
    AntibodyVESMCollator,
    AntibodyVESMDataset,
    TeacherEnsembleSpec,
)
from scripts.research.eval_vesm_nb_seqprops import eval_checkpoint as eval_nb_seqprops
from scripts.research.train_v12_vesm_ab import materialize_training_batch
from scripts.downstream import run_v12_nbbench as nb

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
PARENT_82688 = ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'
DEFAULT_NB_INDEX = ROOT / 'output/vesm_multiround_20261126/nb/r2/nb_data/index.json'
DEFAULT_NB_CACHE = ROOT / 'output/vesm_multiround_20261126/nb/r2/llr_cache'
DEFAULT_NB_SPEC = ROOT / 'output/vesm_multiround_20261126/nb/r2_ensemble_spec.json'


def save_vesm_checkpoint(model: V12VESMModel, out_dir: Path, step: int, meta: dict) -> Path:
    ckpt_dir = out_dir / f'checkpoint-{step}'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        str(ckpt_dir / 'model.safetensors'),
    )
    base_cfg = asdict(model.config)
    (ckpt_dir / 'immune_config.json').write_text(json.dumps(base_cfg, indent=2) + '\n')
    (ckpt_dir / 'vocabulary.json').write_text(
        json.dumps([model.tokenizer.token(i) for i in range(model.tokenizer.vocab_size)], indent=2) + '\n'
    )
    research_cfg = {
        'schema': SCHEMA,
        'variant': OBJECTIVE,
        'options': model.architecture_options,
        'base': base_cfg,
        'recipe': model.vesm_recipe.to_dict(),
        'anti_collapse': meta,
    }
    (ckpt_dir / 'research_config.json').write_text(json.dumps(research_cfg, indent=2) + '\n')
    (ckpt_dir / 'state.json').write_text(json.dumps({'step': step, 'saved_at_utc': datetime.now(timezone.utc).isoformat()}, indent=2) + '\n')
    return ckpt_dir


@torch.no_grad()
def eval_nb_geometry_and_zeroshot(
    student: V12VESMModel,
    parent: V12Model,
    valid_ds: AntibodyVESMDataset,
    collator: AntibodyVESMCollator,
    device: torch.device,
) -> dict:
    student.eval()
    # 1. Valid LLR Spearman on 256 valid VHH records
    rng = torch.Generator().manual_seed(1701)
    idx_sel = torch.randperm(len(valid_ds), generator=rng)[:256].tolist()
    rho_vals = []
    huber_sum, entries_sum = 0.0, 0
    for st in range(0, len(idx_sel), 32):
        items = [valid_ds[i] for i in idx_sel[st:st + 32]]
        raw = collator(items)
        batch = materialize_training_batch(raw, student.tokenizer, torch.Generator().manual_seed(7000 + st))
        dev_b = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            res = student(**dev_b)
        huber_sum += float(res['llr_loss_sum'].item())
        entries_sum += int(res['llr_entries'].item())
        stu_np = res['student_llr'].float().cpu().numpy()
        tea_np = batch['teacher_llr'].float().numpy()
        wt_np = batch['clean_wt_aa20'].numpy()
        vmask_np = batch['llr_valid_mask'].numpy()
        for r in range(len(items)):
            vpos = np.flatnonzero(vmask_np[r])
            if len(vpos) >= 8:
                s_sub = stu_np[r, vpos]
                t_sub = tea_np[r, vpos]
                nwt = np.ones_like(s_sub, dtype=bool)
                nwt[np.arange(len(vpos)), wt_np[r, vpos]] = False
                rv = float(spearmanr(s_sub[nwt], t_sub[nwt]).statistic)
                if np.isfinite(rv):
                    rho_vals.append(rv)

    # 2. Geometry (anisotropy, eff_rank, cos_vs_82688) & zero-shot mean_logp on thermo-tm test set
    tm_test = nb.frame('thermo-tm', 'test')
    tm_seqs = list(tm_test['sequences'])
    tm_y = np.asarray(tm_test['targets'], dtype=np.float64)
    from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
    v12_collator = V12Collator(student.config)
    stu_vecs, ref_vecs, mean_logps = [], [], []
    for st in range(0, len(tm_seqs), 64):
        grp = tm_seqs[st:st + 64]
        recs = [BioSeqRecord([BioSeqChain(s, 'nanobody_vhh')], 'nanobody', 'eval') for s in grp]
        raw = v12_collator(recs)
        dev_in = {k: raw[k].to(device) for k in INPUT_FEATURES}
        res_m = (raw['residue_mask'] & raw['attention_mask']).to(device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits_s, h_s = student.denoise(**dev_in, output_hidden_states=True)
            _, h_r = parent.denoise(**dev_in, output_hidden_states=True)
        h_s_f = h_s.float()
        h_r_f = h_r.float()
        aa_logits = logits_s.index_select(-1, student.aa20_token_ids).float()
        logp_aa = F.log_softmax(aa_logits, dim=-1)
        wt_aa = student.vocab_to_aa20[dev_in['input_ids']]
        for b in range(len(grp)):
            m = res_m[b]
            stu_vecs.append(h_s_f[b, m].mean(0).cpu().numpy())
            ref_vecs.append(h_r_f[b, m].mean(0).cpu().numpy())
            valid_aa = m & wt_aa[b].ge(0)
            wt_lp = logp_aa[b, valid_aa].gather(-1, wt_aa[b, valid_aa].unsqueeze(-1)).squeeze(-1)
            mean_logps.append(float(wt_lp.mean().item()))

    S = np.stack(stu_vecs, axis=0)
    R = np.stack(ref_vecs, axis=0)
    Sn = S / np.clip(np.linalg.norm(S, axis=1, keepdims=True), 1e-8, None)
    Rn = R / np.clip(np.linalg.norm(R, axis=1, keepdims=True), 1e-8, None)
    cos_vs_82688 = float(np.mean(np.sum(Sn * Rn, axis=1)))
    # Sampled pairwise cosine anisotropy
    sub = Sn[:512]
    G = sub @ sub.T
    n_sub = G.shape[0]
    aniso = float((G.sum() - n_sub) / max(1, n_sub * (n_sub - 1)))
    # Effective rank
    Sc = S - S.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Sc, compute_uv=False)
    p = (sv ** 2)
    p = p / max(float(p.sum()), 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(np.clip(p, 1e-12, None)))))
    zs_tm = float(spearmanr(mean_logps, tm_y).statistic)

    return {
        'valid_llr_huber': round(huber_sum / max(1, entries_sum), 5),
        'valid_llr_spearman': round(float(np.mean(rho_vals)), 4),
        'tm_test_mean_cos_anisotropy': round(aniso, 4),
        'tm_test_eff_rank': round(eff_rank, 2),
        'tm_test_cos_vs_82688': round(cos_vs_82688, 4),
        'tm_test_zs_mean_logp_spearman': round(zs_tm, 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--nb-index', type=Path, default=DEFAULT_NB_INDEX)
    ap.add_argument('--nb-cache', type=Path, default=DEFAULT_NB_CACHE)
    ap.add_argument('--nb-spec', type=Path, default=DEFAULT_NB_SPEC)
    ap.add_argument('--max-steps', type=int, default=3000)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--micro-batch', type=int, default=64)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--bottom-lr-mult', type=float, default=0.2)
    ap.add_argument('--lambda-v12', type=float, default=1.0)
    ap.add_argument('--lambda-llr', type=float, default=0.5)
    ap.add_argument('--lambda-perp', type=float, default=2.0)
    ap.add_argument('--lambda-cos', type=float, default=1.0)
    ap.add_argument('--lambda-iso', type=float, default=2.0)
    ap.add_argument('--iso-tau', type=float, default=0.82)
    ap.add_argument('--seed', type=int, default=20261128)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    spec = TeacherEnsembleSpec.from_dict(json.loads(args.nb_spec.read_text()))
    recipe = VESMRecipe(
        domain='nanobody',
        phase1_fraction=1.0,
        lambda_v12_phase1=args.lambda_v12,
        lambda_llr_phase1=args.lambda_llr,
        lambda_v12_phase2=args.lambda_v12,
        lambda_llr_phase2=args.lambda_llr,
        lr_phase1=args.lr,
        lr_phase2=args.lr * 0.2,
        mu_base=spec.target_mu,
        mu_target=spec.target_mu,
        sig=spec.target_sigma,
        llr_clip_min=spec.clip_min,
        llr_clip_max=spec.clip_max,
    )

    student = V12VESMModel.from_parent(PARENT_82688, vesm_recipe=recipe).to(device)
    parent = V12Model.from_pretrained(PARENT_82688).to(device).eval().requires_grad_(False)

    # Precompute orthonormal basis Q [1280, 20] of frozen parent wte[aa20] for orthogonal-subspace anchoring
    with torch.no_grad():
        wte_aa = parent.backbone.transformer.wte.weight.index_select(0, student.aa20_token_ids).float()  # [20, 1280]
        Q_aa, _ = torch.linalg.qr(wte_aa.T, mode='reduced')  # [1280, 20], Q^T Q = I_20
        Q_aa = Q_aa.to(device)

    train_ds = AntibodyVESMDataset(args.nb_index, args.nb_cache, split='train')
    valid_ds = AntibodyVESMDataset(args.nb_index, args.nb_cache, split='valid')
    collator = AntibodyVESMCollator(student.config)

    # Parameter groups: bottom blocks/embeddings get bottom_lr_mult; top block (block2) + ln_f get full lr
    top_params, bottom_params = [], []
    for n, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if '.blocks.2.' in n or '.ln_f.' in n:
            top_params.append(p)
        else:
            bottom_params.append(p)
    opt = torch.optim.AdamW(
        [
            {'params': top_params, 'lr': args.lr, 'weight_decay': 0.01},
            {'params': bottom_params, 'lr': args.lr * args.bottom_lr_mult, 'weight_decay': 0.01},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    warmup = max(1, int(0.05 * args.max_steps))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.max_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    meta = {
        'lambda_v12': args.lambda_v12,
        'lambda_llr': args.lambda_llr,
        'lambda_perp': args.lambda_perp,
        'lambda_cos': args.lambda_cos,
        'lambda_iso': args.lambda_iso,
        'iso_tau': args.iso_tau,
        'lr': args.lr,
        'bottom_lr_mult': args.bottom_lr_mult,
        'global_batch': args.micro_batch * args.grad_accum,
        'max_steps': args.max_steps,
    }
    (out_dir / 'config.json').write_text(json.dumps(meta, indent=2) + '\n')

    # Baseline step-0 geometry check
    g0 = eval_nb_geometry_and_zeroshot(student, parent, valid_ds, collator, device)
    print(f'[step=0] {json.dumps(g0)}', flush=True)

    n_train = len(train_ds)
    rng_data = np.random.default_rng(args.seed)
    order = rng_data.permutation(n_train)
    cursor = 0
    corrupt_gen = torch.Generator(device='cpu').manual_seed(args.seed + 17)
    metrics_path = out_dir / 'metrics.jsonl'
    eval_history = [{'step': 0, 'geometry': g0}]
    t0 = time.time()

    for step in range(1, args.max_steps + 1):
        student.train()
        opt.zero_grad(set_to_none=True)
        acc_v12, acc_llr, acc_perp, acc_cos, acc_iso = 0.0, 0.0, 0.0, 0.0, 0.0

        for _ in range(args.grad_accum):
            if cursor + args.micro_batch > n_train:
                order = rng_data.permutation(n_train)
                cursor = 0
            idxs = order[cursor:cursor + args.micro_batch].tolist()
            cursor += args.micro_batch

            raw = collator([train_ds[i] for i in idxs])
            batch = materialize_training_batch(raw, student.tokenizer, corrupt_gen)
            dev_b = {k: v.to(device) for k, v in batch.items()}
            clean_ids = dev_b['clean_input_ids']
            clean_features = {k: (clean_ids if k == 'input_ids' else dev_b[k]) for k in INPUT_FEATURES}
            res_mask = dev_b['residue_mask'].bool() & dev_b['attention_mask'].bool()

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                # Branch 1: Native V12 noisy anchor
                logits_noisy, _ = student.denoise(**student.feature_args(dev_b))
                v12_loss_sum = selected_loss(logits_noisy, dev_b['labels'])
                n_tok = dev_b['labels'].ne(-100).sum().clamp_min(1)
                loss_v12 = v12_loss_sum / n_tok

                # Branch 2: Clean LLR + Hidden
                logits_clean, h_stu = student.denoise(**clean_features, output_hidden_states=True)
                with torch.no_grad():
                    _, h_ref = parent.denoise(**clean_features, output_hidden_states=True)

                stu_llr, is_aa20 = compute_aa20_llrs(
                    logits_clean, clean_ids, student.aa20_token_ids, student.vocab_to_aa20
                )
                llr_stats = vesm_llr_huber_loss(
                    stu_llr, dev_b['teacher_llr'], dev_b['clean_wt_aa20'],
                    dev_b['llr_valid_mask'] & is_aa20, student.vesm_recipe,
                )
                loss_llr = llr_stats['llr_loss_sum'] / llr_stats['llr_entries'].clamp_min(1)

            # Anti-collapse regularizers in FP32
            h_s_res = h_stu[res_mask].float()
            h_r_res = h_ref[res_mask].float()

            # 1. Orthogonal-complement MSE (1260 dims perpendicular to span(wte[aa20]))
            diff = h_s_res - h_r_res
            diff_par = (diff @ Q_aa) @ Q_aa.T
            diff_perp = diff - diff_par
            loss_perp = diff_perp.square().mean()

            # 2. Full-hidden cosine anchor to V12-82688
            loss_cos = (1.0 - F.cosine_similarity(h_s_res, h_r_res, dim=-1)).mean()

            # 3. Sequence-level mean-pool anti-anisotropy penalty
            m_f = res_mask.unsqueeze(-1).float()
            seq_vecs = (h_stu.float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
            u = F.normalize(seq_vecs, dim=-1)
            sim = u @ u.T
            B = sim.shape[0]
            off_diag = ~torch.eye(B, dtype=torch.bool, device=device)
            loss_iso = F.relu(sim[off_diag] - float(args.iso_tau)).square().mean()

            loss = (
                args.lambda_v12 * loss_v12
                + args.lambda_llr * loss_llr
                + args.lambda_perp * loss_perp
                + args.lambda_cos * loss_cos
                + args.lambda_iso * loss_iso
            )
            (loss / float(args.grad_accum)).backward()

            acc_v12 += float(loss_v12.detach().item()) / args.grad_accum
            acc_llr += float(loss_llr.detach().item()) / args.grad_accum
            acc_perp += float(loss_perp.detach().item()) / args.grad_accum
            acc_cos += float(loss_cos.detach().item()) / args.grad_accum
            acc_iso += float(loss_iso.detach().item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 100 == 0 or step == args.max_steps:
            rec = {
                'step': step,
                'v12_ce': round(acc_v12, 4),
                'llr_huber': round(acc_llr, 5),
                'loss_perp': round(acc_perp, 5),
                'loss_cos': round(acc_cos, 5),
                'loss_iso': round(acc_iso, 5),
                'lr': sched.get_last_lr()[0],
                'elapsed_s': round(time.time() - t0, 1),
            }
            with metrics_path.open('a') as f:
                f.write(json.dumps(rec) + '\n')
            if step == 1 or step % 500 == 0 or step == args.max_steps:
                print(
                    f'[step={step:4d}/{args.max_steps}] ce={acc_v12:.4f} llr={acc_llr:.4f} '
                    f'perp={acc_perp:.4f} cos={acc_cos:.4f} iso={acc_iso:.5f} t={time.time()-t0:.0f}s',
                    flush=True,
                )

        if step % args.eval_every == 0 or step == args.max_steps:
            geom = eval_nb_geometry_and_zeroshot(student, parent, valid_ds, collator, device)
            ckpt = save_vesm_checkpoint(student, out_dir, step, meta)
            print(f'[EVAL step={step}] geom={json.dumps(geom)}', flush=True)
            # Run official 3-seed NbBench seqprops evaluation directly
            torch.cuda.empty_cache()
            seqprops = eval_nb_seqprops(ckpt, out_dir / f'eval_step{step}_seqprops', f'nb_anticollapse_s{step}')
            eval_history.append({'step': step, 'geometry': geom, 'seqprops': seqprops['tasks']})
            (out_dir / 'eval_summary.json').write_text(json.dumps(eval_history, indent=2) + '\n')

    print(f'[DONE] Saved anti-collapse Nb summary -> {out_dir / "eval_summary.json"}', flush=True)


if __name__ == '__main__':
    main()
