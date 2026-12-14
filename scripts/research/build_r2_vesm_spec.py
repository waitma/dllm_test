"""Build Round-2 VESM Mean Ensemble Spec by re-calibrating Round-1 evolved teachers on V10 valid shards.

Reusable across all 3 domains (ab / nb / tcr):
- Loads each R1-evolved external teacher delta (lastlayer_delta.safetensors) and V12-R1 checkpoint.
- Keeps frozen general protein anchors (esmc_600m, dplm_650m) untouched with their original stats.
- Re-calibrates (mu, sigma) on V10 valid shards (~200 sequences per domain, ~20s on 1 A100).
- Emits r2_ensemble_spec.json with agg_mode='mean' and teacher_overrides for Round-2 LLR export.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from scripts.research.ab_vesm_teachers import (
    TeacherEnsembleSpec,
    is_clean_aa20,
    non_wt_stats,
)
from scripts.research.immune_vesm_domain_teachers import (
    CDR3_ONLY_TCR_TEACHERS,
    NB_SINGLE_CHAIN_TEACHERS,
    V10_INDEX_PATH,
    load_domain_teacher,
)
from scripts.research.train_vesm_teacher_lastlayer import FROZEN_ANCHOR_TEACHERS


def _load_valid_samples(domain: str, max_n: int = 200):
    idx = json.loads(V10_INDEX_PATH.read_text())
    rng = np.random.default_rng(20261126)
    if domain == 'ab':
        sh = [s for s in idx['shards'] if s['split'] == 'valid' and s['source'] == 'oas'][0]
        rows = [json.loads(line) for line in Path(sh['path']).open()]
        pairs = []
        for r in rows:
            vh, vl = None, None
            for ci, rn in enumerate(r['chain_roles']):
                s = r['chains'][ci]
                if rn == 'antibody_heavy' and is_clean_aa20(s) and len(s) <= 200:
                    vh = s
                elif rn == 'antibody_light' and is_clean_aa20(s) and len(s) <= 200:
                    vl = s
            if vh and vl:
                pairs.append((vh, vl))
            if len(pairs) >= max_n:
                break
        return {'pairs': pairs}
    if domain == 'nb':
        sh = [s for s in idx['shards'] if s['split'] == 'valid' and s['source'] == 'vhh_repertoire'][0]
        rows = [json.loads(line) for line in Path(sh['path']).open()]
        seqs = [r['chains'][0] for r in rows if is_clean_aa20(r['chains'][0]) and len(r['chains'][0]) <= 180]
        pick = rng.choice(len(seqs), size=min(max_n, len(seqs)), replace=False)
        return {'seqs': [seqs[int(i)] for i in pick]}
    # tcr
    sh = [s for s in idx['shards'] if s['split'] == 'valid' and s['source'] == 'ots'][0]
    rows = [json.loads(line) for line in Path(sh['path']).open()]
    pairs, cdr3s = [], []
    for r in rows:
        b, a = None, None
        for ci, rn in enumerate(r['chain_roles']):
            s = r['chains'][ci]
            if rn == 'tcr_beta' and is_clean_aa20(s):
                b = s
                reg_c = (r.get('regions') or {}).get(str(ci), {})
                c3 = reg_c.get('CDR3') or reg_c.get('cdr3')
                if isinstance(c3, list) and len(c3) == 2:
                    c3 = s[int(c3[0]):int(c3[1])]
                if isinstance(c3, str) and is_clean_aa20(c3) and 5 <= len(c3) <= 43:
                    cdr3s.append(c3)
            elif rn == 'tcr_alpha' and is_clean_aa20(s):
                a = s
        if b and a:
            pairs.append((b, a))
        if len(pairs) >= max_n and len(cdr3s) >= max_n:
            break
    return {'pairs': pairs[:max_n], 'cdr3s': cdr3s[:max_n]}


def calibrate_one(
    domain: str,
    t_name: str,
    override_path: str | Path,
    samples: dict,
    device: str = 'cuda',
    eval_m396: bool = False,
) -> tuple[dict, dict | None]:
    t = load_domain_teacher(t_name, device=device, bf16=True, override_path=override_path)
    try:
        m396_scores = None
        if domain == 'ab':
            pairs = samples['pairs']
            res = t.score_paired_antibodies(pairs, stepwise_masking=False, batch_size=32)
            u_flat = [x[0] for x in res] + [x[1] for x in res]
            s_flat = [p[0] for p in pairs] + [p[1] for p in pairs]
            stats = non_wt_stats(u_flat, s_flat)
            if eval_m396:
                from scripts.research.verify_ab_vesm_teachers import evaluate_m396_zero_shot, load_m396_fv_wt
                wt_h, wt_l = load_m396_fv_wt()
                m_res = t.score_paired_antibodies([(wt_h, wt_l)], stepwise_masking=False, batch_size=1)[0]
                if m_res[0] is not None and m_res[1] is not None:
                    m396_scores = evaluate_m396_zero_shot(m_res[0], m_res[1])
            return stats, m396_scores
        if domain == 'nb':
            seqs = samples['seqs']
            if t_name == 'ours_v12_82688':
                res = t.score_single_nanobodies(seqs, role='nanobody_vhh', stepwise_masking=False, batch_size=32)
            elif t_name in NB_SINGLE_CHAIN_TEACHERS:
                res = t.score_single_chains(seqs, stepwise_masking=False, batch_size=32)
            else:
                paired = t.score_paired_antibodies([(s, None) for s in seqs], stepwise_masking=False, batch_size=32)
                res = [x[0] for x in paired]
            return non_wt_stats(res, seqs), None
        # tcr
        if t_name in CDR3_ONLY_TCR_TEACHERS:
            c3 = samples['cdr3s']
            res = t.score_single_chains(c3, stepwise_masking=False, batch_size=64)
            return non_wt_stats(res, c3), None
        pairs = samples['pairs']
        if t_name in ('ours_v12_82688', 'tcrlang_paired'):
            res = t.score_paired_tcrs(pairs, stepwise_masking=False, batch_size=32)
            u_flat = [x[0] for x in res] + [x[1] for x in res]
            s_flat = [p[0] for p in pairs] + [p[1] for p in pairs]
            return non_wt_stats(u_flat, s_flat), None
        s_flat = [p[0] for p in pairs] + [p[1] for p in pairs]
        res = t.score_single_chains(s_flat, stepwise_masking=False, batch_size=32)
        return non_wt_stats(res, s_flat), None
    finally:
        del t
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--domain', choices=('ab', 'nb', 'tcr'), required=True)
    ap.add_argument('--r1-ensemble', type=Path, required=True)
    ap.add_argument('--r1-teachers-dir', type=Path, required=True)
    ap.add_argument('--r1-v12-ckpt', type=Path, default=None)
    ap.add_argument('--out-spec', type=Path, required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--select-top-k', type=int, default=0,
                    help='If >0 (e.g. 4 for official VESM R2), rank evolved external teachers on dev m396 and keep top-K')
    ap.add_argument('--keep-teachers', type=str, default='',
                    help='Optional comma-separated explicit external teachers to retain (overrides --select-top-k)')
    ap.add_argument('--skip-v12', action='store_true',
                    help='Exclude ours_v12_82688 from the output mean ensemble (keep target_mu/sigma anchored to parent)')
    ap.add_argument('--rank-report', type=Path, default=None,
                    help='Optional JSON path to save external teacher dev evaluation & Top-K ranking')
    ap.add_argument('--selected-list-out', type=Path, default=None,
                    help='Optional text file (one teacher per line) of retained external teachers for next stage')
    args = ap.parse_args()

    if args.out_spec.is_file():
        print(f'[SKIP] Round-2 ensemble spec already exists: {args.out_spec}', flush=True)
        return

    r1 = TeacherEnsembleSpec.from_dict(json.loads(args.r1_ensemble.read_text()))
    samples = _load_valid_samples(args.domain, max_n=200)

    new_stats = dict(r1.teacher_stats)
    overrides: dict[str, str] = {}
    dev_rankings: list[dict] = []

    eval_m396 = (args.domain == 'ab') and (args.select_top_k > 0 or args.rank_report is not None)
    all_teachers = sorted(set(list(r1.ab_teachers) + [r1.general_teacher]))
    ext_candidates = [t for t in r1.ab_teachers if t not in FROZEN_ANCHOR_TEACHERS and t != 'ours_v12_82688']

    for t_name in all_teachers:
        if t_name in FROZEN_ANCHOR_TEACHERS:
            continue
        if t_name == 'ours_v12_82688':
            if args.skip_v12:
                continue
            if args.r1_v12_ckpt is None or not (args.r1_v12_ckpt / 'model.safetensors').is_file():
                raise FileNotFoundError(f'Missing V12-R1 checkpoint: {args.r1_v12_ckpt}')
            ov = args.r1_v12_ckpt
        else:
            ov = args.r1_teachers_dir / t_name / 'lastlayer_delta.safetensors'
            if not ov.is_file():
                raise FileNotFoundError(f'Missing evolved teacher delta for {t_name}: {ov}')
        st, m396 = calibrate_one(
            args.domain, t_name, ov, samples, device=args.device,
            eval_m396=(eval_m396 and t_name in ext_candidates),
        )
        new_stats[t_name] = st
        overrides[t_name] = str(ov.resolve())
        msg = f'[R2-Calib {args.domain}] {t_name:16s} -> mu={st["mu"]:.4f} sig={st["sigma"]:.4f}'
        if m396 is not None:
            m_mean = float(m396['mean_spearman_favorable'])
            msg += f' m396_mean={m_mean:.4f}'
            dev_rankings.append({
                'teacher': t_name,
                'mu': st['mu'],
                'sigma': st['sigma'],
                'm396_mean_spearman_favorable': m_mean,
                'm396_detail': m396,
                'override': str(ov.resolve()),
            })
        print(msg, flush=True)

    # Determine retained external teachers (all, explicit list, or Top-K by m396 dev score)
    explicit_keep = [x.strip() for x in args.keep_teachers.split(',') if x.strip()]
    if explicit_keep:
        missing_k = [t for t in explicit_keep if t not in ext_candidates]
        if missing_k:
            raise ValueError(f'--keep-teachers not in R1 pool: {missing_k}')
        kept_ext = explicit_keep
    elif args.select_top_k > 0:
        if len(dev_rankings) < args.select_top_k:
            raise ValueError(f'Requested top-{args.select_top_k} but only {len(dev_rankings)} evaluated')
        dev_rankings.sort(key=lambda x: x['m396_mean_spearman_favorable'], reverse=True)
        kept_ext = [row['teacher'] for row in dev_rankings[:args.select_top_k]]
        print(f'[R2-TopK {args.domain}] Selected Top-{args.select_top_k}: {kept_ext}', flush=True)
    else:
        kept_ext = list(ext_candidates)

    if args.rank_report is not None:
        args.rank_report.parent.mkdir(parents=True, exist_ok=True)
        args.rank_report.write_text(json.dumps({
            'built_at_utc': datetime.now(timezone.utc).isoformat(),
            'domain': args.domain,
            'r1_ensemble': str(args.r1_ensemble),
            'r1_teachers_dir': str(args.r1_teachers_dir),
            'select_top_k': args.select_top_k,
            'selected_external_teachers': kept_ext,
            'rankings': dev_rankings,
        }, indent=2) + '\n')

    if args.selected_list_out is not None:
        args.selected_list_out.parent.mkdir(parents=True, exist_ok=True)
        args.selected_list_out.write_text('\n'.join(kept_ext) + '\n')

    # Rebuild weights cleanly for the retained teacher set
    gen_t = r1.general_teacher
    frozen_in_ab = [t for t in r1.ab_teachers if t in FROZEN_ANCHOR_TEACHERS and t != gen_t]
    kept_ab = ([] if args.skip_v12 else (['ours_v12_82688'] if 'ours_v12_82688' in r1.ab_teachers else [])) + kept_ext + frozen_in_ab

    if explicit_keep or args.select_top_k > 0 or args.skip_v12:
        gen_fr_w = float(r1.fr_weights.get(gen_t, 0.15))
        frozen_fr_total = sum(float(r1.fr_weights.get(t, 0.0)) for t in frozen_in_ab)
        v12_fr_w = 0.0 if args.skip_v12 else float(r1.fr_weights.get('ours_v12_82688', 0.20))
        v12_cdr_w = 0.0 if args.skip_v12 else float(r1.cdr_weights.get('ours_v12_82688', 0.20))
        kept_fr_ext = [t for t in kept_ext if not (args.domain == 'tcr' and t in CDR3_ONLY_TCR_TEACHERS)]
        ext_fr_each = round((1.0 - gen_fr_w - frozen_fr_total - v12_fr_w) / max(1, len(kept_fr_ext)), 6)
        ext_cdr_each = round((1.0 - v12_cdr_w) / max(1, len(kept_ext)), 6)

        fr_weights: dict[str, float] = {}
        cdr_weights: dict[str, float] = {}
        if not args.skip_v12 and 'ours_v12_82688' in kept_ab:
            fr_weights['ours_v12_82688'] = v12_fr_w
            cdr_weights['ours_v12_82688'] = v12_cdr_w
        for t_name in kept_ext:
            fr_weights[t_name] = 0.0 if (args.domain == 'tcr' and t_name in CDR3_ONLY_TCR_TEACHERS) else ext_fr_each
            cdr_weights[t_name] = ext_cdr_each
        for t_name in frozen_in_ab:
            fr_weights[t_name] = float(r1.fr_weights.get(t_name, 0.0))
            cdr_weights[t_name] = float(r1.cdr_weights.get(t_name, 0.0))
        fr_weights[gen_t] = gen_fr_w
        cdr_weights[gen_t] = float(r1.cdr_weights.get(gen_t, 0.0))
    else:
        fr_weights = dict(r1.fr_weights)
        cdr_weights = dict(r1.cdr_weights)

    kept_all = set(kept_ab) | {gen_t}
    kept_stats = {k: v for k, v in new_stats.items() if k in kept_all}
    kept_overrides = {k: v for k, v in overrides.items() if k in kept_all}
    target_mu = r1.target_mu if args.skip_v12 else new_stats['ours_v12_82688']['mu']
    target_sigma = r1.target_sigma if args.skip_v12 else new_stats['ours_v12_82688']['sigma']

    r2_dict = {
        'ab_teachers': kept_ab,
        'general_teacher': gen_t,
        'fr_weights': fr_weights,
        'cdr_weights': cdr_weights,
        'ag_weights': dict(r1.ag_weights),
        'teacher_stats': kept_stats,
        'target_mu': target_mu,
        'target_sigma': target_sigma,
        'clip_min': r1.clip_min,
        'clip_max': r1.clip_max,
        'agg_mode': 'mean',
        'teacher_overrides': kept_overrides,
        'built_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    args.out_spec.parent.mkdir(parents=True, exist_ok=True)
    clean_spec = {k: v for k, v in r2_dict.items() if k != 'built_at_utc'}
    TeacherEnsembleSpec.from_dict(clean_spec)
    args.out_spec.write_text(json.dumps(clean_spec, indent=2) + '\n')
    print(f'[DONE] Wrote Round-2/3 mean spec -> {args.out_spec} (ab_teachers={kept_ab})', flush=True)


if __name__ == '__main__':
    main()
