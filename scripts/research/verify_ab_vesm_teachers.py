"""Stage-0 Antibody Teacher Screening, Calibration, and Ensemble Selection.

Activate pllm, then run on local GPU:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0 \
  /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
  /project_c20250601/251105016/project/dllm_test/scripts/research/verify_ab_vesm_teachers.py \
  --out-dir /project_c20250601/251105016/project/dllm_test/output/diagnostics/v12_vesm_ab_20261124

Evaluates candidate antibody and general protein teachers on:
  1. Unmasked vs Stepwise Masked-Marginal LLR Spearman rho_unmask (Gate 1 >= 0.75)
  2. Validation (mu, sigma) LLR scale calibration on valid/oas paired antibodies
  3. Pairwise LLR correlation matrix R (architectural diversity & complementarity)
  4. Zero-shot mutational ΔLLR Spearman on Desautels m396 antibody mutants (WT 2G75)
  5. Forward greedy ensemble selection + frozen TeacherEnsembleSpec export
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from dllm.pipelines.immune_llada.release_versions import DATA_INDEX
from scripts.research.ab_vesm_teachers import (
    AA_TO_IDX,
    ESMC_600M_DIR,
    ESM2_650M_DIR,
    PARENT_82688_DIR,
    ROOT,
    TEACHER_WEIGHTS_ROOT,
    TeacherEnsembleSpec,
    is_clean_aa20,
    load_teacher_by_name,
    non_wt_stats,
    standardize_chain_llr,
)
from scripts.research.bert_mlm_data import write_json

CANDIDATE_AB_TEACHERS = (
    'ours_v12_82688',
    'currab',
    'ablang2',
    'igbert',
    'antiberta2',
    'balm_paired',
)
CANDIDATE_GEN_TEACHERS = (
    'esmc_600m',
    'esm2_650m',
)


def available_teachers() -> list[str]:
    found = ['ours_v12_82688']
    checks = [
        ('currab', TEACHER_WEIGHTS_ROOT / 'CurrAb/model.safetensors'),
        ('ablang2', TEACHER_WEIGHTS_ROOT / 'ablang2_pkg/ablang2/model-weights-ablang2-paired/model.pt'),
        ('igbert', TEACHER_WEIGHTS_ROOT / 'IgBert/model.safetensors'),
        ('antiberta2', TEACHER_WEIGHTS_ROOT / 'antiberta2/model.safetensors'),
        ('balm_paired', TEACHER_WEIGHTS_ROOT / 'BALM-paired/model.safetensors'),
        ('esmc_600m', ESMC_600M_DIR / 'model.safetensors'),
        ('esm2_650m', ESM2_650M_DIR / 'model.safetensors'),
    ]
    for name, path in checks:
        if path.is_file():
            found.append(name)
        elif name == 'igbert' and (TEACHER_WEIGHTS_ROOT / 'IgBert/pytorch_model.bin').is_file():
            found.append(name)
    return found


def sample_valid_oas_pairs(n_pairs: int = 400, n_antigens: int = 200) -> tuple[list[dict], list[str]]:
    index = json.loads(Path(DATA_INDEX).read_text())
    oas_shards = [s for s in index['shards'] if s['split'] == 'valid' and s['source'] == 'oas']
    asd_shards = [s for s in index['shards'] if s['split'] == 'valid' and s['source'] == 'asd_antibody']

    rng = np.random.default_rng(20261124)
    pairs = []
    for shard in oas_shards:
        offsets = np.load(shard['index'], mmap_mode='r')
        chosen = rng.choice(len(offsets), size=min(len(offsets), n_pairs * 2), replace=False)
        chosen.sort()
        with Path(shard['path']).open('rb') as f:
            for idx in chosen:
                f.seek(int(offsets[idx]))
                row = json.loads(f.readline())
                roles = row['chain_roles']
                if roles == ['antibody_heavy', 'antibody_light']:
                    vh, vl = row['chains']
                    if is_clean_aa20(vh) and is_clean_aa20(vl) and len(vh) + len(vl) <= 480:
                        reg_h = (row.get('regions') or {}).get('0', {})
                        pairs.append({'vh': vh, 'vl': vl, 'regions_h': reg_h})
                        if len(pairs) >= n_pairs:
                            break
        if len(pairs) >= n_pairs:
            break

    antigens = []
    seen_ag = set()
    for shard in asd_shards:
        offsets = np.load(shard['index'], mmap_mode='r')
        chosen = rng.choice(len(offsets), size=min(len(offsets), n_antigens * 6), replace=False)
        chosen.sort()
        with Path(shard['path']).open('rb') as f:
            for idx in chosen:
                f.seek(int(offsets[idx]))
                row = json.loads(f.readline())
                if (row.get('labels') or {}).get('relation') != 'binding':
                    continue
                for r_name, seq in zip(row['chain_roles'], row['chains']):
                    if r_name == 'antigen' and is_clean_aa20(seq) and 30 <= len(seq) <= 1000 and seq not in seen_ag:
                        seen_ag.add(seq)
                        antigens.append(seq)
                        if len(antigens) >= n_antigens:
                            break
                if len(antigens) >= n_antigens:
                    break

    return pairs, antigens


M396_SCORE_COLS = (
    'FoldX_Average_Whole_Model_DDG',
    'FoldX_Average_Interface_Only_DDG',
    'Statium',
    'Sum_of_Rosetta_Flex_single_point_mutations',
    'Sum_of_Rosetta_Total_Energy_single_point_mutations',
)
M396_FAB_HEAVY_SPLIT = 245


def load_m396_fv_wt() -> tuple[str, str]:
    vr_path = ROOT / 'data/downstream/in_silico/rcsb_pdb_2G75_vr.fasta'
    lines = [ln.strip() for ln in vr_path.read_text().splitlines() if ln.strip()]
    vh, vl = None, None
    for i in range(0, len(lines), 2):
        hdr, seq = lines[i].lower(), lines[i + 1].strip()
        if 'heavy' in hdr:
            vh = seq
        elif 'light' in hdr:
            vl = seq
    if not vh or not vl or (len(vh), len(vl)) != (118, 107):
        raise ValueError(f'Unexpected 2G75 Fv lengths in {vr_path}')
    return vh, vl


def evaluate_m396_zero_shot(llr_wt_h: np.ndarray, llr_wt_l: np.ndarray) -> dict[str, float]:
    """Zero-shot unmasked mutational ΔLLR Spearman on Desautels m396 Fv (WT 2G75 118H/107L).

    Every single mutated residue in Desautels m396 lies strictly inside Fv (VH<=104, VL<=96).
    Desautels values are FoldX/Rosetta/Statium energies where lower = tighter binding;
    we correlate ΔLLR against -energy so positive Spearman = favorable correlation.
    """
    csv_path = ROOT / 'data/downstream/in_silico/Desautels_insilico_data.csv'
    df = pd.read_csv(csv_path)
    if 'Statium' in df.columns:
        df = df[~df['Statium'].isnull()].copy()
    wt_h, wt_l = load_m396_fv_wt()
    if llr_wt_h.shape != (len(wt_h), 20) or llr_wt_l.shape != (len(wt_l), 20):
        raise ValueError('WT LLR shapes do not match 2G75 Fv (118, 107)')

    scores = np.zeros(len(df), dtype=np.float64)
    for row_i, full_seq in enumerate(df['Antibody_Sequence'].astype(str)):
        mh = full_seq[:len(wt_h)]
        ml = full_seq[M396_FAB_HEAVY_SPLIT:M396_FAB_HEAVY_SPLIT + len(wt_l)]
        s = 0.0
        for pos, (w_ch, m_ch) in enumerate(zip(wt_h, mh)):
            if w_ch != m_ch and m_ch in AA_TO_IDX:
                s += float(llr_wt_h[pos, AA_TO_IDX[m_ch]])
        for pos, (w_ch, m_ch) in enumerate(zip(wt_l, ml)):
            if w_ch != m_ch and m_ch in AA_TO_IDX:
                s += float(llr_wt_l[pos, AA_TO_IDX[m_ch]])
        scores[row_i] = s

    per_col = {}
    for col in M396_SCORE_COLS:
        neg_energy = -df[col].to_numpy(dtype=np.float64)
        per_col[col] = float(spearmanr(scores, neg_energy).statistic)
    per_col['mean_spearman_favorable'] = float(np.mean([per_col[c] for c in M396_SCORE_COLS]))
    return per_col


def flatten_non_wt_standardized(
    pair_llrs: list[tuple[np.ndarray | None, np.ndarray | None]],
    pairs: list[dict],
    mu: float,
    sigma: float,
) -> np.ndarray:
    chunks = []
    for (lh, ll), item in zip(pair_llrs, pairs):
        for arr, seq in ((lh, item['vh']), (ll, item['vl'])):
            z = standardize_chain_llr(arr, seq, mu, sigma)
            mask = np.ones((len(seq), 20), dtype=bool)
            wt = np.fromiter((AA_TO_IDX[c] for c in seq), dtype=np.int64, count=len(seq))
            mask[np.arange(len(seq)), wt] = False
            chunks.append(z[mask])
    return np.concatenate(chunks, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--n-unmask-check', type=int, default=120,
                        help='Number of valid/oas paired antibodies for exact stepwise masked-marginal check')
    parser.add_argument('--n-calib-pairs', type=int, default=400,
                        help='Number of valid/oas paired antibodies for (mu, sigma) & correlation')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs, antigens = sample_valid_oas_pairs(n_pairs=args.n_calib_pairs, n_antigens=160)
    pair_tuples = [(p['vh'], p['vl']) for p in pairs]
    unmask_tuples = pair_tuples[:args.n_unmask_check]
    wt_h, wt_l = load_m396_fv_wt()

    names = available_teachers()
    print(f'Screening {len(names)} available teachers on {args.device}: {names}', flush=True)

    teacher_reports = {}
    standardized_vectors: dict[str, np.ndarray] = {}
    masked_marginal_vectors: dict[str, np.ndarray] = {}
    m396_wt_standardized: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    calib_stats: dict[str, dict[str, float]] = {}

    for name in names:
        t0 = time.time()
        print(f'  -> Evaluating teacher: {name} ...', flush=True)
        teacher = load_teacher_by_name(name, device=args.device, bf16=True)

        # 1. Unmasked LLRs on calibration set
        unmasked_all = teacher.score_paired_antibodies(pair_tuples, stepwise_masking=False, batch_size=32)
        flat_chains = []
        flat_seqs = []
        for (lh, ll), p in zip(unmasked_all, pairs):
            if lh is not None:
                flat_chains.append(lh)
                flat_seqs.append(p['vh'])
            if ll is not None:
                flat_chains.append(ll)
                flat_seqs.append(p['vl'])
        st = non_wt_stats(flat_chains, flat_seqs)
        calib_stats[name] = st

        # 2. Exact stepwise masked-marginal LLRs on subset for Gate 1 rho_unmask
        masked_sub = teacher.score_paired_antibodies(unmask_tuples, stepwise_masking=True, batch_size=8)
        per_seq_rhos = []
        mm_chunks = []
        mm_flat_chains, mm_flat_seqs = [], []
        for (uh, ul), (mh, ml), p in zip(unmasked_all[:args.n_unmask_check], masked_sub, pairs[:args.n_unmask_check]):
            for u_arr, m_arr, seq in ((uh, mh, p['vh']), (ul, ml, p['vl'])):
                if u_arr is None or m_arr is None:
                    continue
                mm_flat_chains.append(m_arr)
                mm_flat_seqs.append(seq)
                mask = np.ones((len(seq), 20), dtype=bool)
                wt = np.fromiter((AA_TO_IDX[c] for c in seq), dtype=np.int64, count=len(seq))
                mask[np.arange(len(seq)), wt] = False
                r_val = float(spearmanr(u_arr[mask], m_arr[mask]).statistic)
                if np.isfinite(r_val):
                    per_seq_rhos.append(r_val)
        mm_st = non_wt_stats(mm_flat_chains, mm_flat_seqs)
        masked_marginal_vectors[name] = flatten_non_wt_standardized(
            masked_sub, pairs[:args.n_unmask_check], mm_st['mu'], mm_st['sigma']
        )
        standardized_vectors[name] = flatten_non_wt_standardized(
            unmasked_all, pairs, st['mu'], st['sigma']
        )

        # 3. Zero-shot m396 WT (245H / 213L) mutational scoring
        wt_scored = teacher.score_paired_antibodies([(wt_h, wt_l)], stepwise_masking=False, batch_size=1)[0]
        m396_metrics = None
        if wt_scored[0] is not None and wt_scored[1] is not None:
            m396_metrics = evaluate_m396_zero_shot(wt_scored[0], wt_scored[1])
            m396_wt_standardized[name] = (
                standardize_chain_llr(wt_scored[0], wt_h, st['mu'], st['sigma']),
                standardize_chain_llr(wt_scored[1], wt_l, st['mu'], st['sigma']),
            )

        # 4. If general protein teacher, also measure antigen calibration stats
        ag_st = None
        if name in CANDIDATE_GEN_TEACHERS and antigens:
            ag_llrs = teacher.score_single_chains(antigens, stepwise_masking=False, batch_size=16)
            valid_ag = [(arr, s) for arr, s in zip(ag_llrs, antigens) if arr is not None]
            ag_st = non_wt_stats([x[0] for x in valid_ag], [x[1] for x in valid_ag])

        rho_unmask = float(np.mean(per_seq_rhos))
        dt = time.time() - t0
        teacher_reports[name] = {
            'rho_unmask_mean': rho_unmask,
            'rho_unmask_median': float(np.median(per_seq_rhos)),
            'gate1_passed': bool(rho_unmask >= 0.75),
            'ab_non_wt_mu': st['mu'],
            'ab_non_wt_sigma': st['sigma'],
            'ag_non_wt_stats': ag_st,
            'm396_zero_shot': m396_metrics,
            'elapsed_seconds': round(dt, 2),
        }
        print(
            f"     {name}: rho_unmask={rho_unmask:.4f} (gate1={rho_unmask >= 0.75}), "
            f"mu={st['mu']:.3f}, sigma={st['sigma']:.3f}, "
            f"m396_spearman={(m396_metrics or {}).get('mean_spearman_favorable')}",
            flush=True,
        )
        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pairwise correlation matrix across standardized calibration vectors
    pairwise_corr = {}
    for n1 in names:
        pairwise_corr[n1] = {}
        for n2 in names:
            v1, v2 = standardized_vectors[n1], standardized_vectors[n2]
            if len(v1) == len(v2):
                pairwise_corr[n1][n2] = round(float(np.corrcoef(v1, v2)[0, 1]), 4)

    # Forward greedy selection among Gate-1 passing external paired antibody teachers
    eligible_external_ab = [
        t for t in CANDIDATE_AB_TEACHERS
        if t != 'ours_v12_82688' and t in teacher_reports and teacher_reports[t]['gate1_passed']
    ]
    # Build consensus masked-marginal reference across all Gate-1 passing antibody teachers
    ab_pool_for_ref = ['ours_v12_82688'] + eligible_external_ab
    consensus_mm = np.mean([masked_marginal_vectors[t] for t in ab_pool_for_ref], axis=0)
    n_sub_len = len(consensus_mm)

    def score_candidate_subset(ext_list: list[str]) -> dict:
        # Blend: 0.25 ours_v12_82688 + 0.75 split across ext_list
        w_ours = 0.25
        w_each = 0.75 / max(1, len(ext_list))
        blend_sub = w_ours * standardized_vectors['ours_v12_82688'][:n_sub_len]
        for t in ext_list:
            blend_sub = blend_sub + w_each * standardized_vectors[t][:n_sub_len]
        mm_corr = float(spearmanr(blend_sub, consensus_mm).statistic)
        m396_sp = None
        if all(t in m396_wt_standardized for t in ['ours_v12_82688'] + ext_list):
            zh = w_ours * m396_wt_standardized['ours_v12_82688'][0]
            zl = w_ours * m396_wt_standardized['ours_v12_82688'][1]
            for t in ext_list:
                zh = zh + w_each * m396_wt_standardized[t][0]
                zl = zl + w_each * m396_wt_standardized[t][1]
            m396_sp = evaluate_m396_zero_shot(zh, zl)['mean_spearman_favorable']
        # Composite dev score: 0.6 * masked-marginal consensus fidelity + 0.4 * m396 zero-shot ΔLLR
        comp = 0.6 * mm_corr + 0.4 * (m396_sp if m396_sp is not None else mm_corr)
        return {
            'external_teachers': list(ext_list),
            'masked_marginal_spearman': round(mm_corr, 5),
            'm396_zero_shot_spearman': round(m396_sp, 5) if m396_sp is not None else None,
            'composite_dev_score': round(comp, 5),
        }

    # Deduplicate same-family BALM-paired vs CurrAb if pairwise corr > 0.90 (keep stronger one)
    filtered_ext = list(eligible_external_ab)
    if 'currab' in filtered_ext and 'balm_paired' in filtered_ext:
        r_cb = pairwise_corr['currab'].get('balm_paired', 0.0)
        s_c = score_candidate_subset(['currab'])['composite_dev_score']
        s_b = score_candidate_subset(['balm_paired'])['composite_dev_score']
        if r_cb > 0.88:
            drop = 'balm_paired' if s_c >= s_b else 'currab'
            filtered_ext.remove(drop)

    # Greedy forward selection up to 3 complementary external antibody teachers
    selected_ext: list[str] = []
    selection_trace = []
    remaining = list(filtered_ext)
    best_so_far = -1e9
    while remaining and len(selected_ext) < 3:
        candidates_eval = [score_candidate_subset(selected_ext + [c]) for c in remaining]
        candidates_eval.sort(key=lambda x: x['composite_dev_score'], reverse=True)
        winner = candidates_eval[0]
        if len(selected_ext) < 2 or winner['composite_dev_score'] > best_so_far + 0.001:
            chosen_t = winner['external_teachers'][-1]
            selected_ext.append(chosen_t)
            remaining.remove(chosen_t)
            best_so_far = winner['composite_dev_score']
            selection_trace.append(winner)
        else:
            break

    # Select general teacher (prefer esmc_600m)
    gen_teacher = 'esmc_600m' if 'esmc_600m' in teacher_reports else 'esm2_650m'

    # Construct final weights following Plan Section 3.2 & 5.3:
    # FR: ours_v12_82688 = 0.25, external Ab pool = 0.60, general = 0.15
    # CDR: ours_v12_82688 = 0.25, external Ab pool = 0.75, general = 0.00
    # Ag: general = 1.00
    n_ext = len(selected_ext)
    fr_weights = {'ours_v12_82688': 0.25, gen_teacher: 0.15}
    cdr_weights = {'ours_v12_82688': 0.25, gen_teacher: 0.0}
    for t in selected_ext:
        fr_weights[t] = round(0.60 / n_ext, 6)
        cdr_weights[t] = round(0.75 / n_ext, 6)

    # Normalize exact sum=1.0
    fr_sum = sum(fr_weights.values())
    cdr_sum = sum(cdr_weights.values())
    fr_weights = {k: v / fr_sum for k, v in fr_weights.items()}
    cdr_weights = {k: v / cdr_sum for k, v in cdr_weights.items()}

    base_st = calib_stats['ours_v12_82688']
    used_teachers = sorted(set(['ours_v12_82688', gen_teacher] + selected_ext))
    ensemble = TeacherEnsembleSpec(
        ab_teachers=tuple(['ours_v12_82688'] + selected_ext),
        general_teacher=gen_teacher,
        fr_weights=fr_weights,
        cdr_weights=cdr_weights,
        ag_weights={gen_teacher: 1.0},
        teacher_stats={t: calib_stats[t] for t in used_teachers},
        target_mu=base_st['mu'],
        target_sigma=base_st['sigma'],
        clip_min=-12.0,
        clip_max=4.0,
    )

    ensemble_m396 = score_candidate_subset(selected_ext)
    report = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'n_unmask_check_pairs': args.n_unmask_check,
        'n_calib_pairs': len(pairs),
        'n_calib_antigens': len(antigens),
        'teachers': teacher_reports,
        'pairwise_standardized_correlation': pairwise_corr,
        'ours_v12_82688_baseline': {
            'm396_zero_shot': teacher_reports['ours_v12_82688']['m396_zero_shot'],
            'rho_unmask_mean': teacher_reports['ours_v12_82688']['rho_unmask_mean'],
        },
        'greedy_selection_trace': selection_trace,
        'selected_ensemble_eval': ensemble_m396,
        'selected_ensemble_spec': ensemble.to_dict(),
    }
    write_json(args.out_dir / 'teacher_screening_report.json', report)
    write_json(args.out_dir / 'ensemble_spec.json', ensemble.to_dict())
    print('=== STAGE-0 TEACHER SCREENING COMPLETE ===', flush=True)
    print(json.dumps({
        'selected_ab_teachers': list(ensemble.ab_teachers),
        'general_teacher': ensemble.general_teacher,
        'ours_82688_m396_spearman': (teacher_reports['ours_v12_82688']['m396_zero_shot'] or {}).get('mean_spearman_favorable'),
        'selected_ensemble_m396_spearman': ensemble_m396['m396_zero_shot_spearman'],
        'report': str(args.out_dir / 'teacher_screening_report.json'),
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
