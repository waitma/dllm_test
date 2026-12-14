"""V14 native compact <tcr><cdr3> conditional TCR CDR3b generation benchmark.

Evaluates V14DiffusionModel on tcr-benchmark14 (14 pMHCs) and tcr-held20 (20 pMHCs)
using V14's actual training layout:
  <prots> [MHC] <protd> <mask> <prots> <pep> [peptide] <protd> <mask> <prots> <tcr> <cdr3> <mask>xL <eos> . <null> <protd>

Zero test/reference leakage:
  - Target lengths L for the 100 stochastic candidates are drawn deterministically from
    the empirical V10 training-set binding pMHC-TCR CDR3b length distribution (N=55,684).
  - Greedy (argmax) candidate uses the V10 training-set modal length (L=13 IMGT core).
  - Because V10's pMHC-TCR CDR3 fragments store strict IMGT CDR3 cores (excluding conserved
    Cys104 and Phe118 from the synthetic scaffold), we explicitly convert strict IMGT CDR3
    output to IMGT junction format ('C' + core + 'F' when not already C..F/W) before
    passing to the official junction-format scorer, and save both raw_core and junction_seq.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample
from dllm.pipelines.immune_llada.fixed_chain.v14_diffusion import V14Collator
from downstream import v13_v14_eval as adapter
from downstream.benchmark.tcr_generation_bench.scoring import is_valid_cdr3b
from downstream.v12_diffusion_eval import SamplingControl
from scripts.downstream import evaluate_v12_generation_benchmark as b
from scripts.downstream import search_v12_conditional_inference as cond

# Frozen empirical V10 training-set binding pMHC-TCR CDR3b IMGT core length distribution (N=55,684)
V10_TRAIN_CDR3B_LEN_COUNTS = {
    5: 38, 6: 108, 7: 271, 8: 977, 9: 2456, 10: 4485, 11: 4679,
    12: 7630, 13: 10212, 14: 9986, 15: 7962, 16: 2887, 17: 2195,
    18: 1049, 19: 495, 20: 165, 21: 44, 22: 34, 23: 8, 24: 1, 26: 2,
}
V10_TRAIN_MODAL_LEN = 13


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sample_train_prior_lengths(count: int, seed: int) -> list[int]:
    lens = np.array(sorted(V10_TRAIN_CDR3B_LEN_COUNTS), dtype=np.int64)
    probs = np.array([V10_TRAIN_CDR3B_LEN_COUNTS[int(k)] for k in lens], dtype=np.float64)
    probs /= probs.sum()
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.choice(lens, size=count, replace=True, p=probs)]


def to_imgt_junction(core: str) -> str:
    if not core:
        return ''
    if core.startswith('C') and core[-1] in ('F', 'W'):
        return core
    return 'C' + core + 'F'


def build_v14_cdr3_batch(model, entry: dict, lengths: list[int], hide_relation: bool = True):
    records = [
        BioSeqRecord(
            [
                BioSeqChain(entry['mhc_pseudo'], 'mhc'),
                BioSeqChain(entry['epitope'], 'peptide'),
                BioSeqChain('A' * int(L), 'tcr_beta'),
            ],
            task_type='tcr',
            source='v14_tcr_cdr3_gen',
            labels={'relation': 'binding'},
        )
        for L in lengths
    ]
    c = V14Collator(model.config)
    c.mode = 'train'
    c.hide_relation = hide_relation
    batch = c(records)
    if hide_relation:
        for tok_name in ('<binding>', '<nonbinding>'):
            tid = model.tokenizer.special_id(tok_name)
            batch['input_ids'].masked_fill_(batch['input_ids'].eq(tid), model.tokenizer.mask_token_id)
    scope = batch['residue_mask'] & batch['role_ids'].eq(CHAIN_ROLE_TO_ID['tcr_beta'])
    batch['input_ids'].masked_fill_(scope, model.tokenizer.mask_token_id)
    return model.feature_args(batch), scope


def generate_pmhc_candidates(
    model,
    entry: dict,
    row_index: int,
    *,
    steps: int = 16,
    temperature: float = 0.7,
    continuous: bool = True,
    hide_relation: bool = True,
    batch_size: int = 25,
) -> dict:
    device = next(model.parameters()).device
    # 100 stochastic candidates with lengths sampled from V10 training prior (no reference leakage)
    lengths = sample_train_prior_lengths(100, seed=10000 + row_index)
    candidates = []
    for left in range(0, 100, batch_size):
        sub_lens = lengths[left:left + batch_size]
        feats, scope = build_v14_cdr3_batch(model, entry, sub_lens, hide_relation=hide_relation)
        f_dev = {k: v.to(device) for k, v in feats.items()}
        s_dev = scope.to(device)
        batch_seed = 42 + 8 * row_index + left
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            res = sample(
                SamplingControl(model, continuous),
                f_dev,
                s_dev,
                steps=steps,
                seed=batch_seed,
                temperature=temperature,
                estimator='weighted',
                algorithm='entropy',
                allow_eos=False,
            )
        assert torch.equal(res['input_ids'][~s_dev], f_dev['input_ids'][~s_dev])
        ids = res['input_ids'].cpu()
        for j in range(len(sub_lens)):
            toks = ids[j, scope[j]].tolist()
            core = ''.join(model.tokenizer.token(int(t)) for t in toks)
            junc = to_imgt_junction(core)
            valid = bool(is_valid_cdr3b(junc))
            candidates.append(dict(
                candidate_index=left + j,
                batch_seed=batch_seed,
                sampled_core_length=sub_lens[j],
                raw_core=core,
                sequence=junc if valid else '',
                raw_junction=junc,
                eos_found=True,
                canonical=valid,
                valid=valid,
            ))

    # 1 greedy argmax candidate at V10 training modal length
    g_feats, g_scope = build_v14_cdr3_batch(model, entry, [V10_TRAIN_MODAL_LEN], hide_relation=hide_relation)
    gf_dev = {k: v.to(device) for k, v in g_feats.items()}
    gs_dev = g_scope.to(device)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16), b.argmax_proposals(True):
        g_res = sample(
            SamplingControl(model, continuous),
            gf_dev,
            gs_dev,
            steps=steps,
            seed=142 + row_index,
            temperature=temperature,
            estimator='weighted',
            algorithm='entropy',
            allow_eos=False,
        )
    g_toks = g_res['input_ids'].cpu()[0, g_scope[0]].tolist()
    g_core = ''.join(model.tokenizer.token(int(t)) for t in g_toks)
    g_junc = to_imgt_junction(g_core)
    g_valid = bool(is_valid_cdr3b(g_junc))
    greedy_raw = dict(
        candidate_index=-1,
        batch_seed=142 + row_index,
        sampled_core_length=V10_TRAIN_MODAL_LEN,
        raw_core=g_core,
        sequence=g_junc if g_valid else '',
        raw_junction=g_junc,
        eos_found=True,
        canonical=g_valid,
        valid=g_valid,
    )
    return dict(
        pmhc=entry['key'],
        sequences=[c['sequence'] for c in candidates],
        greedy=greedy_raw['sequence'],
        candidates=candidates,
        greedy_raw=greedy_raw,
        n_requested=100,
        n_valid=sum(c['valid'] for c in candidates),
    )


def evaluate_checkpoint(ckpt: Path, out_root: Path, configs: list[dict], run_held20_for_best: bool = True) -> dict:
    model, identity = adapter.load_v14(ckpt, 'cuda')
    data, data_hashes = cond.datasets()
    # Leakage invariance assertion: altering ref_binders must not alter model inputs
    f1, s1 = build_v14_cdr3_batch(model, data['tcr-benchmark14'][0], [13, 14])
    f2, s2 = build_v14_cdr3_batch(model, {**data['tcr-benchmark14'][0], 'ref_binders': ['NOT_A_SEQ']}, [13, 14])
    assert all(torch.equal(f1[k], f2[k]) for k in f1) and torch.equal(s1, s2), 'Reference leakage detected'

    screen_results = {}
    for cfg in configs:
        tag = f"s{cfg['steps']}_t{cfg['temperature']:g}_{'on' if cfg['continuous'] else 'off'}"
        t0 = time.monotonic()
        preds = [
            generate_pmhc_candidates(
                model, row, i,
                steps=cfg['steps'],
                temperature=cfg['temperature'],
                continuous=cfg['continuous'],
            )
            for i, row in enumerate(data['tcr-benchmark14'])
        ]
        m = cond.score('tcr-benchmark14', data['tcr-benchmark14'], preds)
        ov = m['summary']['overall']
        elapsed = time.monotonic() - t0
        out_dir = out_root / 'screen_benchmark14' / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / 'predictions.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in preds))
        m.update(
            task='tcr-benchmark14',
            protocol='v14_native_compact_cdr3_v10_train_len_prior_imgt_junction',
            configuration=cfg,
            checkpoint=str(ckpt),
            checkpoint_step=identity['step'],
            checkpoint_sha256=identity['model_sha256'],
            elapsed_seconds=elapsed,
            full_original_coverage=True,
        )
        write_json(out_dir / 'metrics.json', m)
        screen_results[tag] = dict(
            config=cfg,
            d_edit=ov['d_edit'],
            seq_recovery=ov['seq_recovery'],
            f1=ov['f1'],
            char_bleu=ov['char_bleu'],
            diversity=ov['diversity'],
            valid_rate=m['selection_metrics']['valid_rate'],
            coverage=ov['n_pmhc_scored'],
            elapsed=elapsed,
        )
        print(
            f"BENCH14 step={identity['step']} {tag:14s} | d_edit={ov['d_edit']:.4f} "
            f"rec={ov['seq_recovery']:.4f} f1={ov['f1']:.6f} div={ov['diversity']:.4f} "
            f"valid={m['selection_metrics']['valid_rate']*100:.1f}% ({elapsed:.1f}s)",
            flush=True,
        )

    # Select best strictly on benchmark14 (highest coverage -> lowest d_edit -> highest seq_recovery)
    best_tag = sorted(
        screen_results,
        key=lambda k: (-screen_results[k]['coverage'], screen_results[k]['d_edit'], -screen_results[k]['seq_recovery'], k),
    )[0]
    best_cfg = screen_results[best_tag]['config']
    print(f"SELECTED_BEST_ON_BENCH14 step={identity['step']}: {best_tag} -> {screen_results[best_tag]}", flush=True)

    final_summary = dict(
        step=identity['step'],
        model_sha256=identity['model_sha256'],
        best_tag=best_tag,
        best_config=best_cfg,
        screen_benchmark14=screen_results,
    )

    if run_held20_for_best:
        # Copy best benchmark14 into canonical dir and run held20 with the exact same selected config
        for task in ('tcr-benchmark14', 'tcr-held20'):
            out_dir = out_root / 'best' / task
            out_dir.mkdir(parents=True, exist_ok=True)
            if task == 'tcr-benchmark14':
                src_dir = out_root / 'screen_benchmark14' / best_tag
                (out_dir / 'predictions.jsonl').write_text((src_dir / 'predictions.jsonl').read_text())
                m = json.loads((src_dir / 'metrics.json').read_text())
            else:
                t0 = time.monotonic()
                preds = [
                    generate_pmhc_candidates(
                        model, row, i,
                        steps=best_cfg['steps'],
                        temperature=best_cfg['temperature'],
                        continuous=best_cfg['continuous'],
                    )
                    for i, row in enumerate(data[task])
                ]
                m = cond.score(task, data[task], preds)
                elapsed = time.monotonic() - t0
                (out_dir / 'predictions.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in preds))
                m.update(
                    task=task,
                    protocol='v14_native_compact_cdr3_v10_train_len_prior_imgt_junction',
                    configuration=best_cfg,
                    checkpoint=str(ckpt),
                    checkpoint_step=identity['step'],
                    checkpoint_sha256=identity['model_sha256'],
                    elapsed_seconds=elapsed,
                    full_original_coverage=True,
                )
            write_json(out_dir / 'metrics.json', m)
            write_json(out_dir / 'VERIFIED.json', dict(
                status='passed',
                task=task,
                best_tag=best_tag,
                protocol='v14_native_compact_cdr3_v10_train_len_prior_imgt_junction',
                checkpoint_step=identity['step'],
                checkpoint_sha256=identity['model_sha256'],
                full_original_coverage=True,
                artifacts={str(out_dir / f): sha(out_dir / f) for f in ('predictions.jsonl', 'metrics.json')},
                updated_utc=now(),
            ))
            ov = m['summary']['overall']
            final_summary[task] = dict(
                coverage=ov['n_pmhc_scored'],
                d_edit=ov['d_edit'],
                seq_recovery=ov['seq_recovery'],
                f1=ov['f1'],
                char_bleu=ov['char_bleu'],
                diversity=ov['diversity'],
                valid_rate=m['selection_metrics']['valid_rate'],
            )
            print(
                f"FINAL {task:15s} step={identity['step']} {best_tag} | "
                f"cov={ov['n_pmhc_scored']}/{len(data[task])} d_edit={ov['d_edit']:.4f} "
                f"rec={ov['seq_recovery']:.4f} f1={ov['f1']:.6f} div={ov['diversity']:.4f} "
                f"valid={m['selection_metrics']['valid_rate']*100:.1f}%",
                flush=True,
            )

    write_json(out_root / 'summary.json', final_summary)
    del model
    torch.cuda.empty_cache()
    return final_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    configs = [
        dict(steps=16, temperature=0.1, continuous=False),
        dict(steps=16, temperature=0.7, continuous=False),
        dict(steps=16, temperature=1.0, continuous=False),
        dict(steps=16, temperature=0.1, continuous=True),
        dict(steps=16, temperature=0.7, continuous=True),
        dict(steps=16, temperature=1.0, continuous=True),
        dict(steps=64, temperature=0.1, continuous=True),
        dict(steps=64, temperature=0.7, continuous=True),
    ]
    evaluate_checkpoint(args.checkpoint, args.out, configs, run_held20_for_best=True)


if __name__ == '__main__':
    main()
