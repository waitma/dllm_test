"""Local A100 daemon watcher: automatically evaluate every 1,000-step V13 checkpoint.

Activate pllm, then run in background:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B -u \
    /project_c20250601/251105016/project/dllm_test/scripts/research/watch_v13_eval_local.py \
    --run-dir /project_c20250601/251105016/project/dllm_test/output/bert_v13_77m_data_v10_8gpu_gb1024_20261126

For every saved checkpoint-{step} not yet recorded in auto_eval_history.jsonl:
  1. Safely snapshots weights to a temp dir (immune to Top-3 pruning during eval).
  2. Runs clean frozen-backbone representation probes (GDPa1, Specificity, TCR Relation).
  3. Merges with validation_step{step}.json and zeroshot_step{step}.json (or runs zeroshot if missing).
  4. Appends to auto_eval_history.jsonl and regenerates AUTO_EVAL_BOARD.md.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
import time

import torch

from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import V13Model
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import (
    BERT_SCHEMA as V141_BERT_SCHEMA,
    DIFF_SCHEMA as V141_DIFF_SCHEMA,
    V141BERTModel,
    V141DiffusionModel,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_bert import (
    SCHEMA as V14_BERT_SCHEMA,
    V14BERTModel,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_diffusion import (
    SCHEMA as V14_SCHEMA,
    V14DiffusionModel,
)
from dllm.pipelines.immune_llada.release_versions import DATA_INDEX
from scripts.research.v13_zeroshot_eval import representation_probe_validation, zeroshot_validation


def load_done_steps(history_path: Path) -> dict[int, dict]:
    done = {}
    if history_path.exists():
        for line in history_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[int(row['step'])] = row
    return done


def write_board(board_path: Path, history: dict[int, dict], title: str, gdpa1_only: bool = False) -> None:
    if gdpa1_only:
        lines = [
            f'# {title} Every-1000-Step Auto Evaluation Board (GDPa1 Focus)',
            '',
            f'Last updated (UTC): {datetime.now(timezone.utc).isoformat()}',
            '',
            '| Step | `val_loss` | `AA / CDR` | `GDPa1 main4` | `HIC` | `PR_CHO` | `AC-SINS` | `Tm2` | `Titer` | `SAb23H2 H3 / Macro` | `TCR β3 / α3` |',
            '| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
        ]
        for step in sorted(history):
            r = history[step]
            m = r['metrics']
            g = r.get('gdpa1') or {}
            val_s = f"{r['val_loss']:.4f}" if r.get('val_loss') is not None else '—'
            if r.get('aa_acc') is not None and r.get('cdr_acc') is not None:
                aa_s = f"{r['aa_acc']*100:.2f}% / {r['cdr_acc']*100:.2f}%"
            elif r.get('aa_acc') is not None:
                aa_s = f"{r['aa_acc']*100:.2f}% / —"
            else:
                aa_s = '—'
            lines.append(
                f"| **{step}** | {val_s} | {aa_s} "
                f"| **{g.get('main4_mean_spearman', 0):.4f}** "
                f"| {g.get('HIC', 0):.4f} "
                f"| {g.get('PR_CHO', 0):.4f} "
                f"| {g.get('AC-SINS_pH7.4', 0):.4f} "
                f"| {g.get('Tm2', 0):.4f} "
                f"| {g.get('Titer', 0):.4f} "
                f"| {m.get('zeroshot/ab_sab23h2_cdrh3_aar', 0)*100:.2f}% / {m.get('zeroshot/ab_sab23h2_macro_aar', 0)*100:.2f}% "
                f"| {m.get('zeroshot/tcr_cdr_beta3_aar', 0)*100:.2f}% / {m.get('zeroshot/tcr_cdr_alpha3_aar', 0)*100:.2f}% |"
            )
    else:
        lines = [
            f'# {title} Every-1000-Step Auto Evaluation Board',
            '',
            f'Last updated (UTC): {datetime.now(timezone.utc).isoformat()}',
            '',
            '| Step | `val_loss` | `AA / CDR` | `GDPa1 main4` | `Spec Acc / F1` | `TCR Probe` | `m396` | `Ab-Ag AUROC` | `SAb23H2 H3 / Macro` | `IMMREP25` | `TCR β3 / α3` |',
            '| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
        ]
        for step in sorted(history):
            r = history[step]
            m = r['metrics']
            val_s = f"{r['val_loss']:.4f}" if r.get('val_loss') is not None else '—'
            if r.get('aa_acc') is not None and r.get('cdr_acc') is not None:
                aa_s = f"{r['aa_acc']*100:.2f}% / {r['cdr_acc']*100:.2f}%"
            elif r.get('aa_acc') is not None:
                aa_s = f"{r['aa_acc']*100:.2f}% / —"
            else:
                aa_s = '—'
            lines.append(
                f"| **{step}** | {val_s} | {aa_s} "
                f"| {m.get('repr/ab_gdpa1_main4_spearman', 0):.4f} "
                f"| {m.get('repr/ab_specificity_acc', 0)*100:.2f}% / {m.get('repr/ab_specificity_macro_f1', 0)*100:.2f}% "
                f"| {m.get('repr/tcr_relation_probe_macro_auroc', 0):.4f} "
                f"| {m.get('zeroshot/ab_m396_mean_spearman', 0):.4f} "
                f"| {m.get('zeroshot/ab_ag_binding_auroc', 0):.4f} "
                f"| {m.get('zeroshot/ab_sab23h2_cdrh3_aar', 0)*100:.2f}% / {m.get('zeroshot/ab_sab23h2_macro_aar', 0)*100:.2f}% "
                f"| {m.get('zeroshot/tcr_immrep25_macro_auroc', 0):.4f} "
                f"| {m.get('zeroshot/tcr_cdr_beta3_aar', 0)*100:.2f}% / {m.get('zeroshot/tcr_cdr_alpha3_aar', 0)*100:.2f}% |"
            )
    tmp = board_path.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(board_path)


def eval_checkpoint(
    ckpt_dir: Path,
    step: int,
    run_dir: Path,
    index: dict | None,
    device: torch.device,
    gdpa1_only: bool = False,
) -> dict:
    with tempfile.TemporaryDirectory(prefix=f'v13_eval_s{step}_') as tmpdir:
        snap = Path(tmpdir)
        for fn in ('model.safetensors', 'immune_config.json', 'research_config.json', 'vocabulary.json'):
            shutil.copy2(ckpt_dir / fn, snap / fn)
        rcfg = json.loads((snap / 'research_config.json').read_text())
        if rcfg.get('schema') == V141_DIFF_SCHEMA:
            model = V141DiffusionModel.from_pretrained(snap).to(device).eval()
            is_v14 = True
        elif rcfg.get('schema') == V141_BERT_SCHEMA:
            model = V141BERTModel.from_pretrained(snap).to(device).eval()
            is_v14 = False
        elif rcfg.get('schema') == V14_SCHEMA:
            model = V14DiffusionModel.from_pretrained(snap).to(device).eval()
            is_v14 = True
        elif rcfg.get('schema') == V14_BERT_SCHEMA:
            model = V14BERTModel.from_pretrained(snap).to(device).eval()
            is_v14 = False
        else:
            model = V13Model.from_pretrained(snap).to(device).eval()
            is_v14 = False

    try:
        rp = representation_probe_validation(model, None if gdpa1_only else index, device, batch_size=32, gdpa1_only=gdpa1_only)
        zs_file = run_dir / f'zeroshot_step{step}.json'
        if zs_file.exists():
            zs = json.loads(zs_file.read_text())
        elif gdpa1_only or is_v14:
            zs = dict(flat={})
        else:
            zs = zeroshot_validation(model, device, rank=0, world=1, batch_size=64)
    finally:
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    val_loss, aa_acc, cdr_acc = None, None, None
    val_file = run_dir / f'validation_step{step}.json'
    if val_file.exists():
        all_m = json.loads(val_file.read_text()).get('all', {})
        val_loss = all_m.get('loss')
        aa_acc = all_m.get('receptor_aa_accuracy')
        cdr_acc = all_m.get('cdr_span_accuracy')
    else:
        elog = run_dir / 'eval_log.jsonl'
        if elog.exists():
            for ln in elog.read_text().splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if int(r.get('step', -1)) == step:
                    val_loss = r.get('val_loss')
                    aa_acc = r.get('val_acc')
                    break

    return dict(
        step=step,
        evaluated_utc=datetime.now(timezone.utc).isoformat(),
        val_loss=val_loss,
        aa_acc=aa_acc,
        cdr_acc=cdr_acc,
        metrics={**zs['flat'], **rp['flat']},
        gdpa1=rp['gdpa1'],
        ab_sab23h2=zs.get('ab_sab23h2'),
        tcr_cdr=zs.get('tcr_cdr'),
    )


def discover_checkpoints(run_dir: Path, every: int = 0) -> list[tuple[int, Path]]:
    """Find evaluable checkpoints; persistent auto_eval_snapshots/ (snapshot_ckpts_every_n.py) win over pruned ones."""
    found = {}
    for parent in (
        run_dir / 'auto_eval_snapshots',
        run_dir / 'checkpoints',
        run_dir / 'eval_s20000_vs_v12_82688' / 'snapshots',
    ):
        if not parent.exists():
            continue
        for d in parent.glob('checkpoint-*'):
            if not d.is_dir() or d.name.endswith('.tmp'):
                continue
            if not (d / 'model.safetensors').exists():
                continue
            try:
                step = int(d.name.split('-')[1])
            except (IndexError, ValueError):
                continue
            if every and step % every != 0:
                continue
            if step > 0 and step not in found:
                found[step] = d
    return sorted(found.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=int, default=60)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--gdpa1-only', action='store_true')
    parser.add_argument('--wandb', action='store_true', help='Also sync newly evaluated repr metrics to W&B')
    parser.add_argument('--title', type=str, default=None)
    parser.add_argument('--every', type=int, default=0, help='Only evaluate steps divisible by this (0 = all)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    index = None if args.gdpa1_only else json.loads(DATA_INDEX.read_text())
    history_path = args.run_dir / 'auto_eval_history.jsonl'
    board_path = args.run_dir / 'AUTO_EVAL_BOARD.md'
    title = args.title or ('V13 300M' if '300m' in args.run_dir.name.lower() else 'V13 77M')

    print(
        f'WATCH_START run_dir={args.run_dir} title={title} gdpa1_only={args.gdpa1_only} '
        f'device={device} poll={args.poll_seconds}s',
        flush=True,
    )
    while True:
        done = load_done_steps(history_path)
        for step, ckpt_dir in discover_checkpoints(args.run_dir, every=args.every):
            if step in done:
                continue
            try:
                print(f'EVAL_START step={step} path={ckpt_dir}', flush=True)
                row = eval_checkpoint(ckpt_dir, step, args.run_dir, index, device, gdpa1_only=args.gdpa1_only)
                with history_path.open('a') as handle:
                    handle.write(json.dumps(row) + '\n')
                done[step] = row
                write_board(board_path, done, title=title, gdpa1_only=args.gdpa1_only)
                if args.wandb:
                    try:
                        from scripts.research.sync_v13_v14_wandb import sync_run_dir
                        prefix = 'v14' if 'v14' in args.run_dir.name.lower() else 'v13'
                        sync_run_dir(args.run_dir, prefix=prefix)
                    except Exception as wexc:
                        print(f'WANDB_SYNC_WARN step={step}: {type(wexc).__name__}', flush=True)
                g = row.get('gdpa1') or {}
                if args.gdpa1_only:
                    print(
                        f"EVAL_DONE step={step} val={row['val_loss']} "
                        f"gdpa1_main4={g.get('main4_mean_spearman', 0):.4f} "
                        f"(HIC={g.get('HIC', 0):.4f} PR_CHO={g.get('PR_CHO', 0):.4f} "
                        f"AC-SINS={g.get('AC-SINS_pH7.4', 0):.4f} Tm2={g.get('Tm2', 0):.4f} Titer={g.get('Titer', 0):.4f})",
                        flush=True,
                    )
                else:
                    print(
                        f"EVAL_DONE step={step} val={row['val_loss']} "
                        f"gdpa1={row['metrics']['repr/ab_gdpa1_main4_spearman']:.4f} "
                        f"spec={row['metrics']['repr/ab_specificity_acc']*100:.2f}% "
                        f"tcr_probe={row['metrics']['repr/tcr_relation_probe_macro_auroc']:.4f}",
                        flush=True,
                    )
            except Exception as exc:
                print(f'EVAL_ERROR step={step}: {exc}', flush=True)
        if args.once:
            break
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
