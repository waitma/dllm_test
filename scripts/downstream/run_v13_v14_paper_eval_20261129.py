"""Paper-protocol evaluation suite for the 2026-11-29 checkpoint wave:
  - V14 BERT 77M (single fixed checkpoint): 10 repr + 6 NbBench + fixed-Ab
  - V14 77M Diffusion (single fixed checkpoint): 10 repr + 6 NbBench + fixed-Ab + all 7 Gen tasks (native <tcr> <cdr3>)
  - V13 300M (single fixed checkpoint): 10 repr + 6 NbBench + fixed-Ab
  - V13 77M V12-LR (single fixed checkpoint): 10 repr + 6 NbBench + fixed-Ab

Strictly one frozen checkpoint snapshot per model (zero cross-checkpoint metric cherry-picking).
Skips AbBiBench per user instruction.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

from downstream import v13_v14_eval as adapter
from scripts.downstream import run_v13_v14_paper_eval as base
from scripts.downstream import run_v14_native_tcr_gen as native_tcr
from scripts.downstream.run_v12_representation_suite import now, read, sha, write

RUN_ROOT = ROOT / 'output/downstream_generation/v13_v14_paper_eval_20261129'

DEFAULT_SOURCES = {
    'v14_bert_77m': ROOT / 'output/bert_v14_77m_v10_bal_16gpu_gb1024_v12lr_std_20261128/checkpoints/checkpoint-40000',
    'v14_diff_77m': ROOT / 'output/diff_v14_77m_v10_bal_8gpu_gb512_low_20261127/checkpoints/checkpoint-78000',
    'v13_300m': ROOT / 'output/bert_v13_300m_data_v10_8gpu_gb1024_20261126/checkpoints/checkpoint-26500',
    'v13_77m_v12lr': ROOT / 'output/bert_v13_77m_v12lr_v10_8gpu_gb512_low_20261127/checkpoints/checkpoint-111000',
}

# V14 Diffusion non-TCR generation tasks (TCR uses native compact <cdr3> protocol)
V14_NON_TCR_GEN_TASKS = ('kong', 'sab23', 'chimera-imgt', 'pairing', 'pairing_p3')


def _latest_ckpt(run_dir: Path) -> Path:
    meta = read(run_dir / 'latest_checkpoint.json')
    p = Path(meta['path'])
    assert p.is_dir(), f'Missing latest checkpoint: {p}'
    return p


def prepare(run_root: Path, use_latest: bool = False) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    srcs = {}
    for key, default_ckpt in DEFAULT_SOURCES.items():
        srcs[key] = _latest_ckpt(default_ckpt.parent.parent) if use_latest else default_ckpt

    identities = {}
    for key, src in srcs.items():
        snap = base._copy_snapshot(src, run_root / 'checkpoints' / key)
        _, ident = adapter.load_any(snap, 'cpu')
        identities[key] = ident
        step = int(ident['step'])
        if key == 'v14_bert_77m':
            label = f'bert_v14_77m_{step}'
        elif key == 'v14_diff_77m':
            label = f'v14_diff_77m_{step}_clean'
        elif key == 'v13_300m':
            label = f'bert_v13_300m_{step}'
        elif key == 'v13_77m_v12lr':
            label = f'bert_v13_77m_v12lr_{step}'
        else:
            label = f'{key}_{step}'
        base._prepare_repr_dir(run_root / key / 'repr', snap, ident, label)
        base._prepare_nb_dir(run_root / key / 'nbbench', snap, ident)

    # Prepare V14 Diffusion generation plan (5 non-TCR tasks via base runner + native <cdr3> TCR)
    v14_snap = run_root / 'checkpoints/v14_diff_77m'
    v14_id = identities['v14_diff_77m']
    best = read(base.BEST_GEN_SETTINGS)['settings']
    gen_configs = {
        t: dict(best[t]['primary']['configuration'], checkpoint=v14_id['step'])
        for t in ('kong', 'sab23', 'chimera-imgt', 'pairing')
    }
    gen_configs['pairing_p3'] = dict(
        checkpoint=v14_id['step'], steps=32, temperature=0.1, cfg=1.5,
        continuous=True, estimator='weighted', prefix=3,
    )
    gen_dir = run_root / 'v14_diff_77m/gen'
    gen_dir.mkdir(parents=True, exist_ok=True)
    write(gen_dir / 'plan.json', dict(
        frozen_utc=now(),
        identity=v14_id,
        checkpoint=str(v14_snap),
        tasks=list(V14_NON_TCR_GEN_TASKS),
        configs=gen_configs,
        best_settings_sha256=sha(base.BEST_GEN_SETTINGS),
    ))

    master = dict(
        frozen_utc=now(),
        models=identities,
        repr_tasks=list(base.REPR_TASKS),
        nb_tasks=list(base.NB_TASKS),
        v14_gen_tasks=list(V14_NON_TCR_GEN_TASKS) + ['tcr-native-benchmark14', 'tcr-native-held20'],
    )
    write(run_root / 'master_plan.json', master)
    print('PREPARED_20261129', json.dumps({k: v['step'] for k, v in identities.items()}, indent=2), flush=True)


def run_smoke(run_root: Path) -> None:
    import torch
    results = {}
    for key in ('v14_bert_77m', 'v14_diff_77m', 'v13_300m', 'v13_77m_v12lr'):
        results[key] = adapter.check_adapter(run_root / 'checkpoints' / key, 'cuda')
        print(f'SMOKE_{key.upper()}', json.dumps(results[key]), flush=True)
    torch.cuda.empty_cache()
    gate = dict(status='passed', checked_utc=now(), models=results)
    write(run_root / 'smoke_gate.json', gate)
    print('ALL_20261129_SMOKE_PASSED', flush=True)


def run_v14_gen_all(run_root: Path) -> None:
    # 1. Run the 5 non-TCR generation tasks via base._run_v14_gen
    orig_tasks = base.GEN_TASKS
    try:
        base.GEN_TASKS = V14_NON_TCR_GEN_TASKS
        base._run_v14_gen(run_root / 'v14_diff_77m/gen')
    finally:
        base.GEN_TASKS = orig_tasks

    # 2. Run native compact <tcr> <cdr3> generation (16s off, exact protocol as 38k/56k)
    v14_snap = run_root / 'checkpoints/v14_diff_77m'
    tcr_out = run_root / 'v14_diff_77m/gen_tcr_native_cdr3'
    v14_v = tcr_out / 'best/tcr-benchmark14/VERIFIED.json'
    v20_v = tcr_out / 'best/tcr-held20/VERIFIED.json'
    if v14_v.is_file() and v20_v.is_file() and read(v14_v).get('status') == 'passed' and read(v20_v).get('status') == 'passed':
        print('SKIP_NATIVE_TCR_GEN (already verified)', flush=True)
    else:
        configs = [dict(steps=16, temperature=0.1, continuous=False)]
        native_tcr.evaluate_checkpoint(v14_snap, tcr_out, configs, run_held20_for_best=True)
        print('DONE_NATIVE_TCR_GEN', flush=True)


def run_worker(run_root: Path, role: str) -> None:
    lock_dir = run_root / 'locks'
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f'{role}.lock'
    with lock_path.open('w') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if role in ('v14_bert_77m', 'v14_diff_77m', 'v13_300m', 'v13_77m_v12lr'):
            base._run_repr_suite(run_root / role / 'repr')
            base._run_nbbench(run_root / role / 'nbbench')
        elif role == 'v14_gen':
            run_v14_gen_all(run_root)
        else:
            raise ValueError(f'Unknown role: {role}')


def collect_fixed_ab(run_root: Path) -> None:
    # First collect all historical + 20261128 runs, then add 20261129 models
    prev_root = ROOT / 'output/downstream_generation/v13_v14_paper_eval_20261128'
    res = base.collect_covunibind_fixed_ab(prev_root)
    master = read(run_root / 'master_plan.json')['models']
    extra = {
        f"Ours BERT V14 77M / {master['v14_bert_77m']['step']}": run_root / 'v14_bert_77m/repr/abag-ridge',
        f"V14 Diffusion {int(master['v14_diff_77m']['step']) // 1000}k / clean": run_root / 'v14_diff_77m/repr/abag-ridge',
        f"Ours BERT V13 300M / {master['v13_300m']['step']}": run_root / 'v13_300m/repr/abag-ridge',
        f"Ours BERT V13 77M V12-LR / {master['v13_77m_v12lr']['step']}": run_root / 'v13_77m_v12lr/repr/abag-ridge',
    }
    for label, abag_dir in extra.items():
        if (abag_dir / 'binding_pooled_oof.json').is_file() and (abag_dir / 'spr_pooled_oof.json').is_file():
            res[label] = adapter.compute_covunibind_fixed_ab(abag_dir)
    dest = run_root / 'covunibind_fixed_ab_all.json'
    write(dest, dict(updated_utc=now(), count=len(res), models=res))
    # Also update the canonical 20261128 location read by apply_covunibind_fixed_ab
    write(prev_root / 'covunibind_fixed_ab_all.json', dict(updated_utc=now(), count=len(res), models=res))
    print(f'FIXED_AB_20261129_COLLECTED count={len(res)} -> {dest}', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('prepare', 'smoke', 'worker', 'fixed-ab'))
    ap.add_argument('--run', type=Path, default=RUN_ROOT)
    ap.add_argument('--use-latest', action='store_true')
    ap.add_argument('--role', choices=('v14_bert_77m', 'v14_diff_77m', 'v13_300m', 'v13_77m_v12lr', 'v14_gen'))
    args = ap.parse_args()

    if args.action == 'prepare':
        prepare(args.run, use_latest=args.use_latest)
    elif args.action == 'smoke':
        run_smoke(args.run)
    elif args.action == 'worker':
        if not args.role:
            ap.error('--role is required for worker')
        run_worker(args.run, args.role)
    elif args.action == 'fixed-ab':
        collect_fixed_ab(args.run)


if __name__ == '__main__':
    main()
