"""Paper-protocol downstream evaluation suite for the 2026-12-01 V14.1 checkpoint wave:
  - V14.1 BERT 77M (single fixed snapshot): 10 repr + 6 NbBench + fixed-Ab CoV-UniBind
  - V14.1 Diffusion 77M (single fixed snapshot): 10 clean repr + 6 NbBench + fixed-Ab CoV-UniBind
  - V14.1 BERT 300M (single fixed snapshot): 10 repr + 6 NbBench + fixed-Ab CoV-UniBind

Covers antibody (specificity, GDPa1, m396 complex, CoV-UniBind complex), nanobody (NbBench 6 tasks
including Paratope / SARS-CoV-2 / hIL6 complex), and TCR-pMHC complex (t1-cdr3b, t1-others_cdr3b,
t1-cdr3ab, t1-others_longab, UpTCR, SCEPTR). Strictly one frozen checkpoint snapshot per model.

How to run:
  source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
  conda activate /project_c20250601/251105016/conda/envs/pllm
  USE_TF=0 /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/run_v14_1_paper_eval_20261201.py \
    prepare --use-latest
  USE_TF=0 /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/downstream/run_v14_1_paper_eval_20261201.py \
    smoke
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

from downstream import v13_v14_eval as adapter
from scripts.downstream import run_v13_v14_paper_eval as base
from scripts.downstream.run_v12_representation_suite import now, read, write

RUN_ROOT = ROOT / 'output/downstream_generation/v14_1_paper_eval_20261201'

DIFF_GAMMA2_ROLE = 'v14_1_diff_77m_from_diff49k_gamma2'
RUN_DIRS = {
    'v14_1_bert_77m': ROOT / 'output/bert_v14_1_77m_v11_gb1024_low_20261130',
    'v14_1_diff_77m': ROOT / 'output/diff_v14_1_77m_v11_gb1024_low_20261130',
    DIFF_GAMMA2_ROLE: ROOT / 'output/diff_v14_1_77m_from_diff49k_gamma2_v11_gb1024_low_20261204',
    'v14_1_bert_300m': ROOT / 'output/bert_v14_1_300m_v11_gb1024_low_20261130',
}

DEFAULT_SOURCES = {
    'v14_1_bert_77m': RUN_DIRS['v14_1_bert_77m'] / 'auto_eval_snapshots/checkpoint-25000',
    'v14_1_diff_77m': RUN_DIRS['v14_1_diff_77m'] / 'auto_eval_snapshots/checkpoint-13000',
    'v14_1_bert_300m': RUN_DIRS['v14_1_bert_300m'] / 'auto_eval_snapshots/checkpoint-4000',
}


def _latest_snapshot(run_dir: Path) -> Path:
    """Prefer latest persistent auto_eval_snapshots/ checkpoint; fall back to latest_checkpoint.json."""
    snap_root = run_dir / 'auto_eval_snapshots'
    if snap_root.is_dir():
        cands = []
        for d in snap_root.glob('checkpoint-*'):
            if d.is_dir() and not d.name.endswith('.tmp') and (d / 'model.safetensors').is_file() and (d / 'state.json').is_file():
                try:
                    cands.append((int(d.name.split('-')[1]), d))
                except (IndexError, ValueError):
                    pass
        if cands:
            return sorted(cands)[-1][1]
    meta = read(run_dir / 'latest_checkpoint.json')
    p = Path(meta['path'])
    assert p.is_dir(), f'Missing latest checkpoint: {p}'
    return p


def prepare(run_root: Path, use_latest: bool = False, sources: dict | None = None) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    srcs = sources or {
        key: (_latest_snapshot(RUN_DIRS[key]) if use_latest else default_ckpt)
        for key, default_ckpt in DEFAULT_SOURCES.items()
    }

    identities = {}
    for key, src in srcs.items():
        snap = base._copy_snapshot(src, run_root / 'checkpoints' / key)
        _, ident = adapter.load_any(snap, 'cpu')
        identities[key] = ident
        step = int(ident['step'])
        if key == 'v14_1_bert_77m':
            label = f'bert_v14_1_77m_{step}'
        elif key in ('v14_1_diff_77m', DIFF_GAMMA2_ROLE):
            label = f'{key}_{step}_clean'
        elif key == 'v14_1_bert_300m':
            label = f'bert_v14_1_300m_{step}'
        else:
            label = f'{key}_{step}'
        base._prepare_repr_dir(run_root / key / 'repr', snap, ident, label)
        base._prepare_nb_dir(run_root / key / 'nbbench', snap, ident)

    master = dict(
        frozen_utc=now(),
        models=identities,
        repr_tasks=list(base.REPR_TASKS),
        nb_tasks=list(base.NB_TASKS),
    )
    write(run_root / 'master_plan.json', master)
    print('PREPARED_V14_1_20261201', json.dumps({k: v['step'] for k, v in identities.items()}, indent=2), flush=True)


def run_smoke(run_root: Path) -> None:
    import torch
    results = {}
    for key in read(run_root / 'master_plan.json')['models']:
        results[key] = adapter.check_adapter(run_root / 'checkpoints' / key, 'cuda')
        print(f'SMOKE_{key.upper()}', json.dumps(results[key]), flush=True)
    torch.cuda.empty_cache()
    gate = dict(status='passed', checked_utc=now(), models=results)
    write(run_root / 'smoke_gate.json', gate)
    print('ALL_V14_1_20261201_SMOKE_PASSED', flush=True)


def run_worker(run_root: Path, role: str, *, resume_seeds=False) -> None:
    lock_dir = run_root / 'locks'
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f'{role}.lock'
    with lock_path.open('w') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if role in RUN_DIRS:
            base._run_repr_suite(run_root / role / 'repr')
            base._run_nbbench(run_root / role / 'nbbench', resume_seeds=resume_seeds)
        elif role == 'v14_1_bert_300m_repr':
            base._run_repr_suite(run_root / 'v14_1_bert_300m/repr')
        elif role == 'v14_1_bert_300m_nbbench':
            base._run_nbbench(run_root / 'v14_1_bert_300m/nbbench')
        else:
            raise ValueError(f'Unknown role: {role}')


def collect_fixed_ab(run_root: Path) -> None:
    master = read(run_root / 'master_plan.json')['models']
    res = {}
    labels = {'v14_1_bert_77m': 'Ours BERT V14.1 77M / {}',
              'v14_1_diff_77m': 'V14.1 Diffusion 77M / {} clean',
              DIFF_GAMMA2_ROLE: 'V14.1 Diffusion 77M from 49k, gamma 2 / {} clean',
              'v14_1_bert_300m': 'Ours BERT V14.1 300M / {}'}
    extra = {labels[key].format(ident['step']): run_root / key / 'repr/abag-ridge'
             for key, ident in master.items()}
    for label, abag_dir in extra.items():
        if (abag_dir / 'binding_pooled_oof.json').is_file() and (abag_dir / 'spr_pooled_oof.json').is_file():
            res[label] = adapter.compute_covunibind_fixed_ab(abag_dir)
    dest = run_root / 'covunibind_fixed_ab_v14_1.json'
    write(dest, dict(updated_utc=now(), count=len(res), models=res))
    print(f'FIXED_AB_V14_1_COLLECTED count={len(res)} -> {dest}', flush=True)


def reuse_local_probes(run: Path, role: str, step: int) -> None:
    """Reuse separately completed local probes with the same checkpoint, data and readout."""
    source = ROOT / 'output/diagnostics/v141_local_properties_20261202' / role / f'step-{step}'
    target = run / role / 'repr'
    if not (source / 'plan.json').exists():
        return
    src_plan, dst_plan = read(source / 'plan.json'), read(target / 'plan.json')
    fields = ('model_sha256', 'step', 'model', 'data_sha256', 'representation_mode')
    if any(src_plan[k] != dst_plan[k] for k in fields):
        return
    for task in ('gdp_a1', 'specificity'):
        dest = target / task
        receipt = source / task / 'completion.json'
        if dest.exists() or not receipt.is_file():
            continue
        result = read(receipt)
        if (result['status'] != 'success' or result['model_sha256'] != dst_plan['model_sha256']
                or result['plan_sha256'] != base.sha(source / 'plan.json')
                or not all(base.sha(source / p) == digest for p, digest in result['artifacts_sha256'].items())):
            continue
        temp = target / ('.reuse-' + task)
        if temp.exists():
            shutil.rmtree(temp)
        shutil.copytree(source / task, temp)
        result.update(plan_sha256=base.sha(target / 'plan.json'), reused_from=str(receipt))
        write(temp / 'completion.json', result)
        temp.rename(dest)


def evaluate_checkpoint(run: Path, role: str, *, reuse_probes: bool, resume_seeds: bool) -> None:
    ident = read(run / 'master_plan.json')['models'][role]
    gate = read(run / 'smoke_gate.json')['models'][role]
    assert gate['status'] == 'passed' and gate['model_sha256'] == ident['model_sha256']
    # Some benchmark drivers require a fresh directory for an interrupted task.
    repr_dir = run / role / 'repr'
    for task in base.REPR_TASKS:
        out = repr_dir / task
        if out.exists() and not (out / 'completion.json').exists():
            archive = run / 'interrupted' / now()
            archive.mkdir(parents=True)
            out.rename(archive / task)
    if reuse_probes:
        reuse_local_probes(run, role, ident['step'])
    run_worker(run, role, resume_seeds=resume_seeds)
    collect_fixed_ab(run)
    assert read(run / 'covunibind_fixed_ab_v14_1.json')['count'] == 1
    assert read(run / role / 'nbbench/FINAL_VERIFIED.json')['endpoints'] == 6
    assert all(read(repr_dir / task / 'completion.json')['model_sha256'] == ident['model_sha256']
               for task in base.REPR_TASKS)
    write(run / 'complete.json', dict(step=ident['step'], model_sha256=ident['model_sha256'],
                                          repr_tasks=10, nb_tasks=6, fixed_ab=True, completed_utc=now()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('prepare', 'smoke', 'worker', 'fixed-ab', 'qualify-one', 'evaluate-one'))
    ap.add_argument('--run', type=Path, default=RUN_ROOT)
    backend = ap.add_mutually_exclusive_group()
    backend.add_argument('--local', action='store_true')
    backend.add_argument('--cloud-trial', action='store_true')
    ap.add_argument('--use-latest', action='store_true')
    ap.add_argument('--source', type=Path)
    ap.add_argument(
        '--role',
        choices=(*RUN_DIRS, 'v14_1_bert_300m_repr', 'v14_1_bert_300m_nbbench'),
    )
    args = ap.parse_args()

    if args.action in ('qualify-one', 'evaluate-one'):
        if args.role not in RUN_DIRS:
            ap.error('Single-checkpoint actions require a model role')
        if args.action == 'qualify-one':
            if not args.source:
                ap.error('--source is required for qualification')
            if not (args.run / 'master_plan.json').exists():
                prepare(args.run, sources={args.role: args.source})
            run_smoke(args.run)
        else:
            if (args.run.parent.parent / 'local_only').exists() and not (args.local or args.cloud_trial):
                sys.exit('This checkpoint queue now runs on the local GPU')
            if args.cloud_trial:
                trial = read(args.run / 'single_gpu_trial' / 'scope.json')
                if trial['run'] != str(args.run.resolve()) or trial['role'] != args.role:
                    ap.error('This run has no matching single-GPU trial')
                if (args.run / 'local_takeover.json').is_file():
                    print('Checkpoint assigned to the local worker', flush=True)
                    return
            with (args.run / 'evaluation.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    sys.exit('Another worker is evaluating this checkpoint')
                if (args.run / 'complete.json').exists():
                    return
                if args.cloud_trial:
                    if (args.run / 'local_takeover.json').is_file():
                        return
                    if not (args.run / 'master_plan.json').exists():
                        prepare(args.run, sources={args.role: args.run / 'checkpoints' / args.role})
                    if not (args.run / 'smoke_gate.json').exists():
                        run_smoke(args.run)
                    gate = read(args.run / 'smoke_gate.json')['models'][args.role]
                    assert gate['status'] == 'passed' and gate['step'] == trial['step'] and gate['model_sha256'] == trial['sha256']
                    if trial.get('workload') == 'nbbench':
                        base._run_nbbench(args.run / args.role / 'nbbench', resume_seeds=True)
                        return
                evaluate_checkpoint(args.run, args.role, reuse_probes=args.local or args.cloud_trial,
                                    resume_seeds=args.local or args.cloud_trial)
    elif args.action == 'prepare':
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
