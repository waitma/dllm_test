"""Run with pllm Python and --watch. Score all saved V14.1/V14.2 checkpoints locally on GDPa1 (retaining Top-3 weights + full history for V14.2)."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from functools import lru_cache
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import watch_v14_1_full_eval as full

OUT = ROOT / 'output/downstream_generation/v14_1_gdpa1_20261204'
PRIORITY = OUT / 'backlog'
PROBES = ROOT / 'output/diagnostics/v141_local_properties_20261202'
PAPER = [full.OUT.parent / name for name in ('v14_1_paper_eval_20261201', 'v14_1_paper_eval_20261201_latest')]
BRANCH = 'v14_1_diff_77m_from_bert62k'
RUNS = {BRANCH: 'diff_v14_1_77m_from_bert62k_v11_gb1024_low_20261202',
        'v14_1_diff_77m_from_diff49k_gamma2': 'diff_v14_1_77m_from_diff49k_gamma2_v11_gb1024_low_20261204',
        'v14_1_bert_77m_epoch': 'bert_v14_1_77m_v11_epoch_low_20261205',
        'v14_1_diff_77m_uniform_gamma2': 'diff_v14_1_77m_v11_uniform_gamma2_low_20261205',
        'v14_2_bert_77m': 'bert_v14_2_77m_v11_gb1024_low_20261209',
        'v14_2_diff_77m': 'diff_v14_2_77m_v11_gb1024_low_20261209',
        **{role: pair[0] for role, pair in full.RUNS.items()}}
TOP_K_RETENTION = {
    'v14_2_bert_77m': 3,
    'v14_2_diff_77m': 3,
}
PROPERTIES = ('AC-SINS_pH7.4', 'HIC', 'PR_CHO', 'Titer')
read = full.read


@lru_cache(maxsize=8192)
def digest_version(path, ino, size, mtime):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
        return h.hexdigest()


def digest(path):
    s = path.stat()
    return digest_version(path, s.st_ino, s.st_size, s.st_mtime_ns)


def freeze_live(role, source):
    dest = OUT / 'snapshots' / role / source.name
    if dest.exists():
        return dest
    temp = dest.with_suffix('.partial')
    temp.mkdir(parents=True, exist_ok=True)
    try:
        for name in full.FILES:
            if not (temp/name).exists():
                os.link(source/name, temp/name)
        assert read(temp/'state.json')['step'] == int(source.name.split('-')[1])
        temp.rename(dest)
    except (FileNotFoundError, json.JSONDecodeError):
        shutil.rmtree(temp, ignore_errors=True)
        return None
    return dest


def inventory():
    snapshots = {}
    receipts = {}
    for role, train in RUNS.items():
        sources = {}
        historical_done = set()
        if role in TOP_K_RETENTION and (PROBES/role).is_dir():
            for probe_dir in (PROBES/role).glob('step-*'):
                if probe_dir.name[5:].isdigit():
                    s = int(probe_dir.name[5:])
                    if verified(probe_dir, s, ckpt=None):
                        historical_done.add(s)
        for wave in PAPER:
            ckpt = wave / 'checkpoints' / role
            if (ckpt/'state.json').is_file():
                step = read(ckpt/'state.json')['step']
                sources[step] = ckpt
                receipts.setdefault((role, step), []).append(wave/role/'repr')
        for pattern in (OUT/'snapshots'/role, ROOT/'output'/train/'auto_eval_snapshots'):
            for ckpt in pattern.glob('checkpoint-*'):
                if ckpt.name[11:].isdigit() and all((ckpt/f).is_file() for f in full.FILES):
                    sources[int(ckpt.name[11:])] = ckpt
        for run in (full.OUT/role).glob('step-*'):
            ckpt = run/'checkpoints'/role
            if all((ckpt/f).is_file() for f in full.FILES):
                sources[int(run.name[5:])] = ckpt
        done_dir = ROOT/'output'/train/'auto_eval_snapshots'/'.done'
        for ckpt in (ROOT/'output'/train/'checkpoints').glob('checkpoint-*'):
            if ckpt.name[11:].isdigit():
                s = int(ckpt.name[11:])
                if s in sources:
                    continue
                if role in TOP_K_RETENTION and (s in historical_done or (done_dir/ckpt.name).exists()):
                    continue
                # The trainer publishes the checkpoint directory before finishing its writes.
                if all((ckpt/f).is_file() and (ckpt/f).stat().st_size for f in full.FILES):
                    saved = freeze_live(role, ckpt)
                    if saved:
                        sources[s] = saved
        for step, ckpt in sources.items():
            key = (role, step)
            snapshots[key] = ckpt
            receipts[key] = [full.OUT/role/f'step-{step}'/role/'repr', PROBES/role/f'step-{step}',
                             *receipts.get(key, ())]
        for step in historical_done:
            key = (role, step)
            if key not in receipts:
                receipts[key] = [full.OUT/role/f'step-{step}'/role/'repr', PROBES/role/f'step-{step}']
    return snapshots, receipts


def verified(rep, step, ckpt=None):
    comp = rep/'gdp_a1/completion.json'
    if not comp.is_file() or not (rep/'plan.json').is_file():
        return None
    row, plan = read(comp), read(rep/'plan.json')
    if not (row.get('status') == 'success' and row['task'] == 'gdp_a1'
            and row['step'] == plan['step'] == step and row['plan_sha256'] == digest(rep/'plan.json')
            and row['model_sha256'] == plan['model_sha256']
            and (ckpt is None or row['model_sha256'] == digest(ckpt/'model.safetensors'))
            and 'gdp_a1/metrics.json' in row['artifacts_sha256']
            and all((rep/p).is_file() and digest(rep/p) == h for p,h in row['artifacts_sha256'].items())):
        return None
    path = rep/'gdp_a1/metrics.json'
    metrics = read(path)
    assert metrics['protocol'] == 'native_ab_gdp_reference_only_v2'
    assert metrics['feature_manifest']['model_sha256'] == row['model_sha256']
    scores = {key: metrics['properties'][key]['legacy_reference']['cv_mean_spearman'] for key in PROPERTIES}
    assert all(map(math.isfinite, scores.values()))
    manifest = read(rep/'gdp_a1/run_manifest.json')
    data = ROOT/'data/downstream/dev/GDPa1_v1.2_20250814.csv'
    assert plan['data_sha256'][str(data)] == digest(data)
    assert metrics['run_manifest_sha256'] == digest(rep/'gdp_a1/run_manifest.json')
    assert manifest['task'] == 'gdp_a1' and plan['representation_mode'] == 'clean'
    return dict(**scores, mean4=statistics.mean(scores.values()),
                Tm2=metrics['properties']['Tm2']['legacy_reference']['cv_mean_spearman'], metrics=str(path))


def evaluate(role, step, checkpoint):
    from scripts.downstream import run_v13_v14_paper_eval as base
    rep = PROBES/role/f'step-{step}'
    rep.mkdir(parents=True, exist_ok=True)
    if verified(rep, step, checkpoint):
        return
    if not (rep/'plan.json').exists():
        if role.startswith('v14_2_'):
            version = 'V14_2_DIFF' if 'diff' in role else 'V14_2_BERT'
            label = (f'bert_v14_2_{role.removeprefix("v14_2_bert_")}_{step}' if role.startswith('v14_2_bert_')
                     else f'{role}_{step}_clean')
        else:
            version = 'V14_1_DIFF' if 'diff' in role else 'V14_1_BERT'
            label = (f'bert_v14_1_{role.removeprefix("v14_1_bert_")}_{step}' if role.startswith('v14_1_bert_')
                     else f'{role}_{step}_clean')
        ident = dict(step=step, architecture_version=version, model_sha256=digest(checkpoint/'model.safetensors'))
        plan = base._prepare_repr_dir(rep, checkpoint, ident, label)
        plan['tasks'] = ['gdp_a1']
        base.write(rep/'plan.json', plan)
    plan = read(rep/'plan.json')
    assert plan['step'] == step and plan['model_sha256'] == digest(checkpoint/'model.safetensors')
    if (rep/'gdp_a1').exists():
        (rep/'gdp_a1').rename(rep/f'interrupted_gdp_a1_{time.time_ns()}')
    base._run_repr_suite(rep, tasks=('gdp_a1',))
    assert verified(rep, step, checkpoint)


def ensure_canonical_snapshot(role, step, expected_sha256=None):
    train_dir = ROOT / 'output' / RUNS[role]
    dst_root = train_dir / 'auto_eval_snapshots'
    canonical = dst_root / f'checkpoint-{step}'
    if canonical.is_dir() and all((canonical / f).is_file() for f in full.FILES):
        if expected_sha256 is None or digest(canonical / 'model.safetensors') == expected_sha256:
            return canonical
    for cand in (OUT / 'snapshots' / role / f'checkpoint-{step}', train_dir / 'checkpoints' / f'checkpoint-{step}'):
        if cand.is_dir() and all((cand / f).is_file() for f in full.FILES):
            if expected_sha256 is not None and digest(cand / 'model.safetensors') != expected_sha256:
                continue
            dst_root.mkdir(parents=True, exist_ok=True)
            tmp = dst_root / f'checkpoint-{step}.keep.tmp'
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True, exist_ok=True)
            try:
                for f in full.FILES:
                    shutil.copy2(cand / f, tmp / f)
                    if (tmp / f).stat().st_size != (cand / f).stat().st_size:
                        raise RuntimeError(f'size mismatch copying {f}')
                if expected_sha256 is not None and digest(tmp / 'model.safetensors') != expected_sha256:
                    raise RuntimeError('sha256 mismatch after copying canonical snapshot')
                shutil.rmtree(canonical, ignore_errors=True)
                tmp.replace(canonical)
                return canonical
            except Exception:
                shutil.rmtree(tmp, ignore_errors=True)
    return canonical if canonical.is_dir() else None


def prune_top_k_snapshots(rows, snapshots):
    summary = {}
    fields = ('role', 'step', *PROPERTIES, 'mean4', 'Tm2', 'metrics')
    for role, k in TOP_K_RETENTION.items():
        train_dir = ROOT / 'output' / RUNS[role]
        dst_root = train_dir / 'auto_eval_snapshots'
        done_dir = dst_root / '.done'
        done_dir.mkdir(parents=True, exist_ok=True)

        role_rows = [(step, val) for (r, step), val in rows.items() if r == role]
        hist_tmp = train_dir / 'gdpa1_history.csv.tmp'
        with hist_tmp.open('w') as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for step, val in sorted(role_rows, key=lambda item: item[0]):
                writer.writerow(dict(role=role, step=step, **val))
        hist_tmp.replace(train_dir / 'gdpa1_history.csv')

        if not role_rows:
            continue

        ranked = sorted(role_rows, key=lambda item: (item[1]['mean4'], item[0]), reverse=True)
        top_items = ranked[:k]
        keep_steps = {step for step, _ in top_items}

        top_entries = []
        all_top_verified = True
        for rank_idx, (step, val) in enumerate(top_items, start=1):
            metrics_path = Path(val['metrics'])
            expected_sha = None
            if metrics_path.is_file():
                expected_sha = read(metrics_path).get('feature_manifest', {}).get('model_sha256')
            canonical = ensure_canonical_snapshot(role, step, expected_sha)
            if canonical is not None and canonical.is_dir():
                snapshots[(role, step)] = canonical
                dup = OUT / 'snapshots' / role / f'checkpoint-{step}'
                if dup.exists():
                    shutil.rmtree(dup, ignore_errors=True)
            else:
                all_top_verified = False
            (done_dir / f'checkpoint-{step}').touch()
            top_entries.append(dict(
                rank=rank_idx,
                step=step,
                mean4=round(val['mean4'], 6),
                scores={p: round(val[p], 6) for p in PROPERTIES},
                Tm2=round(val['Tm2'], 6),
                checkpoint_path=str(canonical) if canonical is not None else None,
                checkpoint_present=bool(canonical is not None and canonical.is_dir()),
                model_sha256=expected_sha,
                metrics_path=val['metrics'],
            ))

        pruned_steps = []
        for step, _ in role_rows:
            (done_dir / f'checkpoint-{step}').touch()
            if step in keep_steps or not all_top_verified:
                continue
            removed_any = False
            for target in (
                dst_root / f'checkpoint-{step}',
                OUT / 'snapshots' / role / f'checkpoint-{step}',
            ):
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                    removed_any = True
            snapshots.pop((role, step), None)
            if removed_any:
                pruned_steps.append(step)
        if pruned_steps:
            print(full.now(), 'PRUNED_NON_TOP3', role, f'count={len(pruned_steps)}', f'kept={sorted(keep_steps)}', flush=True)

        manifest = dict(
            utc=full.now(),
            role=role,
            run_dir=str(train_dir),
            retention_policy=f'top_{k}_by_gdpa1_mean4',
            total_scored_steps=len(role_rows),
            history_csv=str(train_dir / 'gdpa1_history.csv'),
            global_results_csv=str(OUT / 'results.csv'),
            top_checkpoints=top_entries,
        )
        full.write(train_dir / 'TOP3_GDPA1_CHECKPOINTS.json', manifest)
        summary[role] = manifest
    if summary:
        full.write(OUT / 'top3_v14_2_checkpoints.json', dict(utc=full.now(), roles=summary))
    return summary


def publish(rows, snapshots, active=None):
    fields = ('role','step',*PROPERTIES,'mean4','Tm2','metrics')
    temp = OUT/'results.csv.tmp'
    with temp.open('w') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for (role,step), values in sorted(rows.items()):
            writer.writerow(dict(role=role, step=step, **values))
    temp.replace(OUT/'results.csv')
    all_keys = set(rows) | set(snapshots)
    counts = {
        role: dict(
            done=sum(k[0] == role for k in rows),
            total=sum(k[0] == role for k in all_keys),
            retained_ckpts=sum(k[0] == role for k in snapshots if snapshots[k].is_dir()),
        )
        for role in RUNS
    }
    full.write(OUT/'status.json', dict(utc=full.now(), counts=counts, active=active, pid=os.getpid()))


def score_one(key, ckpt, candidates):
    role, step = key
    for rep in candidates:
        result = verified(rep, step, ckpt)
        if result:
            return result
    folder = PROBES/role/f'step-{step}'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'gdpa1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not verified(folder, step, ckpt):
            with (folder/'gdpa1_worker.log').open('a') as log:
                process = subprocess.run([str(full.EVAL_PY), '-Bu', __file__, '--score', role, str(step), str(ckpt)],
                                         env=os.environ | full.WORK_ENV, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if process.returncode:
                return None
        return verified(folder, step, ckpt)


def watch():
    retry_after = {}
    while True:
        snapshots, options = inventory()
        rows = {}
        for key, candidates in options.items():
            ckpt = snapshots.get(key)
            if ckpt is None and key[0] not in TOP_K_RETENTION:
                continue
            for rep in candidates:
                result = verified(rep, key[1], ckpt)
                if result:
                    rows[key] = result
                    break
        prune_top_k_snapshots(rows, snapshots)
        todo = {role: sorted((k for k in snapshots if k[0] == role and k not in rows), reverse=True) for role in RUNS}
        pending_count = sum(len(v) for v in todo.values())
        if pending_count == 0:
            PRIORITY.unlink(missing_ok=True)
        else:
            PRIORITY.touch()
        publish(rows, snapshots)
        if pending_count == 0:
            time.sleep(30)
            continue
        ordered = [key for group in zip_longest(*todo.values()) for key in group
                   if key and time.monotonic() >= retry_after.get(key, 0)]
        if not ordered:
            time.sleep(30)
            continue
        # Single worker avoids multi-process contention on the local A100.
        batch = ordered[:2]
        with ThreadPoolExecutor(max_workers=1) as pool:
            futures = {pool.submit(score_one, key, snapshots[key], options[key]): key for key in batch}
            publish(rows, snapshots, active=batch)
            for future in as_completed(futures):
                key = futures[future]
                result = future.result()
                if result:
                    rows[key] = result
                    print(full.now(), 'DONE', *key, result['mean4'], flush=True)
                    prune_top_k_snapshots(rows, snapshots)
                else:
                    retry_after[key] = time.monotonic()+300
                    print(full.now(), 'RETRY', *key, flush=True)
                publish(rows, snapshots, active=[k for f,k in futures.items() if not f.done()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--watch', action='store_true')
    action.add_argument('--score', nargs=3, metavar=('ROLE','STEP','CHECKPOINT'))
    args = parser.parse_args()
    if args.score:
        role, step, path = args.score
        evaluate(role, int(step), Path(path))
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        with (OUT/'watch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while True:
                try:
                    watch()
                except Exception:
                    traceback.print_exc()
                    time.sleep(15)
