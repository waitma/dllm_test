"""Run only the prepared V9 frozen representation tasks on four GPUs.

Activate pllm/protenix_abtcr; bash RUN/entrypoint.sh [--verify-only|--cpu-check].
Each GPU consumes independent tasks; no distributed training or generation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from downstream.v9_bert_eval import load, V9Backbone, check, sha, INFERENCE_FILES

CORE_TASKS = ('specificity', 'gdp_a1', 'm396', 't1-cdr3b', 't1-others_cdr3b',
              't1-cdr3ab', 't1-others_longab', 'uptcr')
TASKS = (*CORE_TASKS, 'tcrvalid-paper', 'sceptr-paper', 'abag-ridge')


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def invoke(mod, *args):
    old = sys.argv
    try:
        sys.argv = [mod.__file__, *map(str, args)]
        mod.main()
    finally:
        sys.argv = old


def assets(run):
    plan = read(run / 'plan.json')
    if (set(plan['tasks']) != set(TASKS) or len(plan['tasks']) != len(TASKS)
            or plan['generation_enabled'] is not False or plan['gpu_workers'] != 4):
        raise ValueError('Invalid representation-only task registry')
    for section in ('code_sha256', 'data_sha256'):
        for path, digest in plan[section].items():
            if sha(path) != digest:
                raise ValueError('Frozen evaluation asset changed: ' + path)
    receipt = read(run / 'checkpoint/checkpoint_receipt.json')
    if (receipt['status'] != 'complete' or receipt['step'] != plan['step']
            or receipt['world_size'] != 8 or len(receipt['rank_parameter_sha256']) != 8
            or len(set(receipt['rank_parameter_sha256'])) != 1):
        raise ValueError('Incomplete eight-rank training checkpoint')
    for name in INFERENCE_FILES:
        if sha(run / 'checkpoint' / name) != receipt['files'][name]:
            raise ValueError('Changed inference snapshot: ' + name)
    if receipt['files']['model.safetensors'] != plan['model_sha256']:
        raise ValueError('Wrong model weights')
    return plan


def report(run):
    with (run / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(run / 'plan.json')
        states = {}
        for task in plan['tasks']:
            path = run / task / 'dispatch_status.json'
            states[task] = read(path) if path.exists() else dict(status='pending')
        result = dict(updated_utc=now(), step=plan['step'], model=plan['model'],
                      counts=dict(Counter(s['status'] for s in states.values())), tasks=states)
        write(run / 'summary.json', result)
        return result


def core(run, task, model, identity):
    plan = read(run / 'plan.json')
    from downstream import v5_native_eval as native
    native.load = lambda *a, **kw: (model, identity)
    native.NativeBackbone = V9Backbone
    from scripts.downstream import report_v5_suite, run_v5_suite_task as runner
    report_v5_suite.update = report
    old_install, old_probes = runner.install, runner.probes

    def install(backbone):
        binding = old_install(backbone)
        binding.OURS_METHOD = plan['model'] + ' frozen observed-mean + MLP'
        return binding

    def probes(name, checkpoint, out, backbone):
        old_probes(name, checkpoint, out, backbone)
        manifest = read(out / 'run_manifest.json')
        manifest['model'] = plan['model']
        write(out / 'run_manifest.json', manifest)
        metrics = read(out / 'metrics.json')
        metrics.update(model=plan['model'], run_manifest_sha256=sha(out / 'run_manifest.json'))
        write(out / 'metrics.json', metrics)

    runner.install, runner.probes = install, probes
    invoke(runner, '--run', run, '--task', task)


def paper(run, task, model, identity):
    import numpy as np
    import pandas as pd
    from scripts.downstream import extract_tcr_paper_features as extractor
    from scripts.downstream import run_tcr_paper_scores as scorer
    from downstream.grammar.tcr_features import TCRRepresentationProtocol
    name = 'sceptr' if task == 'sceptr-paper' else 'tcrvalid'
    method = read(run / 'plan.json')['paper_method']
    base = run / 'paper'
    frame = pd.read_csv(base / 'data' / name / 'inputs.csv').fillna('')
    backbone = V9Backbone(model, identity, batch_size=32)
    protocols = {n: TCRRepresentationProtocol(input_mode=n) for n in ('cdr3b', 'cdr3ab')}
    gate = extractor.check_ours(backbone, protocols, frame)
    out = base / 'features' / method / name
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'cuda_checks.json', gate)
    input_sha = sha(base / 'data' / name / 'inputs.csv')
    vectors = np.lib.format.open_memmap(out / 'vectors.npy', mode='w+', dtype=np.float32,
                                       shape=(len(frame), backbone.dim))
    for left in range(0, len(frame), 2048):
        chunk = frame.iloc[left:left + 2048]
        values = backbone.vectors([extractor.record_from_cdrs(row, protocols)
                                   for row in chunk.to_dict('records')])
        if values.shape != (len(chunk), backbone.dim) or not np.isfinite(values).all():
            raise ValueError('Invalid paper-protocol feature batch')
        vectors[left:left + len(chunk)] = values
        vectors.flush()
        write(run / task / 'progress.json', dict(rows_done=left + len(chunk), total=len(frame)))
    del vectors
    write(out / 'manifest.json', dict(model=method, task=name, input_sha256=input_sha,
          rows=len(frame), dim=backbone.dim, checkpoint_identity=identity,
          vectors_sha256=sha(out / 'vectors.npy')))
    invoke(scorer, '--run', base, '--task', name, '--method', method)
    target = base / 'results' / method / name
    metrics = read(target / ('metrics.json' if name == 'sceptr' else 'manifest.json'))
    if name == 'tcrvalid' and metrics.get('splits_complete') != 102:
        raise ValueError('Incomplete TCR-VALID splits')
    write(run / task / 'metrics.json', metrics)
    write(run / task / 'result_location.json', dict(path=str(target)))


def abag(run, task, model, identity):
    import numpy as np
    import torch
    from downstream.benchmark.ab_antigen import pooled_ridge_cv as pooled, ridge_cv as lineage
    from downstream.benchmark.ab_antigen.sequence_data import DATA
    from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
    backbone = V9Backbone(model, identity)
    datasets = {name: lineage.read_rows(DATA / (name + '.jsonl')) for name in ('binding', 'spr')}
    folds = pooled.make_folds(datasets, 42)
    cache = {}
    keys = sorted({tuple(row[k] for k in ('antigen', 'heavy', 'light'))
                   for rows in datasets.values() for row in rows})
    for index, key in enumerate(keys):
        ag, heavy, light = key
        record = BioSeqRecord([BioSeqChain(ag, 'antigen'), BioSeqChain(heavy, 'antibody_heavy'),
                              BioSeqChain(light, 'antibody_light')],
                             task_type='antibody_antigen', source='native_ab_ag')
        batch = backbone.collator([record])
        observed = batch['residue_mask'].bool()
        receptor = observed & batch['target_slot_mask'].bool()
        pos = receptor[0].nonzero().flatten()
        if len(pos) != len(heavy) + len(light) or int((observed & ~batch['target_slot_mask'].bool()).sum()) != len(ag):
            raise ValueError('Truncated AB–Ag input')
        masks = [observed & ~batch['target_slot_mask'].bool()]
        for indices in (pos[:len(heavy)], pos[len(heavy):]):
            mask = torch.zeros_like(observed)
            mask[0, indices] = True
            masks.append(mask)
        batch = {k: v.to(backbone.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        hidden, _ = backbone._final_hidden(batch)
        cache[key] = torch.cat([hidden.float()[mask.to(backbone.device)].mean(0)
                                for mask in masks]).cpu().numpy()
        if index % 50 == 0:
            write(run / task / 'progress.json', dict(rows_done=index + 1, total=len(keys)))
    results = {}
    for name, rows in datasets.items():
        x = np.stack([cache[tuple(row[k] for k in ('antigen', 'heavy', 'light'))] for row in rows])
        global_metrics, predictions = pooled.evaluate(rows, x, folds[name], name, 1.)
        local_folds, excluded = lineage.make_folds(rows, 42)
        local_metrics, local_predictions = lineage.evaluate(rows, x, local_folds, name, 1.)
        write(run / task / (name + '_pooled_oof.json'), predictions)
        write(run / task / (name + '_lineage_oof.json'), local_predictions)
        results[name] = dict(pooled=global_metrics, per_lineage=local_metrics, excluded_lineages=excluded)
    write(run / task / 'folds.json', folds)
    write(run / task / 'metrics.json', dict(status='complete', identity=identity, tasks=results,
          protocol='Ag/H/L final observed means; Ridge alpha1; train-fold StandardScaler; seed42',
          limitation='Supplementary local five-fold protocols; author fold IDs not established'))


def worker(run, task):
    plan = assets(run)
    if task not in TASKS:
        raise ValueError('Task outside the representation-only registry')
    import torch
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise ValueError('Task worker must see exactly one assigned GPU')
    model, identity = load(run / 'checkpoint', 'cuda')
    if identity['model_sha256'] != plan['model_sha256']:
        raise ValueError('Wrong model identity')
    out = run / task
    write(out / 'model_identity.json', identity)
    if task in CORE_TASKS:
        core(run, task, model, identity)
    elif task in ('tcrvalid-paper', 'sceptr-paper'):
        paper(run, task, model, identity)
    elif task == 'abag-ridge':
        abag(run, task, model, identity)
    artifacts = [p for p in out.rglob('*') if p.is_file() and p.name not in (
        'dispatch_status.json', 'run.log', 'completion.json') and p.suffix in ('.json', '.jsonl', '.csv')]
    if not list(out.rglob('metrics.json')):
        raise ValueError('Task did not produce metrics')
    write(out / 'completion.json', dict(status='success', step=plan['step'], task=task,
          model_sha256=plan['model_sha256'], plan_sha256=sha(run / 'plan.json'),
          artifacts_sha256={str(p.relative_to(run)): sha(p) for p in artifacts}, completed_utc=now()))


def qualification(run, device, slot=None):
    plan = assets(run)
    import torch
    import pandas as pd
    torch.set_num_threads(4)
    if device == 'cuda' and torch.cuda.device_count() != 1:
        raise ValueError('Qualification must see one assigned GPU')
    adapter = check(run / 'checkpoint', device)
    model, identity = load(run / 'checkpoint', device)
    from scripts.downstream import extract_tcr_paper_features as extractor
    from downstream.grammar.tcr_features import TCRRepresentationProtocol
    protocols = {n: TCRRepresentationProtocol(input_mode=n) for n in ('cdr3b', 'cdr3ab')}
    paper_checks = {}
    for name in ('sceptr', 'tcrvalid'):
        frame = pd.read_csv(run / 'paper/data' / name / 'inputs.csv').fillna('')
        paper_checks[name] = extractor.check_ours(V9Backbone(model, identity, batch_size=4), protocols, frame)
    # Import CPU scorers and inspect actual AB inputs before reserving four GPUs.
    from downstream.grammar import ab_probes
    from downstream.grammar.ab_fv_input import adapt_pairs
    ab_inputs = {}
    for name in ('specificity', 'gdp_a1', 'm396'):
        frame, pairs, _, _ = ab_probes.prepare_task(name)
        if name in ('specificity', 'm396'):
            pairs, _ = adapt_pairs(name, pairs)
        ab_inputs[name] = dict(records=len(frame), max_chain_lengths=[max(len(p[i]) for p in pairs) for i in (0, 1)])
        if any(len(p[0]) > model.config.first_chain_capacity or len(p[1]) > model.config.second_chain_capacity for p in pairs):
            raise ValueError('AB probe exceeds fixed-chain capacities: ' + name)
    from downstream.benchmark.ab_antigen import pooled_ridge_cv, ridge_cv
    from downstream.benchmark.tcr_paper import protocols as scoring_protocols
    result = dict(status='passed', device=device, slot=slot, checked_utc=now(),
                  plan_sha256=sha(run / 'plan.json'), adapter=adapter,
                  paper_checks=paper_checks, ab_inputs=ab_inputs, generation_invoked=False)
    write(run / ('cpu_qualification.json' if device == 'cpu' else f'gpu_qualification_{slot}.json'), result)
    print('QUALIFICATION_PASSED', device, slot, flush=True)


def assigned_devices(mask, count):
    tokens = mask.split(',') if mask else [str(i) for i in range(count)]
    if count != 4 or len(tokens) != 4 or len(set(tokens)) != 4 or any(not t.strip() for t in tokens):
        raise ValueError('Exactly four distinct visible GPUs on one node are required')
    return tokens


def completed(run, task):
    path = run / task / 'completion.json'
    if not path.exists():
        return False
    record, plan = read(path), read(run / 'plan.json')
    if (record['status'] != 'success' or record['plan_sha256'] != sha(run / 'plan.json')
            or record['model_sha256'] != plan['model_sha256']):
        raise ValueError('Completed task belongs to another plan/model: ' + task)
    for name, digest in record['artifacts_sha256'].items():
        if sha(run / name) != digest:
            raise ValueError('Completed artifact changed: ' + name)
    return True


def schedule(run, plan, devices):
    pending, failures = queue.Queue(), []
    stop, mutex = threading.Event(), threading.Lock()
    active = {}
    for task in plan['tasks']:
        if completed(run, task):
            continue
        out = run / task
        if any((out / name).exists() for name in ('dispatch_status.json', 'status.json', 'run.log')):
            raise ValueError('An incomplete attempt exists; inspect it before retry: ' + task)
        out.mkdir(exist_ok=True)
        pending.put(task)

    def stopped(signum, _):
        stop.set()
        with mutex:
            for process in active.values():
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stopped)

    def launch(slot):
        while not stop.is_set() and not (run / 'STOP').exists():
            try:
                task = pending.get_nowait()
            except queue.Empty:
                return
            folder = run / task
            state = dict(status='running', task=task, gpu_slot=slot, visible_device=devices[slot], started_utc=now())
            write(folder / 'dispatch_status.json', state)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[slot])
            with (folder / 'run.log').open('x') as log:
                process = subprocess.Popen([sys.executable, '-u', '-B', str(run / 'driver.py'),
                    '--run', str(run), '--task', task], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                with mutex:
                    active[slot] = process
                code = process.wait()
                with mutex:
                    active.pop(slot, None)
            good = code == 0 and completed(run, task)
            state.update(status='success' if good else 'failed', returncode=code, finished_utc=now())
            write(folder / 'dispatch_status.json', state)
            if not good:
                failures.append(task)
            print(f'{now()} GPU{slot} {task}: {state["status"]}', flush=True)
            pending.task_done()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(launch, slot) for slot in range(4)]
        while futures:
            done, _ = wait(futures, timeout=15)
            for future in done:
                future.result()
                futures.remove(future)
            report(run)
    return not failures and not stop.is_set() and pending.empty() and all(completed(run, t) for t in plan['tasks'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--verify-only', action='store_true')
    modes.add_argument('--cpu-check', action='store_true')
    modes.add_argument('--dry-run', action='store_true')
    modes.add_argument('--gpu-check', type=int)
    modes.add_argument('--task', choices=TASKS)
    args = parser.parse_args()
    run = args.run.resolve()
    plan = assets(run)
    if args.task:
        worker(run, args.task)
        return 0
    if args.cpu_check:
        qualification(run, 'cpu')
        return 0
    if args.gpu_check is not None:
        qualification(run, 'cuda', args.gpu_check)
        return 0
    if args.dry_run:
        print(json.dumps(dict(step=plan['step'], workers=4, tasks=plan['tasks'], generation=False), indent=2))
        return 0
    gate = read(run / 'cpu_qualification.json')
    if gate['status'] != 'passed' or gate['plan_sha256'] != sha(run / 'plan.json'):
        raise ValueError('Run --cpu-check for this frozen plan first')
    if args.verify_only:
        print(f'VERIFIED V9 step{plan["step"]}; 11 representation tasks; 4 GPUs; generation disabled')
        return 0
    with (run / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        count = subprocess.check_output([sys.executable, '-c', 'import torch; print(torch.cuda.device_count())'], text=True)
        devices = assigned_devices(os.environ.get('CUDA_VISIBLE_DEVICES', ''), int(count.strip()))
        write(run / 'launch_receipt.json', dict(started_utc=now(), devices=devices, step=plan['step'],
              plan_sha256=sha(run / 'plan.json'), generation=False, pid=os.getpid()))

        def gpu_gate(slot):
            with (run / f'gpu_qualification_{slot}.log').open('a') as log:
                subprocess.run([sys.executable, '-u', '-B', str(run / 'driver.py'), '--run', str(run),
                    '--gpu-check', str(slot)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[slot]),
                    stdout=log, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(gpu_gate, range(4)))
        success = schedule(run, plan, devices)
        write(run / 'COMPLETE.json', dict(status='success' if success else 'incomplete_or_failed',
              finished_utc=now(), plan_sha256=sha(run / 'plan.json'), summary=report(run)['counts']))
        return 0 if success else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
