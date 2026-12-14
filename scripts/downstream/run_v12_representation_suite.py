"""Run V12's established representation tasks sequentially, with independent checks.

Activate pllm; use protenix_abtcr/bin/python -B THIS_FILE --run ABS --prepare,
then bash ABS/entrypoint.sh. --check --device cpu|cuda runs real-model gates.
Failed workers or checks stop the queue; prior successful tasks are hash-verified.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from downstream.v12_airgen_eval import load, V12Backbone, sha, check, audit_training_source

TASKS = ('t1-cdr3b', 'tcrvalid-paper', 'sceptr-paper', 'm396',
         't1-others_cdr3b', 't1-cdr3ab', 't1-others_longab', 'uptcr',
         'specificity', 'gdp_a1', 'abag-ridge')
TEMPLATE = ROOT / 'output/downstream_generation/bert_v9_step220000_repr_4gpu_20261031'
MARKER = 'v12-representation-best-20261111'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def report(run):
    with (run / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(run / 'plan.json')
        states = {}
        for task in plan['tasks']:
            path = run / task / 'dispatch_status.json'
            states[task] = read(path) if path.exists() else dict(status='pending')
        result = dict(updated_utc=now(), model=plan['model'], step=plan['step'],
                      counts=dict(Counter(s['status'] for s in states.values())), tasks=states)
        write(run / 'summary.json', result)
        return result


def sync_documents(run, message):
    stamp = now()
    link = str(ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md') + '#' + MARKER
    block = f'<!-- {MARKER} -->\n{stamp} {message} [执行与结果]({link})。\n<!-- /{MARKER} -->'
    pattern = r'<!-- ' + MARKER + r' -->[\s\S]*?<!-- /' + MARKER + r' -->'
    for path in (ROOT / 'PROJECT_PROCESS.md', ROOT / 'downstream/benchmark/PROGRESS.md'):
        value = path.read_text()
        value = re.sub(pattern, lambda _: block, value, count=1) if re.search(pattern, value) else block + '\n\n' + value
        if path.name == 'PROJECT_PROCESS.md':
            value = re.sub(r'Last updated \(UTC\): [^\n]+', 'Last updated (UTC): ' + stamp, value, count=1)
        temporary = path.with_suffix('.v12.tmp')
        temporary.write_text(value)
        temporary.replace(path)
    path = ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md'
    value = path.read_text()
    block = (f'<!-- {MARKER} -->\n<a id="{MARKER}"></a>\n'
        '## 2026-11-11 V12 best82688：逐任务冻结表征评测\n\n'
        f'当前：{stamp} {message}\n\n'
        '用户授权沿用旧版十一组原任务逐个执行。固定V12/AirGen-MINT checkpoint82688（训练内开发探针best）；'
        '77,476,073参数、3×1280、20头、SwiGLU3584，独立链内/链间QKV、QK LayerNorm、关系score bias、动态type反馈，'
        '无scope embedding/family head。严格核对schema/options/recipe/vocabulary及权重SHA；'
        '推理源码对照训练provenance，路径迁移单独审计并绑定当前源码SHA；版本登记表仅三个推理身份常量进入加载。'
        'CPU/CUDA实际执行三层，核查隐藏relation、无加噪、1280维读出和原生VNAR；复用旧缓存前抽样重算。\n\n'
        '复用V9/V10/V11已验收的core/paper/AB–Ag入口，保留242份数据绑定、原划分/种子/预测头预算，'
        'TCR-VALID全部102 splits、SCEPTR全部6950共享episodes。先激活pllm，再用既有protenix_abtcr解释器；'
        '本机单A100、单任务进程串行，逐项保存预测独立重评分，失败即停止。'
        '旧sklearn失败记录和旧计划归档，原缓存保留；修复旧V12入口误将paper/AB–Ag送入generation fallback及旧V7方法名。'
        'GDP参考CV、m396 Fv、AB–Ag本地五折及不同预训练数据/步数的原限制保持。无生成、预训练或云submit/cancel。\n\n'
        f'[入口]({run / "entrypoint.sh"}) · [计划]({run / "plan.json"}) · [状态]({run / "summary.json"}) · '
        f'[报告]({run / "README.md"}) · [独立验收]({run / "verification.json"}) · [日志]({run / "entrypoint.log"})\n'
        f'<!-- /{MARKER} -->')
    value = re.sub(pattern, lambda _: block, value, count=1) if re.search(pattern, value) else block + '\n\n' + value
    temporary = path.with_suffix('.v12.tmp')
    temporary.write_text(value)
    temporary.replace(path)


def prepare(run):
    old = read(run / 'plan.json')
    if old.get('sequential_v12_driver'):
        raise FileExistsError('Already prepared; use the immutable existing plan')
    own = {str(Path(__file__).resolve()), str(ROOT / 'downstream/v12_airgen_eval.py')}
    for section in ('code_sha256', 'data_sha256'):
        for path, expected in old[section].items():
            if path not in own and sha(path) != expected:
                raise ValueError('Original evaluation asset changed: ' + path)
    history = run / 'attempts' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    history.mkdir(parents=True)
    for name in ('plan.json', 'summary.json', 'README.md', 'cpu_adapter_checks.json', 'cuda_adapter_checks.json'):
        if (run / name).exists():
            shutil.copy2(run / name, history / name)
    for task in TASKS:
        path = run / task / 'status.json'
        if path.exists():
            if read(path)['status'] != 'failed':
                raise ValueError('Unexpected prior task state: ' + task)
            (history / task).mkdir()
            shutil.move(str(path), str(history / task / 'status.json'))
    audit = audit_training_source(run / 'checkpoint')
    write(run / 'training_source_audit.json', audit)
    code = {**old['code_sha256'], **{p: d['sha256'] for p, d in audit['files'].items()}}
    for relative in ('scripts/downstream/run_v12_representation_suite.py', 'downstream/v12_airgen_eval.py',
                     'scripts/downstream/run_v9_representation_suite.py',
                     'scripts/downstream/report_bert_v8_v9_final_local.py',
                     'scripts/downstream/report_v10_representation_local.py',
                     'scripts/downstream/verify_tcr_paper_results.py'):
        path = ROOT / relative
        code[str(path)] = sha(path)
    plan = dict(old, frozen_utc=now(), tasks=list(TASKS), sequential_v12_driver=True,
        paper_method='bert_v12_airgen_best82688', gpu_workers=1, concurrent_processes=1,
        generation_enabled=False, code_sha256=code, source_script=str(Path(__file__).resolve()),
        source_script_sha256=sha(__file__), selection='Training-internal best checkpoint82688; fixed before downstream scores',
        execution='single local A100; sequential isolated workers; independent verification after every task',
        original_plan_sha256=sha(history / 'plan.json'), training_source_audit_sha256=sha(run / 'training_source_audit.json'))
    write(run / 'plan.json', plan)
    (run / 'paper').mkdir(exist_ok=True)
    (run / 'paper/data').symlink_to(TEMPLATE / 'paper/data', target_is_directory=True)
    (run / 'entrypoint.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
        'source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh\n'
        'conda activate /project_c20250601/251105016/conda/envs/pllm\n'
        'export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\n'
        'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 IMMUNE_SDPA_BACKEND=efficient\n'
        'export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}\n'
        f'cd {ROOT}\nexec /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B -u '
        f'{Path(__file__).resolve()} --run {run} "$@"\n')
    report(run)
    (run / 'README.md').write_text('# V12 best82688 表征评测\n\n准备完成，实际CPU/CUDA架构检查通过后逐项运行。\n')
    sync_documents(run, '已核对旧版流程并修复V12调度，冻结十一组串行计划；新的实际CPU/CUDA门禁待执行。')
    print('PREPARED', run, flush=True)


def verify(run):
    plan = read(run / 'plan.json')
    if (tuple(plan['tasks']) != TASKS or not plan.get('sequential_v12_driver')
            or plan['generation_enabled'] or plan['concurrent_processes'] != 1):
        raise ValueError('Invalid V12 sequential representation-only plan')
    for section in ('code_sha256', 'data_sha256'):
        for path, expected in plan[section].items():
            if sha(path) != expected:
                raise ValueError('Pinned evaluation asset changed: ' + path)
    return plan


def qualification(run, device):
    plan = verify(run)
    result = check(run / 'checkpoint', device)
    model, identity = load(run / 'checkpoint', device)
    import numpy as np
    import pandas as pd
    from scripts.downstream import extract_tcr_paper_features as extractor
    from downstream.grammar.tcr_features import TCRRepresentationProtocol
    from downstream.benchmark.tcr_binding.query_protocol import TCRBindingQueryProtocol, TCRBindingEmbedder
    backbone = V12Backbone(model, identity, batch_size=4)
    protocols = {n: TCRRepresentationProtocol(input_mode=n) for n in ('cdr3b', 'cdr3ab')}
    result['paper_checks'] = {name: extractor.check_ours(backbone, protocols,
        pd.read_csv(run / 'paper/data' / name / 'inputs.csv').fillna('')) for name in ('sceptr', 'tcrvalid')}
    if device == 'cuda':
        result['cache_checks'] = []
        for path in (run / 't1-cdr3b').rglob('feature_manifest.json'):
            meta = read(path)
            if meta.get('status') != 'complete':
                raise ValueError('Incomplete prior feature cache')
            pairs = pd.read_csv(path.with_name('pairs.csv')).fillna('')
            batch_size = meta['effective_embedding_batch_size']
            # Reproduce original BF16 GEMM shapes, not arbitrary mixed batches.
            # Changing batch composition changes padding and can shift BF16
            # features slightly despite identical weights and implementation.
            starts = (0, (len(pairs) // 2 // batch_size) * batch_size,
                      (len(pairs) // batch_size - 1) * batch_size)
            backbone.batch_size = batch_size
            embedder = TCRBindingEmbedder(backbone, TCRBindingQueryProtocol(input_mode='cdr3b'))
            cached = np.load(path.with_name('features.npy'), mmap_mode='r')
            if cached.shape != (meta['n_pairs'], 1280) or meta['checkpoint_sha256'] != plan['model_sha256']:
                raise ValueError('Prior cache model or dimensions differ')
            deltas = []
            for left in starts:
                sample = pairs.iloc[left:left + batch_size]
                values = embedder.embed_pairs(sample.CDR3B.tolist(), None, sample.Epitope.tolist())
                expected = cached[left:left + len(sample)]
                deltas.append(float(np.max(np.abs(values - expected))))
                if not np.array_equal(values, expected):
                    raise ValueError('Prior V12 cache differs at original batch shape: ' + str(deltas[-1]))
            result['cache_checks'].append(dict(manifest=str(path), rows=len(pairs),
                batch_starts=list(starts), original_batch_size=batch_size,
                maximum_absolute_delta=max(deltas), bitwise_equal=True, status='passed',
                features_sha256=sha(path.with_name('features.npy'))))
    result.update(checked_utc=now(), plan_sha256=sha(run / 'plan.json'))
    write(run / f'{device}_adapter_checks.json', result)
    print('QUALIFICATION_PASSED', device, flush=True)


def suite_for_v12():
    from scripts.downstream import run_v9_representation_suite as suite
    suite.V9Backbone = V12Backbone
    suite.report = report
    return suite


def worker(run, task):
    plan = verify(run)
    if task not in TASKS:
        raise ValueError('Task outside the pinned representation-only suite')
    import torch
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise ValueError('V12 worker must see one assigned GPU')
    model, identity = load(run / 'checkpoint')
    if identity['model_sha256'] != plan['model_sha256'] or identity['step'] != plan['step']:
        raise ValueError('Wrong V12 checkpoint identity')
    out = run / task
    out.mkdir(exist_ok=True)
    write(out / 'model_identity.json', identity)
    suite = suite_for_v12()
    if task in suite.CORE_TASKS:
        suite.core(run, task, model, identity)
    elif task in ('tcrvalid-paper', 'sceptr-paper'):
        suite.paper(run, task, model, identity)
    elif task == 'abag-ridge':
        suite.abag(run, task, model, identity)
    else:
        raise ValueError('No representation handler: ' + task)
    if any(p.requires_grad for p in model.parameters()) or not list(out.rglob('metrics.json')):
        raise ValueError('Backbone unfrozen or task metrics missing')
    paths = [p for p in out.rglob('*') if p.is_file() and p.suffix in ('.json', '.jsonl', '.csv')
             and p.name not in ('dispatch_status.json', 'completion.json', 'verification.json')]
    write(out / 'completion.json', dict(status='success', task=task, step=plan['step'],
        model_sha256=plan['model_sha256'], plan_sha256=sha(run / 'plan.json'), completed_utc=now(),
        artifacts_sha256={str(p.relative_to(run)): sha(p) for p in paths}))


def verify_task(run, task):
    from scripts.downstream.report_bert_v8_v9_final_local import verify_predictions
    completion, plan = read(run / task / 'completion.json'), verify(run)
    if completion['model_sha256'] != plan['model_sha256'] or completion['plan_sha256'] != sha(run / 'plan.json'):
        raise ValueError('Completion belongs to another plan/model')
    if any(sha(run / path) != digest for path, digest in completion['artifacts_sha256'].items()):
        raise ValueError('Task artifact changed')
    result = verify_predictions(run, task)
    if task.endswith('-paper'):
        from scripts.downstream.verify_tcr_paper_results import verify as paper_verify
        paper_verify(run / 'paper')
        checks = read(run / 'paper/verification.json')['checks']
        key = plan['paper_method'] + ('_sceptr' if task == 'sceptr-paper' else '_tcrvalid')
        if key not in checks or checks[key]['status'] != 'passed':
            raise ValueError('Missing independent paper-task check')
        result['paper_check'] = checks[key]
    if task == 'm396':
        reference = read(ROOT / 'output/downstream_generation/bert_v11_a5_step300000_repr_20261107/v11/m396/metrics.json')['splits']
        current = read(run / task / 'metrics.json')['splits']
        keys = ('split_protocol', 'train_fraction', 'train_index_sha256', 'test_index_sha256')
        if len(current) != 12 or any(any(a[k] != b[k] for k in keys) for a, b in zip(current, reference)):
            raise ValueError('m396 split membership differs from previous evaluations')
        result['original_split_membership'] = True
    result.update(verified_utc=now(), model_sha256=plan['model_sha256'])
    write(run / task / 'verification.json', result)
    return result


def summarize(run):
    from scripts.downstream.report_v10_representation_local import metric_entries
    import pandas as pd
    summary = report(run)
    done = [t for t in TASKS if summary['tasks'][t]['status'] == 'success']
    write(run / 'verification.json', dict(status='passed', updated_utc=now(),
        completed_tasks=done, checks={t: read(run / t / 'verification.json') for t in done},
        all_tasks_complete=len(done) == len(TASKS), model_sha256=read(run / 'plan.json')['model_sha256']))
    entries, table = metric_entries(run, done), ''
    if entries:
        frame = pd.DataFrame(entries).rename(columns={'v10_25000': 'v12_best82688'})
        reference = pd.read_csv(ROOT / 'output/diagnostics/v9_300000_v10_215604_v11_300000_20261108/comparison.csv')
        frame = frame.merge(reference[['task', 'setting', 'metric', 'v9_300000', 'v10_215604', 'v11_300000']],
                            on=['task', 'setting', 'metric'], how='left', validate='one_to_one')
        frame.to_csv(run / 'comparison.csv', index=False)
        table = '\n| 任务 | 设置 | 指标 | V12 best82688 | V9 300000 | V10 215604 | V11 300000 |\n|---|---|---|---:|---:|---:|---:|\n'
        for row in frame.to_dict('records'):
            table += '| ' + ' | '.join([row['task'], row['setting'], row['metric'],
                *[f'{row[k]:.6f}' for k in ('v12_best82688', 'v9_300000', 'v10_215604', 'v11_300000')]]) + ' |\n'
    value = f'# V12 best82688：逐任务表征评测\n\n更新：{now()}。已完成并独立验收 {len(done)}/11 组。\n\n'
    value += '固定V12新架构/77,476,073参数/3×1280/20头，冻结骨干；保留原数据、划分、种子和预测头预算。单A100串行，失败停止。\n\n'
    value += '预训练数据、架构和步数不同；GDP参考CV、m396 Fv、AB–Ag本地五折保留原限制。单次比较不作纯架构或显著性结论。\n\n'
    value += '| 任务 | 状态 |\n|---|---|\n' + ''.join(f'| {t} | {summary["tasks"][t]["status"]} |\n' for t in TASKS)
    value += table + f'\n[计划]({run / "plan.json"}) · [实时状态]({run / "summary.json"}) · [独立验收]({run / "verification.json"})\n'
    (run / 'README.md').write_text(value)


def sequential(run):
    with (run / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = verify(run)
        write(run / 'launch_receipt.json', dict(started_utc=now(), pid=os.getpid(),
            python=sys.executable, concurrent_processes=1, plan_sha256=sha(run / 'plan.json')))
        try:
            for device in ('cpu', 'cuda'):
                with (run / f'{device}_adapter_checks.log').open('a') as stream:
                    subprocess.run([sys.executable, '-B', '-u', __file__, '--run', str(run),
                        '--check', '--device', device], stdout=stream, stderr=subprocess.STDOUT, check=True)
        except BaseException:
            write(run / 'heartbeat.json', dict(updated_utc=now(), status='qualification_failed',
                                              traceback=traceback.format_exc()))
            sync_documents(run, '实际架构/缓存门禁未通过，队列停止，尚未进入任务执行。')
            raise
        sync_documents(run, '新的CPU/CUDA架构与缓存复算门禁通过，十一组任务按计划逐个执行。')
        for task in TASKS:
            out = run / task
            out.mkdir(exist_ok=True)
            path = out / 'dispatch_status.json'
            if path.exists():
                if read(path)['status'] == 'success':
                    verify_task(run, task)
                    continue
                raise ValueError('Inspect failed/incomplete attempt before retry: ' + task)
            state = dict(status='running', task=task, started_utc=now())
            write(path, state)
            summarize(run)
            print(now(), 'START', task, flush=True)
            try:
                with (out / 'run.log').open('x') as stream:
                    process = subprocess.Popen([sys.executable, '-B', '-u', __file__, '--run', str(run),
                        '--task', task], stdout=stream, stderr=subprocess.STDOUT)
                    while True:
                        write(run / 'heartbeat.json', dict(updated_utc=now(), task=task,
                            driver_pid=os.getpid(), worker_pid=process.pid, status='running'))
                        try:
                            code = process.wait(timeout=30)
                            break
                        except subprocess.TimeoutExpired:
                            if (run / 'STOP').exists():
                                process.terminate()
                                process.wait()
                                raise RuntimeError('Stop requested')
                if code:
                    raise RuntimeError(f'Task worker exited {code}; inspect {out / "run.log"}')
                verify_task(run, task)
                state.update(status='success', returncode=0, finished_utc=now())
                write(path, state)
                summarize(run)
                done = report(run)['counts'].get('success', 0)
                sync_documents(run, f'{done}/11组完成并独立验收；刚完成{task}，队列继续串行执行。')
                print(now(), 'VERIFIED', task, flush=True)
            except BaseException as error:
                state.update(status='failed', error=repr(error), traceback=traceback.format_exc(), finished_utc=now())
                write(path, state)
                summarize(run)
                write(run / 'heartbeat.json', dict(updated_utc=now(), task=task, status='failed'))
                sync_documents(run, f'{task}失败，串行队列已停止，日志和已完成验收保留。')
                raise
        write(run / 'COMPLETE.json', dict(status='success', finished_utc=now(), completed_tasks=11,
            model_sha256=plan['model_sha256'], plan_sha256=sha(run / 'plan.json')))
        write(run / 'FINAL_VERIFIED.json', dict(status='success', completed_tasks=11,
            verification_sha256=sha(run / 'verification.json'), finished_utc=now()))
        write(run / 'heartbeat.json', dict(updated_utc=now(), status='complete'))
        sync_documents(run, '全部11/11组完成并独立验收，完整V12结果及三版既有参考见报告。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    if args.prepare:
        prepare(run)
    elif args.check:
        qualification(run, args.device)
    elif args.task:
        worker(run, args.task)
    elif args.report:
        summarize(run)
    else:
        sequential(run)


if __name__ == '__main__':
    main()
