"""Evaluate the transferred V12 checkpoint110000 using the verified serial suite.

Activate pllm; use protenix_abtcr/bin/python -B THIS_FILE --run ABS --prepare,
then bash ABS/entrypoint.sh. Best82688's frozen driver, plan and results stay bound
to their original hashes. Each latest worker has its own features and predictions.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v12_representation_suite as shared

DRIVER = Path(__file__).resolve()
BEST = ROOT / 'output/v12_representation_best_20261111'
SOURCE = ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-110000'
MARKER = 'v12-representation-latest110000-20261112'
read, write, sha, now = shared.read, shared.write, shared.sha, shared.now


def sync_documents(run, message):
    message = message.replace('新的CPU/CUDA架构与缓存复算门禁通过', '110000步CPU/CUDA架构与输入门禁通过')
    stamp = now()
    owner = ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md'
    link = str(owner) + '#' + MARKER
    block = f'<!-- {MARKER} -->\n{stamp} {message} [110000步执行与结果]({link})。\n<!-- /{MARKER} -->'
    pattern = r'<!-- ' + MARKER + r' -->[\s\S]*?<!-- /' + MARKER + r' -->'
    for path in (ROOT / 'PROJECT_PROCESS.md', ROOT / 'downstream/benchmark/PROGRESS.md'):
        value = path.read_text()
        value = re.sub(pattern, lambda _: block, value, count=1) if re.search(pattern, value) else block + '\n\n' + value
        if path.name == 'PROJECT_PROCESS.md':
            value = re.sub(r'Last updated \(UTC\): [^\n]+', 'Last updated (UTC): ' + stamp, value, count=1)
        temporary = path.with_suffix('.v12_latest.tmp')
        temporary.write_text(value)
        temporary.replace(path)
    block = (f'<!-- {MARKER} -->\n<a id="{MARKER}"></a>\n'
        '## 2026-11-12 V12 latest110000：补齐最新权重表征评测\n\n'
        f'当前：{stamp} {message}\n\n'
        '范围更正：前轮11/11仅指best82688，未包含已传回的latest110000；本机还保留109000历史快照。'
        '本轮固定已传回latest完整checkpoint110000，在看到本轮下游成绩前确定，不按下游分数选点。'
        '复用best82688已验收的V12加载器和串行worker/评分/独立验收代码，原源码与计划字节保持；'
        '严格核验八rank receipt、六份推理文件SHA、V12 schema/options/recipe、77,476,073参数、3×1280/20头。'
        '再次执行真实CPU/CUDA架构、relation隐藏、原生VNAR及paper输入检查。\n\n'
        '沿用原十一组任务、242份原任务数据绑定及预测头预算；本机单A100、一个任务进程串行。'
        '本checkpoint独立生成特征和预测，不使用best82688的特征；每项独立重评分后继续，失败停止。'
        'TCR-VALID全部102 splits、SCEPTR全部6950共享episodes；保存与best82688及V9/V10/V11原参考的逐指标对照。'
        'GDP参考CV、m396 Fv及AB–Ag本地五折等限制保持。没有生成、预训练或云submit/cancel。\n\n'
        f'[入口]({run / "entrypoint.sh"}) · [计划]({run / "plan.json"}) · [状态]({run / "summary.json"}) · '
        f'[报告]({run / "README.md"}) · [验收]({run / "verification.json"}) · [日志]({run / "entrypoint.log"})\n'
        f'<!-- /{MARKER} -->')
    value = owner.read_text()
    value = re.sub(pattern, lambda _: block, value, count=1) if re.search(pattern, value) else block + '\n\n' + value
    temporary = owner.with_suffix('.v12_latest.tmp')
    temporary.write_text(value)
    temporary.replace(owner)


def summarize(run):
    from scripts.downstream.report_v10_representation_local import metric_entries
    import pandas as pd
    summary, plan = shared.report(run), read(run / 'plan.json')
    done = [t for t in shared.TASKS if summary['tasks'][t]['status'] == 'success']
    write(run / 'verification.json', dict(status='passed', updated_utc=now(), completed_tasks=done,
        checks={t: read(run / t / 'verification.json') for t in done},
        all_tasks_complete=len(done) == len(shared.TASKS), model_sha256=plan['model_sha256']))
    entries, table = metric_entries(run, done), ''
    if entries:
        reference = run / 'reference_best82688_comparison.csv'
        if sha(reference) != plan['reference_best82688']['comparison_sha256']:
            raise ValueError('Frozen best82688 comparison changed')
        frame = pd.DataFrame(entries).rename(columns={'v10_25000': 'v12_step110000'})
        frame = frame.merge(pd.read_csv(reference), on=['task', 'setting', 'metric'],
                            how='left', validate='one_to_one')
        frame['latest_minus_best'] = frame.v12_step110000 - frame.v12_best82688
        frame.to_csv(run / 'comparison.csv', index=False)
        table = '\n| 任务 | 设置 | 指标 | V12 110000 | V12 best82688 | 差值 |\n|---|---|---|---:|---:|---:|\n'
        for row in frame.to_dict('records'):
            table += '| ' + ' | '.join([row['task'], row['setting'], row['metric'],
                *[f'{row[k]:.6f}' for k in ('v12_step110000', 'v12_best82688', 'latest_minus_best')]]) + ' |\n'
    value = f'# V12 latest110000：逐任务表征评测\n\n更新：{now()}。已完成并独立验收 {len(done)}/11组。\n\n'
    value += '固定110000步的V12新架构；与best82688相同模型实现/数据版本，使用独立特征和预测。原任务划分、种子、头预算保持。\n\n'
    value += '单A100逐项执行、独立重评分、失败停止。GDP参考CV、m396 Fv及AB–Ag本地五折限制保持。\n\n'
    value += '| 任务 | 状态 |\n|---|---|\n' + ''.join(f'| {t} | {summary["tasks"][t]["status"]} |\n' for t in shared.TASKS)
    value += table + f'\n[状态]({run / "summary.json"}) · [验收]({run / "verification.json"}) · [完整CSV]({run / "comparison.csv"})\n'
    (run / 'README.md').write_text(value)


def prepare(run):
    if run.exists():
        raise FileExistsError('Use a fresh independent latest-checkpoint run')
    original = shared.verify(BEST)
    final = read(BEST / 'FINAL_VERIFIED.json')
    if final['status'] != 'success' or final['verification_sha256'] != sha(BEST / 'verification.json'):
        raise ValueError('Best82688 reference is not verified')
    receipt, state = read(SOURCE / 'checkpoint_receipt.json'), read(SOURCE / 'state.json')
    if (receipt['status'] != 'complete' or receipt['step'] != 110000 or state['step'] != 110000
            or receipt['world_size'] != 8 or len(receipt['rank_parameter_sha256']) != 8
            or len(set(receipt['rank_parameter_sha256'])) != 1):
        raise ValueError('Latest110000 checkpoint is incomplete')
    from downstream.v12_airgen_eval import INFERENCE_FILES, audit_training_source
    for name in INFERENCE_FILES:
        if sha(SOURCE / name) != receipt['files'][name]:
            raise ValueError('Latest inference file changed: ' + name)
    audit = audit_training_source(SOURCE)
    run.mkdir(parents=True)
    (run / 'checkpoint').symlink_to(SOURCE, target_is_directory=True)
    (run / 'paper').mkdir()
    (run / 'paper/data').symlink_to(BEST / 'paper/data', target_is_directory=True)
    shutil.copy2(BEST / 'comparison.csv', run / 'reference_best82688_comparison.csv')
    write(run / 'training_source_audit.json', audit)
    (run / 'entrypoint.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
        'source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh\n'
        'conda activate /project_c20250601/251105016/conda/envs/pllm\n'
        'export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\n'
        'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 IMMUNE_SDPA_BACKEND=efficient\n'
        'export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}\n'
        f'cd {ROOT}\nexec /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B -u '
        f'{DRIVER} --run {run} "$@"\n')
    code = dict(original['code_sha256'])
    for path in (DRIVER, run / 'entrypoint.sh'):
        code[str(path)] = sha(path)
    data = dict(original['data_sha256'])
    data[str(run / 'reference_best82688_comparison.csv')] = sha(run / 'reference_best82688_comparison.csv')
    plan = dict(original, frozen_utc=now(), model='bert_v12_airgen_latest_checkpoint-110000', step=110000,
        model_sha256=receipt['files']['model.safetensors'], checkpoint=str(run / 'checkpoint'),
        checkpoint_source=str(SOURCE), paper_method='bert_v12_airgen_step110000',
        selection='Latest transferred complete checkpoint110000 fixed before its downstream scores',
        code_sha256=code, data_sha256=data, source_script=str(DRIVER), source_script_sha256=sha(DRIVER),
        training_source_audit_sha256=sha(run / 'training_source_audit.json'),
        reference_best82688=dict(run=str(BEST), plan_sha256=sha(BEST / 'plan.json'),
            final_verification_sha256=sha(BEST / 'FINAL_VERIFIED.json'),
            comparison_sha256=sha(run / 'reference_best82688_comparison.csv')))
    plan.pop('original_plan_sha256', None)
    write(run / 'plan.json', plan)
    summarize(run)
    sync_documents(run, '已补齐独立110000步十一组串行计划，权重/源码SHA通过；真实CPU/CUDA架构检查待执行。')
    print('PREPARED', run, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--task', choices=shared.TASKS)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    # Keep subprocesses on this checkpoint-aware entrypoint; disk source and
    # all original best82688 integrity bindings remain unchanged.
    shared.__file__ = str(DRIVER)
    shared.sync_documents, shared.summarize = sync_documents, summarize
    if args.prepare:
        prepare(run)
        return
    plan = shared.verify(run)
    if plan['step'] != 110000 or plan['checkpoint_source'] != str(SOURCE):
        raise ValueError('This entrypoint only accepts the pinned latest110000 run')
    if args.check:
        shared.qualification(run, args.device)
    elif args.task:
        shared.worker(run, args.task)
    elif args.report:
        summarize(run)
    else:
        shared.sequential(run)


if __name__ == '__main__':
    main()
