"""Run one retained 300M checkpoint using the existing eleven-task protocol.

Activate pllm; protenix_abtcr/bin/python -B THIS_FILE --prepare --run ABS
--checkpoint ABS. Then bash ABS/entrypoint.sh. Each checkpoint has its own
immutable snapshot, plan, features, predictions, and independent verification.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v12_300m_representation as base
from scripts.downstream import run_v12_representation_suite as shared
from downstream import v12_300m_eval as adapter

DRIVER = Path(__file__).resolve()
TASKS, TEMPLATE = base.TASKS, base.TEMPLATE
read, write, sha, now = shared.read, shared.write, shared.sha, shared.now


def configure():
    shared.__file__ = str(DRIVER)
    shared.TASKS = TASKS
    shared.load, shared.check, shared.V12Backbone = adapter.load, adapter.check, adapter.V12Backbone
    shared.summarize, shared.sync_documents = summarize, sync_documents
    shared.qualification = base.qualification


def prepare(run, checkpoint):
    # Reuse its receipt/data/source gates, while leaving the running 10336
    # script and its bound plan untouched. These overrides are process-local.
    original = (base.DRIVER, base.summarize, base.sync_documents)
    base.DRIVER = DRIVER
    base.summarize = lambda run: None
    base.sync_documents = lambda run, message: None
    try:
        base.prepare(run, checkpoint)
    finally:
        base.DRIVER, base.summarize, base.sync_documents = original
    plan = read(run / 'plan.json')
    state = read(run / 'checkpoint/state.json')
    plan.update(selection='All three retained complete 300M checkpoints: 9000, 10000, 10336; user requested comparison',
        selection_used_final_test=False, checkpoint_comparison_is_development=True,
        training_state_epoch=state['epoch'],
        comparison_limit='Different training steps; 77M reference has 8 epochs. Checkpoint comparison is development analysis, not independent final-test model selection.',
        execution='Single local A100; queued after the already-running 10336 evaluation; isolated serial workers')
    for path in (Path(base.__file__), ROOT / 'scripts/downstream/run_v12_300m_multi_checkpoint.py',
                 ROOT / 'scripts/downstream/report_v12_300m_representation.py'):
        plan['code_sha256'][str(path)] = sha(path)
    write(run / 'plan.json', plan)
    shared.verify(run)
    summarize(run)
    sync_documents(run, '权重、训练来源和原11项数据已校验；等待前序checkpoint完成后执行CPU/CUDA检查及评测。')


def summarize(run):
    import pandas as pd
    from scripts.downstream.report_v10_representation_local import metric_entries
    summary, plan = shared.report(run), read(run / 'plan.json')
    done = [task for task in TASKS if summary['tasks'][task]['status'] == 'success']
    write(run / 'verification.json', dict(status='passed', updated_utc=now(),
        completed_tasks=done, checks={task: read(run / task / 'verification.json') for task in done},
        all_tasks_complete=len(done) == len(TASKS), model_sha256=plan['model_sha256']))
    column = f'v12_300m_{plan["step"]}'
    entries, table = metric_entries(run, done), ''
    if entries:
        frame = pd.DataFrame(entries).rename(columns={'v10_25000': column})
        reference = pd.read_csv(TEMPLATE / 'comparison.csv')
        frame = frame.merge(reference[['task', 'setting', 'metric', 'v12_best82688']],
            on=['task', 'setting', 'metric'], how='left', validate='one_to_one')
        if frame.v12_best82688.isna().any():
            raise ValueError('Missing corresponding 77M reference')
        frame['delta_300m_minus_77m'] = frame[column] - frame.v12_best82688
        frame.to_csv(run / 'comparison.csv', index=False)
        table = f'\n| Task | Setting | Metric | 300M / {plan["step"]} | 77M / 82688 | Difference |\n|---|---|---|---:|---:|---:|\n'
        for row in frame.to_dict('records'):
            table += '| ' + ' | '.join([row['task'], row['setting'], row['metric'],
                *[f'{row[key]:.6f}' for key in (column, 'v12_best82688', 'delta_300m_minus_77m')]]) + ' |\n'
    (run / 'README.md').write_text(f'# V12 300M checkpoint-{plan["step"]} 表征评测\n\n'
        f'更新：{now()}。完成并独立验收 {len(done)}/11 项。\n\n'
        '304,731,662参数，12层，冻结骨干，末层观测残基池化。沿用原数据、划分、种子和任务头预算；'
        '独立提取本checkpoint特征。不同checkpoint训练量不同；77M/82688参考训练8 epochs。'
        '多checkpoint对比属于开发分析，不能据此声称独立测试集上的模型选择结论。'
        'GDP参考CV、m396本地Fv、AB–Ag本地五折及原预训练曝光限制保持。\n\n'
        '| Task | Status |\n|---|---|\n' + ''.join(
            f'| {task} | {summary["tasks"][task]["status"]} |\n' for task in TASKS) + table)


def sync_documents(run, message):
    plan = read(run / 'plan.json')
    marker = f'v12-300m-step{plan["step"]}-repr-20261116'
    # The reused suite's completion message names historical comparisons.
    if message.startswith('全部11/11组完成'):
        message = '全部11/11项完成并独立验收，等待结果发布及多checkpoint汇总。'
    owner = ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md'
    pattern = r'<!-- ' + marker + r' -->[\s\S]*?<!-- /' + marker + r' -->'
    stamp = now()
    brief = f'<!-- {marker} -->\n{stamp} [300M checkpoint-{plan["step"]}评测记录]({owner}#{marker})。\n<!-- /{marker} -->'
    detail = (f'<!-- {marker} -->\n<a id="{marker}"></a>\n'
        f'## V12 300M checkpoint-{plan["step"]}：十一项表征评测\n\n{stamp} {message}\n\n'
        '与10336沿用相同11项任务、242份数据、划分、种子、冻结表征和预测头设置。'
        '单A100逐checkpoint串行；独立权重快照及特征，CPU/CUDA实际检查、逐任务预测重评分，失败停止。'
        'TCR-VALID全部102 splits，SCEPTR全部6950 episodes；不跨checkpoint拼接结果。\n\n'
        f'[计划]({run}/plan.json) · [逐项报告]({run}/README.md) · [状态]({run}/summary.json) · '
        f'[验收]({run}/verification.json)\n<!-- /{marker} -->')
    for path in (ROOT / 'PROJECT_PROCESS.md', ROOT / 'downstream/benchmark/PROGRESS.md',
                 ROOT / 'docs/EXPERIMENT_LOG.md', owner):
        text = path.read_text()
        block = detail if path == owner else brief
        text = re.sub(pattern, lambda _: block, text, count=1) if re.search(pattern, text) else block + '\n\n' + text
        if path.name == 'PROJECT_PROCESS.md':
            text = re.sub(r'Last updated \(UTC\): [^\n]+', 'Last updated (UTC): ' + stamp, text, count=1)
        temporary = path.with_suffix('.300m-candidate.tmp')
        temporary.write_text(text)
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if not args.run.is_absolute() or (args.checkpoint and not args.checkpoint.is_absolute()):
        raise ValueError('Use absolute paths')
    configure()
    if args.prepare:
        if args.checkpoint is None:
            parser.error('--prepare requires --checkpoint')
        prepare(args.run, args.checkpoint)
    elif args.check:
        base.qualification(args.run, args.device)
    elif args.task:
        shared.worker(args.run, args.task)
    elif args.report:
        summarize(args.run)
    else:
        shared.sequential(args.run)


if __name__ == '__main__':
    main()
