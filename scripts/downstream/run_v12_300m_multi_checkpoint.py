"""Queue retained 300M checkpoints after the existing evaluation, then compare.

Activate pllm; protenix_abtcr/bin/python -B THIS_FILE --queue ABS starts a
previously prepared immutable queue.json. --publish-one ABS verifies and
publishes a completed candidate. --report-only refreshes queue status.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v12_300m_candidate as candidate
from scripts.downstream import report_v12_300m_representation as publisher

read, write, sha, now = candidate.read, candidate.write, candidate.sha, candidate.now
DRIVER = Path(__file__).resolve()
MARKER = 'v12-300m-multi-checkpoint-20261116'


def alive(identity):
    path = Path(f'/proc/{identity["pid"]}/stat')
    try:
        fields = path.read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[0] != 'Z' and fields[19] == str(identity['proc_start_ticks'])


def process_identity(pid):
    return dict(pid=pid, proc_start_ticks=Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])


def check_manifest(queue):
    launch = read(queue / 'launch.json')
    if sha(queue / 'queue.json') != launch['queue_sha256']:
        raise ValueError('Queue manifest changed')
    manifest = read(queue / 'queue.json')
    for name, expected in manifest['code_sha256'].items():
        if sha(name) != expected:
            raise ValueError('Queue source changed: ' + name)
    for item in manifest['checkpoints']:
        run = Path(item['run'])
        if sha(run / 'plan.json') != item['plan_sha256']:
            raise ValueError('Checkpoint plan changed: ' + str(run))
        plan = read(run / 'plan.json')
        if plan['step'] != item['step'] or plan['model_sha256'] != item['model_sha256']:
            raise ValueError('Checkpoint identity changed')
        candidate.configure()
        candidate.shared.verify(run)
        for name, expected in read(run / 'snapshot.json')['files'].items():
            if sha(run / 'checkpoint' / name) != expected:
                raise ValueError('Checkpoint snapshot changed: ' + name)
    return manifest


def refresh(queue, state):
    manifest = read(queue / 'queue.json')
    entries = []
    for item in manifest['checkpoints']:
        run = Path(item['run'])
        counts = {}
        for task in candidate.TASKS:
            path = run / task / 'dispatch_status.json'
            status = read(path)['status'] if path.exists() else 'pending'
            counts[status] = counts.get(status, 0) + 1
        entries.append(dict(step=item['step'], run=str(run), counts=counts,
            publication=read(run / 'publication.json')['status'] if (run / 'publication.json').exists() else 'pending'))
    state.update(updated_utc=now(), checkpoints=entries)
    write(queue / 'status.json', state)
    text = ('# V12 300M：多个checkpoint表征评测\n\n'
        f'更新：{state["updated_utc"]}。队列状态：`{state["status"]}`。\n\n'
        '覆盖当前保留的全部3个完整checkpoint：9000、10000、10336。每个11项，共33项；'
        '已有10336评测继续，之后按9000、10000顺序使用同一张A100串行执行。'
        '沿用相同数据、划分、种子、预测头预算及独立重评分，各checkpoint独立提取特征。\n\n'
        '| Checkpoint | 完成/11 | 运行中 | 失败 | 报告 |\n|---|---:|---:|---:|---|\n')
    for item in sorted(entries, key=lambda x: x['step']):
        counts = item['counts']
        text += f'| {item["step"]} | {counts.get("success", 0)} | {counts.get("running", 0)} | {counts.get("failed", 0)} | [逐项结果]({item["run"]}/README.md) |\n'
    text += ('\n全部完成后生成三checkpoint与77M/82688参考的CSV及PDF，并分别回填原任务表。'
        '训练步数/训练量不同；多checkpoint比较属于开发分析，不能当作独立最终测试集选优。'
        '保留GDP参考CV、m396本地Fv、AB–Ag本地五折与既有预训练曝光限制。\n')
    for name in ('comparison.csv', 'figures/representation_comparison.pdf', 'figures/tcrvalid_comparison.pdf', 'FINAL_VERIFIED.json'):
        if (queue / name).exists():
            text += f'\n[{name}]({queue / name})\n'
    if state.get('error'):
        text += '\n队列停止：' + state['error'] + '\n'
    (queue / 'README.md').write_text(text)


def sync_documents(queue, message):
    owner = ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md'
    pattern = r'<!-- ' + MARKER + r' -->[\s\S]*?<!-- /' + MARKER + r' -->'
    stamp = now()
    brief = f'<!-- {MARKER} -->\n{stamp} [300M多checkpoint表征评测]({owner}#{MARKER})。\n<!-- /{MARKER} -->'
    detail = (f'<!-- {MARKER} -->\n<a id="{MARKER}"></a>\n'
        f'## V12 300M：全部保留checkpoint的同协议比较\n\n{stamp} {message}\n\n'
        '用户要求多个ckpt都测试，冻结范围9000/10000/10336，每个11项，共33项。'
        '当前10336及其完成监督器继续运行；队列核对进程启动时间与原计划SHA，待其完成、验收、发布后，'
        '串行执行9000、10000。三份独立权重快照，绑定相同原242份数据/划分/种子/任务头；'
        '每项预测独立重评分、错误即停止，不混用checkpoint特征。全部完成后生成对比CSV、PDF和验收回执，'
        '各checkpoint独立回填现有任务表，保留原baseline单元格。\n\n'
        '本机单A100后台评测队列，不启动新的预训练；多checkpoint结果属于开发比较，'
        '不宣称独立最终测试集选优或纯模型规模效应。\n\n'
        f'[实时报告]({queue}/README.md) · [冻结队列]({queue}/queue.json) · [启动回执]({queue}/launch.json) · '
        f'[状态]({queue}/status.json) · [入口]({queue}/entrypoint.sh)\n<!-- /{MARKER} -->')
    for path in (ROOT / 'PROJECT_PROCESS.md', ROOT / 'downstream/benchmark/PROGRESS.md',
                 ROOT / 'docs/EXPERIMENT_LOG.md', owner):
        text = path.read_text()
        block = detail if path == owner else brief
        text = re.sub(pattern, lambda _: block, text, count=1) if re.search(pattern, text) else block + '\n\n' + text
        if path.name == 'PROJECT_PROCESS.md':
            text = re.sub(r'Last updated \(UTC\): [^\n]+', 'Last updated (UTC): ' + stamp, text, count=1)
        temporary = path.with_suffix('.multi-ckpt.tmp')
        temporary.write_text(text)
        temporary.replace(path)


def figures(runs, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    keys = ['task', 'setting', 'metric']
    reference = pd.read_csv(candidate.TEMPLATE / 'comparison.csv')[keys + ['v12_best82688']]
    columns, labels = ['v12_best82688'], ['77M / 82688 (8 epochs)']
    frame = reference
    for run in sorted(runs, key=lambda p: read(p / 'plan.json')['step']):
        step = read(run / 'plan.json')['step']
        col = f'v12_300m_{step}'
        part = pd.read_csv(run / 'comparison.csv')
        if set(map(tuple, part[keys].values)) != set(map(tuple, reference[keys].values)):
            raise ValueError('Completed checkpoints have different metric keys')
        frame = frame.merge(part[keys + [col]], on=keys, validate='one_to_one')
        columns.append(col)
        labels.append(f'300M / {step}')
    if not np.isfinite(frame[columns].to_numpy()).all():
        raise ValueError('Missing or nonfinite comparison scores')
    output.mkdir(exist_ok=True, parents=True)
    frame.to_csv(output / 'comparison.csv', index=False)
    folder = output / 'figures'
    folder.mkdir(exist_ok=True)
    colors = ['#747d8c', '#e67e22', '#27ae60', '#1864ab'][:len(columns)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    selections = [(axes[0, 0], frame[frame.task == 'gdp_a1'], 'GDPa1: Spearman', 'setting'),
        (axes[1, 1], frame[frame.task == 'abag-ridge'], 'AB–Ag: local five-fold', 'metric'),
        (axes[1, 0], frame[frame.task.str.startswith('t1-') & (frame.setting == 'unseen_independent') &
                           (frame.metric == 'auroc_mean')], 'T1: unseen-independent AUROC', 'task')]
    for ax, part, title, label in selections:
        if part.empty:
            raise ValueError('Missing plot group: ' + title)
        x, width = np.arange(len(part)), .8 / len(columns)
        for i, col in enumerate(columns):
            ax.bar(x + (i - (len(columns)-1)/2) * width, part[col], width, color=colors[i], label=labels[i])
        ax.set_xticks(x, part[label].str.removeprefix('t1-'), rotation=15)
        ax.set(title=title, ylim=(-.05, 1.))
        ax.grid(axis='y', alpha=.2)
    part = frame[frame.task == 'sceptr-paper'].copy()
    part['shot'] = part.setting.str.removeprefix('shot=').astype(int)
    part = part.sort_values('shot')
    for col, label, color in zip(columns, labels, colors):
        axes[0, 1].plot(part.shot, part[col], marker='o', color=color, label=label)
    axes[0, 1].set(xscale='log', title='SCEPTR: few-shot macro AUROC', xlabel='Support TCRs per target', ylim=(.45, 1.))
    axes[0, 1].grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Frozen representations: retained checkpoints, unequal training budgets')
    for ext in ('pdf', 'png'):
        fig.savefig(folder / ('representation_comparison.' + ext), dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    curve_inputs = {}
    for run, label, color in zip([candidate.TEMPLATE, *sorted(runs, key=lambda p: read(p / 'plan.json')['step'])], labels, colors):
        plan = read(run / 'plan.json')
        path = run / 'paper/results' / plan['paper_method'] / 'tcrvalid/curve_summary.csv'
        curve_inputs[str(path)] = sha(path)
        data = pd.read_csv(path)
        for i, ref in enumerate(('tcrvalid', 'gliph')):
            for j, spike in enumerate((0, 2, 4)):
                part = data[(data.reference == ref) & (data.spike_x == spike) & (data.minsize == 3)]
                if part.empty:
                    raise ValueError('Missing TCR-VALID curve')
                axes[i, j].plot(part.csi_mean, part.precision_mean, marker='.', color=color, label=label)
                axes[i, j].set(title=f'{ref}: {spike}x noise', xlabel='CSI (%)', ylabel='Precision (%)')
                axes[i, j].grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('TCR-VALID: minimum cluster size 3; full curves in per-checkpoint CSVs')
    for ext in ('pdf', 'png'):
        fig.savefig(folder / ('tcrvalid_comparison.' + ext), dpi=180)
    plt.close(fig)
    write(folder / 'evidence.json', dict(created_utc=now(), comparison_sha256=sha(output / 'comparison.csv'),
        inputs={str(run / 'comparison.csv'): sha(run / 'comparison.csv') for run in runs},
        reference_comparison_sha256=sha(candidate.TEMPLATE / 'comparison.csv'), curves=curve_inputs,
        artifacts={path.name: sha(path) for path in folder.iterdir() if path.suffix in ('.pdf', '.png')}))


def verify_result(run):
    candidate.configure()
    publisher.driver = candidate
    step = read(run / 'plan.json')['step']
    publisher.LABEL = f'Ours BERT V12 300M / {step}（冻结表征）'
    if not (run / 'publication.json').exists():
        return publisher.verified_rows(run)
    # A completed publication binds this file's hash. Rechecking must not
    # rewrite its timestamp, label or evidence underneath the old receipt.
    publication = read(run / 'publication.json')
    checks = read(run / 'publication_checks.json')
    if publication['checks_sha256'] != sha(run / 'publication_checks.json'):
        raise ValueError('Published verification receipt changed')
    publisher.LABEL = checks['rows'][0]['label']
    original_write = publisher.write
    def preserve_published_checks(path, value):
        if Path(path) != run / 'publication_checks.json':
            raise ValueError('Unexpected publication verification output')
        if value['rows'] != checks['rows']:
            raise ValueError('Published scores differ from current verification')
    publisher.write = preserve_published_checks
    try:
        return publisher.verified_rows(run)
    finally:
        publisher.write = original_write


def publish_one(run):
    plan, rows = verify_result(run)
    # Keep the candidate's comparison CSV (including its deltas) immutable.
    figures([run], run / 'report')
    publisher.publish(run, plan, rows)
    with (run / 'README.md').open('a') as stream:
        stream.write(f'\n[Comparison PDF]({run}/report/figures/representation_comparison.pdf) · '
                     f'[TCR-VALID PDF]({run}/report/figures/tcrvalid_comparison.pdf)\n')


def sequential(queue):
    with (queue / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(status='checking', queue_pid=os.getpid())
        try:
            manifest = check_manifest(queue)
            current = Path(manifest['existing']['run'])
            state['status'] = 'waiting_for_checkpoint_10336'
            while True:
                refresh(queue, state)
                if (queue / 'STOP').exists():
                    raise RuntimeError('Queue stop requested')
                path = current / 'completion_supervisor.json'
                supervision = read(path) if path.exists() else {}
                if supervision.get('status') == 'complete':
                    if alive(manifest['existing']['driver']):
                        time.sleep(30)
                        continue
                    if read(current / 'publication.json')['status'] != 'published':
                        raise ValueError('10336 publication not complete')
                    verify_result(current)
                    break
                if supervision.get('status') == 'failed':
                    raise RuntimeError('10336 evaluation/publication failed; inspect its logs')
                if not alive(manifest['existing']['supervisor']):
                    raise RuntimeError('10336 completion supervisor disappeared')
                if not (current / 'FINAL_VERIFIED.json').exists() and not alive(manifest['existing']['driver']):
                    raise RuntimeError('10336 driver exited before completion')
                time.sleep(30)
            for item in manifest['checkpoints']:
                run = Path(item['run'])
                if run == current:
                    continue
                check_manifest(queue)
                state.update(status=f'running_checkpoint_{item["step"]}', active_run=str(run))
                sync_documents(queue, f'前序评测完成，开始checkpoint-{item["step"]}的11项评测。')
                with (run / 'entrypoint.log').open('x') as log:
                    process = subprocess.Popen(['bash', str(run / 'entrypoint.sh')], cwd=ROOT,
                        stdout=log, stderr=subprocess.STDOUT)
                    identity = process_identity(process.pid)
                    write(run / 'local_launch.json', dict(started_utc=now(), **identity,
                        plan_sha256=sha(run / 'plan.json'), launched_by=str(queue)))
                    state['active_process'] = identity
                    while True:
                        refresh(queue, state)
                        try:
                            code = process.wait(timeout=30)
                            break
                        except subprocess.TimeoutExpired:
                            if (queue / 'STOP').exists():
                                (run / 'STOP').touch()
                    if code:
                        raise RuntimeError(f'Checkpoint {item["step"]} exited {code}; inspect {run}/entrypoint.log')
                state['status'] = f'publishing_checkpoint_{item["step"]}'
                refresh(queue, state)
                with (run / 'publication.log').open('x') as log:
                    subprocess.run([sys.executable, '-B', str(DRIVER), '--publish-one', str(run)],
                        stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, check=True)
            state['status'] = 'verifying_comparison'
            refresh(queue, state)
            check_manifest(queue)
            runs = [Path(item['run']) for item in manifest['checkpoints']]
            for run in runs:
                verify_result(run)
            figures(runs, queue)
            write(queue / 'FINAL_VERIFIED.json', dict(status='success', finished_utc=now(),
                completed_checkpoints=3, completed_task_groups=33,
                queue_sha256=sha(queue / 'queue.json'), comparison_sha256=sha(queue / 'comparison.csv'),
                figure_evidence_sha256=sha(queue / 'figures/evidence.json'),
                verifications={str(run): sha(run / 'FINAL_VERIFIED.json') for run in runs}))
            state.update(status='complete', active_run=None, active_process=None)
            refresh(queue, state)
            sync_documents(queue, '三个checkpoint共33/33项均完成并独立验收；CSV、PDF及原任务表已更新。')
        except BaseException as error:
            state.update(status='failed', error=repr(error), traceback=traceback.format_exc())
            refresh(queue, state)
            sync_documents(queue, '队列停止，已完成结果保留；失败原因见状态和对应checkpoint日志。')
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', type=Path)
    parser.add_argument('--publish-one', type=Path)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.publish_one:
        if not args.publish_one.is_absolute():
            parser.error('Use absolute paths')
        publish_one(args.publish_one)
    elif args.queue and args.queue.is_absolute():
        if args.report_only:
            refresh(args.queue, read(args.queue / 'status.json'))
        else:
            sequential(args.queue)
    else:
        parser.error('Specify --queue ABS or --publish-one ABS')


if __name__ == '__main__':
    main()
