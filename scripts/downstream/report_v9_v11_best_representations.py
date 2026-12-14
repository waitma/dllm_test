"""Verify saved best-checkpoint predictions and compare with the three prior models.

Activate pllm; use protenix_abtcr Python with --run ABS [--publish --require-all].
Publication requires all 22 tasks and independent prediction/paper verification.
"""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import re
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream.report_v10_representation_local import metric_entries
from scripts.downstream.report_bert_v8_v9_final_local import verify_predictions
from scripts.downstream.publish_diffusion_edit_results import collect, number, render_rows, table_bounds
from scripts.downstream import run_v9_v11_best_representations as driver

read, write, sha, now = driver.read, driver.write, driver.sha, driver.now
REFERENCE = ROOT / 'output/diagnostics/v9_300000_v10_215604_v11_300000_20261108'
REF_RUNS = {
    'V9 / 300000': ROOT / 'output/downstream_generation/bert_v8_v9_final300000_local_20261101/v9',
    'V10 / 215604': ROOT / 'output/downstream_generation/bert_v10_step215604_repr_local_20261106/v10',
    'V11 / 300000': ROOT / 'output/downstream_generation/bert_v11_a5_step300000_repr_20261107/v11',
}
MARKER = 'v9-v11-best-representation-20261108-status'
ANCHOR = 'v9-v11-best-representation-20261108'


def plot_results(root, done):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    folder = root / 'figures'
    folder.mkdir(exist_ok=True)
    models = dict(REF_RUNS)
    models.update({f'{v.upper()} best / {driver.STEPS[v]}': root / v for v in driver.SOURCES})
    if all('sceptr-paper' in tasks for tasks in done.values()):
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        for label, run in models.items():
            plan = read(run / 'plan.json')
            values = read(run / 'paper/results' / plan['paper_method'] / 'sceptr/metrics.json')['auroc_by_shot']
            shots = sorted(map(int, values))
            ax.plot(shots, [values[str(k)] for k in shots], marker='o', label=label)
        ax.set(xscale='log', xlabel='Support TCRs per target', ylabel='Macro AUROC',
               title='SCEPTR: fixed checkpoints; training data and stages differ')
        ax.grid(alpha=.2)
        ax.legend()
        for suffix in ('png', 'pdf'):
            fig.savefig(folder / ('sceptr_comparison.' + suffix), dpi=180)
        plt.close(fig)
    if all('tcrvalid-paper' in tasks for tasks in done.values()):
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
        for label, run in models.items():
            plan = read(run / 'plan.json')
            frame = pd.read_csv(run / 'paper/results' / plan['paper_method'] / 'tcrvalid/curve_summary.csv')
            for i, reference in enumerate(('tcrvalid', 'gliph')):
                for j, spike in enumerate((0, 2, 4)):
                    part = frame[(frame.reference == reference) & (frame.spike_x == spike)
                                 & (frame.minsize == 3)].sort_values('epsilon')
                    axes[i, j].plot(part.csi_mean, part.precision_mean, marker='.', label=label)
                    axes[i, j].set(title=f'{reference}: {spike}x noise', xlabel='CSI (%)', ylabel='Precision (%)')
                    axes[i, j].grid(alpha=.2)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle('TCR-VALID: fixed checkpoints; minimum cluster size 3')
        for suffix in ('png', 'pdf'):
            fig.savefig(folder / ('tcrvalid_comparison.' + suffix), dpi=180)
        plt.close(fig)


def sync_status(root, stamp):
    link = str(ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md') + '#' + ANCHOR
    message = (stamp + ' V9 best71868与V11 A5 best63800的22/22组表征评测全部完成，'
               '保存预测重评分和paper协议复核通过，已发布独立best行及五checkpoint对照。'
               '[执行与完整结果](' + link + ')。')
    for path in (ROOT / 'PROJECT_PROCESS.md', ROOT / 'downstream/benchmark/PROGRESS.md'):
        text = path.read_text()
        text, count = re.subn(r'<!-- ' + MARKER + r' -->[\s\S]*?<!-- /' + MARKER + r' -->',
            '<!-- ' + MARKER + ' -->\n' + message + '\n<!-- /' + MARKER + ' -->', text, count=1)
        if count != 1:
            raise ValueError('Missing status marker: ' + str(path))
        if path.name == 'PROJECT_PROCESS.md':
            text = re.sub(r'Last updated \(UTC\): [^\n]+', 'Last updated (UTC): ' + stamp, text, count=1)
        temporary = path.with_suffix('.best_status.tmp')
        temporary.write_text(text)
        temporary.replace(path)
    path = ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md'
    text = path.read_text()
    start = text.index('当前：', text.index('<a id="' + ANCHOR + '">'))
    end = text.index('\n\n', start)
    text = text[:start] + (f'当前：{stamp} 全部22/22组完成、独立复核并发布。'
        f'[完整报告]({root / "README.md"}) · [五checkpoint逐指标对照]({root / "comparison.csv"}) · '
        f'[最终验收]({root / "FINAL_VERIFIED.json"})。') + text[end:]
    temporary = path.with_suffix('.best_status.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--require-all', action='store_true')
    args = parser.parse_args()
    root = args.run.resolve()
    driver.shared.SOURCES = driver.SOURCES
    import pandas as pd
    checks, done, plans, rows, paper_rows = {}, {}, {}, [], []
    for version in driver.SOURCES:
        run, plan = driver.shared.verify(root, version)
        plans[version] = plan
        done[version] = [t for t in driver.TASKS if driver.shared.complete(root, version, t)]
        if (args.require_all or args.publish) and len(done[version]) != 11:
            raise ValueError('All 22 tasks are required for final verification/publication')
        checks[version] = {t: verify_predictions(run, t) for t in done[version]}
        if all(t in done[version] for t in ('sceptr-paper', 'tcrvalid-paper')):
            from scripts.downstream.verify_tcr_paper_results import verify
            verify(run / 'paper')
        label = f'Ours BERT {version.upper()} / {plan["step"]}（冻结表征，开发探针best）'
        task_rows, _, _, _ = collect(run, {**plan, 'tasks': done[version], 'generation_tasks': []})
        default = f'Ours diffusion/edit V7 / {plan["step"]}（BERT287000 起始）'
        rows += [(h, n.replace(default, label), p, v) for h, n, p, v in task_rows]
        if 'abag-ridge' in done[version]:
            path = run / 'abag-ridge/metrics.json'
            data = read(path)['tasks']
            values = [data['binding']['pooled']['pooled'][k] for k in ('auroc', 'auprc')]
            values += [data['spr']['pooled']['pooled']['spearman']]
            rows.append(('#### Ours Ag+H+L：整体共享 Ridge', label, path, list(map(number, values))))
        if 'sceptr-paper' in done[version]:
            path = run / 'paper/results' / plan['paper_method'] / 'sceptr/metrics.json'
            data = read(path)['auroc_by_shot']
            rows.append(('### §0.3 T3 SCEPTR', label, path,
                         [number(data[str(k)]) for k in (1, 2, 5, 10, 20, 50, 100, 200)]))
        if 'tcrvalid-paper' in done[version]:
            paper_rows.append((label, run / 'paper/results' / plan['paper_method'] / 'tcrvalid/manifest.json'))
    all_complete = all(len(tasks) == 11 for tasks in done.values())
    if all_complete and read(root / 'COMPLETE.json')['status'] != 'success':
        raise ValueError('Missing successful driver completion')
    verification = dict(status='passed', checked_utc=now(), models=checks,
        all_tasks_complete=all_complete, completed_tasks=sum(map(len, done.values())),
        verifier_sha256=sha(__file__))
    write(root / 'verification.json', verification)
    evidence = read(REFERENCE / 'evidence.json')
    reference_path = REFERENCE / 'comparison.csv'
    if evidence['status'] != 'passed' or sha(reference_path) != evidence['outputs_sha256'][str(reference_path)]:
        raise ValueError('Verified three-checkpoint reference changed')
    frame = pd.read_csv(reference_path)[['task', 'setting', 'metric', 'v9_300000', 'v10_215604', 'v11_300000']]
    for version in driver.SOURCES:
        raw = pd.DataFrame(metric_entries(root / version, done[version]))
        column = f'{version}_best{driver.STEPS[version]}'
        if all_complete:
            keys = ['task', 'setting', 'metric']
            if len(raw) != 61 or set(map(tuple, raw[keys].values)) != set(map(tuple, frame[keys].values)):
                raise ValueError('Incomplete or different scalar metric keys: ' + version)
            current_splits = read(root / version / 'm396/metrics.json')['splits']
            reference_run = REF_RUNS['V9 / 300000' if version == 'v9' else 'V11 / 300000']
            reference_splits = read(reference_run / 'm396/metrics.json')['splits']
            split_keys = ('split_protocol', 'train_fraction', 'train_index_sha256', 'test_index_sha256')
            if len(current_splits) != 12 or any(
                    any(a[k] != b[k] for k in split_keys) for a, b in zip(current_splits, reference_splits)):
                raise ValueError('m396 split membership differs: ' + version)
        if len(raw):
            frame = frame.merge(raw.rename(columns={'v10_25000': column}),
                                on=['task', 'setting', 'metric'], how='left', validate='one_to_one')
        else:
            frame[column] = float('nan')
    frame['v9_best_minus_final'] = frame.v9_best71868 - frame.v9_300000
    frame['v11_best_minus_final'] = frame.v11_best63800 - frame.v11_300000
    frame.to_csv(root / 'comparison.csv', index=False)
    write(root / 'results_index.json', dict(models={v: dict(step=p['step'], model_sha256=p['model_sha256'],
        completed_tasks=done[v]) for v, p in plans.items()},
        metric_rows=[dict(heading=h, label=n, evidence=str(p), values=v) for h, n, p, v in rows],
        reference_sha256=sha(reference_path), reference_evidence_sha256=sha(REFERENCE / 'evidence.json')))
    plot_results(root, done)
    text = '# V9 best71868 / V11 A5 best63800：既有表征任务评测\n\n'
    text += f'已完成并独立复核 {sum(map(len, done.values()))}/22 组。两个best均按训练内开发探针预先固定。\n\n'
    text += '原下游数据、划分、种子、头预算及末层观测残基读出保持；训练数据、架构和步数不同，不能作纯架构消融。GDP参考CV、m396 Fv、AB–Ag补充五折及预训练暴露限制保留，单次点估计无显著性结论。\n\n'
    text += '| 任务 | 设置 | 指标 | V9 / 300000 | V10 / 215604 | V11 / 300000 | V9 best / 71868 | V11 best / 63800 |\n'
    text += '|---|---|---|---:|---:|---:|---:|---:|\n'
    columns = ['v9_300000', 'v10_215604', 'v11_300000', 'v9_best71868', 'v11_best63800']
    for row in frame.to_dict('records'):
        text += '| ' + ' | '.join([row['task'], row['setting'], row['metric'],
            *['—' if pd.isna(row[k]) else number(row[k]) for k in columns]]) + ' |\n'
    text += f'\n[计划]({root / "plan.json"}) · [实时状态]({root / "summary.json"}) · [独立重评分]({root / "verification.json"})\n'
    (root / 'README.md').write_text(text)
    if args.publish:
        bench = ROOT / 'downstream/benchmark'
        lock_path = ROOT / 'output/downstream_generation/v5_native_best_20261008/results_update.lock'
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for filename in ('RESULTS.md', 'RESULTS_SUMMARY.md'):
                path = bench / filename
                original = text = path.read_text()
                for row in rows:
                    if filename == 'RESULTS_SUMMARY.md' and row[0] == '### §0.3 T3 SCEPTR':
                        row = ('### T3 SCEPTR', *row[1:])
                    if row[0] == '#### GDPa1：':
                        heading = '#### GDPa1：属性回归，参考流程 CV' if filename == 'RESULTS.md' else '#### GDPa1：Spearman'
                        offset = text.index(heading)
                        text = text[:offset] + render_rows(text[offset:], [row])
                    else:
                        text = render_rows(text, [row])
                for label, artifact in paper_rows:
                    heading = '### §0.2 T2 TCR-VALID' if filename == 'RESULTS.md' else '### T2 TCR-VALID'
                    start, end = table_bounds(text, heading)
                    if label not in text[start:end]:
                        text = text[:end] + f'\n| {label} | [102 splits与完整曲线]({artifact}) |' + text[end:]
                if text != original:
                    history = root / 'publication_history'
                    history.mkdir(exist_ok=True)
                    (history / (filename + '.' + sha(path) + '.before')).write_text(original)
                    temp = path.with_suffix('.best_repr.tmp')
                    temp.write_text(text)
                    temp.replace(path)
            stamp = now()
            write(root / 'publication.json', dict(updated_utc=stamp, completed_tasks=22,
                verification_sha256=sha(root / 'verification.json'),
                documents_sha256={str(bench / n): sha(bench / n) for n in ('RESULTS.md', 'RESULTS_SUMMARY.md')}))
            write(root / 'FINAL_VERIFIED.json', dict(status='success', completed_utc=stamp,
                completed_tasks=22, models={v: p['model_sha256'] for v, p in plans.items()},
                verification_sha256=sha(root / 'verification.json'), published=True))
            sync_status(root, stamp)
    print('VERIFIED', sum(map(len, done.values())), '/ 22', flush=True)


if __name__ == '__main__':
    main()
