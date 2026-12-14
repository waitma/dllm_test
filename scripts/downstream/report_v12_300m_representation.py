"""Verify and publish the fixed 300M V12 eleven-task evaluation.

Activate pllm; protenix_abtcr/bin/python -B THIS_FILE --run ABS [--publish].
Requires all tasks independently completed; preserves existing result cells.
"""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import statistics
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v12_300m_representation as driver
from scripts.downstream import run_v12_representation_suite as shared
from scripts.downstream.publish_diffusion_edit_results import collect, number, render_rows, table_bounds
from scripts.downstream.report_bert_v8_v9_final_local import close

LABEL = 'Ours BERT V12 300M / 10336（冻结表征，2 epochs）'
read, write, sha, now = shared.read, shared.write, shared.sha, shared.now


def grouped_check(run, task, expected):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    groups = defaultdict(list)
    rows = read(run / f'abag-ridge/{task}_lineage_oof.json')
    for row in rows:
        groups[row['lineage']].append(row)
    scores = {}
    for name, items in groups.items():
        y, pred = [row['label'] for row in items], [row['prediction'] for row in items]
        if task == 'binding' and len(set(y)) == 1:
            continue
        scores[name] = float(roc_auc_score(y, pred) if task == 'binding' else spearmanr(y, pred).statistic)
    assert len(rows) == expected['n_oof_rows']
    assert set(scores) == {x['lineage'] for x in expected['per_lineage']}
    for item in expected['per_lineage']:
        close(scores[item['lineage']], item['metric'])
    close(statistics.fmean(scores.values()), expected['mean'])
    close(statistics.stdev(scores.values()) / len(scores) ** .5, expected['sem'])
    return dict(rows=len(rows), lineages=len(scores), status='passed')


def verified_rows(run):
    shared.TASKS = driver.TASKS
    plan = shared.verify(run)
    final = read(run / 'FINAL_VERIFIED.json')
    assert final['status'] == 'success' and final['completed_tasks'] == 11
    assert final['verification_sha256'] == sha(run / 'verification.json')
    assert sha(run / 'checkpoint/model.safetensors') == plan['model_sha256']
    checks = {}
    for task in driver.TASKS:
        assert read(run / task / 'dispatch_status.json')['status'] == 'success'
        completion = read(run / task / 'completion.json')
        assert completion['model_sha256'] == plan['model_sha256']
        assert completion['plan_sha256'] == sha(run / 'plan.json')
        for name, expected in completion['artifacts_sha256'].items():
            assert sha(run / name) == expected, name
        # Reuse the saved independent scores without altering their receipts.
        check = read(run / task / 'verification.json')
        assert check['status'] == 'passed'
        assert check['task_completion_sha256'] == sha(run / task / 'completion.json')
        checks[task] = check
    rows, _, _, _ = collect(run, {**plan, 'generation_tasks': []})
    old = f'Ours diffusion/edit V7 / {plan["step"]}（BERT287000 起始）'
    rows = [(h, label.replace(old, LABEL), path, values) for h, label, path, values in rows]
    path = run / 'abag-ridge/metrics.json'
    data = read(path)['tasks']
    for task in ('binding', 'spr'):
        checks['abag_grouped_' + task] = grouped_check(run, task, data[task]['per_lineage'])
    values = [data['binding']['pooled']['pooled'][k] for k in ('auroc', 'auprc')]
    values.append(data['spr']['pooled']['pooled']['spearman'])
    rows.append(('#### Ours Ag+H+L：整体共享 Ridge', LABEL, path, list(map(number, values))))
    rows.append(('#### Ours 本地分组 Ridge 五折验证', LABEL, path,
        [number(data[t]['per_lineage']['mean']) + ' ± ' + number(data[t]['per_lineage']['sem'])
         for t in ('binding', 'spr')]))
    path = run / 'paper/results' / plan['paper_method'] / 'sceptr/metrics.json'
    scores = read(path)['auroc_by_shot']
    rows.append(('### §0.3 T3 SCEPTR', LABEL, path, [number(scores[str(k)]) for k in (1, 2, 5, 10, 20, 50, 100, 200)]))
    assert len(rows) == 14, [row[0] for row in rows]
    write(run / 'publication_checks.json', dict(status='passed', checked_utc=now(),
        plan_sha256=sha(run / 'plan.json'), verification_sha256=sha(run / 'verification.json'),
        task_checks=checks, rows=[dict(heading=h, label=n, evidence=str(p), values=v) for h, n, p, v in rows]))
    return plan, rows


def figures(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    frame = pd.read_csv(run / 'comparison.csv')
    reference = driver.TEMPLATE
    folder = run / 'figures'
    folder.mkdir(exist_ok=True)
    cols = ['v12_best82688', 'v12_300m_10336']
    labels = ['V12 77M / 82688 (8 epochs)', 'V12 300M / 10336 (2 epochs)']
    colors = ['#747d8c', '#1864ab']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, task, title in [(axes[0, 0], 'gdp_a1', 'GDPa1: Spearman'),
                             (axes[1, 1], 'abag-ridge', 'AB–Ag: local five-fold')]:
        part = frame[frame.task == task]
        x = np.arange(len(part))
        for i, col in enumerate(cols):
            ax.bar(x + (i - .5) * .35, part[col], .35, color=colors[i], label=labels[i])
        names = part.setting.tolist() if task == 'gdp_a1' else ['binding AUROC', 'binding AUPRC', 'SPR Spearman']
        ax.set_xticks(x, names, rotation=15)
        ax.set_title(title)
        ax.set_ylim(-.05, 1.)
        ax.grid(axis='y', alpha=.2)
    part = frame[frame.task == 'sceptr-paper'].copy()
    part['shot'] = part.setting.str.removeprefix('shot=').astype(int)
    part = part.sort_values('shot')
    for i, col in enumerate(cols):
        axes[0, 1].plot(part.shot, part[col], marker='o', color=colors[i], label=labels[i])
    axes[0, 1].set(xscale='log', title='SCEPTR: few-shot macro AUROC', xlabel='Support TCRs per target', ylim=(.45, 1.))
    axes[0, 1].grid(alpha=.2)
    part = frame[(frame.task.str.startswith('t1-')) & (frame.setting == 'unseen_independent') & (frame.metric == 'auroc_mean')]
    x = np.arange(len(part))
    for i, col in enumerate(cols):
        axes[1, 0].bar(x + (i - .5) * .35, part[col], .35, color=colors[i], label=labels[i])
    axes[1, 0].set_xticks(x, part.task.str.removeprefix('t1-'), rotation=15)
    axes[1, 0].set(title='T1: unseen-independent AUROC', ylim=(0, 1.))
    axes[1, 0].axhline(.5, color='gray', linestyle=':', linewidth=1)
    axes[1, 0].grid(axis='y', alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Frozen representations — unequal pretraining budgets', fontsize=14)
    for ext in ('pdf', 'png'):
        fig.savefig(folder / ('representation_comparison.' + ext), dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for base, label, color in zip((reference, run), labels, colors):
        p = read(base / 'plan.json')
        data = pd.read_csv(base / 'paper/results' / p['paper_method'] / 'tcrvalid/curve_summary.csv')
        for i, ref in enumerate(('tcrvalid', 'gliph')):
            for j, spike in enumerate((0, 2, 4)):
                part = data[(data.reference == ref) & (data.spike_x == spike) & (data.minsize == 3)]
                axes[i, j].plot(part.csi_mean, part.precision_mean, marker='.', label=label, color=color)
                axes[i, j].set(title=f'{ref}: {spike}x noise', xlabel='CSI (%)', ylabel='Precision (%)')
                axes[i, j].grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('TCR-VALID: min cluster size 3; full curves in saved CSVs')
    for ext in ('pdf', 'png'):
        fig.savefig(folder / ('tcrvalid_comparison.' + ext), dpi=180)
    plt.close(fig)
    write(folder / 'evidence.json', dict(comparison_sha256=sha(run / 'comparison.csv'),
        model_sha256=read(run / 'plan.json')['model_sha256'],
        artifacts={p.name: sha(p) for p in folder.iterdir() if p.suffix in ('.png', '.pdf')}))


def render_one(text, filename, row):
    if filename == 'RESULTS_SUMMARY.md' and row[0] == '### §0.3 T3 SCEPTR':
        row = ('### T3 SCEPTR', *row[1:])
    if row[0] != '#### GDPa1：':
        return render_rows(text, [row])
    if filename == 'RESULTS_SUMMARY.md':
        offset = text.index('#### GDPa1：Spearman')
        return text[:offset] + render_rows(text[offset:], [row])
    # The canonical GDP section starts with a separate four-property paper table.
    # Our five-property reference-CV results belong to the following property table.
    offset = text.index('#### GDPa1：属性回归，参考流程 CV')
    start = text.index('\n| 属性 | n |', offset) + 1
    end = text.index('\n\n', start)
    lines = text[start:end].splitlines()
    assert len(lines) == 7
    assert [line.split('|')[1].strip() for line in lines[2:]] == [
        'AC-SINS pH7.4', 'HIC', 'PR_CHO', 'Titer', 'Tm2（附加）']
    _, label, evidence, values = row
    assert len(values) == 5
    lines[0] += f' [{label}]({evidence}) |'
    lines[1] += ' ---: |'
    for i, value in enumerate(values, 2):
        lines[i] += ' ' + value + ' |'
    return text[:start] + '\n'.join(lines) + text[end:]


def publish(run, plan, rows):
    bench = ROOT / 'downstream/benchmark'
    with (ROOT / 'output/downstream_generation/v5_native_best_20261008/results_update.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        updated = {}
        for name in ('RESULTS.md', 'RESULTS_SUMMARY.md'):
            path = bench / name
            original = text = path.read_text()
            assert LABEL not in text, 'Already published; inspect receipt instead of appending again'
            for row in rows:
                text = render_one(text, name, row)
            heading = '### §0.2 T2 TCR-VALID' if name == 'RESULTS.md' else '### T2 TCR-VALID'
            start, end = table_bounds(text, heading)
            evidence = run / 'paper/results' / plan['paper_method'] / 'tcrvalid/manifest.json'
            text = text[:end] + f'\n| {LABEL} | [102 splits与完整曲线]({evidence}) |' + text[end:]
            # Remove exactly the new rows/column and require byte-identical old content.
            stripped = []
            in_new_column = False
            for line in text.splitlines():
                if line.startswith('| 属性') and LABEL in line:
                    in_new_column = True
                if in_new_column and line.startswith('|'):
                    line = line[:line.rfind('|', 0, len(line)-1)+1]
                elif in_new_column:
                    in_new_column = False
                if LABEL not in line:
                    stripped.append(line)
            assert '\n'.join(stripped) + ('\n' if text.endswith('\n') else '') == original, name
            history = run / 'publication_history'
            history.mkdir(exist_ok=True)
            (history / (name + '.' + sha(path) + '.before')).write_text(original)
            updated[path] = text
        for path, text in updated.items():
            temporary = path.with_suffix('.300m.tmp')
            temporary.write_text(text)
            temporary.replace(path)
    write(run / 'publication.json', dict(status='published', at_utc=now(), rows_per_document=len(rows)+1,
        original_cells_unchanged=True, checks_sha256=sha(run / 'publication_checks.json'),
        documents={str(p): sha(p) for p in updated}))
    driver.sync_documents(run, '全部11/11项独立验收，300M与77M对照及PDF已生成，新结果已回填原任务表。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    assert args.run.is_absolute()
    plan, rows = verified_rows(args.run)
    figures(args.run)
    with (args.run / 'README.md').open('a') as stream:
        stream.write(f'\n[Comparison PDF]({args.run}/figures/representation_comparison.pdf) · '
                     f'[TCR-VALID PDF]({args.run}/figures/tcrvalid_comparison.pdf)\n')
    if args.publish:
        publish(args.run, plan, rows)
    print('Verified 11 tasks; comparison figures generated', flush=True)


if __name__ == '__main__':
    main()
