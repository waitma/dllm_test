"""Verify and publish final V8/V9 representation results in existing task tables.

Activate pllm/protenix_abtcr; python -B THIS_FILE --run ABS [--publish].
Completed tasks alone are eligible. Saved predictions are independently rescored;
the full paper-task verifier checks shared episodes and all 102 clustering splits.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, average_precision_score
from scripts.downstream.run_bert_v8_v9_final_local import complete, read, sha, write, TASKS
from scripts.downstream.publish_diffusion_edit_results import collect, render_rows, number, table_bounds


def close(actual, expected, tolerance=1e-7):
    if not np.isfinite(actual) or abs(actual - expected) > tolerance:
        raise ValueError(f'Prediction-derived metric disagrees: {actual} vs {expected}')


def verify_predictions(run, task):
    out = run / task
    metric = read(out / 'metrics.json') if (out / 'metrics.json').exists() else None
    checked = 0
    if task == 'specificity':
        df = pd.read_csv(out / 'oof_predictions.csv')
        for item in metric['folds']:
            part = df[df.fold == item['fold']]
            scores = dict(accuracy=accuracy_score(part.y_true, part.y_pred),
                          f1_macro=f1_score(part.y_true, part.y_pred, average='macro'),
                          mcc=matthews_corrcoef(part.y_true, part.y_pred))
            for k, value in scores.items():
                close(value, item[k])
            checked += len(part)
    elif task == 'gdp_a1':
        for prop, values in metric['properties'].items():
            data = np.load(out / prop / 'legacy_oof.npz')
            score = np.mean([spearmanr(data['y_transformed'][data['fold'] == fold],
                                      data['prediction'][data['fold'] == fold]).statistic
                             for fold in np.unique(data['fold'])])
            close(float(score), values['legacy_reference']['cv_mean_spearman'])
            checked += len(data['prediction'])
    elif task == 'm396':
        for split in metric['splits']:
            folder = out / f"{split['split_protocol']}_{split['train_fraction']:g}"
            data = np.load(folder / 'predictions.npz')
            score = np.mean([spearmanr(data['y_true'][:, i], data['prediction'][:, i]).statistic
                             for i in range(data['y_true'].shape[1])])
            close(float(score), split['spearman_mean'])
            checked += len(data['test_index'])
    elif task.startswith('t1-'):
        for path in out.rglob('predictions.csv'):
            data = pd.read_csv(path)
            scores = read(path.with_name('metrics.json'))['metrics']
            close(roc_auc_score(data.label, data.score), scores['auroc'])
            close(average_precision_score(data.label, data.score), scores['average_precision_sklearn'])
            checked += len(data)
        assert checked > 0
    elif task == 'uptcr':
        for setting in ('few-shot', 'majority', 'zero-shot'):
            folder = out / 'protocol_outputs' / setting
            data = pd.read_csv(folder / 'predictions.csv')
            scores = read(folder / 'metrics.json')
            # UpTCR retains the source schema: some splits use lowercase label.
            label = 'Label' if 'Label' in data.columns else 'label'
            if not data[label].isin([0, 1]).all():
                raise ValueError('Invalid UpTCR binary labels')
            close(roc_auc_score(data[label], data['prediction']), scores['auroc'])
            close(average_precision_score(data[label], data['prediction']), scores['auprc_average_precision'])
            checked += len(data)
    elif task == 'abag-ridge':
        for name in ('binding', 'spr'):
            data = read(out / (name + '_pooled_oof.json'))
            y, pred = [np.asarray([row[k] for row in data]) for k in ('label', 'prediction')]
            scores = metric['tasks'][name]['pooled']['pooled']
            if name == 'binding':
                close(roc_auc_score(y, pred), scores['auroc'])
                close(average_precision_score(y, pred), scores['auprc'])
            else:
                close(float(spearmanr(y, pred).statistic), scores['spearman'])
            checked += len(data)
    return dict(status='passed', prediction_rows_checked=checked,
                task_completion_sha256=sha(out / 'completion.json'))


def plot_papers(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = root / 'figures'
    output.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for version in ('v8', 'v9'):
        run = root / version
        plan = read(run / 'plan.json')
        path = run / 'paper/results' / plan['paper_method'] / 'sceptr/metrics.json'
        if path.exists():
            data = read(path)['auroc_by_shot']
            shots = sorted(map(int, data))
            ax.plot(shots, [data[str(k)] for k in shots], marker='o', label=version.upper() + ' final 300000')
    ax.set(xscale='log', xlabel='Support TCRs per target', ylabel='Macro AUROC')
    ax.legend(); ax.grid(alpha=.2)
    fig.savefig(output / 'sceptr_final_comparison.png', dpi=180)
    fig.savefig(output / 'sceptr_final_comparison.pdf')
    plt.close(fig)
    if not all((root / v / 'tcrvalid-paper/completion.json').exists() for v in ('v8', 'v9')):
        return
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for version in ('v8', 'v9'):
        run = root / version; plan = read(run / 'plan.json')
        path = run / 'paper/results' / plan['paper_method'] / 'tcrvalid/curve_summary.csv'
        frame = pd.read_csv(path)
        for i, reference in enumerate(('tcrvalid', 'gliph')):
            for j, spike in enumerate((0, 2, 4)):
                subset = frame[(frame.reference == reference) & (frame.spike_x == spike) & (frame.minsize == 3)]
                axes[i, j].plot(subset.csi_mean, subset.precision_mean, marker='.', label=version.upper())
                axes[i, j].set(title=f'{reference}: {spike}x noise', xlabel='CSI (%)', ylabel='Precision (%)')
                axes[i, j].grid(alpha=.2)
    axes[0, 0].legend()
    fig.savefig(output / 'tcrvalid_final_comparison.png', dpi=180)
    fig.savefig(output / 'tcrvalid_final_comparison.pdf')
    plt.close(fig)


def comparison_table(root, index):
    """Keep paired task metrics in a downloadable CSV, without a synthetic score."""
    rows = []

    def add(task, setting, metric, a, b):
        rows.append(dict(task=task, setting=setting, metric=metric,
                         v8=float(a), v9=float(b), v9_minus_v8=float(b-a)))

    shared = set(index['v8']['completed_tasks']) & set(index['v9']['completed_tasks'])
    for task in shared:
        out = {v: root / v / task for v in ('v8', 'v9')}
        if task.startswith('t1-'):
            track = task[3:]
            data = {v: read(next(out[v].glob(f'protocol_outputs/*/{track}/AS/summary.json'))) for v in out}
            for setting in ('seen_test', 'seen_independent', 'unseen_independent'):
                for k in ('auroc_mean', 'auprc_precrec_mean'):
                    add(task, setting, k, *[data[v]['eval_sets'][setting]['local'][k] for v in out])
        elif task == 'uptcr':
            for setting in ('few-shot', 'majority', 'zero-shot'):
                data = {v: read(out[v] / 'protocol_outputs' / setting / 'metrics.json') for v in out}
                for k in ('auroc', 'auprc_average_precision'):
                    add(task, setting, k, *[data[v][k] for v in out])
        elif task in ('specificity', 'gdp_a1', 'm396', 'abag-ridge', 'sceptr-paper'):
            data = {v: read(out[v] / 'metrics.json') for v in out}
            if task == 'specificity':
                for k in ('accuracy', 'f1_macro', 'mcc'):
                    add(task, 'five_fold_mean', k, *[data[v]['mean'][k] for v in out])
            elif task == 'gdp_a1':
                for prop in data['v8']['properties']:
                    add(task, prop, 'cv_mean_spearman',
                        *[data[v]['properties'][prop]['legacy_reference']['cv_mean_spearman'] for v in out])
            elif task == 'm396':
                for i, split in enumerate(data['v8']['splits']):
                    other = data['v9']['splits'][i]
                    assert all(split[k] == other[k] for k in ('split_protocol', 'train_fraction',
                               'train_index_sha256', 'test_index_sha256'))
                    add(task, f"{split['split_protocol']}/{split['train_fraction']:g}",
                        'spearman_mean', split['spearman_mean'], other['spearman_mean'])
            elif task == 'abag-ridge':
                for name, keys in [('binding', ('auroc', 'auprc')), ('spr', ('spearman',))]:
                    for k in keys:
                        add(task, name + '/pooled', k, *[data[v]['tasks'][name]['pooled']['pooled'][k] for v in out])
            else:
                for shot in ('1', '2', '5', '10', '20', '50', '100', '200'):
                    add(task, 'shot=' + shot, 'macro_auroc', *[data[v]['auroc_by_shot'][shot] for v in out])
    if rows:
        pd.DataFrame(rows).sort_values(['task', 'setting', 'metric']).to_csv(root / 'comparison.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--wait-for-completion', action='store_true')
    args = parser.parse_args(); root = args.run.resolve()
    if args.wait_for_completion:
        write(root / 'finalizer_launch.json', dict(pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat()))
        while not (root / 'COMPLETE.json').exists():
            time.sleep(20)
        os.execv(sys.executable, [sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                 '--run', str(root), *(['--publish'] if args.publish else [])])
    checks, rows, paper_rows, index = {}, [], [], {}
    for version in ('v8', 'v9'):
        run = root / version; plan = read(run / 'plan.json')
        done = [task for task in TASKS if complete(root, version, task)]
        checks[version] = {task: verify_predictions(run, task) for task in done}
        label = f'Ours BERT {version.upper()} / 300000（冻结表征，最终权重）'
        core_rows, _, _, _ = collect(run, {**plan, 'tasks': done, 'generation_tasks': []})
        default = 'Ours diffusion/edit V7 / 300000（BERT287000 起始）'
        rows.extend((h, n.replace(default, label), p, v) for h, n, p, v in core_rows)
        if 'abag-ridge' in done:
            path = run / 'abag-ridge/metrics.json'; d = read(path)['tasks']
            values = [d['binding']['pooled']['pooled'][k] for k in ('auroc', 'auprc')]
            values.append(d['spr']['pooled']['pooled']['spearman'])
            rows.append(('#### Ours Ag+H+L：整体共享 Ridge', label, path, list(map(number, values))))
        for task, subtask, filename in [('sceptr-paper', 'sceptr', 'metrics.json'),
                                        ('tcrvalid-paper', 'tcrvalid', 'manifest.json')]:
            if task not in done:
                continue
            path = run / 'paper/results' / plan['paper_method'] / subtask / filename
            if subtask == 'sceptr':
                d = read(path)
                rows.append(('### §0.3 T3 SCEPTR', label, path,
                             [number(d['auroc_by_shot'][str(k)]) for k in (1, 2, 5, 10, 20, 50, 100, 200)]))
            else:
                paper_rows.append((label, path))
        index[version] = dict(model_sha256=plan['model_sha256'], completed_tasks=done,
                             metric_rows=[dict(heading=h, label=n, evidence=str(p), values=v)
                                          for h, n, p, v in rows if version.upper() in n])
        if all(task in done for task in ('sceptr-paper', 'tcrvalid-paper')):
            from scripts.downstream.verify_tcr_paper_results import verify
            verify(run / 'paper')
    write(root / 'verification.json', dict(status='passed', checked_utc=datetime.now(timezone.utc).isoformat(),
          models=checks, completion_scope='Only task completions present at verification time',
          verifier_sha256=sha(__file__)))
    write(root / 'results_index.json', index)
    comparison_table(root, index)
    if all('sceptr-paper' in index[v]['completed_tasks'] for v in ('v8', 'v9')):
        plot_papers(root)
    if args.publish:
        bench = ROOT / 'downstream/benchmark'
        lock_path = ROOT / 'output/downstream_generation/v5_native_best_20261008/results_update.lock'
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for filename in ('RESULTS.md', 'RESULTS_SUMMARY.md'):
                path = bench / filename; original = text = path.read_text()
                for row in rows:
                    if filename == 'RESULTS_SUMMARY.md' and row[0] == '### §0.3 T3 SCEPTR':
                        row = ('### T3 SCEPTR', *row[1:])
                    if row[0] == '#### GDPa1：':
                        heading = ('#### GDPa1：属性回归，参考流程 CV' if filename == 'RESULTS.md'
                                   else '#### GDPa1：Spearman')
                        offset = text.index(heading)
                        text = text[:offset] + render_rows(text[offset:], [row])
                    else:
                        text = render_rows(text, [row])
                for label, evidence in paper_rows:
                    heading = '### §0.2 T2 TCR-VALID' if filename == 'RESULTS.md' else '### T2 TCR-VALID'
                    start, end = table_bounds(text, heading)
                    if label not in text[start:end]:
                        text = text[:end] + f'\n| {label} | [102 splits与完整曲线]({evidence}) |' + text[end:]
                if text != original:
                    folder = root / 'publication_history'
                    folder.mkdir(exist_ok=True)
                    (folder / (filename + '.' + sha(path) + '.before')).write_text(original)
                    temporary = path.with_suffix(f'.final_repr_{os.getpid()}.tmp')
                    temporary.write_text(text)
                    temporary.replace(path)
            write(root / 'publication.json', dict(updated_utc=datetime.now(timezone.utc).isoformat(),
                  task_counts={v: len(index[v]['completed_tasks']) for v in index},
                  verification_sha256=sha(root / 'verification.json'),
                  documents_sha256={str(bench / name): sha(bench / name) for name in ('RESULTS.md', 'RESULTS_SUMMARY.md')}))
        if all(len(index[v]['completed_tasks']) == len(TASKS) for v in index):
            assert read(root / 'COMPLETE.json')['status'] == 'success'
            receipt = root / 'FINAL_VERIFIED.json'
            if not receipt.exists():
                stamp = datetime.now(timezone.utc).isoformat()
                note = (f'\n\n{stamp} V8/V9最终300000步本地同协议表征评测22/22成功；'
                        '全部任务完成身份/产物SHA核验，AB与binding保存预测独立复算、'
                        '两版TCR-VALID全部102 splits与SCEPTR全部6950 episodes验收通过。'
                        f'[结果索引]({root / "results_index.json"})、'
                        f'[复核]({root / "verification.json"})、'
                        f'[SCEPTR曲线]({root / "figures/sceptr_final_comparison.png"})、'
                        f'[TCR-VALID曲线]({root / "figures/tcrvalid_final_comparison.png"})。'
                        '新分数已回填两份结果页的原任务表；未重新选择预训练checkpoint或修改原训练。\n')
                with (bench / 'EVALUATION_PROCESS.md').open('a') as stream:
                    stream.write(note)
                short = (f'\n{stamp} V8/V9最终300000步本地表征22/22完成并复核，原任务表已更新。'
                         f'[执行与验收]({bench / "EVALUATION_PROCESS.md"}#v8-v9-final-local-20261101)。\n')
                for path in (bench / 'PROGRESS.md', ROOT / 'PROJECT_PROCESS.md'):
                    with path.open('a') as stream:
                        stream.write(short)
                write(receipt, dict(status='verified_and_published', completed_utc=stamp,
                      models={v: index[v]['model_sha256'] for v in index}, tasks_complete=22,
                      publication_sha256=sha(root / 'publication.json'),
                      verification_sha256=sha(root / 'verification.json')))
    print(json.dumps({v: len(index[v]['completed_tasks']) for v in index}))


if __name__ == '__main__':
    main()
