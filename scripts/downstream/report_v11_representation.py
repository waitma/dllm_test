"""Verify, summarize, and publish completed V11 A5 representation evaluations.

Activate pllm/protenix_abtcr; python -B THIS_FILE --run ABS [--publish]
[--require-all]. Saved predictions are independently rescored before publication.
Existing V8/V9 final300000 scores are references; V9 uses different cleaned data.
"""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v11_representation as driver
from scripts.downstream.report_bert_v8_v9_final_local import verify_predictions
from scripts.downstream.publish_diffusion_edit_results import collect, number, render_rows, table_bounds

read, write, sha, now = driver.read, driver.write, driver.sha, driver.now
REFERENCE = ROOT / 'output/downstream_generation/bert_v8_v9_final300000_local_20261101'
LABEL = 'Ours BERT V11 A5 / 300000（冻结表征，全层global）'


def plot_results(root, run, done):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    folder = root / 'figures'
    folder.mkdir(exist_ok=True)
    models = [('V11 A5 / 300000', run)]
    models += [(version.upper() + ' / 300000', REFERENCE / version) for version in ('v9', 'v8')]
    if 'sceptr-paper' in done:
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        for label, base in models:
            plan = read(base / 'plan.json')
            values = read(base / 'paper/results' / plan['paper_method'] / 'sceptr/metrics.json')['auroc_by_shot']
            shots = sorted(map(int, values))
            ax.plot(shots, [values[str(k)] for k in shots], marker='o', label=label)
        ax.set(xscale='log', xlabel='Support TCRs per target', ylabel='Macro AUROC',
               title='SCEPTR: final checkpoints at step300000', ylim=(.45, 1.))
        ax.axhline(.5, color='gray', linestyle=':', linewidth=1)
        ax.grid(alpha=.2); ax.legend()
        for suffix in ('png', 'pdf'):
            fig.savefig(folder / ('sceptr_comparison.' + suffix), dpi=180)
        plt.close(fig)
    if 'tcrvalid-paper' in done:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
        for label, base in models:
            plan = read(base / 'plan.json')
            frame = pd.read_csv(base / 'paper/results' / plan['paper_method'] / 'tcrvalid/curve_summary.csv')
            for i, reference in enumerate(('tcrvalid', 'gliph')):
                for j, spike in enumerate((0, 2, 4)):
                    part = frame[(frame.reference == reference) & (frame.spike_x == spike) & (frame.minsize == 3)]
                    axes[i, j].plot(part.csi_mean, part.precision_mean, marker='.', label=label)
                    axes[i, j].set(title=f'{reference}: {spike}x noise', xlabel='CSI (%)', ylabel='Precision (%)')
                    axes[i, j].grid(alpha=.2)
        axes[0, 0].legend()
        fig.suptitle('TCR-VALID: final checkpoints at step300000')
        for suffix in ('png', 'pdf'):
            fig.savefig(folder / ('tcrvalid_comparison.' + suffix), dpi=180)
        plt.close(fig)


def metric_entries(run, done):
    entries = []

    def add(task, setting, metric, value):
        entries.append(dict(task=task, setting=setting, metric=metric, v11_300000=float(value)))

    for task in done:
        out = run / task
        if task.startswith('t1-'):
            track = task[3:]
            data = read(next(out.glob(f'protocol_outputs/*/{track}/AS/summary.json')))
            for setting in ('seen_test', 'seen_independent', 'unseen_independent'):
                for key in ('auroc_mean', 'auprc_precrec_mean'):
                    add(task, setting, key, data['eval_sets'][setting]['local'][key])
        elif task == 'uptcr':
            for setting in ('few-shot', 'majority', 'zero-shot'):
                data = read(out / 'protocol_outputs' / setting / 'metrics.json')
                for key in ('auroc', 'auprc_average_precision'):
                    add(task, setting, key, data[key])
        elif task == 'specificity':
            for key, value in read(out / 'metrics.json')['mean'].items():
                add(task, 'five_fold_mean', key, value)
        elif task == 'gdp_a1':
            for prop, values in read(out / 'metrics.json')['properties'].items():
                add(task, prop, 'cv_mean_spearman', values['legacy_reference']['cv_mean_spearman'])
        elif task == 'm396':
            for split in read(out / 'metrics.json')['splits']:
                add(task, f"{split['split_protocol']}/{split['train_fraction']:g}",
                    'spearman_mean', split['spearman_mean'])
        elif task == 'abag-ridge':
            data = read(out / 'metrics.json')['tasks']
            for name, keys in [('binding', ('auroc', 'auprc')), ('spr', ('spearman',))]:
                for key in keys:
                    add(task, name + '/pooled', key, data[name]['pooled']['pooled'][key])
        elif task == 'sceptr-paper':
            for shot, value in read(out / 'metrics.json')['auroc_by_shot'].items():
                add(task, 'shot=' + shot, 'macro_auroc', value)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--require-all', action='store_true')
    args = parser.parse_args()
    root = args.run.resolve()
    run, plan = driver.shared.verify(root, driver.VERSION)
    done = [task for task in driver.TASKS if driver.shared.complete(root, driver.VERSION, task)]
    if args.require_all and len(done) != len(driver.TASKS):
        raise ValueError('All eleven task completions are required')
    if not done:
        raise ValueError('No completed tasks to verify')
    checked = {task: verify_predictions(run, task) for task in done}
    paper_receipt = None
    if any(task in done for task in ('sceptr-paper', 'tcrvalid-paper')):
        from scripts.downstream.verify_tcr_paper_results import verify
        verify(run / 'paper')
        paper_receipt = dict(path=str(run / 'paper/verification.json'),
                             sha256=sha(run / 'paper/verification.json'),
                             results=read(run / 'paper/verification.json'))
    write(root / 'verification.json', dict(status='passed', checked_utc=now(),
        completed_tasks=done, prediction_checks=checked, model_sha256=plan['model_sha256'],
        paper_protocol_verification=paper_receipt,
        verifier_sha256=sha(__file__), all_tasks_complete=len(done) == len(driver.TASKS)))
    rows, _, _, _ = collect(run, {**plan, 'tasks': done, 'generation_tasks': []})
    default = f'Ours diffusion/edit V7 / {plan["step"]}（BERT287000 起始）'
    rows = [(heading, label.replace(default, LABEL), path, values)
            for heading, label, path, values in rows]
    if 'abag-ridge' in done:
        path = run / 'abag-ridge/metrics.json'
        data = read(path)['tasks']
        values = [data['binding']['pooled']['pooled'][key] for key in ('auroc', 'auprc')]
        values.append(data['spr']['pooled']['pooled']['spearman'])
        rows.append(('#### Ours Ag+H+L：整体共享 Ridge', LABEL, path, list(map(number, values))))
    if 'sceptr-paper' in done:
        path = run / 'paper/results' / plan['paper_method'] / 'sceptr/metrics.json'
        data = read(path)
        rows.append(('### §0.3 T3 SCEPTR', LABEL, path,
                     [number(data['auroc_by_shot'][str(k)]) for k in (1, 2, 5, 10, 20, 50, 100, 200)]))
    import pandas as pd
    entries = metric_entries(run, done)
    frame = pd.DataFrame(entries)
    reference_path = REFERENCE / 'comparison.csv'
    if len(frame):
        reference = pd.read_csv(reference_path).rename(columns={'v8': 'v8_300000', 'v9': 'v9_300000'})
        reference = reference.drop(columns=['v9_minus_v8'])
        frame = frame.merge(reference, on=['task', 'setting', 'metric'], how='left', validate='one_to_one')
        frame.sort_values(['task', 'setting', 'metric']).to_csv(root / 'comparison.csv', index=False)
    write(root / 'results_index.json', dict(model_sha256=plan['model_sha256'], completed_tasks=done,
        metric_rows=[dict(heading=h, label=n, evidence=str(p), values=v) for h, n, p, v in rows],
        reference_comparison=str(reference_path), reference_sha256=sha(reference_path),
        comparison_limit='V11 A5 and V8/V9 step300000; V9 uses different cleaned pretraining data; single-run comparison'))
    plot_results(root, run, done)
    text = '# V11 A5 / step300000：全部表征任务本地评测\n\n'
    text += f'已完成并复核 {len(done)}/{len(driver.TASKS)} 组。固定用户指定V11 A5最终权重，模型骨干冻结；原任务划分、随机种子、头预算及最终层读出保持。\n\n'
    text += '下表V8/V9为已有最终300000步结果；V11沿用V8 R2历史数据，V9的数据清理范围不同，单次对照不能证明架构收益。GDP、m396、AB–Ag和预训练暴露等原协议限制保持。\n\n'
    if len(frame):
        text += '| 任务 | 设置 | 指标 | V11 A5 / 300000 | V9 / 300000 | V8 / 300000 |\n'
        text += '|---|---|---|---:|---:|---:|\n'
        for row in frame.sort_values(['task', 'setting', 'metric']).to_dict('records'):
            values = ['—' if pd.isna(row[k]) else number(row[k])
                      for k in ('v11_300000', 'v9_300000', 'v8_300000')]
            text += '| ' + ' | '.join([row['task'], row['setting'], row['metric'], *values]) + ' |\n'
    text += '\n任务产物：\n\n'
    for task in driver.TASKS:
        state = '完成并验收' if task in done else '待完成'
        text += f'- {task}：{state}；[产物]({run / task})\n'
    if 'tcrvalid-paper' in done:
        path = run / 'paper/results' / plan['paper_method'] / 'tcrvalid/manifest.json'
        text += f'\nTCR-VALID使用全部102 splits，以[完整precision–CSI曲线及manifest]({path})为结果，不用单个点代替整套任务。\n'
        text += f'\n![TCR-VALID曲线]({root / "figures/tcrvalid_comparison.png"})\n'
    if 'sceptr-paper' in done:
        text += f'\n![SCEPTR曲线]({root / "figures/sceptr_comparison.png"})\n'
    text += f'\n[计划]({root / "plan.json"}) · [实时状态]({root / "summary.json"}) · [逐指标CSV]({root / "comparison.csv"}) · [独立重评分]({root / "verification.json"})\n'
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
                        heading = ('#### GDPa1：属性回归，参考流程 CV' if filename == 'RESULTS.md'
                                   else '#### GDPa1：Spearman')
                        offset = text.index(heading)
                        text = text[:offset] + render_rows(text[offset:], [row])
                    else:
                        text = render_rows(text, [row])
                if 'tcrvalid-paper' in done:
                    evidence = run / 'paper/results' / plan['paper_method'] / 'tcrvalid/manifest.json'
                    heading = '### §0.2 T2 TCR-VALID' if filename == 'RESULTS.md' else '### T2 TCR-VALID'
                    start, end = table_bounds(text, heading)
                    if LABEL not in text[start:end]:
                        text = text[:end] + f'\n| {LABEL} | [102 splits与完整曲线]({evidence}) |' + text[end:]
                if text != original:
                    history = root / 'publication_history'
                    history.mkdir(exist_ok=True)
                    (history / (filename + '.' + sha(path) + '.before')).write_text(original)
                    temporary = path.with_suffix('.v10_repr.tmp')
                    temporary.write_text(text)
                    temporary.replace(path)
            write(root / 'publication.json', dict(updated_utc=now(), completed_tasks=done,
                verification_sha256=sha(root / 'verification.json'),
                documents_sha256={str(bench / n): sha(bench / n) for n in ('RESULTS.md', 'RESULTS_SUMMARY.md')}))
    if len(done) == len(driver.TASKS):
        assert read(root / 'COMPLETE.json')['status'] == 'success'
        write(root / 'FINAL_VERIFIED.json', dict(status='success', at_utc=now(),
            completed_tasks=len(done), model_sha256=plan['model_sha256'],
            verification_sha256=sha(root / 'verification.json'), published=args.publish))
    print('VERIFIED', len(done), '/', len(driver.TASKS), flush=True)


if __name__ == '__main__':
    main()
