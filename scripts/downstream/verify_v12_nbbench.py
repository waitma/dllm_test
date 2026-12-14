"""Independently verify V12 NbBench predictions, selection and raw row alignment.

Activate pllm; protenix_abtcr/bin/python -B THIS_FILE --run ABS [--step N --task T].
No model is trained here. Raw test/validation labels are reloaded from frozen
CSV files; test scores and validation-only head selection are recomputed.
"""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v12_nbbench as driver


def independent_metrics(task, labels, logits):
    import numpy as np
    from scipy.stats import spearmanr
    from scipy.special import expit, softmax
    from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite saved logits')
    if task.startswith('thermo'):
        values = logits.reshape(-1)
        return dict(spearman=float(spearmanr(labels, values).statistic), rmse=float(np.mean((values-labels)**2)**.5))
    if task in ('SARS-CoV-2', 'hIL6'):
        values = expit(logits.reshape(-1))
        pred = (values >= .5).astype(int)
    else:
        values = expit(logits[:, 1]) if task == 'Paratope' else softmax(logits, axis=1)[:, 1]
        pred = np.argmax(logits, axis=1)
    result = dict(auroc=float(roc_auc_score(labels, values)), auprc=float(average_precision_score(labels, values)), accuracy=float(accuracy_score(labels, pred)))
    if task == 'Paratope':
        result.update(softmax_auroc=float(roc_auc_score(labels, softmax(logits, axis=1)[:, 1])),
                      softmax_auprc=float(average_precision_score(labels, softmax(logits, axis=1)[:, 1])))
    return result


def saved_prediction(path, task, split):
    import numpy as np
    data = driver.frame(task, split)
    saved = np.load(path)
    if task == 'Paratope':
        labels = np.concatenate([np.asarray(y) for y in data['targets']])
        row_ids = np.concatenate([np.full(len(y), i) for i, y in enumerate(data['targets'])])
        position = np.concatenate([np.arange(len(y)) for y in data['targets']])
        if not np.array_equal(saved['position'], position):
            raise ValueError('Residue coordinates include padding, missing or reordered residues')
    else:
        labels = np.asarray(data['targets'])
        row_ids = np.arange(len(labels))
    # Heads train on FP32 temperatures. Check the exact FP32 conversion of the
    # original CSV, rather than rejecting legitimate decimal roundoff.
    labels = labels.astype(saved['y'].dtype)
    if not np.array_equal(saved['y'], labels) or not np.array_equal(saved['row_id'], row_ids):
        raise ValueError('Saved predictions do not match original split rows/labels')
    if len(saved['logits']) != len(labels):
        raise ValueError('Missing predictions')
    return independent_metrics(task, labels, saved['logits']), len(labels)


def same(actual, expected):
    import numpy as np
    if set(actual) != set(expected) or any(not np.isfinite(v) or abs(v-expected[k]) > 1e-6 for k, v in actual.items()):
        raise ValueError(f'Independent re-score differs: {actual} vs {expected}')


def verify_task(run, step, task):
    import numpy as np
    plan = driver.verify_plan(run)
    out = run / f'step{step}' / task
    scores, evidence, total = [], {}, 0
    for seed in driver.SEEDS:
        folder = out / f'seed{seed}'
        metric = driver.read(folder / 'metrics.json')
        if (metric['status'] != 'complete' or metric['step'] != step or metric['seed'] != seed
                or metric['task'] != task or metric['test_used_for_head_selection'] is not False
                or metric['plan_sha256'] != driver.sha(run / 'plan.json')
                or metric['model_sha256'] != plan['checkpoints'][str(step)]['model_sha256']):
            raise ValueError('Task/model/selection identity mismatch')
        for name, expected in metric['files_sha256'].items():
            if driver.sha(folder / name) != expected:
                raise ValueError('Task artifact changed')
            evidence[str((folder / name).relative_to(run))] = expected
        score, rows = saved_prediction(folder / 'test_predictions.npz', task, 'test')
        same(score, metric['test'])
        validation, _ = saved_prediction(folder / 'validation_predictions.npz', task, 'val')
        history = driver.read(folder / 'train_history.json')
        if not history or [x['update'] for x in history] != sorted(set(x['update'] for x in history)):
            raise ValueError('Invalid validation history')
        key = lambda row: -row['validation']['rmse'] if task.startswith('thermo') else row['validation']['accuracy']
        selected = max(history, key=key)
        if metric['best_update'] != selected['update']:
            raise ValueError('Head was not chosen by validation alone')
        same(validation, selected['validation'])
        scores.append(score)
        total += rows
        evidence[str((folder / 'metrics.json').relative_to(run))] = driver.sha(folder / 'metrics.json')
    summary = driver.read(out / 'metrics.json')
    mean = {k: float(np.mean([v[k] for v in scores])) for k in scores[0]}
    std = {k: float(np.std([v[k] for v in scores], ddof=0)) for k in scores[0]}
    same(mean, summary['mean'])
    same(std, summary['std'])
    evidence[str((out / 'metrics.json').relative_to(run))] = driver.sha(out / 'metrics.json')
    result = dict(status='passed', checked_utc=driver.now(), step=step, task=task,
        seeds=list(driver.SEEDS), model_sha256=metric['model_sha256'], plan_sha256=driver.sha(run / 'plan.json'),
        prediction_rows_checked=total, original_split_order=True, no_padding_scored=True,
        validation_only_head_selection=True, evidence_sha256=evidence)
    driver.write(out / 'VERIFIED.json', result)
    return result


def final_report(run):
    plan = driver.verify_plan(run)
    results, checks = {}, {}
    for step in driver.STEPS:
        results[step] = {}
        for task in driver.TASKS:
            checks[f'{step}/{task}'] = verify_task(run, step, task)
            results[step][task] = driver.read(run / f'step{step}' / task / 'metrics.json')
    path = run / 'comparison.csv'
    with path.open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['task', 'metric'] + [f'{step}_{kind}' for step in driver.STEPS for kind in ('mean', 'std')])
        for task in driver.TASKS:
            for metric in results[driver.STEPS[0]][task]['mean']:
                writer.writerow([task, metric] + [results[step][task][kind][metric] for step in driver.STEPS for kind in ('mean', 'std')])
    with (run / 'all_seed_metrics.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'task', 'seed', 'metric', 'value'])
        for step in driver.STEPS:
            for task in driver.TASKS:
                for seed in driver.SEEDS:
                    values = driver.read(run / f'step{step}' / task / f'seed{seed}/metrics.json')['test']
                    writer.writerows([step, task, seed, k, v] for k, v in values.items())
    text = '# V12 纳米抗体四checkpoint完整结果\n\n'
    text += f'更新：{driver.now()}。四类六端点、四份checkpoint、三个seed：24/24端点、72/72种子完成并独立验收。\n\n'
    text += '原始split不变，骨干冻结，仅验证集选头；本地读出/seed/推理适配，不能称逐字节论文复现。\n\n'
    text += '| 任务 / 指标 | 82688 | 109000 | 110000 | 182000 |\n|---|---:|---:|---:|---:|\n'
    for task in driver.TASKS:
        metric = 'spearman' if task.startswith('thermo') else 'auroc'
        text += '| ' + ' | '.join([f'{task} / {metric}', *[f'{results[step][task]["mean"][metric]:.6f} ± {results[step][task]["std"][metric]:.6f}' for step in driver.STEPS]]) + ' |\n'
    text += '\nParatope主AUROC使用作者sigmoid(logit1)；标准softmax AUROC/AP在完整CSV另列。标准差为三seed总体标准差(ddof=0)。\n\n'
    text += f'[完整指标CSV]({path}) · [逐seed指标]({run / "all_seed_metrics.csv"}) · [冻结计划]({run / "plan.json"})\n'
    (run / 'README.md').write_text(text)
    driver.write(run / 'FINAL_VERIFIED.json', dict(status='passed', checked_utc=driver.now(),
        endpoints=24, seed_evaluations=72, plan_sha256=driver.sha(run / 'plan.json'), checks=checks,
        outputs_sha256={name: driver.sha(run / name) for name in ('comparison.csv', 'all_seed_metrics.csv', 'README.md')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--step', type=int, choices=driver.STEPS)
    parser.add_argument('--task', choices=driver.TASKS)
    args = parser.parse_args()
    if args.task:
        if args.step is None:
            parser.error('--task requires --step')
        verify_task(args.run, args.step, args.task)
    else:
        final_report(args.run)


if __name__ == '__main__':
    main()
