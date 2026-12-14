"""Score fully verified V12 representation runs without changing their artifacts.

Activate pllm; python -B -m scripts.downstream.representation_selection --run ABS
The composite is an exploratory checkpoint-selection score, not a published
benchmark metric. Every checkpoint must finish the same eleven complete tasks.
"""
from collections import defaultdict
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

TASKS = ('t1-cdr3b', 'tcrvalid-paper', 'sceptr-paper', 'm396',
         't1-others_cdr3b', 't1-cdr3ab', 't1-others_longab', 'uptcr',
         'specificity', 'gdp_a1', 'abag-ridge')
PROTOCOL = dict(schema='bert.representation.selection.v1', tasks=list(TASKS),
    task_weight='equal: 1/11; settings and metrics averaged within each task',
    normalization='AUROC/AP/accuracy/F1 unchanged; MCC/Spearman mapped by (x+1)/2',
    abag='binding mean(AUROC,AP) and normalized SPR Spearman, then equal mean',
    tcrvalid='mean harmonic(precision,CSI) over all 20 original radii, then folds, '
             'minsize=2/3, noise=0..5 and references equally; empty clustering=0',
    sceptr='equal mean of all 8 shot-wise target-macro AUROCs; all 6950 episodes',
    selection_scope='benchmark_development', selection_used_final_test=True,
    direction='max', tie_break='earlier step, then model SHA', save_top_k=3)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


PROTOCOL_SHA256 = digest(PROTOCOL)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def unit(value, signed=False):
    value = float(value)
    if not math.isfinite(value) or not (-1 if signed else 0) <= value <= 1:
        raise ValueError('Nonfinite or out-of-range selection metric')
    return (value + 1) / 2 if signed else value


def mean(values):
    values = list(values)
    if not values:
        raise ValueError('Missing selection metrics')
    return math.fsum(values) / len(values)


def task_scores(entries, tcrvalid):
    """Require the exact fixed 61 scalar settings, plus the full TCR-VALID curve."""
    metrics = {}
    for row in entries:
        key = (row['task'], row['setting'], row['metric'])
        if key in metrics:
            raise ValueError('Duplicate selection metric')
        metrics[key] = row['v10_25000']
    used = set()

    def get(task, setting, metric, signed=False):
        key = (task, setting, metric)
        used.add(key)
        if key not in metrics:
            raise ValueError('Missing selection metric: ' + str(key))
        return unit(metrics[key], signed)

    scores = {'tcrvalid-paper': unit(tcrvalid)}
    for task in TASKS:
        if task.startswith('t1-'):
            scores[task] = mean(get(task, setting, metric)
                for setting in ('seen_test', 'seen_independent', 'unseen_independent')
                for metric in ('auroc_mean', 'auprc_precrec_mean'))
    scores['uptcr'] = mean(get('uptcr', setting, metric)
        for setting in ('few-shot', 'majority', 'zero-shot')
        for metric in ('auroc', 'auprc_average_precision'))
    scores['specificity'] = mean(get('specificity', 'five_fold_mean', metric, metric == 'mcc')
                                 for metric in ('accuracy', 'f1_macro', 'mcc'))
    scores['gdp_a1'] = mean(get('gdp_a1', prop, 'cv_mean_spearman', True)
                            for prop in ('AC-SINS_pH7.4', 'HIC', 'PR_CHO', 'Titer', 'Tm2'))
    scores['m396'] = mean(get('m396', f'{protocol}/{fraction:g}', 'spearman_mean', True)
        for protocol in ('row_reference', 'sequence_grouped')
        for fraction in (.005, .01, .02, .05, .1, .2))
    scores['abag-ridge'] = mean((mean(get('abag-ridge', 'binding/pooled', metric)
        for metric in ('auroc', 'auprc')), get('abag-ridge', 'spr/pooled', 'spearman', True)))
    scores['sceptr-paper'] = mean(get('sceptr-paper', f'shot={shot}', 'macro_auroc')
                                   for shot in (1, 2, 5, 10, 20, 50, 100, 200))
    if used != set(metrics) or set(scores) != set(TASKS):
        raise ValueError('Unexpected selection metrics or tasks')
    return {task: scores[task] for task in TASKS}


def tcrvalid_score(rows):
    groups, seen = defaultdict(list), set()
    radii = defaultdict(set)
    for row in rows:
        reference, noise, fold, minimum = (row['reference'], int(row['spike_x']),
                                          int(row['fold']), int(row['minsize']))
        epsilon = float(row['epsilon'])
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError('Invalid TCR-VALID radius')
        key = reference, noise, fold, minimum
        if (*key, epsilon) in seen:
            raise ValueError('Duplicate TCR-VALID operating point')
        seen.add((*key, epsilon))
        csi = unit(float(row['well_clustered_total']) / 100)
        precision = row['well_clustered']
        if precision == '' or str(precision).lower() == 'nan':
            if csi != 0 or int(row['n_clusters']) != 0:
                raise ValueError('Undefined precision for a nonempty clustering')
            precision = 0.
        else:
            precision = unit(float(precision) / 100)
        groups[key].append(2 * precision * csi / (precision + csi) if precision + csi else 0.)
        radii[reference, noise, fold, minimum].add(epsilon)
    expected = {(reference, noise, fold, minimum)
        for reference in ('tcrvalid', 'gliph') for noise in range(6)
        for fold in (range(1) if noise == 0 else range(1, 11)) for minimum in (2, 3)}
    if set(groups) != expected or any(len(values) != 20 for values in groups.values()):
        raise ValueError('Require all 102 TCR-VALID splits and 4080 operating points')
    for reference, noise, fold, minimum in expected:
        if radii[reference, noise, fold, minimum] != radii[reference, 0, 0, 2]:
            raise ValueError('TCR-VALID original radius grid differs across settings')
    return mean(mean(mean(mean(mean(groups[reference, noise, fold, minimum])
        for fold in (range(1) if noise == 0 else range(1, 11))) for minimum in (2, 3))
        for noise in range(6)) for reference in ('tcrvalid', 'gliph'))


def benchmark_contract(plan):
    """Exclude only the frozen display comparison; all actual input files stay bound."""
    wrappers = {'run_v12_representation_suite.py', 'run_v12_latest_representation.py',
                'run_v12_representation_candidate.py', 'representation_selection.py', 'entrypoint.sh'}
    return digest(dict(tasks=plan['tasks'], code_sha256={path: value
        for path, value in plan['code_sha256'].items() if Path(path).name not in wrappers},
        data_sha256={path: value
        for path, value in plan['data_sha256'].items()
        if Path(path).name != 'reference_best82688_comparison.csv'}))


def score_run(run):
    """Read-only audit of receipts, identities and independently verified artifacts."""
    run = Path(run)
    plan, final, complete, verified = (read(run / name) for name in
        ('plan.json', 'FINAL_VERIFIED.json', 'COMPLETE.json', 'verification.json'))
    model_sha = plan['model_sha256']
    if (tuple(plan['tasks']) != TASKS or final['status'] != 'success'
            or final['completed_tasks'] != 11 or complete['status'] != 'success'
            or complete['completed_tasks'] != 11 or complete['model_sha256'] != model_sha
            or complete['plan_sha256'] != sha(run / 'plan.json')
            or final['verification_sha256'] != sha(run / 'verification.json')
            or verified['status'] != 'passed' or not verified['all_tasks_complete']
            or verified['completed_tasks'] != list(TASKS) or verified['model_sha256'] != model_sha):
        raise ValueError('All eleven tasks must be complete and independently verified')
    evidence = {name: sha(run / name) for name in
        ('plan.json', 'FINAL_VERIFIED.json', 'COMPLETE.json', 'verification.json')}
    for device in ('cpu', 'cuda'):
        gate_path = run / f'{device}_adapter_checks.json'
        gate = read(gate_path)
        if (gate['status'] != 'passed' or gate['plan_sha256'] != evidence['plan.json']
                or gate['model']['step'] != plan['step'] or gate['model']['model_sha256'] != model_sha):
            raise ValueError('Actual V12 architecture gates are missing or belong to another checkpoint')
        evidence[gate_path.name] = sha(gate_path)
    for task in TASKS:
        completion = read(run / task / 'completion.json')
        check = read(run / task / 'verification.json')
        if (completion['status'] != 'success' or completion['task'] != task
                or completion['step'] != plan['step'] or completion['model_sha256'] != model_sha
                or completion['plan_sha256'] != evidence['plan.json']
                or check != verified['checks'][task] or check['status'] != 'passed'
                or check['model_sha256'] != model_sha
                or check['task_completion_sha256'] != sha(run / task / 'completion.json')):
            raise ValueError('Mixed checkpoint identities or invalid task verification')
        for name, expected_sha in completion['artifacts_sha256'].items():
            if not (run / name).resolve().is_relative_to(run.resolve()) or sha(run / name) != expected_sha:
                raise ValueError('Verified task artifact changed: ' + name)
            evidence[name] = expected_sha
        for name in ('completion.json', 'verification.json'):
            evidence[f'{task}/{name}'] = sha(run / task / name)
        if task.startswith('t1-'):
            paths = list((run / task).glob(f'protocol_outputs/*/{task[3:]}/AS/summary.json'))
        elif task == 'uptcr':
            paths = [run / task / 'protocol_outputs' / setting / 'metrics.json'
                     for setting in ('few-shot', 'majority', 'zero-shot')]
        else:
            paths = [run / task / 'metrics.json']
        if (task.startswith('t1-') and len(paths) != 1) or any(
                str(path.relative_to(run)) not in completion['artifacts_sha256'] for path in paths):
            raise ValueError('Selection input is ambiguous or outside verified task artifacts')
    checkpoint = Path(plan['checkpoint']).resolve()
    receipt = read(checkpoint / 'checkpoint_receipt.json')
    if (receipt['status'] != 'complete' or receipt['step'] != plan['step']
            or receipt['files']['model.safetensors'] != model_sha
            or sha(checkpoint / 'model.safetensors') != model_sha):
        raise ValueError('Evaluated checkpoint changed or disappeared')
    folder = run / 'paper/results' / plan['paper_method'] / 'tcrvalid'
    manifest = read(folder / 'manifest.json')
    scores_path = folder / 'all_scores.csv'
    paper_check = verified['checks']['tcrvalid-paper']['paper_check']
    if (paper_check['splits'] != 102 or manifest['splits_complete'] != 102
            or paper_check['manifest_sha256'] != sha(folder / 'manifest.json')
            or manifest['scores_sha256'] != sha(scores_path)):
        raise ValueError('Full TCR-VALID curve verification differs')
    evidence[str(scores_path.relative_to(run))] = sha(scores_path)
    evidence[str((folder / 'manifest.json').relative_to(run))] = sha(folder / 'manifest.json')
    sceptr = run / 'paper/results' / plan['paper_method'] / 'sceptr'
    metrics = read(sceptr / 'metrics.json')
    check = verified['checks']['sceptr-paper']['paper_check']
    if (check['episodes'] != 6950 or metrics['episodes'] != 6950
            or check['metrics_sha256'] != sha(sceptr / 'metrics.json')
            or read(run / 'sceptr-paper/metrics.json') != metrics):
        raise ValueError('SCEPTR metrics differ from the independently verified episodes')
    for name, key in (('query_scores.npy', 'query_scores_sha256'),
                      ('episode_auroc.csv', 'episode_auroc_sha256'),
                      ('distance_manifest.json', 'distance_manifest_sha256')):
        if sha(sceptr / name) != metrics[key]:
            raise ValueError('SCEPTR episode evidence changed')
        evidence[str((sceptr / name).relative_to(run))] = metrics[key]
    evidence[str((sceptr / 'metrics.json').relative_to(run))] = check['metrics_sha256']
    with scores_path.open() as stream:
        tcrvalid = tcrvalid_score(csv.DictReader(stream))
    from scripts.downstream.report_v10_representation_local import metric_entries
    scores = task_scores(metric_entries(run, TASKS), tcrvalid)
    return dict(status='complete', selection_scope='benchmark_development',
        selection_used_final_test=True, protocol_sha256=PROTOCOL_SHA256,
        benchmark_contract_sha256=benchmark_contract(plan), step=plan['step'],
        model_sha256=model_sha, checkpoint=str(checkpoint), evaluation_run=str(run),
        checkpoint_receipt_sha256=sha(checkpoint / 'checkpoint_receipt.json'),
        overall_score=mean(scores.values()), task_scores=scores, evidence_sha256=evidence)


def ranked(results, top_k=3):
    unique = {}
    for result in results:
        if (result['status'] != 'complete' or result['protocol_sha256'] != PROTOCOL_SHA256
                or result['selection_scope'] != 'benchmark_development'
                or result['selection_used_final_test'] is not True
                or set(result['task_scores']) != set(TASKS)
                or unit(result['overall_score']) != mean(unit(v) for v in result['task_scores'].values())):
            raise ValueError('Invalid or partial representation selection result')
        key = result['model_sha256']
        if key in unique and unique[key] != result:
            raise ValueError('Conflicting evaluations for the same model')
        unique[key] = result
    if len({row['benchmark_contract_sha256'] for row in unique.values()}) > 1:
        raise ValueError('Cannot rank different benchmark contracts')
    return sorted(unique.values(), key=lambda row: (-row['overall_score'], row['step'], row['model_sha256']))[:top_k]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = score_run(args.run)
    if args.output:
        write(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != 'evidence_sha256'}, indent=2))


if __name__ == '__main__':
    main()
