"""Compare the verified V10/215604 and V11/300000 representation evaluations.

Activate pllm, then run with the protenix_abtcr Python:
python -B /project_c20250601/251105016/project/dllm_test/scripts/downstream/compare_v10_v11_representations.py --out ABS_DIR
Reads existing predictions/metrics only; never trains, evaluates a model or updates rankings.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream.report_v10_representation_local import metric_entries

RUNS = {
    'v10': ROOT / 'output/downstream_generation/bert_v10_step215604_repr_local_20261106',
    'v11': ROOT / 'output/downstream_generation/bert_v11_a5_step300000_repr_20261107',
}
COLUMNS = {'v10': 'v10_215604', 'v11': 'v11_300000'}
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    SOURCES[str(path)] = sha(path)
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    plans, values = {}, {}
    for version, root in RUNS.items():
        final = read(root / 'FINAL_VERIFIED.json')
        verification = read(root / 'verification.json')
        run = root / version
        plan = plans[version] = read(run / 'plan.json')
        if (final['status'] != 'success' or final['completed_tasks'] != 11
                or final['verification_sha256'] != sha(root / 'verification.json')
                or final['model_sha256'] != plan['model_sha256']
                or verification['status'] != 'passed' or not verification['all_tasks_complete']):
            raise ValueError('Unverified evaluation: ' + version)
        for task in plan['tasks']:
            completion = read(run / task / 'completion.json')
            if (sha(run / task / 'completion.json')
                    != verification['prediction_checks'][task]['task_completion_sha256']
                    or completion['model_sha256'] != plan['model_sha256']
                    or completion['plan_sha256'] != sha(run / 'plan.json')):
                raise ValueError('Changed task/model identity: ' + task)
            for relative, expected in completion['artifacts_sha256'].items():
                if Path(relative).name in ('metrics.json', 'summary.json', 'model_identity.json'):
                    if sha(run / relative) != expected:
                        raise ValueError('Changed metric source: ' + relative)
                    SOURCES[str(run / relative)] = expected
        # Reuse the existing raw-metric extractor; its historical value-column
        # name is independent of the checkpoint being read.
        raw = {(r['task'], r['setting'], r['metric']): r['v10_25000']
               for r in metric_entries(run, plan['tasks'])}
        with (root / 'comparison.csv').open() as stream:
            table = {(r['task'], r['setting'], r['metric']): float(r[COLUMNS[version]])
                     for r in csv.DictReader(stream)}
        if set(raw) != set(table) or any(abs(raw[k] - table[k]) > 1e-12 for k in raw):
            raise ValueError('Summary differs from raw task metrics: ' + version)
        SOURCES[str(root / 'comparison.csv')] = sha(root / 'comparison.csv')
        values[version] = raw
    if (plans['v10']['tasks'] != plans['v11']['tasks']
            or plans['v10']['data_sha256'] != plans['v11']['data_sha256']
            or not all(n in plans['v11']['protocol_notes'] for n in plans['v10']['protocol_notes'])
            or set(values['v10']) != set(values['v11']) or len(values['v10']) != 61):
        raise ValueError('Evaluation inputs, protocols or metric keys differ')
    fields = ['task', 'setting', 'metric', 'v10_215604', 'v11_300000', 'v11_minus_v10']
    with (out / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key in sorted(values['v10']):
            x, y = values['v10'][key], values['v11'][key]
            writer.writerow(dict(zip(fields, (*key, x, y, y - x))))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    for version, root in RUNS.items():
        label = version.upper() + ' / ' + str(plans[version]['step'])
        points = {int(k[1].split('=')[1]): v for k, v in values[version].items()
                  if k[0] == 'sceptr-paper'}
        shots = sorted(points)
        ax.plot(shots, [points[k] for k in shots], marker='o', label=label)
    ax.set(xscale='log', xlabel='Support TCRs per target', ylabel='Macro AUROC',
           title='SCEPTR: different training data and stages', ylim=(.58, .81))
    ax.grid(alpha=.2)
    ax.legend()
    for suffix in ('png', 'pdf'):
        fig.savefig(out / ('sceptr_comparison.' + suffix), dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for version, root in RUNS.items():
        folder = root / version / 'paper/results' / plans[version]['paper_method'] / 'tcrvalid'
        manifest = read(folder / 'manifest.json')
        scores = folder / 'all_scores.csv'
        if manifest['splits_complete'] != 102 or manifest['scores_sha256'] != sha(scores):
            raise ValueError('Incomplete or changed TCR-VALID results')
        SOURCES[str(scores)] = sha(scores)
        frame = pd.read_csv(scores).groupby(
            ['reference', 'spike_x', 'minsize', 'epsilon'], as_index=False).agg(
                precision_mean=('well_clustered', 'mean'),
                csi_mean=('well_clustered_total', 'mean'))
        frame.to_csv(out / (version + '_tcrvalid_curve_summary.csv'), index=False)
        for i, reference in enumerate(('tcrvalid', 'gliph')):
            for j, spike in enumerate((0, 2, 4)):
                part = frame[(frame.reference == reference) & (frame.spike_x == spike)
                             & (frame.minsize == 3)].sort_values('epsilon')
                axes[i, j].plot(part.csi_mean, part.precision_mean, marker='.',
                               label=version.upper() + ' / ' + str(plans[version]['step']))
                axes[i, j].set(title=f'{reference}: {spike}x noise',
                              xlabel='CSI (%)', ylabel='Precision (%)')
                axes[i, j].grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle('TCR-VALID: different training data and stages; minimum cluster size 3')
    for suffix in ('png', 'pdf'):
        fig.savefig(out / ('tcrvalid_comparison.' + suffix), dpi=180)
    plt.close(fig)
    limitations = [
        'Checkpoint performance comparison; not an architecture-only controlled experiment.',
        'V10 step215604 uses V9 data (train9198999); V11 step300000 uses V8 R2 data (train6533037).',
        'Negative sequence corruption differs: label-independent in V10; clean negative context in V11.',
        'Both retain the same evaluation data, splits, seeds and task-head recipes/budgets; feature dimensions differ.',
        'GDP reference CV, m396 Fv adaptation, AB-Ag local five-fold and pretraining-exposure limitations remain.',
        'Metrics are correlated; do not interpret scalar counts as independent task wins or significance.',
        'TCR-VALID remains a curve comparison over all102 splits, not a selected scalar operating point.',
    ]
    SOURCES[str(Path(__file__).resolve())] = sha(__file__)
    evidence = dict(status='passed', checked_utc=datetime.now(timezone.utc).isoformat(),
        tasks_per_model=11, aligned_scalar_metrics=61, equal_evaluation_data_files=242,
        raw_metrics_match_existing_csv=True, training_or_inference_invoked=False,
        models={k: dict(step=p['step'], model_sha256=p['model_sha256']) for k, p in plans.items()},
        limitations=limitations, sources_sha256=SOURCES,
        outputs_sha256={str(p): sha(p) for p in out.iterdir() if p.suffix in ('.csv', '.png', '.pdf')})
    (out / 'evidence.json').write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: evidence[k] for k in ('status', 'tasks_per_model',
        'aligned_scalar_metrics', 'equal_evaluation_data_files')}, indent=2))


if __name__ == '__main__':
    main()
