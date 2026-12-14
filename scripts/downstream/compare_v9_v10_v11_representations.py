"""Compare saved, verified V9/300000, V10/215604 and V11/300000 results.

Activate pllm, then use the protenix_abtcr Python to run:
python -B /project_c20250601/251105016/project/dllm_test/scripts/downstream/compare_v9_v10_v11_representations.py --out ABS_DIR
Only reads existing evaluation results; writes a new comparison without inference.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import compare_v10_v11_representations as previous

RUNS = {'v9': ROOT / 'output/downstream_generation/bert_v8_v9_final300000_local_20261101',
        **previous.RUNS}
COLUMNS = {'v9': 'v9_300000', **previous.COLUMNS}
read, sha, sources = previous.read, previous.sha, previous.SOURCES


def load_verified(version, root):
    final = read(root / 'FINAL_VERIFIED.json')
    verification = read(root / 'verification.json')
    run = root / version
    plan = read(run / 'plan.json')
    if version == 'v9':
        valid = (final['status'] == 'verified_and_published'
                 and final['tasks_complete'] == 22
                 and final['models'][version] == plan['model_sha256'])
        checks = verification['models'][version]
    else:
        valid = (final['status'] == 'success' and final['completed_tasks'] == 11
                 and final['model_sha256'] == plan['model_sha256']
                 and verification['all_tasks_complete'])
        checks = verification['prediction_checks']
    if (not valid or verification['status'] != 'passed'
            or final['verification_sha256'] != sha(root / 'verification.json')
            or set(checks) != set(plan['tasks']) or len(plan['tasks']) != 11):
        raise ValueError('Incomplete or changed evaluation: ' + version)
    for task in plan['tasks']:
        completion = read(run / task / 'completion.json')
        if (checks[task]['status'] != 'passed' or completion['status'] != 'success'
                or checks[task]['task_completion_sha256'] != sha(run / task / 'completion.json')
                or completion['model_sha256'] != plan['model_sha256']
                or completion['plan_sha256'] != sha(run / 'plan.json')):
            raise ValueError('Changed task identity: ' + version + '/' + task)
        for relative, expected in completion['artifacts_sha256'].items():
            if Path(relative).name in ('metrics.json', 'summary.json', 'model_identity.json'):
                if sha(run / relative) != expected:
                    raise ValueError('Changed metric source: ' + relative)
                sources[str(run / relative)] = expected
    raw = {(r['task'], r['setting'], r['metric']): r['v10_25000']
           for r in previous.metric_entries(run, plan['tasks'])}
    table_path = root / 'comparison.csv'
    with table_path.open() as stream:
        rows = list(csv.DictReader(stream))
    column = 'v9' if version == 'v9' else COLUMNS[version]
    saved = {(r['task'], r['setting'], r['metric']): float(r[column]) for r in rows}
    if set(raw) != set(saved) or any(abs(raw[k] - saved[k]) > 1e-12 for k in raw):
        raise ValueError('Raw metrics differ from published comparison: ' + version)
    sources[str(table_path)] = sha(table_path)
    return plan, raw, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    plans, values = {}, {}
    for version, root in RUNS.items():
        plan, raw, rows = load_verified(version, root)
        plans[version], values[version] = plan, raw
        if version != 'v9':
            if any(abs(values['v9'][(r['task'], r['setting'], r['metric'])]
                       - float(r['v9_300000'])) > 1e-12 for r in rows):
                raise ValueError('V9 references differ: ' + version)
    for version in RUNS:
        if (plans[version]['tasks'] != plans['v9']['tasks']
                or plans[version]['data_sha256'] != plans['v9']['data_sha256']
                or len(plans[version]['data_sha256']) != 242
                or not all(n in plans[version]['protocol_notes'] for n in plans['v9']['protocol_notes'])
                or set(values[version]) != set(values['v9']) or len(values[version]) != 61):
            raise ValueError('Evaluation protocols or metric keys differ: ' + version)
    fields = ['task', 'setting', 'metric', *COLUMNS.values(),
              'v10_minus_v9', 'v11_minus_v9', 'v11_minus_v10']
    with (out / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key in sorted(values['v9']):
            x, y, z = (values[v][key] for v in RUNS)
            writer.writerow(dict(zip(fields, (*key, x, y, z, y-x, z-x, z-y))))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    fig, ax = plt.subplots(figsize=(6.6, 4.4), constrained_layout=True)
    for version in RUNS:
        points = {int(k[1].split('=')[1]): val for k, val in values[version].items()
                  if k[0] == 'sceptr-paper'}
        shots = sorted(points)
        ax.plot(shots, [points[k] for k in shots], marker='o',
                label=f'{version.upper()} / {plans[version]["step"]}')
    ax.set(xscale='log', xlabel='Support TCRs per target', ylabel='Macro AUROC',
           title='SCEPTR: different training data and stages')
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
            raise ValueError('Incomplete or changed TCR-VALID results: ' + version)
        sources[str(scores)] = sha(scores)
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
                               label=f'{version.upper()} / {plans[version]["step"]}')
                axes[i, j].set(title=f'{reference}: {spike}x noise',
                              xlabel='CSI (%)', ylabel='Precision (%)')
                axes[i, j].grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle('TCR-VALID: different training data and stages; minimum cluster size 3')
    for suffix in ('png', 'pdf'):
        fig.savefig(out / ('tcrvalid_comparison.' + suffix), dpi=180)
    plt.close(fig)
    for path in (Path(__file__).resolve(), Path(previous.__file__).resolve()):
        sources[str(path)] = sha(path)
    evidence = dict(status='passed', checked_utc=datetime.now(timezone.utc).isoformat(),
        tasks_per_model=11, aligned_scalar_metrics=61, equal_evaluation_data_files=242,
        raw_metrics_match_existing_csv=True, v9_references_match_raw_metrics=True,
        training_or_inference_invoked=False,
        models={v: dict(step=p['step'], model_sha256=p['model_sha256'],
                       checkpoint_source=p['checkpoint_source']) for v, p in plans.items()},
        limitations=[
            'Checkpoint performance comparison, not an architecture-only ablation or significance test.',
            'V9 and V10 use V9 pretraining data; V11 uses V8 R2 data. Steps and corruption rules differ.',
            'Original GDP reference CV, m396 Fv, local AB-Ag CV and pretraining-exposure limitations remain.',
            'Correlated scalar metrics are not independent task wins; TCR-VALID remains a curve comparison.'
        ], sources_sha256=sources,
        outputs_sha256={str(p): sha(p) for p in out.iterdir() if p.suffix in ('.csv', '.png', '.pdf')})
    (out / 'evidence.json').write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: evidence[k] for k in ('status', 'tasks_per_model',
                     'aligned_scalar_metrics', 'equal_evaluation_data_files')}, indent=2))


if __name__ == '__main__':
    main()
