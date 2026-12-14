"""Independently verify and publish completed V8 1B representation tasks.

Activate pllm; protenix_abtcr/bin/python -B THIS_FILE --run ABS
[--require-all] [--publish]. Metrics come from saved predictions, not a new fit.
"""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import re
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v8_1b_representation as driver
from scripts.downstream.report_bert_v8_v9_final_local import verify_predictions
from scripts.downstream.report_v10_representation_local import metric_entries
from scripts.downstream.publish_diffusion_edit_results import collect, number, render_rows, table_bounds

read, write, sha, now = driver.read, driver.write, driver.sha, driver.now
LABEL = 'Ours BERT V8 R2 1B / 88000（冻结表征）'
REFERENCE = ROOT / 'output/downstream_generation/bert_v8_v9_final300000_local_20261101/comparison.csv'
STATUS_MARKER = 'bert-v8-1b-repr-20261105-status'
EXECUTION_LINK = (str(ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md')
                  + '#bert-v8-1b-repr-20261105')


def update_status(path, message):
    path = Path(path)
    text = path.read_text()
    start, end = f'<!-- {STATUS_MARKER} -->', f'<!-- /{STATUS_MARKER} -->'
    if start not in text or end not in text:
        raise ValueError('Missing live status block: ' + str(path))
    before, tail = text.split(start, 1)
    _, after = tail.split(end, 1)
    text = before + start + '\n' + message + '\n' + end + after
    if path.name == 'PROJECT_PROCESS.md':
        text = re.sub(r'Last updated \(UTC\): [^\n]+',
                      'Last updated (UTC): ' + now(), text, count=1)
    temp = path.with_suffix('.1b_status.tmp')
    temp.write_text(text)
    temp.replace(path)


def publish(run, rows, done):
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
                evidence = run / 'paper/results/bert_v8_1b_step88000/tcrvalid/manifest.json'
                heading = '### §0.2 T2 TCR-VALID' if filename == 'RESULTS.md' else '### T2 TCR-VALID'
                start, end = table_bounds(text, heading)
                if LABEL not in text[start:end]:
                    text = text[:end] + f'\n| {LABEL} | [102 splits与完整曲线]({evidence}) |' + text[end:]
            if text != original:
                history = run / 'publication_history'
                history.mkdir(exist_ok=True)
                (history / (filename + '.' + sha(path) + '.before')).write_text(original)
                temp = path.with_suffix('.1b_repr.tmp')
                temp.write_text(text)
                temp.replace(path)
        write(run / 'publication.json', dict(updated_utc=now(), completed_tasks=done,
            verification_sha256=sha(run / 'verification.json'),
            documents_sha256={str(bench / n): sha(bench / n)
                             for n in ('RESULTS.md', 'RESULTS_SUMMARY.md')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--require-all', action='store_true')
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    plan = driver.suite.assets(run)
    done = [task for task in plan['tasks'] if driver.suite.completed(run, task)]
    if not done or (args.require_all and len(done) != len(plan['tasks'])):
        raise ValueError('Required task completions are missing')
    checks = {task: verify_predictions(run, task) for task in done}
    paper = None
    if any(task in done for task in ('sceptr-paper', 'tcrvalid-paper')):
        from scripts.downstream.verify_tcr_paper_results import verify
        verify(run / 'paper')
        paper = dict(path=str(run / 'paper/verification.json'),
                     sha256=sha(run / 'paper/verification.json'))
    write(run / 'verification.json', dict(status='passed', checked_utc=now(),
        model_sha256=plan['model_sha256'], completed_tasks=done,
        prediction_checks=checks, paper_protocol_verification=paper,
        verifier_sha256=sha(__file__)))
    rows, _, _, _ = collect(run, {**plan, 'tasks': done, 'generation_tasks': []})
    default = f'Ours diffusion/edit V7 / {plan["step"]}（BERT287000 起始）'
    rows = [(heading, label.replace(default, LABEL), path, values)
            for heading, label, path, values in rows]
    if 'abag-ridge' in done:
        path = run / 'abag-ridge/metrics.json'
        data = read(path)['tasks']
        values = [data['binding']['pooled']['pooled'][k] for k in ('auroc', 'auprc')]
        values.append(data['spr']['pooled']['pooled']['spearman'])
        rows.append(('#### Ours Ag+H+L：整体共享 Ridge', LABEL, path, list(map(number, values))))
    if 'sceptr-paper' in done:
        path = run / 'paper/results' / plan['paper_method'] / 'sceptr/metrics.json'
        data = read(path)
        rows.append(('### §0.3 T3 SCEPTR', LABEL, path,
                     [number(data['auroc_by_shot'][str(k)]) for k in (1, 2, 5, 10, 20, 50, 100, 200)]))
    import pandas as pd
    frame = pd.DataFrame(metric_entries(run, done)).rename(columns={'v10_25000': 'v8_1b_88000'})
    if len(frame):
        reference = pd.read_csv(REFERENCE).rename(columns={'v8': 'v8_75m_300000', 'v9': 'v9_75m_300000'})
        reference = reference.drop(columns=['v9_minus_v8'])
        frame = frame.merge(reference, on=['task', 'setting', 'metric'], how='left', validate='one_to_one')
        frame.sort_values(['task', 'setting', 'metric']).to_csv(run / 'comparison.csv', index=False)
    write(run / 'results_index.json', dict(model_sha256=plan['model_sha256'], completed_tasks=done,
        metric_rows=[dict(heading=h, label=n, evidence=str(p), values=v) for h, n, p, v in rows],
        reference=str(REFERENCE), reference_sha256=sha(REFERENCE),
        comparison_limit='1B step88000 vs 75M step300000; unequal stages and pretraining budgets; historical V8 data'))
    if args.publish:
        publish(run, rows, done)
        message = (f'{now()} 1B V8 R2 / 88000已完成并独立验收{len(done)}/11组表征任务，'
                   f'已回填原任务表；[验收]({run / "verification.json"}) · '
                   f'[执行与边界]({EXECUTION_LINK})。与75M最终300000比较保持训练阶段及原协议限制。')
        update_status(ROOT / 'PROJECT_PROCESS.md', message)
        update_status(ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md', message)
        progress = ROOT / 'downstream/benchmark/PROGRESS.md'
        with progress.open('a') as stream:
            stream.write(f'\n{message}\n')
    if len(done) == len(plan['tasks']):
        assert read(run / 'COMPLETE.json')['status'] == 'success'
        write(run / 'FINAL_VERIFIED.json', dict(status='success', at_utc=now(),
            completed_tasks=len(done), model_sha256=plan['model_sha256'], published=args.publish,
            verification_sha256=sha(run / 'verification.json')))
    print('VERIFIED', len(done), '/', len(plan['tasks']), flush=True)


if __name__ == '__main__':
    main()
