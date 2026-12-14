"""Publish independently verified V12 NbBench results without changing baselines.

Activate pllm; downstream Python -B THIS_FILE --run ABS. Requires all 24
endpoint verifications and 72 seed evaluations. Raw run reports remain intact.
"""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v12_nbbench as driver


def publish(run):
    plan = driver.verify_plan(run)
    final = driver.read(run / 'FINAL_VERIFIED.json')
    if (final['status'] != 'passed' or final['endpoints'] != 24
            or final['seed_evaluations'] != 72 or final['plan_sha256'] != driver.sha(run / 'plan.json')):
        raise ValueError('Complete independent acceptance is required')
    for name, digest in final['outputs_sha256'].items():
        if driver.sha(run / name) != digest:
            raise ValueError('Final report changed after acceptance')
    evidence = {}
    columns = ('SARS-CoV-2', 'hIL6', 'Paratope', 'thermo-seq', 'thermo-tm', 'polyreaction')
    rows = []
    for step in driver.STEPS:
        tasks = {}
        for task in driver.TASKS:
            checked = final['checks'][f'{step}/{task}']
            if checked['status'] != 'passed' or checked['model_sha256'] != plan['checkpoints'][str(step)]['model_sha256']:
                raise ValueError('Checkpoint/endpoint identity mismatch')
            for name, digest in checked['evidence_sha256'].items():
                if driver.sha(run / name) != digest:
                    raise ValueError('Accepted prediction or metric changed')
                evidence[name] = digest
            tasks[task] = driver.read(run / f'step{step}' / task / 'metrics.json')
        summary = run / f'step{step}/summary.json'
        driver.write(summary, dict(status='independently_verified', step=step,
            model_sha256=plan['checkpoints'][str(step)]['model_sha256'],
            plan_sha256=driver.sha(run / 'plan.json'), endpoints=tasks,
            note='Same checkpoint in every column; three seeds, population std ddof=0; local adaptation [L]'))
        evidence[str(summary.relative_to(run))] = driver.sha(summary)
        cells = []
        for task in columns:
            metric = 'spearman' if task.startswith('thermo') else 'auroc'
            cells.append(f'{tasks[task]["mean"][metric]:.3f} ± {tasks[task]["std"][metric]:.3f}')
        rows.append('| ' + ' | '.join([f'**[Ours V12 {step}]({summary}) [L]**', *cells]) + ' |')
    owner = ROOT / 'downstream/benchmark/RESULTS.md'
    text = owner.read_text()
    start, end = '<!-- nbbench-selected-20261106 -->', '<!-- /nbbench-selected-20261106 -->'
    a, b = text.index(start), text.index(end)+len(end)
    old = text[a:b]
    baseline_rows = [s for s in old.splitlines() if '[P]' in s and s.startswith('|')]
    # All Ours rows form the final contiguous table block.
    current_rows = [s for s in old.splitlines() if s.startswith('| **') and 'Ours' in s]
    if not current_rows:
        raise ValueError('Missing Ours table block')
    new = old.replace('\n'.join(current_rows), '\n'.join(rows))
    new = re.sub(r'本地旧sklearn单seed结果不并入本表。V12四份checkpoint[^\n]*',
        '本地旧sklearn单seed结果不并入本表。V12四份checkpoint采用[L]本地冻结骨干任务头适配，'
        '六端点三seed均已独立验收；V12残基均值读出、BF16冻结推理与本地补充seed等差异见任务文档§4.3。', new)
    new = new.replace('本地旧sklearn单seed结果不并入本表，Ours尚未执行。',
        '本地旧sklearn单seed结果不并入本表。V12四份checkpoint采用[L]本地冻结骨干任务头适配，六端点三seed均已独立验收，协议差异见任务文档§4.3。')
    note_start, note_end = '<!-- v12-nbbench-results -->', '<!-- /v12-nbbench-results -->'
    note = (f'{note_start}\n\nV12各行均为单份checkpoint的三seed均值±总体标准差，'
        '原始split不变，仅验证集选头；本轮test参与四份已指定权重的效果比较，属于选点开发证据。'
        'Paratope主列遵循作者sigmoid(logit1)，标准softmax AUROC/AP另见完整指标。'
        '原始数据自身的重复、近邻和数量差异仍适用，不能直接据此宣称严格论文复现或独立盲测领先。\n\n'
        f'[完整四权重对照]({run / "README.md"}) · [全部指标]({run / "comparison.csv"}) · '
        f'[72种子明细]({run / "all_seed_metrics.csv"}) · [独立验收]({run / "FINAL_VERIFIED.json"})。\n\n{note_end}')
    if note_start in new:
        new = re.sub(re.escape(note_start)+r'[\s\S]*?'+re.escape(note_end), lambda _: note, new)
    else:
        new = new.replace(end, note+'\n'+end)
    if baseline_rows != [s for s in new.splitlines() if '[P]' in s and s.startswith('|')]:
        raise ValueError('Published baseline rows changed')
    owner.write_text(text[:a]+new+text[b:])
    derived = ROOT / 'downstream/benchmark/RESULTS_SUMMARY.md'
    text = derived.read_text()
    a, b = text.index(start), text.index(end)+len(end)
    derived.write_text(text[:a]+new+text[b:])
    task_doc = ROOT / 'downstream/tasks/NANOBODY_NBBENCH.md'
    text = task_doc.read_text().replace('2026-11-14按用户授权启动四份V12权重的六端点、三seed评测；当前性能值待完整运行及独立验收。',
        driver.now()[:10]+'已完成用户授权的四份V12权重六端点、三seed评测及独立验收，性能值由RESULTS维护。')
    text = text.replace('[L]六端点三seed运行中，验收后收数', '[L]六端点三seed已完成，成绩见RESULTS')
    text = text.replace('已查阅，Ours适配待执行', '已查阅，V12本地适配已执行并独立验收')
    text = text.replace('Ours待实际评测及独立重评分后填入。', 'V12本轮已实际评测并独立重评分，四行成绩由RESULTS维护。')
    task_doc.write_text(text)
    driver.sync_documents(run, '全部评测和独立验收完成，四份checkpoint的三seed成绩已写入RESULTS并同步派生SUMMARY；每行保持单份权重，论文baseline原行未改。')
    driver.write(run / 'PUBLISHED.json', dict(status='published', utc=driver.now(),
        final_verification_sha256=driver.sha(run / 'FINAL_VERIFIED.json'), evidence_sha256=evidence,
        publisher_sha256=driver.sha(Path(__file__)), environment_sha256=driver.sha(run / 'environment.json'),
        baseline_rows_unchanged=True, results=str(owner), summary=str(derived)))
    print('PUBLISHED', run, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    publish(parser.parse_args().run)
