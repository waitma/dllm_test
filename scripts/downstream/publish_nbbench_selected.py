"""Verify the selected NbBench paper scores and publish their four-family table.

Activate pllm and run from /project_c20250601/251105016/project/dllm_test:
  python -m scripts.downstream.publish_nbbench_selected --verify-only
  python -m scripts.downstream.publish_nbbench_selected
Uses the frozen v2 paper and completed data audit; never changes training data.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
BENCH = ROOT / 'downstream/benchmark'
OUT = BENCH / 'outputs/nbbench_selected_20261106/integration'
sys.path.insert(0, str(BENCH / 'scripts'))
from import_nbbench_results import OFFICIAL, SELECTED_TASK_FAMILIES, SELECTED_TASKS, SELECTED_STD, TASK_METRIC
from import_paper_baselines import FROZEN_BENCHMARKS, nbbench_rows, registry


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Tables(HTMLParser):
    """Read numerical HTML table cells without optional parser dependencies."""

    def __init__(self):
        super().__init__()
        self.tables, self.table, self.row, self.cell = [], None, None, None

    def handle_starttag(self, tag, attrs):
        if tag == 'table':
            self.table = []
        elif tag == 'tr' and self.table is not None:
            self.row = []
        elif tag in ('td', 'th') and self.row is not None:
            self.cell = []

    def handle_data(self, value):
        if self.cell is not None:
            self.cell.append(value)

    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self.cell is not None:
            self.row.append(' '.join(''.join(self.cell).split()))
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            self.table.append(self.row)
            self.row = None
        elif tag == 'table' and self.table is not None:
            self.tables.append(self.table)
            self.table = None


def verify():
    downloads = json.loads((OUT / 'source_downloads.json').read_text())
    for path, spec in downloads['artifacts'].items():
        assert sha(path) == spec['sha256'], path
    parser = Tables()
    parser.feed((OUT / 'paper_arxiv_v2.html').read_text())
    table, = [t for t in parser.tables if t and t[0][:4] == ['Model', 'VRCls', 'CDRInf', 'SARS-2']]
    aliases = {'SARS-CoV-2': 'SARS-2', 'thermo-seq': 'Thermo-seq',
               'thermo-tm': 'Thermo-tm', 'polyreaction': 'PolyRx'}
    rows = {row[0]: row for row in table if row[0] in OFFICIAL}
    assert set(rows) == set(OFFICIAL)
    scores = []
    for model in OFFICIAL:
        for n, task in enumerate(SELECTED_TASKS):
            text = rows[model][table[0].index(aliases.get(task, task))]
            match = re.fullmatch(r'([0-9.]+) \(([0-9.]+)\)', text)
            assert match, text
            mean, std = map(float, match.groups())
            assert mean == OFFICIAL[model][list(TASK_METRIC).index(task)]
            assert std == SELECTED_STD[model][n]
            scores.append(dict(model=model, task=task, mean=mean, std=std))
    audit_path = OUT / 'audit/audit.json'
    audit = json.loads(audit_path.read_text())
    assert audit['status'] == 'passed' and audit['shards'] == 260
    assert audit['all_18_files_match_V10_frozen_policy']
    # This paper integration binds the 20261105 audit, not the mutable latest
    # dataset pointer. The heldout-only revision preserves that pointer verbatim.
    pointer_evidence = Path(audit['release_pointer'])
    if sha(pointer_evidence) != audit['release_pointer_sha256']:
        pointer_evidence = ROOT / 'output/immune_v10_nbheldout_20261106/previous_release_pointer.json'
    assert sha(pointer_evidence) == audit['release_pointer_sha256']
    assert json.loads(pointer_evidence.read_text())['index_sha256'] == audit['index_sha256']
    assert sha(audit['index']) == audit['index_sha256']
    for path, digest in audit['files'].items():
        assert sha(path) == digest, path
    for row in audit['datasets']:
        assert all(row[k] == 0 for k in row if k.startswith(('pretrain_', 'benchmark_rows_')))
    return dict(status='passed', timestamp=datetime.now(timezone.utc).isoformat(),
                task_families=SELECTED_TASK_FAMILIES, paper_cells_verified=len(scores),
                scores=scores, data_audit=str(audit_path), data_audit_sha256=sha(audit_path),
                records_scanned=audit['records_scanned'], benchmark_rows=audit['benchmark_rows'],
                pointer_evidence=str(pointer_evidence),
                evidence_scope='Historical 20261105 full scan receipt for exact observed receptor/H3/source exclusion; no all-pairs near-neighbor claim; later revisions have separate audits')


def replace_block(path, block, before=None):
    text = path.read_text()
    begin, end = '<!-- nbbench-selected-20261106 -->', '<!-- /nbbench-selected-20261106 -->'
    block = begin + '\n' + block.strip() + '\n' + end + '\n\n'
    if begin in text:
        text = re.sub(re.escape(begin) + r'.*?' + re.escape(end) + r'\n*',
                      lambda _: block, text, count=1, flags=re.S)
    elif before:
        assert text.count(before) == 1, (path, before)
        text = text.replace(before, block + before, 1)
    else:
        text += '\n' + block
    path.write_text(text)


def publish(report):
    path = BENCH / 'outputs/external/paper_reported_baselines.csv'
    original = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(original.decode())))
    fields = list(rows[0])
    before = [row.copy() for row in rows]
    selected = {(r['task'], r['method']): r for r in nbbench_rows() if r['task'] in SELECTED_TASKS}
    for row in rows:
        if row['benchmark'] != 'nbbench':
            continue
        if row['task'] in SELECTED_TASKS:
            item = selected[(row['task'], row['method'])]
            assert float(row['value']) == item['value']
            for key in ('std', 'citation', 'source_location'):
                row[key] = str(item[key])
            row.update(in_scope='True', frozen_reason='')
        else:
            row.update(in_scope='False', frozen_reason=FROZEN_BENCHMARKS['nbbench'])
    assert len(rows) == len(before)
    assert [r for r in rows if r['benchmark'] != 'nbbench'] == [r for r in before if r['benchmark'] != 'nbbench']
    backup = OUT / 'paper_registry_before.csv'
    if not backup.exists():
        backup.write_bytes(original)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buffer.getvalue())
    registry_path = BENCH / 'outputs/external/baseline_registry.json'
    settings = json.loads(registry_path.read_text())
    fresh = registry()
    settings['scope_policy'] = fresh['scope_policy']
    settings['frozen_benchmarks']['nbbench'] = fresh['frozen_benchmarks']['nbbench']
    settings['benchmarks']['nbbench'] = fresh['benchmarks']['nbbench']
    registry_path.write_text(json.dumps(settings, indent=2) + '\n')
    header = ('| 模型 | Binding：SARS-CoV-2 AUROC ↑ | Binding：hIL6 AUROC ↑ | '
              'Paratope AUROC ↑ | Thermostability：seq ρ ↑ | Thermostability：tm ρ ↑ | Polyreactivity AUROC ↑ |')
    table = [header, '|---|---:|---:|---:|---:|---:|---:|']
    for model, values in OFFICIAL.items():
        cells = [f'{values[list(TASK_METRIC).index(t)]:.3f} ± {SELECTED_STD[model][i]:.3f}'
                 for i, t in enumerate(SELECTED_TASKS)]
        table.append('| ' + model + ' [P] | ' + ' | '.join(cells) + ' |')
    table.append('| **Ours** | 待评测 | 待评测 | 待评测 | 待评测 | 待评测 | 待评测 |')
    protocol = ROOT / 'downstream/tasks/NANOBODY_NBBENCH.md'
    intro = ('四类任务：binding prediction、paratope prediction、thermostability prediction、polyreactivity prediction。'
             'Binding 的两种抗原与 thermostability 的两种划分各占两列，共六个结果列，不增加任务类别。\n\n'
             '来源：[NbBench arXiv v2 Table 3](https://arxiv.org/html/2505.02022v2#S5.T3)，'
             '11个冻结骨干、训练任务头、三seed均值±标准差；与旧v1 Table 5均值逐格一致。'
             'Binding和Paratope使用抗原信息，论文固定抗原编码器为ESM-2 650M。'
             '原始论文排名仅代表该论文协议；本地旧sklearn单seed结果不并入本表，Ours尚未执行。')
    evidence = (f'\n\n[逐格核验与来源]({OUT}/paper_score_verification.json) · '
                f'[统一baseline登记]({BENCH}/outputs/external/paper_reported_baselines.csv) · '
                f'[任务协议、数据差异与去重边界]({protocol}) · '
                f'[V10全量数据核验]({OUT}/audit/audit.json)。\n\n'
                '20261105版V10与所选四类任务的全部train/val/test未发现规范化受体或可观察H3精确交集；后续val/test-only修订的资格见任务协议。'
                '此结论不追溯适用于旧模型checkpoint；官方下游划分自身存在近邻/重复及部分数量差异，详见任务协议。')
    block = '<a id="nbbench-selected"></a>\n## 四、Nanobody：NbBench 四类任务\n\n' + intro + '\n\n' + '\n'.join(table) + evidence
    replace_block(BENCH / 'RESULTS.md', block, '## 文档与历史证据')
    replace_block(BENCH / 'RESULTS_SUMMARY.md', block)
    report.update(published=True, baseline_csv_sha256=sha(path),
                  active_paper_rows=66, archived_nbbench_rows=55,
                  other_baseline_rows_preserved=True, model_evaluation_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    report = verify()
    if not args.verify_only:
        publish(report)
    name = 'paper_score_recheck.json' if args.verify_only else 'paper_score_verification.json'
    (OUT / name).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('status', 'paper_cells_verified', 'records_scanned')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
