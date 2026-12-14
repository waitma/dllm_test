"""After joint-run verification, activate pllm; python THIS_FILE --run ABS.

Writes an exploratory comparison report and updates the linked task status.
Does not publish a leaderboard row or overwrite the alpha-placeholder control.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
MARKER = '<!-- tcr-joint-20261027-status -->'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    run = ap.parse_args().run
    verification = json.loads((run/'verification.json').read_text())
    assert verification['status'] == 'passed'
    assert sum(t['raw_candidates'] for t in verification['tasks']) == 3434
    for task in verification['tasks']:
        for name, digest in task['files'].items():
            assert hashlib.sha256((run/task['task']/name).read_bytes()).hexdigest() == digest
    comparison = json.loads((run/'comparison.json').read_text())
    lines = ['# αβ 联合生成对照（76500，本地）', '',
             '全部3434条候选独立验证通过。β评分保持原提取/过滤口径；α单独使用ANARCI A链识别和IMGT 104–118 CDR3格式检查。双链有效指两者同时通过这些检查，不代表结构、天然配对或结合功能得到验证。', '',
             '| 数据集 | 随机候选 | β CDR3有效 | α CDR3有效 | 双链CDR3有效 | β短链<60 | α短链<60 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for task, item in comparison.items():
        lines.append('| '+task+' | '+' | '.join(str(item[k]) for k in
            ('requested', 'beta_cdr3_valid', 'alpha_cdr3_valid', 'pair_cdr3_valid', 'short_beta', 'short_alpha'))+' |')
    lines += ['', '| 视图 | 协议 | 可评分目标 | d_edit ↓ | seq-rec ↑ | F1 ↑ |',
              '| --- | --- | --- | ---: | ---: | ---: |']
    for item in comparison.values():
        for view, variants in item['views'].items():
            for label, metric in variants.items():
                lines.append(f"| {view} | {label} | {metric['n_pmhc_scored']}/{metric['n_pmhc']} | " +
                             ' | '.join(f'{metric[k]:.6f}' for k in ('d_edit', 'seq_recovery', 'f1'))+' |')
    lines += ['', '两协议使用同一权重、条件、预算和种子规则。增加α目标会改变原生采样器的随机数消耗，不能把同编号候选当作完全相同随机轨迹。均值须结合有效目标集合与覆盖率解读。', '',
              f'[完整对照与逐目标统计]({run}/comparison.json) · [独立验证]({run}/verification.json)', '']
    (run/'REPORT.md').write_text('\n'.join(lines))
    stamp = datetime.now(timezone.utc).isoformat()
    status = f'{MARKER} 状态：本地tmux联合αβ采样与独立验证完成（{stamp}）；[对照报告]({run}/REPORT.md)。'
    task_doc = ROOT/'downstream/tasks/TCR_T4_GENERATION.md'
    text, count = re.subn(re.escape(MARKER)+r'[^\n]*', lambda m: status, task_doc.read_text())
    assert count == 1
    task_doc.write_text(text)
    entry = f'{stamp} 用户授权的76500 αβ联合生成对照已完成；全部候选独立复核通过，结果保留为探索性对照。见 [T4 §7.11]({task_doc}#711-2026-10-27αβ联合生成对照)及[报告]({run}/REPORT.md)。'
    process = ROOT/'PROJECT_PROCESS.md'
    text = entry+'\n\n'+process.read_text()
    text = re.sub(r'^Last updated \(UTC\):[^\n]*', 'Last updated (UTC): '+stamp, text, count=1, flags=re.M)
    process.write_text(text)
    for path in (ROOT/'docs/EXPERIMENT_LOG.md', ROOT/'downstream/benchmark/PROGRESS.md'):
        with path.open('a') as stream:
            stream.write('\n'+entry+'\n')
    print(status, flush=True)


if __name__ == '__main__':
    main()
