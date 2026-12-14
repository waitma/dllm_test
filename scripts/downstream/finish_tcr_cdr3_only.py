"""After CDR3-only verification, activate pllm; python THIS_FILE --run ABS.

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
MARKER = '<!-- tcr-cdr3-only-20261027-status -->'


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
    controls = {
        'alpha_mask_full_beta': ROOT/'output/downstream_generation/diffusion_edit_v7_76500_alpha_context_local_20261027',
        'joint_alpha_beta': ROOT/'output/downstream_generation/diffusion_edit_v7_76500_joint_ab_local_20261027',
        'cdr3_only_generated_scaffold': run,
    }
    comparison = {}
    views = ('held20','benchmark14','paper_sparse13','historical_bioseq_unseen_common')
    lines = ['# 固定α MASK，仅生成CDR3β的探索性对照', '',
        '全部3434条候选独立复核通过。框架及CDR3长度来自固定α实验中每目标的独立greedy生成β，不使用测试参考受体或长度，也未按评分挑选框架。IMGT104–118（含边界锚点）全部重新采样；仅20种标准氨基酸，EOS固定在链末端。固定上下文逐步检查通过。', '',
        '| 视图 | 协议 | 有效目标 | d_edit ↓ | seq-rec ↑ | F1 ↑ |',
        '| --- | --- | --- | ---: | ---: | ---: |']
    for task in ('tcr-held20','tcr-benchmark14'):
        comparison[task] = {}
        for label, folder in controls.items():
            path = folder/task/'metrics.json'
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            receipt = json.loads((folder/'verification.json').read_text())
            assert receipt['status']=='passed'
            task_receipt = next(t for t in receipt['tasks'] if t['task']==task)
            assert task_receipt['files']['metrics.json']==digest
            metrics = json.loads(path.read_text())
            selected = {k:v for k,v in metrics['summary'].items() if k in views}
            comparison[task][label] = dict(summary=selected,metrics_path=str(path),metrics_sha256=digest,
                valid_candidates=sum(v['valid'] for v in metrics['generation_validity'].values()),
                requested_candidates=sum(v['requested'] for v in metrics['generation_validity'].values()))
            for view, metric in selected.items():
                values = ['—' if metric[k] is None else f'{metric[k]:.6f}' for k in ('d_edit','seq_recovery','f1')]
                lines.append(f"| {view} | {label} | {metric['n_pmhc_scored']}/{metric['n_pmhc']} | " + ' | '.join(values)+' |')
    lines += ['', '| 数据集 | 协议 | 有效随机候选 / 请求数 |', '| --- | --- | --- |']
    for task, variants in comparison.items():
        for label, entry in variants.items():
            lines.append(f"| {task} | {label} | {entry['valid_candidates']}/{entry['requested_candidates']} |")
    lines += ['', '这是使用生成框架的固定长度局部补全，不与整链自由生成视为完全相同任务。β指标保持完整链ANARCI/regex提取及格式过滤口径；可评分目标集合不同，须结合覆盖解释均值。每目标只使用一个生成框架，其质量与长度会影响结果。', '',
        f'[全部比较数据]({run}/comparison.json) · [固定框架来源]({run}/scaffolds.json) · [独立验证]({run}/verification.json)', '']
    (run/'comparison.json').write_text(json.dumps(comparison,indent=2,allow_nan=False)+'\n')
    (run/'REPORT.md').write_text('\n'.join(lines))
    stamp = datetime.now(timezone.utc).isoformat()
    status = f'{MARKER} 状态：本地tmux固定α的CDR3β局部采样与独立验证完成（{stamp}）；[对照报告]({run}/REPORT.md)。'
    task_doc = ROOT/'downstream/tasks/TCR_T4_GENERATION.md'
    text, count = re.subn(re.escape(MARKER)+r'[^\n]*', lambda m: status, task_doc.read_text())
    assert count == 1
    task_doc.write_text(text)
    entry = f'{stamp} 用户授权的76500固定α的CDR3β局部生成对照已完成；全部候选独立复核通过，结果保留为探索性对照。见 [T4 §7.12]({task_doc}#712-2026-10-27固定α的cdr3β局部生成对照)及[报告]({run}/REPORT.md)。'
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
