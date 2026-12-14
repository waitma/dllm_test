"""Publish completed soft-feedback results and synchronize repository docs.

Activate pllm; python THIS_FILE --run ABS. Requires both full audits and exact
agreement with the already-complete primary report. Refuses duplicate writes.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re

ROOT=Path('/project_c20250601/251105016/project/dllm_test')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append(path,text):
    path.write_text(path.read_text()+text)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    run=args.run;folder=run/'soft_feedback';plan=json.loads((folder/'plan.json').read_text())
    summary=json.loads((folder/'evaluation/summary.json').read_text());audit=json.loads((folder/'audit.json').read_text())
    trace=json.loads((folder/'independent_trace_audit.json').read_text());primary=json.loads((folder/'primary_report.json').read_text())
    assert summary['status']=='complete' and audit['status']==trace['status']=='passed'
    assert trace['main_audit_sha']==sha(folder/'audit.json') and trace['plan_sha']==sha(folder/'plan.json')
    assert summary['prediction_sha']==sha(folder/'evaluation/predictions.jsonl') and summary['query_sha']==sha(folder/'evaluation/queries.jsonl')
    assert summary['scores']['historically_unseen']==primary['scores']
    assert audit['counts']==plan['counts'] and audit['first16_full_FP32_probabilities_exact']
    marker='cdr62500-soft-feedback-complete-20261031';results=ROOT/'downstream/benchmark/RESULTS.md'
    assert marker not in results.read_text() and not (folder/'completion_receipt.json').exists()
    now=datetime.now(timezone.utc).isoformat();link=str(results)+'#cdr62500-soft-feedback-results-20261031'
    methods=['cold1','hard_progressive_s1.0','soft_progressive_t1.0_s1.0','hard_refine_s1.0','soft_refine_t1.0_s1.0']
    text=f'\n\n<a id="{marker}"></a>\n{now} **本轮全体完成并通过双重审计。** 471个主确认与1024个历史诊断分开报告；所有17个设置预先固定，未选择本轮winner。主确认与此前完整primary报告逐值完全一致。\n\n| 固定主设置 | 主确认471 AAR / % | 历史诊断1024 AAR / % |\n|---|---:|---:|\n'
    for method in methods:
        text+=f'| {method} | {100*summary["scores"]["historically_unseen"][method]:.6f} | {100*summary["scores"]["historical_diagnostic"][method]:.6f} |\n'
    text+='\n历史诊断仅作一致性检查，不是新的未见确认，不与主确认合并：\n\n| 历史诊断的预定对照 | 差 / pp | 99%配对区间 / pp |\n|---|---:|---|\n'
    for x in audit['comparisons']['historical_diagnostic']:
        text+=f'| {x["config"]} − {x["reference"]} | {x["delta_pp"]:+.6f} | [{x["ci99_pp"][0]:+.6f}, {x["ci99_pp"][1]:+.6f}] |\n'
    text+='\n历史诊断全部固定敏感性设置，保留负向结果：\n\n| 设置 | AAR / % |\n|---|---:|\n'
    for method,value in summary['scores']['historical_diagnostic'].items():text+=f'| {method} | {100*value:.6f} |\n'
    extra=64+784+audit['audit_sample_forwards'];main_queries=summary['sample_forwards']
    text+=f'\n主确认四个主要99%区间均跨零，未达到预定采用标准，默认采样未改。主推理{main_queries}次样本前向；真实门禁64、日志精确等价资格784、最终首16例完整重载784，额外完整查询共{extra}；另保留主动中断未完成批次最多784次的保守成本上界，不将其写成精确计数。每个单独多步方法仍为4 NFE，49是17设置共用初始预测的整套成本。\n\n全部{trace["predictions"]}条预测、{trace["queries"]}条主查询日志与缓存数组SHA、每步soft输入分布／目标状态／最终决策／来源真值及均值已回放；首16例全部17设置的49项FP32概率精确重现。模型参数、框架／轻链／EOS均保持；软输入并非原训练输入分布，推理对照不能证明历史edit训练收益。[完整summary]({folder}/evaluation/summary.json)、[主审计]({folder}/audit.json)、[独立逐条trace审计]({folder}/independent_trace_audit.json)。\n'
    content=results.read_text()
    content=content.replace('另1024历史样本仍继续推理。','当时另1024历史样本仍继续推理；现已全部完成，见本节末最终审计。')
    content=content.replace('主确认结果已完整，历史诊断继续固定计划；不以本结果提前停止或选参数。全体审计完成后补充历史表与最终收据。','此为主确认先行发布时的记录；历史诊断亦按原计划完成，完整表与最终审计见下文，未提前停止或选参数。')
    results.write_text(content)
    append(results,text)
    execution=ROOT/'downstream/benchmark/EVALUATION_PROCESS.md'
    append(execution,f'\n\n{now} soft-feedback整套推理、主／历史统计及两层独立审计完成；主要确认与先发布primary一致，额外日志优化／中断成本均保留。未选本轮参数，未替换默认或训练权重。[全部结果]({link})。复现Shell含最终独立trace审计；已完成资产不重复推理。\n')
    process=ROOT/'PROJECT_PROCESS.md';content=process.read_text()
    content=content.replace('主确认全部完成并逐步回放，历史补充仍运行；预定比较尚未通过','主确认／历史补充与完整FP32及逐条trace审计全部完成，预定主比较未通过，默认未改')
    content=re.sub(r'Last updated \(UTC\): [^\n]+','Last updated (UTC): '+now,content,count=1);process.write_text(content)
    append(ROOT/'BIOSEQ_MODEL_PLAN.md',f'\n\n{now} 用户指定soft分布回填对照已完成：固定已提交位置的progressive与全H3循环refine分别和匹配hard4比较，四项主判断未通过；当前仅支持设置相关的方向差异，不采用为默认，不把输入表示实验归因为edit训练因果收益。[结果与适用范围]({link})。\n')
    append(ROOT/'downstream/tasks/AB_CDR_INFILLING.md',f'\n\n{now} soft-feedback主／历史两层评估与全量反馈轨迹审计结束；当前入口保留作研究复现，未修改默认。最终4 NFE与整套共享49 NFE区别、历史隔离边界及原始记录见[结果]({link})。\n')
    for name in ['downstream/benchmark/PROGRESS.md','docs/EXPERIMENT_LOG.md']:
        append(ROOT/name,f'\n\n{now} 用户指定soft分布回填完整测试及两层审计完成，未达到预定采用标准，全部固定候选／历史诊断／中断与资格成本保留，默认与权重不变。[结果]({link})。\n')
    receipt=dict(status='complete',utc=now,model_step=plan['model_step'],model_sha=plan['model_sha'],
        records=summary['n'],primary_records=plan['counts']['historically_unseen'],historical_diagnostic=1024,
        primary_99_successful=audit['primary_successful'],default_changed=False,training_weights_changed=False,
        artifacts={str(p):sha(p) for p in [folder/'plan.json',folder/'primary_report.json',folder/'evaluation/summary.json',
            folder/'audit.json',folder/'independent_trace_audit.json',folder/'logging_equivalence.json']},
        publisher_sha=sha(__file__),results=str(results))
    (folder/'completion_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(status='complete',primary=summary['scores']['historically_unseen'],
        diagnostic=summary['scores']['historical_diagnostic'])),flush=True)


if __name__=='__main__':main()
