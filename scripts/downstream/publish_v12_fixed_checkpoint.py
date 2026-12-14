"""Activate pllm; Python THIS_FILE --run ABS publishes verified fixed-ckpt rows.

Keeps all existing baseline rows and adds the new checkpoint to each original table.
"""
import argparse
import json
from pathlib import Path
import re
import sys
ROOT=Path('/project_c20250601/251105016/project/dllm_test');sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
TASKS=('kong','sab23','pairing','tcr-benchmark14','tcr-held20','chimera-imgt')


def main(run):
    final=b.read(run/'FINAL_VERIFIED.json');assert final['status']=='passed' and final['comparison_sha256']==b.sha(run/'comparison.json')
    plan=b.read(run/'plan.json');assert final['plan_sha256']==b.sha(run/'plan.json')
    result=ROOT/'downstream/benchmark/RESULTS.md';text=result.read_text();marker='v12-fixed64000-results-20261121'
    assert marker not in text,'Already published; verify existing rows instead of duplicating'
    for task in TASKS:
        m=b.read(run/task/'metrics.json');check=final['checks'][task];assert b.sha(run/task/'metrics.json')==check['metrics_sha256']
        label=f'[Ours V12 / 64000 / fixed inference]({run}/{task}/metrics.json)'
        if task in ('kong','sab23'):
            modes=['cdrh1','cdrh2','cdrh3']+(['cdrl1','cdrl2','cdrl3'] if task=='sab23' else [])
            cells=[f'{m["modes"][mode]["airgen_aar_percent"]:.6f}' for mode in modes]
            if task=='kong':cells+=['[C] 原全量；s1/T1/continuous off/argmax；固定旧参数，只换checkpoint']
        elif task=='pairing':cells=[f'{m[k]:.6f}' for k in ['gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean']]
        elif task=='chimera-imgt':cells=[f'{100*m["summary"][k]["mean"]:.6f}' for k in ['best_aar','best_caar']]+['—','[C] 原IMGT H3/K1/292；s1/T1/off/argmax；固定旧参数']
        else:
            s=m['summary']['overall'];n=m['n_pmhc'];valid=m['selection_metrics']['valid_rate']
            cells=[f'{s["n_pmhc_scored"]}/{n}']+[f'{s[k]:.6f}' if s[k] is not None else '—' for k in ['d_edit','seq_recovery','f1']]
            cells+=[f'[C] 原100+1；s64/T0.1/off；有效率{valid:.6f}；diversity={s["diversity"]:.6f}；固定旧参数']
        row='| '+label+' | '+' | '.join(cells)+' |'
        anchor=f'\n\n<!-- v12-standard-search-{task}-20261119 -->'
        assert text.count(anchor)==1,task
        text=text.replace(anchor,'\n'+row+anchor)
    intro=f'''<!-- {marker} -->
<a id="{marker}"></a>
2026-11-21 新完整checkpoint64000的六项生成benchmark全量完成并验收；固定沿用既有选定推理参数/seed/批次/评分，只更换权重，无新参数搜索。各任务新行加入原表末尾，所有论文/旧checkpoint行保留。旧对照分别为10k/18k/24k；held20旧19/20可评分、新20/20，同目标比较另列comparison.json。不将此生成结果外推为表征结果。[完整指标对照]({run}/comparison.csv) · [对比图]({run}/comparison.pdf) · [独立验收]({run}/FINAL_VERIFIED.json)。
<!-- /{marker} -->

'''
    result.write_text(intro+text)
    summary=ROOT/'downstream/benchmark/RESULTS_SUMMARY.md';summary.write_text(f'2026-11-21 V12 diffusion64000固定参数全量生成评测已完成，新增结果见[主表]({result}#{marker})。\n\n'+summary.read_text())
    for rel in ['PROJECT_PROCESS.md','downstream/benchmark/EVALUATION_PROCESS.md','downstream/benchmark/PROGRESS.md','docs/EXPERIMENT_LOG.md']:
        p=ROOT/rel;t=p.read_text();t=t.replace('尚无最终结果。',f'六任务已全量完成，原批次/候选数/评分重算验收通过。[最终结果]({result}#{marker})。',1)
        if rel=='PROJECT_PROCESS.md':t=re.sub(r'Last updated \(UTC\): [^\n]+','Last updated (UTC): '+b.now(),t,count=1)
        p.write_text(t)
    b.write(run/'PUBLICATION_VERIFIED.json',dict(status='passed',tasks=list(TASKS),final_sha256=b.sha(run/'FINAL_VERIFIED.json'),results_sha256=b.sha(result),updated_utc=b.now()))
    print('Published six verified task rows',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);main(p.parse_args().run)
