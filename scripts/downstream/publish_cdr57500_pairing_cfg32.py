"""Activate pllm/protenix_abtcr; python -B THIS_FILE after all6 CFG cells finish.

Verify identity, candidate/score hashes and saved metric aggregates, add paired
500-heavy intervals, then publish in the original pairing sections. No model
selection, generation, or training occurs in this publication step.
"""
from collections import defaultdict
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
RUN=ROOT/'output/downstream_generation/cdr57500_pairing_cfg32_free_eos_20261105'
ANCHOR='pairing57500-cfg32-results-20261105'
EXECUTION=f'{ROOT}/downstream/benchmark/EVALUATION_PROCESS.md#pairing57500-cfg32-20261105'
CANONICAL=f'{ROOT}/downstream/benchmark/RESULTS.md#{ANCHOR}'


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def main():
    import numpy as np
    p=read(RUN/'plan.json');summary=read(RUN/'summary.json')
    assert summary['status']=='complete' and summary['plan_sha256']==sha(RUN/'plan.json')
    assert p['step']==57500 and len(summary['results'])==6 and p['total_candidates']==24000
    assert sha(Path(p['checkpoint'])/'model.safetensors')==p['checkpoint_sha256']
    assert sha(Path(p['data']))==p['data_sha256']
    source=ROOT/'scripts/downstream/summarize_pairing_sampler_debug.py'
    assert sha(source)==p['sources'][str(source)]
    spec=importlib.util.spec_from_file_location('cfg32_independent',source);helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    baseline={prefix:np.asarray(read(RUN/f's32_p{prefix}_cfg0/immunomatch_scores.json')['gen_l_sequence']) for prefix in (0,3)}
    audits={};results=[]
    for cell,row in zip(p['matrix'],summary['results']):
        assert cell['name']==row['name'];folder=RUN/cell['name'];verified=read(folder/'verification.json')
        assert verified['status']=='passed' and verified['candidates']==4000 and verified['plan_sha256']==sha(RUN/'plan.json')
        identity=read(folder/'identity.json');assert identity['model']['step']==57500 and identity['model']['model_sha256']==p['checkpoint_sha256']
        for name,key in [('predictions.jsonl','predictions_sha256'),('metrics.json','metrics_sha256'),('immunomatch_scores.json','scores_sha256')]:assert sha(folder/name)==verified[key]
        scores=np.asarray(read(folder/'immunomatch_scores.json')['gen_l_sequence']);metrics=read(folder/'metrics.json');details=metrics['detailed_results']
        assert scores.shape==(4000,) and len(details)==metrics['total_pairs']==4000 and np.isfinite(scores).all()
        assert abs(scores.mean()-metrics['gen_immunomatch_mean'])<1e-10
        for key,field in [('gen_valid_rate','gen_valid'),('overall_chain_match_rate','chain_match')]:assert abs(sum(bool(d[field]) for d in details)/4000-metrics[key])<1e-10
        groups=defaultdict(list)
        for line in (folder/'predictions.jsonl').read_text().splitlines():
            record=json.loads(line);groups[record['h_sequence']].append(record['gen_l_sequence'])
        assert len(groups)==500 and all(len(g)==8 for g in groups.values())
        assert abs(sum(helper.independent_diversity(g) for g in groups.values())/500-metrics['diversity_mean'])<1e-10
        for key in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean'):assert row[key]==metrics[key]
        delta=(scores-baseline[cell['prefix']]).reshape(500,8).mean(1);rng=np.random.default_rng(20261105)
        boot=delta[rng.integers(0,500,size=(10000,500))].mean(1)
        results.append({**row,'delta_im_vs_cfg0':float(delta.mean()),'paired_heavy_ci95':np.quantile(boot,[.025,.975]).tolist()})
        audits[cell['name']]=dict(verification_sha256=sha(folder/'verification.json'),predictions_sha256=sha(folder/'predictions.jsonl'),metrics_sha256=sha(folder/'metrics.json'),scores_sha256=sha(folder/'immunomatch_scores.json'))
    summary.update(results=results,candidates=24000,new_generated_candidates=16000,reused_candidates=8000,
        scope='Same frozen57500, hidden relation,32-step free-EOS CFG sweep. Fixed seed allocation; intervals resample paired500 heavies; multiple comparisons and test-set tuning exploratory.')
    write(RUN/'summary.json',summary)
    write(RUN/'completion_verification.json',dict(status='passed',plan_sha256=sha(RUN/'plan.json'),summary_sha256=sha(RUN/'summary.json'),cells=audits,
        scope='Independent saved-score aggregation/diversity and receipt checks; no independent neural rescoring.'))
    now=datetime.now(timezone.utc).isoformat()
    start='<!-- pairing57500-cfg32-results-20261105 -->';end='<!-- /pairing57500-cfg32-results-20261105 -->'
    full=start+f'\n<a id="{ANCHOR}"></a>\n\n#### 新版57500：修正relation、自由EOS、32步CFG对照\n\n'
    full+='同一57500权重、原500重链×8候选、prefix0/3，固定32步，CFG0/1/1.5。每组4000，六组24000评估，其中两项CFG0基线8000候选逐字节复用既有修正输入32步结果，四项非零CFG新增16000候选。原Gumbel提案/带噪margin排序/线性提交不变，不加edit或尾部修复，不提供参考长度或EOS。引导为cond+s×(cond−uncond)：两分支relation均MASK，uncond仅遮H观察残基和给定L前三残基，保留H EOS、布局与当前生成状态。\n\n'
    full+=f'[计划]({RUN}/plan.json)、[summary/配对区间]({RUN}/summary.json)、[独立复核]({RUN}/completion_verification.json)、[执行]({EXECUTION})。测试集扫描不作独立选型或未观察测试结论，不能与旧76500/reference结果拼接归因。\n\n'
    full+='| CFG | prefix | IM ↑ | 有效率 ↑ | 轻链类型匹配 ↑ | Diversity | IM差值（对CFG0） | 配对重链95%区间 |\n|---:|---:|---:|---:|---:|---:|---:|---|\n'
    short=start+'\n#### 新版57500：自由EOS、32步CFG对照\n\n'
    short+=f'同一57500、修正relation、500×8/组；六组全部完成并核验。两组CFG0复用8000候选，非零CFG新增16000；[协议、完整指标/区间和证据]({CANONICAL})。测试集探索不作独立选型。\n\n| CFG | 无前缀 p0 IM | 前三残基 p3 IM |\n|---:|---:|---:|\n'
    for row in results:
        lo,hi=row['paired_heavy_ci95']
        full+=f"| [{row['cfg']:g}]({RUN/row['name']}/metrics.json) | {row['prefix']} | "+' | '.join(f'{row[k]:.6f}' for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean'))+f" | {row['delta_im_vs_cfg0']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |\n"
    for cfg in (0.,1.,1.5):
        cells=[r for r in results if r['cfg']==cfg];assert [r['prefix'] for r in cells]==[0,3]
        short+=f"| {cfg:g} | {cells[0]['gen_immunomatch_mean']:.6f} | {cells[1]['gen_immunomatch_mean']:.6f} |\n"
    full+=end+'\n\n';short+=end+'\n\n';changed={}
    for name,block in [('RESULTS.md',full),('RESULTS_SUMMARY.md',short)]:
        path=ROOT/'downstream/benchmark'/name;text=path.read_text();before=sha(path)
        if start in text:text=re.sub(re.escape(start)+r'.*?'+re.escape(end)+r'\n*',lambda _:block,text,count=1,flags=re.S)
        else:
            anchor='<!-- pairing57500-full-edit-results-20261101 -->';assert anchor in text;text=text.replace(anchor,block+anchor,1)
        path.write_text(text);changed[str(path)]=dict(before=before,after=sha(path))
    for name in ('PROJECT_PROCESS.md','downstream/benchmark/EVALUATION_PROCESS.md'):
        path=ROOT/name;text=path.read_text();before=sha(path);a='<!-- pairing57500-cfg32-status -->';b='<!-- /pairing57500-cfg32-status -->'
        assert text.count(a)==text.count(b)==1
        status=f'{a}\n{now} 57500修正relation、自由EOS、32步CFG六组已全部完成并独立复核发布，24000候选评估；[结果]({CANONICAL})、[核验]({RUN}/completion_verification.json)。\n{b}'
        text=re.sub(re.escape(a)+r'.*?'+re.escape(b),lambda _:status,text,count=1,flags=re.S)
        if path.name=='PROJECT_PROCESS.md':text=re.sub(r'^Last updated \(UTC\): .+$','Last updated (UTC): '+now,text,count=1,flags=re.M)
        path.write_text(text);changed[str(path)]=dict(before=before,after=sha(path))
    entry=f'{now} 同一57500的32步自由EOS CFG0/1/1.5×prefix0/3六组已完成，独立核验通过并回填原pairing表及摘要；两基线8000精确复用，16000新增生成。[结果]({CANONICAL}) · [执行]({EXECUTION})。\n\n'
    for name in ('downstream/benchmark/PROGRESS.md','docs/EXPERIMENT_LOG.md'):
        path=ROOT/name;path.write_text(entry+path.read_text())
    write(RUN/'publication_receipt.json',dict(status='published',updated=now,publisher_sha256=sha(Path(__file__)),
        verification_sha256=sha(RUN/'completion_verification.json'),documents=changed))
    print('CFG32 VERIFIED AND PUBLISHED',flush=True)


if __name__=='__main__':main()
