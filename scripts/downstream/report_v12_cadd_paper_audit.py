"""Activate pllm; use protenix_abtcr/bin/python -B this_file after sampling.
Verify full H3 outputs, record paper/code alignment, and publish task-local results.
"""
import json,sys
from pathlib import Path
from statistics import mean
ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
RUN=ROOT/'output/diagnostics/v12_cadd_paper_audit_20261119'
BASE=ROOT/'output/downstream_generation/v12_diffusion18000_generation_benchmark_20261119'
ONE=ROOT/'output/downstream_generation/v12_diffusion18000_one_step_cdr_20261119'
CAUSE=ROOT/'output/diagnostics/v12_cdr_sampling_cause_20261119'
REF=ROOT/'output/reference_sources/ml_cadd_paper_audit_20261119'
PAPER='https://arxiv.org/html/2510.01329v1'
GIT='https://github.com/apple-aiml-research/ml-cadd/blob/a10369bc60f2c96fc253d4aeb33fa3872c44390f/'

def records(p):return [json.loads(s) for s in p.read_text().splitlines()]
def score(rows):
 return mean(mean(sum(a==c for a,c in zip(p['reference'],p['sequence']))/len(p['reference']) for p in rows if p['fold']==f) for f in sorted({p['fold'] for p in rows}))*100

def main():
 b.verify(BASE);plan=b.read(RUN/'plan.json');receipt=b.read(RUN/'COMPLETE.json');assert receipt['status']=='success'
 assert b.sha(RUN/'plan.json')==receipt['plan_sha256'] and b.sha(REF/'manifest.json')==plan['reference_manifest_sha256']
 for group in ('source_sha256','data_sha256'):
  for p,h in plan[group].items():assert b.sha(p)==h
 for p,h in receipt['artifacts'].items():assert b.sha(p)==h
 refs=b.read(REF/'manifest.json')
 for p,h in refs['files'].items():assert b.sha(REF/p)==h['sha256']
 prior_receipts={}
 for prior in (BASE,ONE,CAUSE):
  proof=b.read(prior/'FINAL_VERIFIED.json');assert proof['status']=='passed'
  prior_receipts[str(prior/'FINAL_VERIFIED.json')]=b.sha(prior/'FINAL_VERIFIED.json')
  if prior==BASE:
   for mode in ('continuous_on','continuous_off'):
    for task in ('kong','sab23'):
     evidence=proof['verified'][mode+'/'+task]
     for filename,key in (('metrics.json','metrics_sha256'),('predictions.jsonl','predictions_sha256')):
      assert b.sha(prior/mode/task/filename)==evidence[key]
  else:
   for p,h in proof['artifacts'].items():assert b.sha(p)==h
 assert b.read(RUN/'preflight.json')['native_default_exact_replay']==32
 allmetrics={};artifacts={};verified={}
 for task in ('kong','sab23'):
  truth={(r['fold'],r['row']):r for r in b.reader().records(task)[0] if r['mode']=='cdrh3'}
  originals={(p['fold'],p['row']):p for p in records(BASE/'continuous_on'/task/'predictions.jsonl') if p['mode']=='cdrh3'}
  allmetrics[task]={}
  for name,config in plan['configs'].items():
   out=RUN/name/task;pred=records(out/'predictions.jsonl');m=b.read(out/'metrics.json')
   assert m['config']==config and m['checkpoint_sha256']==plan['checkpoint_sha256']==b.EXPECTED_SHA
   assert len(pred)==len(truth)==m['n'] and {(p['fold'],p['row']) for p in pred}==set(truth)
   for p in pred:
    key=(p['fold'],p['row']);r=truth[key]
    ref=''.join(r['gold_'+k][i] for k in ('h','l') for i in r['mask_'+k])
    assert p['reference']==ref and p['key']==r['key'] and p['seed']==originals[key]['batch_seed']
    assert len(p['sequence'])==len(ref) and set(p['sequence'])<=set('ACDEFGHIKLMNPQRSTVWY')
   value=score(pred);assert abs(value-m['aar_percent'])<1e-9
   assert b.sha(out/'predictions.jsonl')==m['predictions_sha256']
   for f in ('metrics.json','predictions.jsonl'):artifacts[str(out/f)]=b.sha(out/f)
   allmetrics[task][name]=value;verified[name+'/'+task]=dict(n=len(pred),original_reference_and_seed=True,independent_score=True)
  for mode in ('continuous_on','continuous_off'):
   allmetrics[task]['old_soft_t1_'+mode]=b.read(BASE/mode/task/'metrics.json')['modes']['cdrh3']['airgen_aar_percent']
   allmetrics[task]['one_greedy_'+mode]=b.read(ONE/mode/'argmax'/task/'metrics.json')['modes']['cdrh3']['airgen_aar_percent']
   allmetrics[task]['soft_greedy_'+mode]=b.read(CAUSE/('argmax_full_'+mode.removeprefix('continuous_'))/task/'metrics.json')['aar_percent']
 b.write(RUN/'summary.json',allmetrics)
 audit=dict(paper=PAPER,official_commit=refs['commit'],paper_results=dict(HumanEval={'DiffuCoder':67.1,'CADD':72.0},MBPP={'DiffuCoder':74.2,'CADD':75.7},source=PAPER+'#S5.SS3'),
  verified_matches=['masked-position additive continuous input','linear (1-t) embedding + t noise','detached continuous training branch','continuous dropout 0.1','fresh Gaussian at every update matches released code','soft estimate uses raw softmax; token temperature separate'],
  verified_differences=dict(token_temperature={'ours_previous':1.,'official_code_reproduction':.1,'source':GIT+'reproduce.md'},estimator={'paper_main':'hard','released_code_reproduction':'weighted','ours_previous':'weighted','source':[PAPER+'#S4.SS3',GIT+'reproduce.md']},loss={'paper':'simplified CE, optional MSE','ours':'gamma1 focal; reciprocal time weight 1/(t+0.05); target-normalized record/view objective','causality':'Not established without matched training ablation'},unmasking={'ours':'ceil(target_length*s) remaining per row over64 steps','released_code':'one entropy-selected token per step;512-step/512-slot example','causality':'Not isolated by current parameter tests; domain adaptation, not automatically a bug'},comparison={'ours':'same CADD checkpoint with continuous disabled','paper':'separately trained matched MDM/CADD','implication':'Our off ablation cannot establish CADD-vs-MDM training benefit'},metric={'ours':'single-reference CDR AAR','paper':'text MAUVE/genPPL; image FID; code pass@1','implication':'No guaranteed monotonic improvement on CDR AAR'}),
  rejected_bug_claims=['Missing extra MSE is not a violation: paper mainly uses simplified CE','Fresh-noise reconstruction matches official implementation; Gaussian posterior equations alone do not prove a port bug','Official shifted logits belong to its backbone/label convention; do not copy shift into same-position V12'],
  remaining=['Matched CE-only and pure-discrete training controls are absent','Training-budget sufficiency is unproven; epoch count alone cannot decide','Unmasking schedule and embedding/noise calibration not isolated in this run','No claim of paper reproduction or held-out hyperparameter selection'])
 b.write(RUN/'paper_alignment.json',audit)
 b.write(RUN/'FINAL_VERIFIED.json',dict(status='passed',updated_utc=b.now(),verified=verified,artifacts=artifacts,prior_receipts=prior_receipts,summary_sha256=b.sha(RUN/'summary.json'),alignment_sha256=b.sha(RUN/'paper_alignment.json'),plan_sha256=b.sha(RUN/'plan.json'),verifier_sha256=b.sha(Path(__file__))))
 lines=['<a id="v12-cadd-paper-audit-20261119"></a>','##### V12 checkpoint18000：CADD论文/官方代码核对','',
  f'原文：[CADD]({PAPER})；代码固定commit `{refs["commit"]}`，本地[来源清单]({REF}/manifest.json)。公开代码复现设置为weighted/T0.1，论文主文默认hard；二者需分别描述。参考[官方复现说明]({GIT}reproduce.md)。本次固定64步与本地entropy日程，仅隔离估计器/温度，不称512步官方实验复现。','',
  '| 本地设置（全量H3） | Kong AAR % | SAb23H2 AAR % |', '| --- | --- | --- |']
 settings=[('旧：soft/T1/continuous on','old_soft_t1_continuous_on'),('hard/T1/continuous on','hard_t1'),('soft/T0.1/continuous on','soft_t01'),('hard/T0.1/continuous on','hard_t01'),('T0.1/continuous off','off_t01'),('hard/token argmax/continuous on','hard_greedy'),('原soft/token argmax/continuous on','soft_greedy_continuous_on'),('原一步token argmax/continuous off','one_greedy_continuous_off')]
 for label,key in settings:
  if key in plan['configs']:label=f'[{label}]({RUN/key}/kong/metrics.json)'
  lines.append(f'| {label} | {allmetrics["kong"][key]:.2f} | {allmetrics["sab23"][key]:.2f} |')
 lines += ['',f'[全部任务指标与准确路径]({RUN}/summary.json) · [逐项论文/代码对照与未解决项]({RUN}/paper_alignment.json) · [独立验收]({RUN}/FINAL_VERIFIED.json)。',
  '', '本轮发现：固定weighted/64步，T1→T0.1显著提高两个任务的单次AAR；同温度下hard与weighted接近，切换估计器没有解决剩余差距。T0.1的continuous off仍高于on，一步off/argmax仍高于本轮全部多步设置。已定位采样配置影响，尚未建立剩余差距的训练因果解释。单组固定种子结果不作为统计显著性声明。',
  '', '结论边界：temperature同时改变离散token概率和entropy选位排序；hard/weighted只改变连续估计。训练损失并非论文原始CE，当前同权重off对照也不是独立MDM训练baseline。代码接线/每步新噪声/stop-gradient/dropout与公开代码一致；不把论文Gaussian一般推导与公开flow实现的差别误报成我们的移植错误。',
  '', '本轮为已看过测试集上的机制诊断，不将最佳设置宣称为独立验证的新SOTA；多步/整链生成及训练层面的收益需各自对照。']
 block='<!-- v12-cadd-paper-results-20261119 -->\n'+'\n'.join(lines)+'\n<!-- /v12-cadd-paper-results-20261119 -->'
 p=ROOT/'downstream/benchmark/RESULTS.md';s=p.read_text();a='<!-- v12-cadd-paper-results-20261119 -->';z='<!-- /v12-cadd-paper-results-20261119 -->'
 if a in s:left=s.index(a);right=s.index(z,left)+len(z);s=s[:left]+block+s[right:]
 else:i=s.index('### §0.6 AB Light-chain pairing');s=s[:i]+block+'\n\n'+s[i:]
 p.write_text(s)
 p=ROOT/'downstream/benchmark/RESULTS_SUMMARY.md';s=p.read_text();note=f'CADD论文/代码设置核对：[完整温度×连续估计对照]({ROOT}/downstream/benchmark/RESULTS.md#v12-cadd-paper-audit-20261119)。'
 if note not in s:s=s.replace('### AB Light-chain pairing',note+'\n\n### AB Light-chain pairing',1)
 p.write_text(s)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import numpy as np
 keys=['old_soft_t1_continuous_on','hard_t1','soft_t01','hard_t01','off_t01','hard_greedy','one_greedy_continuous_off']
 labels=['Soft\nT=1','Hard\nT=1','Soft\nT=0.1','Hard\nT=0.1','Off\nT=0.1','Hard\nGreedy','1-step\nOff/Greedy']
 fig,axes=plt.subplots(1,2,figsize=(13,5))
 for ax,task in zip(axes,('kong','sab23')):
  bars=ax.bar(np.arange(len(keys)),[allmetrics[task][k] for k in keys],color=['#64748b','#008080','#008080','#008080','#c28c1a','#008080','#c28c1a'])
  ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3);ax.set_xticks(np.arange(len(keys)),labels,fontsize=8);ax.set_ylim(0,55);ax.set_title(task+' H3');ax.set_ylabel('AAR (%)')
 fig.suptitle('CADD paper/code settings audit | Frozen V12 checkpoint 18,000')
 fig.tight_layout();fig.savefig(RUN/'paper_sampling_comparison.pdf');fig.savefig(RUN/'paper_sampling_comparison.png',dpi=150)
 print(json.dumps(allmetrics,indent=2))

if __name__=='__main__':main()
