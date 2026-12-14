"""After diagnose_v12_cdr_sampling.py finishes, activate pllm and run this file.
Independently verify frozen artifacts, native replay, paired RNG, and scores;
publish diagnosis in the CDR result section, with no model/training edits.
"""
import json
import sys
import hashlib
from pathlib import Path
from statistics import mean
ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
RUN=ROOT/'output/diagnostics/v12_cdr_sampling_cause_20261119'
BASE=ROOT/'output/downstream_generation/v12_diffusion18000_generation_benchmark_20261119'
ONE=ROOT/'output/downstream_generation/v12_diffusion18000_one_step_cdr_20261119'

def records(path):return [json.loads(s) for s in path.read_text().splitlines()]
def key(p):return p['fold'],p['row']
def score(rows):
    groups={f:[] for f in sorted({p['fold'] for p in rows})}
    for p in rows:
        assert len(p['reference'])==len(p['sequence'])
        groups[p['fold']].append(sum(x==y for x,y in zip(p['reference'],p['sequence']))/len(p['reference']))
    return mean(mean(v) for v in groups.values())*100

def main():
    import numpy as np
    b.verify(BASE)
    one_verified=b.read(ONE/'FINAL_VERIFIED.json');assert one_verified['status']=='passed'
    for path,expected in one_verified['artifacts'].items():assert b.sha(path)==expected
    base_verified=b.read(BASE/'FINAL_VERIFIED.json');assert base_verified['status']=='passed'
    complete=b.read(RUN/'COMPLETE.json');assert complete['status']=='success'
    plan=b.read(RUN/'plan.json')
    for group in ('source_sha256','data_sha256'):
        for p,h in plan[group].items():assert b.sha(p)==h
    for p,h in complete['artifacts'].items():assert b.sha(p)==h
    summary={};verified={};hashes={}
    for task in ('kong','sab23'):
        truth={key(r):r for r in b.reader().records(task)[0] if r['mode']=='cdrh3'}
        summary[task]={}
        for mode in b.MODES:
            suffix=mode.removeprefix('continuous_')
            for filename,field in [('predictions.jsonl','predictions_sha256'),('metrics.json','metrics_sha256')]:
                assert b.sha(BASE/mode/task/filename)==base_verified['verified'][mode+'/'+task][field]
            gp=RUN/('argmax_full_'+suffix)/task
            sp=RUN/('stochastic_panel_'+suffix)/task
            greedy=records(gp/'predictions.jsonl');panel=records(sp/'predictions.jsonl')
            assert len(panel)==(320 if task=='kong' else 60)
            assert len({key(p) for p in panel})==len(panel)
            base={key(p):p for p in records(BASE/mode/task/'predictions.jsonl') if p['mode']=='cdrh3'}
            assert len(greedy)==len(truth) and {key(p) for p in greedy}==set(truth)
            gm={key(p):p for p in greedy}
            for p in greedy+panel:
                original=truth[key(p)]
                ref=''.join(original['gold_'+k][i] for k in ('h','l') for i in original['mask_'+k])
                assert ref==p['reference']==base[key(p)]['reference']
                assert len(p['sequence'])==len(ref) and set(p['sequence'])<=set('ACDEFGHIKLMNPQRSTVWY')
                assert p['trace']['correct']==sum(x==y for x,y in zip(ref,p['sequence']))
                assert p['trace']['n']==len(ref) and p['forward_calls']==64
                assert p['seed']==base[key(p)]['batch_seed']
            for p in panel:
                assert p['sequence']==base[key(p)]['sequence']
                assert p['rng_sha256']==gm[key(p)]['rng_sha256']
            for path,rows in [(gp,greedy),(sp,panel)]:
                metrics=b.read(path/'metrics.json');assert abs(score(rows)-metrics['aar_percent'])<1e-9
                for f in ('metrics.json','predictions.jsonl'):hashes[str(path/f)]=b.sha(path/f)
                verified[str(path)]=dict(n=len(rows),original_reference=True,score_recomputed=True)
            delta={f:[] for f in sorted({p['fold'] for p in greedy})}
            for p in greedy:
                old=base[key(p)]
                d=(sum(x==y for x,y in zip(p['reference'],p['sequence']))-sum(x==y for x,y in zip(old['reference'],old['sequence'])))/len(p['reference'])*100
                delta[p['fold']].append(d)
            rng=np.random.default_rng(20261119);boot=np.zeros(2000)
            for ds in delta.values():
                arr=np.array(ds);boot+=arr[rng.integers(0,len(arr),size=(2000,len(arr)))].mean(1)/len(delta)
            one={d:score([p for p in records(ONE/mode/d/task/'predictions.jsonl') if p['mode']=='cdrh3']) for d in ('argmax','stochastic')}
            full=b.read(gp/'metrics.json');panelmetrics=b.read(sp/'metrics.json')
            for field in ('selected_probability','max_probability'):
                panelmetrics['mean_'+field]=mean(mean(p['trace'][field]/len(p['reference']) for p in panel if p['fold']==f) for f in sorted({p['fold'] for p in panel}))
            first={key(p):p for p in records(ONE/mode/'argmax'/task/'predictions.jsonl') if p['mode']=='cdrh3'}
            flips={f:[] for f in delta}
            for p in greedy:
                prior=first[key(p)];assert prior['reference']==p['reference']
                lost=sum(a==g and z!=g for a,z,g in zip(prior['sequence'],p['sequence'],p['reference']))/len(p['reference'])*100
                fixed=sum(a!=g and z==g for a,z,g in zip(prior['sequence'],p['sequence'],p['reference']))/len(p['reference'])*100
                flips[p['fold']].append((lost,fixed))
            lost=mean(mean(x[0] for x in group) for group in flips.values())
            fixed=mean(mean(x[1] for x in group) for group in flips.values())
            assert abs((full['aar_percent']-one['argmax'])-(fixed-lost))<1e-9
            summary[task][mode]=dict(one_step=one,stochastic64=score(list(base.values())),argmax64=full['aar_percent'],argmax64_minus_stochastic64=mean(mean(ds) for ds in delta.values()),paired_bootstrap95_pp=np.quantile(boot,[.025,.975]).tolist(),bootstrap_scope='Paired record resampling within each fold; conditional on this seed, not seed uncertainty',first_pass_correct_lost_pp=lost,first_pass_wrong_fixed_pp=fixed,panel=panelmetrics)
    b.write(RUN/'summary.json',summary)
    b.write(RUN/'FINAL_VERIFIED.json',dict(status='passed',updated_utc=b.now(),requirements=dict(same_checkpoint=True,full_H3_coverage=True,native_stochastic_exact_replay=True,paired_rng_equal_on_panel=True,independent_AAR=True,training_unchanged=True),verified=verified,artifacts=hashes,summary_sha256=b.sha(RUN/'summary.json'),plan_sha256=b.sha(RUN/'plan.json'),verifier_sha256=b.sha(Path(__file__))))
    lines=['<a id="v12-sampling-cause-20261119"></a>','##### V12 checkpoint18000：采样下降归因（2026-11-19）','',
        '完整H3受控实验；checkpoint、输入、种子、精度固定。64步argmax仍消耗原categorical抽样的随机数，以保持continuous噪声流。Kong 3127条、SAb23H2 60条；本次为测试集诊断，不作重新选参后的独立SOTA声明。','',
        '| 任务 | continuous | 一步随机 | 一步argmax | 64步随机 | 64步argmax | 固定64步的argmax增益（pp；配对bootstrap95%） |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for task in ('kong','sab23'):
      for mode in b.MODES:
        m=summary[task][mode];lo,hi=m['paired_bootstrap95_pp']
        lines.append(f'| {task} | {mode} | {m["one_step"]["stochastic"]:.2f} | {m["one_step"]["argmax"]:.2f} | {m["stochastic64"]:.2f} | {m["argmax64"]:.2f} | {m["argmax64_minus_stochastic64"]:+.2f} [{lo:+.2f}, {hi:+.2f}] |')
    lines += ['',f'[逐组原始指标与分解]({RUN}/summary.json) · [独立验收]({RUN}/FINAL_VERIFIED.json)。区间仅反映该种子下的样本差异，不覆盖随机种子不确定性。',
      '', '代码证据：native sample最终token使用multinomial；estimator控制continuous向量而非token策略。熵决定填哪个位置，不保证该位置最终抽中最高概率token；已提交token不会再修改。64次前向不是每个token修订64次。观察器真值仅评分，不改变前向。',
      '', '归因面板采用Kong每折原第一批32条（合计320）及全部60条SAb23H2 H3，原随机输出逐条精确回放；同批argmax与随机的每步categorical后RNG指纹一致。固定随机前缀的argmax概率诊断不等同于完整argmax轨迹，因此同时提供上表全量实验。',
      '', '可执行建议：CDR单参考AAR比较显式使用argmax，随机生成另报多样性/有效性；不要把estimator=argmax当作token argmax。continuous和训练不足均不能仅凭旧64步随机结果判为主要原因。本结论限已测试CDR恢复；整链EOS退化、训练校准、实际结合及其他checkpoint未由此解决。']
    lines += ['', '逐步填空的净退化（先逐token配对，再按原评分口径聚合；单位pp）：', '',
        '| 任务 | continuous | 一步正确、64步错误 | 一步错误、64步正确 | 净变化 |',
        '| --- | --- | --- | --- | --- |']
    for task in ('kong','sab23'):
      for mode in b.MODES:
        m=summary[task][mode];lost=m['first_pass_correct_lost_pp'];fixed=m['first_pass_wrong_fixed_pp']
        lines.append(f'| {task} | {mode} | {lost:.2f} | {fixed:.2f} | {fixed-lost:+.2f} |')
    lines += ['', '固定64步时，改token选择直接改善AAR；固定argmax时，64步比一步更差，且64步continuous开启低于关闭。continuous的作用与token策略有交互：不能把各因素的差异当作普适、可独立相加的贡献。',
        '', '机制边界：关闭continuous的argmax路径中，逐步填入的自生成token改变后续上下文；熵选位且提交后不可重写，净损失由上表逐token配对证实。开启continuous后还引入自估计embedding与重采噪声，已测得整体额外影响，但尚未分别定位soft估计、噪声重采或训练校准的贡献。',
        '', 'Kong固定320条随机轨迹诊断：continuous开启/关闭时，提交位置平均最大预测概率约81.20%/47.84%，同位置argmax实际正确率约40.34%/41.48%；置信度与正确率脱节是观察证据，不据此宣称已证明某个训练损失或连续更新公式有bug。']
    block='<!-- v12-sampling-cause-results-20261119 -->\n'+'\n'.join(lines)+'\n<!-- /v12-sampling-cause-results-20261119 -->'
    bench=ROOT/'downstream/benchmark'
    p=bench/'RESULTS.md';text=p.read_text();marker='<!-- v12-sampling-cause-results-20261119 -->'
    if marker in text:
        a=text.index(marker);z=text.index('<!-- /v12-sampling-cause-results-20261119 -->',a)+len('<!-- /v12-sampling-cause-results-20261119 -->');text=text[:a]+block+text[z:]
    else:
        point=text.index('### §0.6 AB Light-chain pairing');text=text[:point]+block+'\n\n'+text[point:]
    p.write_text(text)
    p=bench/'RESULTS_SUMMARY.md';text=p.read_text();note=f'采样下降归因（固定checkpoint18000）：[全量H3因子对照、配对区间与机制证据]({bench}/RESULTS.md#v12-sampling-cause-20261119)。'
    if note not in text:text=text.replace('### AB Light-chain pairing',note+'\n\n### AB Light-chain pairing',1)
    p.write_text(text)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,task in zip(axes,('kong','sab23')):
        x=np.arange(4)
        for j,mode in enumerate(b.MODES):
            m=summary[task][mode];values=[m['one_step']['stochastic'],m['one_step']['argmax'],m['stochastic64'],m['argmax64']]
            bars=ax.bar(x+(j-.5)*.36,values,width=.34,label=mode)
            ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
        ax.set_xticks(x,['1 stochastic','1 argmax','64 stochastic','64 argmax'],rotation=12)
        ax.set_ylim(0,55);ax.set_title(task+' H3, full benchmark');ax.set_ylabel('AAR (%)');ax.legend(fontsize=8)
    fig.suptitle('Sampling-policy diagnosis | Same V12 checkpoint 18,000')
    fig.tight_layout();fig.savefig(RUN/'sampling_cause.pdf');fig.savefig(RUN/'sampling_cause.png',dpi=150)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
