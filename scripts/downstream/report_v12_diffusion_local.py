"""Independently score pinned local CADD outputs and export comparison figures.

Activate pllm; use protenix_abtcr/bin/python -B THIS_FILE --run ABS
[--generation-only]. Reads predictions; never trains or changes model weights.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream.evaluate_v12_diffusion_local import (
    GEN_MODES, TASKS, read, write, sha, now, edit_distance, TEMPLATE)


def generation_report(run):
    import numpy as np
    import pandas as pd
    from dllm.pipelines.immune_llada.data.records import BioSeqRecord
    plan = read(run/'plan.json')
    assert read(run/'generation/COMPLETE.json')['status']=='success'
    assert sha(run/'generation_cases.json')==plan['generation_cases_sha256']
    cases = {r['case_id']:r for r in read(run/'generation_cases.json')}
    expected = {(c,s) for c in cases for s in plan['generation_seeds']}
    rows=[]
    for mode in GEN_MODES:
        p=run/'generation'/f'{mode}.jsonl'
        receipt=read(p.with_name(f'{mode}_completion.json'))
        assert receipt['status']=='success' and receipt['output_sha256']==sha(p)
        items=[json.loads(x) for x in p.read_text().splitlines()]
        assert len(items)==len(expected) and {(x['case_id'],x['seed']) for x in items}==expected
        for x in items:
            c=cases[x['case_id']]
            r=BioSeqRecord.from_prepared_dict(c['record'])
            chain=next(ch for ch in r.chains if ch.role==c['role'])
            reference=chain.sequence if c['whole_chain'] else chain.regions['CDR3']
            assert x['reference']==reference and x['mode']==mode and x['group']==c['group']
            seq=x['sequence']
            assert x['length']==len(seq) and x['reference_length']==len(reference)
            canonical=bool(seq) and all(ch in 'ACDEFGHIKLMNPQRSTVWY' for ch in seq)
            assert x['canonical']==canonical and x['conditions_unchanged']
            if not c['whole_chain']:
                assert len(seq)==len(reference)
                aar=sum(a==b for a,b in zip(seq,reference))/len(reference)
                assert abs(aar-x['amino_acid_recovery'])<1e-12
            assert abs(x['edit_similarity']-(1-edit_distance(seq,reference)/max(len(seq),len(reference),1)))<1e-12
            rows.append(x)
    full=[x for x in rows if x['whole_chain']]
    sequence_list=sorted({x['sequence'] for x in full if x['canonical']})
    path=run/'generation/light_chain_numbering.json'
    identity=sha_bytes(json.dumps(sequence_list).encode())
    if path.exists():
        numbered=read(path)
        assert numbered['sequence_list_sha256']==identity
    else:
        from anarci import anarci
        hmmer = Path('/project_c20250601/251105016/conda/envs/protenix_abtcr/bin')
        if not (hmmer/'hmmscan').is_file():
            raise FileNotFoundError('Required local hmmscan binary missing')
        original_path = os.environ.get('PATH', '')
        # ANARCI's J-region rescue internally omits hmmerpath; scope PATH to this process.
        os.environ['PATH'] = str(hmmer) + os.pathsep + original_path
        try:
            numbering,details,_=anarci([(str(i),s) for i,s in enumerate(sequence_list)],
                scheme='imgt',output=False,ncpu=4,assign_germline=False,hmmerpath=str(hmmer))
        finally:
            os.environ['PATH'] = original_path
        result={}
        for i,(num,detail) in enumerate(zip(numbering,details)):
            types=[d['chain_type'] for d in detail] if num and detail else []
            result[sha_bytes(sequence_list[i].encode())]=dict(chain_types=types,light_domain=any(t in ('K','L') for t in types))
        numbered=dict(sequence_list_sha256=identity,unique_sequences=len(sequence_list),hmmscan_sha256=sha(hmmer/'hmmscan'),
            method='ANARCI IMGT; default bit-score80; recognized K/L domain; no regex fallback',sequences=result)
        write(path,numbered)
    for x in full:
        x['light_domain_recognized']=numbered['sequences'].get(sha_bytes(x['sequence'].encode()),{}).get('light_domain',False)
    grouped=defaultdict(list)
    for x in rows: grouped[x['group'],x['mode']].append(x)
    summary=[]
    for (group,mode),items in grouped.items():
        bycase=defaultdict(list)
        for x in items:bycase[x['case_id']].append(x)
        pair_distance=[]
        for samples in bycase.values():
            pair_distance.extend(edit_distance(a['sequence'],b['sequence'])/max(a['length'],b['length'],1)
                for a,b in combinations(samples,2))
        summary.append(dict(group=group,mode=mode,records=len(bycase),samples=len(items),
            canonical_rate=np.mean([x['canonical'] for x in items]),
            mean_length=np.mean([x['length'] for x in items]),
            edit_similarity=np.mean([x['edit_similarity'] for x in items]),
            amino_acid_recovery=np.mean([x['amino_acid_recovery'] for x in items]) if not items[0]['whole_chain'] else None,
            eos_rate=np.mean([x['eos_found'] for x in items]) if items[0]['whole_chain'] else None,
            light_domain_rate=np.mean([x['light_domain_recognized'] for x in items]) if items[0]['whole_chain'] else None,
            within_prompt_unique_fraction=np.mean([len({x['sequence'] for x in ss})/len(ss) for ss in bycase.values()]),
            pairwise_normalized_edit_distance=np.mean(pair_distance)))
    pd.DataFrame(summary).to_csv(run/'generation_comparison.csv',index=False)
    differences=[]
    for group in plan['generation_coverage']:
        metric='edit_similarity' if group=='oas_heavy_to_light' else 'amino_acid_recovery'
        values={}
        for mode in GEN_MODES:
            bycase=defaultdict(list)
            for x in grouped[group,mode]:bycase[x['case_id']].append(x[metric])
            values[mode]={k:np.mean(v) for k,v in bycase.items()}
        ids=sorted(values[GEN_MODES[0]])
        for left,right in [('diffusion_continuous','diffusion_discrete'),('diffusion_continuous','parent_discrete')]:
            delta=np.array([values[left][k]-values[right][k] for k in ids])
            rng=np.random.default_rng(18000)
            estimates=delta[rng.integers(0,len(delta),(5000,len(delta)))].mean(1)
            lo,hi=np.quantile(estimates,[.025,.975])
            differences.append(dict(group=group,metric=metric,left=left,right=right,
                mean_delta=float(delta.mean()),paired_record_bootstrap95=[float(lo),float(hi)],records=len(ids)))
    write(run/'generation_summary.json',dict(status='passed',at_utc=now(),samples=len(rows),
        cases_per_mode=len(cases),unique_source_records=len({c['record_sha256'] for c in cases.values()}),
        seeds=plan['generation_seeds'],metrics=summary,comparisons=differences,
        uncertainty='Paired bootstrap over records after averaging three seeds; exploratory, no multiple-testing correction',
        limitations=plan['limits']))
    return summary,differences


def sha_bytes(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()


def report(run, generation_only=False):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    summary,differences=generation_report(run)
    if generation_only:
        print(json.dumps(summary,ensure_ascii=False),flush=True)
        return
    assert read(run/'status.json')['status']=='success'
    from scripts.downstream import run_v12_representation_suite as shared
    from scripts.downstream.evaluate_v12_diffusion_local import configure, summarize
    frames=[]
    for mode in ('clean','mask_mc','continuous_mc'):
        sub=run/'representation'/mode
        configure(sub)
        for task in TASKS:
            assert read(sub/task/'dispatch_status.json')['status']=='success'
            shared.verify_task(sub,task)
        summarize(sub)
        f=pd.read_csv(sub/'comparison.csv').rename(columns={'value':mode})
        frames.append(f)
    joined=frames[0]
    for f in frames[1:]:joined=joined.merge(f,on=['task','setting','metric'],validate='one_to_one')
    from scripts.downstream.report_v10_representation_local import metric_entries
    reference_checks={}
    parent_sha=sha(TEMPLATE/'checkpoint/model.safetensors')
    for task in TASKS:
        completion=read(TEMPLATE/task/'completion.json')
        assert completion['model_sha256']==parent_sha
        for name,digest in completion['artifacts_sha256'].items():
            assert sha(TEMPLATE/name)==digest
        reference_checks[task]=dict(completion_sha256=sha(TEMPLATE/task/'completion.json'),artifacts_verified=True)
    ref=pd.DataFrame(metric_entries(TEMPLATE,TASKS)).rename(columns={'v10_25000':'v12_best82688'})
    write(run/'reference_verification.json',dict(status='passed',model_sha256=parent_sha,tasks=reference_checks,
        extraction='Recomputed scalar table from original artifact-bound metrics; no unverified comparison CSV reuse'))
    joined=joined.merge(ref,on=['task','setting','metric'],validate='one_to_one')
    assert not joined.isna().any().any()
    joined['continuous_minus_clean']=joined.continuous_mc-joined.clean
    joined['continuous_minus_mask']=joined.continuous_mc-joined.mask_mc
    joined['diffusion_clean_minus_parent']=joined.clean-joined.v12_best82688
    joined.to_csv(run/'representation_comparison.csv',index=False)
    grouped=[]
    specs=[('gdp_a1','cv_mean_spearman','mean across 4 paper properties; Tm2 reported separately'),
           ('specificity','accuracy','five-fold mean'),
           ('specificity','f1_macro','five-fold mean'),
           ('sceptr-paper','macro_auroc','mean across 8 shot counts'),
           ('t1-cdr3ab','auroc_mean','mean across 3 evaluation splits')]
    for task,metric,label in specs:
        f=joined[(joined.task==task)&(joined.metric==metric)]
        if task=='gdp_a1':
            f=f[f.setting!='Tm2']
        assert len(f)>0
        grouped.append(dict(task=task,metric=metric,aggregation=label,
            **{mode:float(f[mode].mean()) for mode in ('v12_best82688','clean','mask_mc','continuous_mc')}))
    write(run/'representation_summary.json',dict(status='passed',at_utc=now(),tasks=list(TASKS),
        verified_task_mode_pairs=12,scalar_settings=len(joined),summary=grouped,
        limits='Four tasks, not all eleven. No test-tuned view hyperparameters. Original GDP reference CV and dataset exposure limitations remain.'))
    figures=run/'figures'; figures.mkdir(exist_ok=True)
    colors=['#7b8794','#e09f3e','#20788a']
    with PdfPages(figures/'diffusion_continuous_comparison.pdf') as pdf:
        fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
        groups=[g for g in read(run/'plan.json')['generation_coverage'] if g!='oas_heavy_to_light']
        x=np.arange(len(groups)); table={(r['group'],r['mode']):r for r in summary}
        labels=['Parent BERT / discrete','Diffusion / discrete','Diffusion / continuous']
        for i,mode in enumerate(GEN_MODES):
            axes[0].bar(x+(i-1)*.25,[table[g,mode]['amino_acid_recovery'] for g in groups],.25,label=labels[i],color=colors[i])
        axes[0].set(xticks=x,xticklabels=['Ab H3','TCR beta CDR3','VHH CDR3','VNAR CDR3'],ylabel='Record-macro amino acid recovery',ylim=(0,1),title='Same-length CDR recovery / 3 seeds')
        axes[0].tick_params(axis='x',rotation=15);axes[0].legend(fontsize=8)
        fields=['eos_rate','light_domain_rate','edit_similarity','within_prompt_unique_fraction']
        x=np.arange(len(fields))
        for i,mode in enumerate(GEN_MODES):axes[1].bar(x+(i-1)*.25,[table['oas_heavy_to_light',mode][k] for k in fields],.25,color=colors[i],label=labels[i])
        axes[1].set(xticks=x,xticklabels=['EOS','K/L domain','Ref. similarity','Unique / prompt'],ylim=(0,1),title='H-to-L generation / free EOS')
        axes[1].tick_params(axis='x',rotation=15)
        fig.suptitle('V12 diffusion step 18000: fixed development-set generation',fontsize=13)
        pdf.savefig(fig);fig.savefig(figures/'generation_comparison.png',dpi=180);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
        styles=[('v12_best82688','Parent BERT','#7b8794'),('clean','Diffusion clean','#5d69b1'),('mask_mc','Mask MC4','#e09f3e'),('continuous_mc','Continuous MC4','#20788a')]
        for mode,label,color in styles:
            f=joined[joined.task=='gdp_a1']
            axes[0].plot(np.arange(len(f)),f[mode],marker='o',label=label,color=color)
            s=joined[joined.task=='sceptr-paper'].copy()
            s['shot']=s.setting.str.extract(r'(\d+)').astype(int)
            s=s.sort_values('shot')
            axes[1].plot(s.shot,s[mode],marker='o',label=label,color=color)
        axes[0].set(xticks=np.arange(len(f)),xticklabels=f.setting.tolist(),ylabel='Spearman',title='GDPa1 / original reference CV')
        axes[0].tick_params(axis='x',rotation=20)
        axes[1].set(xscale='log',xlabel='Support examples per target',ylabel='Macro AUROC',title='SCEPTR / all 6950 fixed episodes')
        axes[1].legend(fontsize=8)
        for a in axes:a.grid(alpha=.2)
        fig.suptitle('Frozen representation: same data, splits and task heads',fontsize=13)
        pdf.savefig(fig);fig.savefig(figures/'representation_comparison.png',dpi=180);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
        t1=joined[(joined.task=='t1-cdr3ab') & (joined.metric=='auroc_mean')]
        spec=joined[joined.task=='specificity']
        for i,(mode,label,color) in enumerate(styles):
            axes[0].bar(np.arange(len(t1))+(i-1.5)*.19,t1[mode],.19,label=label,color=color)
            axes[1].bar(np.arange(len(spec))+(i-1.5)*.19,spec[mode],.19,label=label,color=color)
        axes[0].set(xticks=np.arange(len(t1)),xticklabels=t1.setting.tolist(),
            ylabel='AUROC / five-fold mean',ylim=(0,1),title='T1 CDR3ab / original evaluation splits')
        axes[1].set(xticks=np.arange(len(spec)),xticklabels=spec.metric.tolist(),
            ylabel='Five-fold mean',ylim=(0,1),title='Antibody specificity / original protocol')
        axes[0].tick_params(axis='x',rotation=15)
        axes[1].legend(fontsize=8)
        for a in axes:a.grid(axis='y',alpha=.2)
        fig.suptitle('Frozen representation: binding and specificity',fontsize=13)
        pdf.savefig(fig);fig.savefig(figures/'binding_specificity_comparison.png',dpi=180);plt.close(fig)
    text='# V12 diffusion18000：本地生成与 continuous 表征对照\n\n'
    text+=f'完成时间：{now()}。完整独立18000快照；生成2610条，表征4项×3模式=12组全部验收。\n\n'
    text+='## 生成\n\n训练内固定验证集241条源记录构成290个任务案例，49条OAS分别用于H3和H→L。每个案例3种子、64步、entropy、temperature1，未按结果调采样参数。三路使用同一原生CADD sample，离散对照仅将连续输入置零。CDR为同长度补全，H→L在建画布前移除目标序列/长度。AAR为先逐记录平均三种子再宏平均。ANARCI K/L识别率是编号识别指标，不代表实验功能或结构质量。\n\n'
    text+='| 任务 | 父BERT离散 | Diffusion离散 | Diffusion连续 | 连续−离散（95%配对bootstrap） |\n|---|---:|---:|---:|---|\n'
    for group in read(run/'plan.json')['generation_coverage']:
        metric='edit_similarity' if group=='oas_heavy_to_light' else 'amino_acid_recovery'
        d=next(x for x in differences if x['group']==group and x['right']=='diffusion_discrete')
        vals=[next(x for x in summary if x['group']==group and x['mode']==mode)[metric] for mode in GEN_MODES]
        text+='| '+group+' | '+' | '.join(f'{v:.4f}' for v in vals)+f' | {d["mean_delta"]:+.4f} [{d["paired_record_bootstrap95"][0]:+.4f}, {d["paired_record_bootstrap95"][1]:+.4f}] |\n'
    text+='\nH→L一行报告与参考链的归一化编辑相似度，其他行为CDR AAR。区间未校正多重比较；仅作探索性诊断。\n\n## 表征\n\nclean为原干净输入；mask_mc/continuous_mc固定t=0.15、4视图与同掩码种子、同前向次数。continuous仅作用在已观测输入的MASK残基，不读取下游标签。1280维读出与原任务头预算保持。\n\n'
    full={r['mode']:r for r in summary if r['group']=='oas_heavy_to_light'}
    chain_table='\nH→L整链诊断（每种模式147条）：\n\n| 指标 | 父BERT离散 | Diffusion离散 | Diffusion连续 |\n|---|---:|---:|---:|\n'
    for key,label in [('eos_rate','EOS结束率'),('light_domain_rate','ANARCI K/L识别率')]:
        chain_table+='| '+label+' | '+' | '.join(f'{100*full[m][key]:.2f}%' for m in GEN_MODES)+' |\n'
    chain_table+='| 平均生成长度 | '+' | '.join(f'{full[m]["mean_length"]:.2f}' for m in GEN_MODES)+' |\n'
    chain_table+='\n本次原生continuous整链采样出现明显EOS退化，当前不能作为H→L整链默认路径；CDR结果须单独判断。编号识别不等同于生物功能验证。\n\n'
    text=text.replace('## 表征\n',chain_table+'## 表征\n',1)
    text+='| 任务/指标 | 父BERT82688 | Diffusion clean | Mask MC4 | Continuous MC4 |\n|---|---:|---:|---:|---:|\n'
    for r in grouped:text+='| '+r['task']+'/'+r['metric']+' | '+' | '.join(f'{r[k]:.4f}' for k in ('v12_best82688','clean','mask_mc','continuous_mc'))+' |\n'
    text+='\nGDP汇总采用论文主列AC-SINS/HIC/PR_CHO/Titer四项；额外Tm2保留在CSV和图中。分属性/分数据集/分shot完整数字见CSV，不能用均值掩盖各任务差异。保留GDP参考CV、原数据曝光限制；此次不覆盖剩余七项、全部官方生成benchmark或实验功能验证。\n\n'
    text+='## sampling核对\n\n训练与原生CADD sample仅向MASK目标注入连续状态，采样缺失目标的embedding由预测估计；连续更新每步重新抽高斯噪声。旧继承model.generate走通用离散路径，本轮显式调用CADD sample并记录开关。干净表征无MASK，连续分支自然不激活；本轮MC读出是独立测试方案，不应预先假设提升。参考[项目实现]('+str(ROOT/'dllm/pipelines/immune_llada/fixed_chain/v12_diffusion.py')+')与[CADD官方说明](https://github.com/apple-aiml-research/ml-cadd/blob/a10369bc60f2c96fc253d4aeb33fa3872c44390f/CADD.md)。\n\n'
    text+=f'\n整链失败的重要差异：训练continuous只作用于已观测残基和真实EOS，未知尾槽始终为普通MASK；整链生成却向全部135个槽注入连续状态。49条H→L案例每条平均多25.39个此类槽位。该差异已核实，是EOS退化的候选解释，尚未通过隔离实验确认因果；训练确实包含EOS监督。见[槽位诊断]({run}/full_chain_continuous_scope_diagnosis.json)。\n\n'
    text+=f'[生成CSV]({run}/generation_comparison.csv) · [表征CSV]({run}/representation_comparison.csv) · [PDF]({figures}/diffusion_continuous_comparison.pdf) · [验收]({run}/FINAL_VERIFIED.json)\n'
    (run/'README.md').write_text(text)
    artifacts=['plan.json','snapshot.json','status.json','cpu_qualification.json','cuda_qualification.json',
        'adapter_pytest.log','generation/light_chain_numbering.json',
        'generation_summary.json','representation_summary.json','generation_comparison.csv',
        'representation_comparison.csv','reference_verification.json','sampling_route_audit.json',
        'full_chain_continuous_scope_diagnosis.json','figures/diffusion_continuous_comparison.pdf',
        'figures/generation_comparison.png','figures/representation_comparison.png',
        'figures/binding_specificity_comparison.png','README.md']
    for mode in GEN_MODES:
        artifacts.extend([f'generation/{mode}.jsonl',f'generation/{mode}_completion.json'])
    for mode in ('clean','mask_mc','continuous_mc'):
        artifacts.extend([f'representation/{mode}/plan.json',f'representation/{mode}/verification.json'])
        artifacts.extend(f'representation/{mode}/{task}/completion.json' for task in TASKS)
    write(run/'FINAL_VERIFIED.json',dict(status='success',at_utc=now(),checkpoint_sha256=read(run/'plan.json')['checkpoint']['model_sha256'],
        generation_samples=2610,representation_task_mode_pairs=12,report_script_sha256=sha(__file__),
        artifacts_sha256={name:sha(run/name) for name in artifacts}))
    print(json.dumps(grouped,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--generation-only',action='store_true')
    a=p.parse_args();report(a.run,a.generation_only)
