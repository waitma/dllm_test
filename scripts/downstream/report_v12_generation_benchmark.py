"""Publish verified V12 generation results in their existing task tables.

Activate pllm; protenix_abtcr/bin/python -B THIS_FILE --run ABS [--publish].
Creates a CSV and a three-page PDF; publication preserves historical rows.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as runner


def fmt(value):
    return '—' if value is None or not math.isfinite(value) else f'{value:.6f}'


def load(run):
    verified=runner.read(run/'FINAL_VERIFIED.json')
    assert verified['status']=='passed' and not verified['pending']
    metrics={}
    for task in runner.TASKS:
        for mode in runner.MODES:
            path=run/mode/task/'metrics.json'
            assert runner.sha(path)==verified['verified'][mode+'/'+task]['metrics_sha256']
            metrics[mode,task]=runner.read(path)
    return metrics


def export(run,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors={'continuous_off':'#64748b','continuous_on':'#087f8c'}
    modes=('continuous_off','continuous_on')
    labels={'continuous_off':'Continuous OFF','continuous_on':'Continuous ON'}
    flat=[]
    def add(task,key,mode,value):
        flat.append(dict(task=task,metric=key,mode=mode,value=value,checkpoint_step=18000,metrics_path=str(run/mode/task/'metrics.json')))
    for (mode,task),m in metrics.items():
        if task in ('kong','sab23'):
            for name,part in m['modes'].items():
                add(task,name+'_aar_percent',mode,part['airgen_aar_percent'])
        elif task=='pairing':
            for key in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean'):
                add(task,key,mode,m[key])
        elif task.startswith('tcr-'):
            part=m['summary'][task.removeprefix('tcr-')]
            for key in ('n_pmhc_scored','n_pmhc','d_edit','seq_recovery','f1'):
                add(task,key,mode,part[key])
            add(task,'valid_candidates',mode,m['generation_validity']['valid'])
            add(task,'requested_candidates',mode,m['generation_validity']['requested'])
        else:
            for key in ('best_aar','best_caar'):
                add(task,key+'_percent',mode,m['summary'][key]['mean']*100)
    with (run/'benchmark_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]))
        writer.writeheader();writer.writerows(flat)
    def bars(ax,names,values,ylabel,ylim=None):
        x=np.arange(len(names))
        for j,mode in enumerate(modes):
            val=values[mode]
            group=ax.bar(x+(j-.5)*.36,[v if v is not None else 0 for v in val],.36,color=colors[mode],label=labels[mode])
            ax.bar_label(group,labels=[f'{v:.2f}' if v is not None else 'N/A' for v in val],padding=3,fontsize=9)
        ax.set_xticks(x,names);ax.set_ylabel(ylabel)
        if ylim:ax.set_ylim(*ylim)
        ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    figure_dir=run/'figures';figure_dir.mkdir(exist_ok=True)
    with PdfPages(run/'generation_benchmark.pdf') as pdf:
        fig,axes=plt.subplots(2,1,figsize=(12,9))
        for ax,task,title in zip(axes,('kong','sab23'),('Kong: 3,127 records per CDR, 10-fold macro','SAb23H2: 60 records per CDR')):
            names=['cdrh1','cdrh2','cdrh3']+(['cdrl1','cdrl2','cdrl3'] if task=='sab23' else [])
            bars(ax,[n[3:].upper() for n in names],{mode:[metrics[mode,task]['modes'][n]['airgen_aar_percent'] for n in names] for mode in modes},'Amino-acid recovery (%)',(0,100))
            ax.set_title(title,loc='left')
        axes[0].legend(loc='upper right')
        fig.suptitle('V12 diffusion checkpoint 18,000 | Full generation benchmarks',fontsize=16)
        fig.text(.06,.018,'Native CADD64, entropy / weighted, T=1; same weights and seeds. Kong bf16; SAb23H2 fp32.\nThese are full benchmark data; decoding differs from historical AirGen argmax iter1/2.',fontsize=10)
        fig.tight_layout(rect=(0,.07,1,.95));pdf.savefig(fig);fig.savefig(figure_dir/'01_cdr.png',dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(12,7))
        keys=['gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean']
        bars(ax,['ImmunoMatch','ANARCI valid','Light-chain type match','Diversity'],{mode:[metrics[mode,'pairing'][k] for k in keys] for mode in modes},'Score / proportion',(0,1.13))
        ax.legend(loc='upper right');ax.set_title('Light-chain pairing | 500 heavies x 8 candidates',loc='left',fontsize=16)
        fig.text(.07,.022,'p0, known reference length and terminal position; no light-chain residues supplied.\nAll 4,000 attempts per mode retained, including early EOS and invalid outputs. Native CADD64; original scoring code.',fontsize=10)
        fig.tight_layout(rect=(0,.10,1,1));pdf.savefig(fig);fig.savefig(figure_dir/'02_pairing.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(12,9))
        tasks=['tcr-benchmark14','tcr-held20']
        parts={mode:[metrics[mode,t]['summary'][t.removeprefix('tcr-')] for t in tasks] for mode in modes}
        bars(axes[0,0],['benchmark14','held20'],{mode:[p['n_pmhc_scored']/p['n_pmhc'] for p in parts[mode]] for mode in modes},'Target coverage',(0,1.15))
        bars(axes[0,1],['benchmark14','held20'],{mode:[p['d_edit'] for p in parts[mode]] for mode in modes},'Edit distance (lower is better)')
        bars(axes[1,0],['benchmark14','held20'],{mode:[metrics[mode,t]['generation_validity']['valid']/metrics[mode,t]['generation_validity']['requested'] for t in tasks] for mode in modes},'Valid candidates / all requests',(0,1.15))
        bars(axes[1,1],['H3 AAR','H3 contact AAR'],{mode:[metrics[mode,'chimera-imgt']['summary'][key]['mean']*100 for key in ('best_aar','best_caar')] for mode in modes},'CHIMERA recovery (%)',(0,100))
        axes[0,0].legend(loc='upper right')
        fig.suptitle('TCR full-beta generation and CHIMERA H3 completion',fontsize=16)
        fig.text(.06,.015,'TCR: 100 stochastic + 1 argmax per target; alpha MASK context; no reference TCR or length.\nQuality averages cover only scored targets. held20 is supplementary validation-source data.\nCHIMERA: IMGT, all 292 epitope-group test complexes, K=1; sequence-only, frozen model. No experimental binding claim.',fontsize=9)
        fig.tight_layout(rect=(0,.10,1,.95));pdf.savefig(fig);fig.savefig(figure_dir/'03_tcr_chimera.png',dpi=160);plt.close(fig)
    runner.write(run/'report_manifest.json',dict(status='generated',source_verification_sha256=runner.sha(run/'FINAL_VERIFIED.json'),reporter_sha256=runner.sha(__file__),files={str(p.relative_to(run)):runner.sha(p) for p in [run/'benchmark_metrics.csv',run/'generation_benchmark.pdf',*sorted(figure_dir.glob('*.png'))]}))


def put_rows(text,heading,rows,note='',tag=''):
    start=text.index('\n|',text.index(heading))+1
    end=text.find('\n\n',start)
    if end<0:end=len(text)
    before=text[start:end].splitlines()
    old=[line for line in before if 'Ours V12 CADD / 18000 /' not in line]
    width=len(old[0].strip('|').split('|'))
    assert all(len(row.strip('|').split('|'))==width for row in rows),(heading,width)
    block='\n'.join(old+rows)
    result=text[:start]+block+text[end:]
    assert all(line in result for line in old)
    if note:
        opening='<!-- '+tag+' -->';closing='<!-- /'+tag+' -->'
        if opening in result:
            left=result.index(opening);right=result.index(closing,left)+len(closing)
            result=result[:left]+result[right:]
        end=start+len(block)
        result=result[:end]+'\n\n'+opening+'\n<a id="'+tag+'"></a>\n'+note+'\n'+closing+result[end:]
    return result


def publish(run,metrics):
    bench=ROOT/'downstream/benchmark'
    paths=[bench/'RESULTS.md',bench/'RESULTS_SUMMARY.md']
    texts={p:p.read_text() for p in paths}
    for path in paths:
        backup=run/'documents_before'/path.name
        if not backup.exists():
            backup.parent.mkdir(exist_ok=True);backup.write_text(texts[path])
    def label(mode,task):
        suffix='on' if mode=='continuous_on' else 'off'
        return f'[Ours V12 CADD / 18000 / continuous={suffix} / 64步]({run/mode/task/"metrics.json"})'
    evidence=f'[本轮协议与验收]({bench}/EVALUATION_PROCESS.md#v12-generation-benchmark-20261119)'
    for path in paths:
        text=texts[path]
        canonical=path.name=='RESULTS.md'
        for task,heading,names in [('kong','#### SAbDab Kong：',['cdrh1','cdrh2','cdrh3']),('sab23','#### SAb23H2：',['cdrh1','cdrh2','cdrh3','cdrl1','cdrl2','cdrl3'])]:
            rows=[]
            for mode in ('continuous_on','continuous_off'):
                cells=[label(mode,task),*[fmt(metrics[mode,task]['modes'][k]['airgen_aar_percent']) for k in names]]
                if canonical and task=='kong':cells+=['原数据/掩码/评分；CADD64；bf16']
                rows.append('| '+' | '.join(cells)+' |')
            text=put_rows(text,heading,rows,'V12两行是同checkpoint的continuous开/关对照，固定CADD64；原数据与评分口径保持，解码不同于历史AirGen argmax iter1/2，不能据此作同解码排名。'+evidence,'v12-generation-'+task+'-20261119')
        rows=[]
        for mode in ('continuous_on','continuous_off'):
            m=metrics[mode,'pairing']
            rows.append('| '+' | '.join([label(mode,'pairing'),*[fmt(m[k]) for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean')]])+' |')
        text=put_rows(text,'### §0.6 AB Light-chain pairing' if canonical else '### AB Light-chain pairing',rows,'V12固定p0、参考长度、500×8全候选，提前EOS/无效候选保留；CADD64不同于历史Gumbel iter16。上一轮自由EOS训练开发集诊断不替代本表。'+evidence,'v12-generation-pairing-20261119')
        if canonical:
            for task,heading in [('tcr-benchmark14','#### T4-1 benchmark14：'),('tcr-held20','#### T4-2 held20：')]:
                rows=[]
                for mode in ('continuous_on','continuous_off'):
                    m=metrics[mode,task];s=m['summary'][task.removeprefix('tcr-')];valid=m['generation_validity']
                    cells=[label(mode,task),f'{s["n_pmhc_scored"]}/{s["n_pmhc"]}',*[fmt(s[k]) for k in ('d_edit','seq_recovery','f1')],f'全β、αMASK；有效候选{valid["valid"]}/{valid["requested"]}；CADD64']
                    rows.append('| '+' | '.join(cells)+' |')
                text=put_rows(text,heading,rows,'V12质量均值只覆盖可评分目标，必须同时读取覆盖率和候选分母；100随机＋1argmax，无目标TCR/长度条件，未重审预训练重叠。'+evidence,'v12-generation-'+task+'-20261119')
        else:
            rows=[]
            for mode in ('continuous_on','continuous_off'):
                cells=[label(mode,'tcr-benchmark14'),'100随机＋1argmax；全β/αMASK/CADD64']
                for task in ('tcr-benchmark14','tcr-held20'):
                    s=metrics[mode,task]['summary'][task.removeprefix('tcr-')]
                    cell=f'{s["n_pmhc_scored"]}/{s["n_pmhc"]}；'+' / '.join(fmt(s[k]) for k in ('d_edit','seq_recovery','f1'))
                    cells.append(f'[{cell}]({run/mode/task/"metrics.json"})')
                rows.append('| '+' | '.join(cells)+' |')
            text=put_rows(text,'### T4 Generation：',rows)
        rows=[]
        for mode in ('continuous_on','continuous_off'):
            m=metrics[mode,'chimera-imgt']
            cells=[label(mode,'chimera-imgt'),fmt(100*m['summary']['best_aar']['mean']),fmt(100*m['summary']['best_caar']['mean'])]
            if canonical: cells += ['—','[L] IMGT H3 / K1 / 292 test / CADD64 / relation MASK']
            rows.append('| '+' | '.join(cells)+' |')
        text=put_rows(text,'### CHIMERA：',rows,'V12使用完整epitope_group测试集及原序列评分器；只给抗原序列和固定框架，无结构/接触输入。冻结zero-shot，预训练重叠未重审；与论文训练和输入条件不同。'+evidence,'v12-generation-chimera-20261119')
        path.write_text(text)
    # Preserve the existing single-table T4 presentation using its official tool.
    from scripts.downstream import unify_tcr_generation_summary
    unify_tcr_generation_summary.summary_only()
    runner.write(run/'publication.json',dict(status='published',at_utc=runner.now(),verified_sha256=runner.sha(run/'FINAL_VERIFIED.json'),tables={str(p):runner.sha(p) for p in paths},report_manifest_sha256=runner.sha(run/'report_manifest.json'),historical_rows_preserved=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args();run=args.run.resolve()
    metrics=load(run);export(run,metrics)
    if args.publish:publish(run,metrics)
    print('Report:',run/'generation_benchmark.pdf')


if __name__=='__main__':
    main()
