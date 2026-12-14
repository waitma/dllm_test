"""Run after evaluate_v12_one_step_cdr.py to publish verified CDR results.
Activate pllm and execute with protenix_abtcr/bin/python -B this_file.
"""
import sys
from pathlib import Path
ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.evaluate_v12_one_step_cdr import RUN, OLD
from scripts.downstream import evaluate_v12_generation_benchmark as b


def main():
    verified=b.read(RUN/'FINAL_VERIFIED.json')
    assert verified['status']=='passed'
    for p,h in verified['artifacts'].items():
        assert b.sha(p)==h
    paths=[ROOT/'downstream/benchmark'/p for p in ['RESULTS.md','RESULTS_SUMMARY.md']]
    data={}
    for task in ('kong','sab23'):
        for mode in b.MODES:
            for decoder in ('argmax','stochastic'):
                data[task,mode,decoder]=b.read(RUN/mode/decoder/task/'metrics.json')
    for path in paths:
        text=path.read_text()
        backup=RUN/'documents_before'/path.name
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():backup.write_text(text)
        for task,heading in [('kong','#### SAbDab Kong：'),('sab23','#### SAb23H2：')]:
            start=text.index('\n|',text.index(heading))+1
            end=text.index('\n\n',start)
            old=text[start:end].splitlines()
            kept=[s for s in old if 'Ours V12 one-step / 18000' not in s]
            rows=[]
            for mode in b.MODES:
                for decoder in ('argmax','stochastic'):
                    m=data[task,mode,decoder]
                    names=['cdrh1','cdrh2','cdrh3']+(['cdrl1','cdrl2','cdrl3'] if task=='sab23' else [])
                    cells=[f'[Ours V12 one-step / 18000 / {mode} / {decoder}]({RUN/mode/decoder/task/"metrics.json"})']+[f'{m["modes"][k]["airgen_aar_percent"]:.6f}' for k in names]
                    if path.name=='RESULTS.md' and task=='kong':cells+=['[C] 原全量数据；native CADD1；单次前向']
                    rows.append('| '+' | '.join(cells)+' |')
            assert all(len(s.split('|'))==len(kept[0].split('|')) for s in rows)
            text=text[:start]+'\n'.join(kept+rows)+text[end:]
            assert all(s in text for s in kept)
        path.write_text(text)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,1,figsize=(12,9))
    for ax,task in zip(axes,('kong','sab23')):
        names=['cdrh1','cdrh2','cdrh3']+(['cdrl1','cdrl2','cdrl3'] if task=='sab23' else [])
        x=np.arange(len(names))
        groups=[]
        for mode in b.MODES:
            for decoder in ('argmax','stochastic'):
                groups.append((f'1 step / {mode.removeprefix("continuous_")} / {decoder}',[data[task,mode,decoder]['modes'][n]['airgen_aar_percent'] for n in names]))
        base=b.read(OLD/'continuous_on'/task/'metrics.json')
        groups.append(('64 steps / on / stochastic',[base['modes'][n]['airgen_aar_percent'] for n in names]))
        for i,(label,values) in enumerate(groups):
            bars=ax.bar(x+(i-2)*.16,values,width=.15,label=label)
            ax.bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
        ax.set_xticks(x,[n[3:].upper() for n in names]);ax.set_ylim(0,100)
        ax.set_ylabel('Amino-acid recovery (%)');ax.set_title(task)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(fontsize=8,ncol=2)
    fig.suptitle('V12 diffusion checkpoint 18,000 | Full CDR benchmarks')
    fig.text(.08,.015,'Same checkpoint, input batches and seeds; Kong bf16 / SAb23H2 fp32.\nOne step has no continuous refinement. Decoding ablations, not a fresh held-out model selection.',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.96))
    fig.savefig(RUN/'one_step_comparison.pdf');fig.savefig(RUN/'one_step_comparison.png',dpi=150)
    b.write(RUN/'publication.json',dict(status='published',updated_utc=b.now(),tables={str(p):b.sha(p) for p in paths},verification_sha256=b.sha(RUN/'FINAL_VERIFIED.json')))

if __name__=='__main__':main()
