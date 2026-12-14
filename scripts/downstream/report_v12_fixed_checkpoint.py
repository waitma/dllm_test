"""Activate pllm; protenix_abtcr Python THIS_FILE --run ABS verifies and compares.

Recompute saved-prediction metrics, preserve denominator/validity boundaries,
and publish numerical comparison artifacts only after all six tasks complete.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
ROOT=Path('/project_c20250601/251105016/project/dllm_test');sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_fixed_checkpoint as e
b=e.b


def flattened(task,m):
    if task in ('kong','sab23'):
        return {cdr+'_aar_percent':v['airgen_aar_percent'] for cdr,v in m['modes'].items()}
    if task=='pairing':return {k:m[k] for k in ['gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean']}
    if task=='chimera-imgt':return {k+'_percent':100*m['summary'][k]['mean'] for k in ['best_aar','best_caar']}
    s=m['summary']['overall'];return dict(d_edit=s['d_edit'],coverage=s['n_pmhc_scored'],valid_rate=m['selection_metrics']['valid_rate'],diversity=s['diversity'])


def main(run):
    plan=e.verify(run);done=b.read(run/'COMPLETE.json');assert done['status']=='passed' and done['summary_sha256']==b.sha(run/'summary.json')
    data,_=e.cdr.datasets();other,_=e.cond.datasets();data.update(other)
    rows=[];checks={};common={}
    for task in e.TASKS:
        out=run/task;proof=b.read(out/'VERIFIED.json');assert proof['status']=='passed' and proof['plan_sha256']==b.sha(run/'plan.json')
        for p,h in proof['artifacts'].items():assert b.sha(p)==h
        pred=[json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()];m=b.read(out/'metrics.json');old=b.read(plan['baselines'][task])
        assert len(pred)==plan['counts'][task]*(8 if task=='pairing' else 1)
        if task in ('kong','sab23'):
            again=e.cdr.metrics(data[task],pred,task);assert again['modes']==m['modes']
            # Independently reduce residue matches by original fold and mode.
            folds={}
            for p in pred:
                value=sum(a==bb for a,bb in zip(p['sequence'],p['reference']))/len(p['reference'])
                folds.setdefault((p['mode'],p['fold']),[]).append(value)
            for mode,stats in m['modes'].items():
                value=statistics.mean(statistics.mean(v) for (md,fold),v in folds.items() if md==mode)*100
                assert abs(value-stats['unrounded_aar_percent'])<1e-10
        elif task=='pairing':
            from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
            scores=b.read(out/'immunomatch_scores.json')['gen_l_sequence'];assert len(scores)==4000
            assert abs(statistics.mean(scores)-m['gen_immunomatch_mean'])<1e-10
            assert abs(statistics.mean(bool(x['gen_valid']) for x in m['detailed_results'])-m['gen_valid_rate'])<1e-10
            assert abs(statistics.mean(independent_diversity([p['gen_l_sequence'] for p in pred if p['row_index']==i]) for i in range(500))-m['diversity_mean'])<1e-10
        else:
            again=e.cond.score(task,data[task],pred);assert again['summary']==m['summary']
            if task.startswith('tcr-'):
                keys=[k for k,v in m['per_pmhc'].items() if v['d_edit'] is not None and old['per_pmhc'][k]['d_edit'] is not None]
                common[task]=dict(n_common=len(keys),old_d_edit=statistics.mean(old['per_pmhc'][k]['d_edit'] for k in keys),new_d_edit=statistics.mean(m['per_pmhc'][k]['d_edit'] for k in keys)) if keys else dict(n_common=0)
        a,z=flattened(task,old),flattened(task,m)
        for key,value in z.items():rows.append(dict(task=task,metric=key,old=a[key],new=value,delta=None if value is None or a[key] is None else value-a[key],baseline=plan['baselines'][task],current=str(out/'metrics.json')))
        checks[task]=dict(status='passed',count=len(pred),metrics_sha256=b.sha(out/'metrics.json'),predictions_sha256=b.sha(out/'predictions.jsonl'))
    b.write(run/'comparison.json',dict(checkpoint=plan['identity'],rows=rows,common_tcr_targets=common,scope=plan['scope']))
    with (run/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    b.write(run/'FINAL_VERIFIED.json',dict(status='passed',checks=checks,plan_sha256=b.sha(run/'plan.json'),comparison_sha256=b.sha(run/'comparison.json'),updated_utc=b.now()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    metrics=[('kong','cdrh3_aar_percent','Kong H3 AAR (%) | higher better'),
             ('sab23','cdrh3_aar_percent','SAb23 H3 AAR (%) | higher better'),
             ('chimera-imgt','best_aar_percent','CHIMERA AAR (%) | higher better'),
             ('pairing','gen_immunomatch_mean','Pairing ImmunoMatch | higher better'),
             ('tcr-benchmark14','d_edit','TCR 14 edit distance | lower better'),
             ('tcr-held20','d_edit','TCR held20 edit distance | lower better')]
    for ax,(task,metric,title) in zip(axes.flat,metrics):
        row=next(x for x in rows if x['task']==task and x['metric']==metric)
        vals=[row['old'],row['new']]
        ax.bar(['Earlier checkpoint','64k'],vals,color=['#8b98a8','#377eb8'])
        ax.set_title(title,fontsize=10)
        ax.set_ylim(0,max(vals)*1.18)
        for i,v in enumerate(vals):ax.text(i,v,f'{v:.4f}',ha='center',va='bottom',fontsize=9)
    fig.suptitle('V12 diffusion: fixed inference settings, full generation benchmarks')
    fig.text(.5,.015,'Earlier checkpoints: task-specific 10k/18k/24k. Held20 coverage: earlier 19/20, 64k 20/20. No parameter search.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(run/'comparison.pdf');fig.savefig(run/'comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(rows=rows,common_tcr_targets=common),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);main(p.parse_args().run)
