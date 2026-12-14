"""Activate pllm/protenix_abtcr; run THIS_FILE inventory|report.

Compare independently verified full search results with existing full native
V12 baselines. Writes JSON/CSV/PDF, never modifies source metrics or benchmarks.
Screen scores and legacy-adapter panel results are not full-result candidates.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
from scripts.downstream import search_v12_standard_inference as pairing
from scripts.downstream import refine_v12_pairing_inference as refinement
OUT=pairing.RUN/'verification'
BASE=pairing.BASE
ONE=ROOT/'output/downstream_generation/v12_diffusion18000_one_step_cdr_20261119'
LOW=ROOT/'output/downstream_generation/v12_diffusion18000_pairing_lowtemp_1gpu_20261119'
HISTORICAL=ROOT/'output/downstream_generation/cdr57500_pairing_reference_cfg32_20261106/s32_p0_cfg1.5'


def historical_pairing(sources):
    """Verify retained historical artifacts, without implying a weight replay."""
    proof=b.read(HISTORICAL/'verification.json')
    assert proof['status']=='passed' and proof['candidates']==4000
    for filename,key in [('metrics.json','metrics_sha256'),('predictions.jsonl','predictions_sha256'),('immunomatch_scores.json','scores_sha256')]:
        path=HISTORICAL/filename
        assert b.sha(path)==proof[key]
        sources[str(path)]=proof[key]
    metrics=b.read(HISTORICAL/'metrics.json')
    scores=b.read(HISTORICAL/'immunomatch_scores.json')['gen_l_sequence']
    assert len(scores)==metrics['total_pairs']==4000
    assert abs(statistics.mean(scores)-metrics['gen_immunomatch_mean'])<1e-10
    sources[str(HISTORICAL/'verification.json')]=b.sha(HISTORICAL/'verification.json')
    return dict(checkpoint=57500,steps=32,cfg=1.5,prefix=0,
                metrics={key:metrics[key] for key in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean')},
                source=str(HISTORICAL/'metrics.json'),
                interpretation='Historical saved results, weights removed; no new forward replay. Same reference-length 500x8 task, different model, original decoder and 25AA+EOS vocabulary. Excluded from native V12 parameter selection.')


def verify_artifacts(path,sources):
    proof=b.read(path)
    assert proof['status'] in ('passed','success')
    for p,h in proof['artifacts'].items():assert b.sha(p)==h;sources[p]=h
    sources[str(path)]=b.sha(path)


def normalized(task,name,path,config,origin):
    config={**dict(continuous=True,greedy=False,cfg=0,estimator='weighted'),**config}
    m=b.read(path)
    if task=='pairing':
        primary=m['gen_immunomatch_mean'];values=dict(immunomatch=primary,valid_rate=m['gen_valid_rate'],chain_match=m['overall_chain_match_rate'],diversity=m['diversity_mean']);count=m['total_pairs'];assert count==4000
    elif task in ('kong','sab23'):
        values={cdr:v['airgen_aar_percent'] for cdr,v in m['modes'].items()}
        values['macro_cdr_aar']=statistics.mean(values.values());primary=values['cdrh3'];count=sum(v['n_sequences'] for v in m['modes'].values());assert count==(9381 if task=='kong' else 360)
    elif task.startswith('tcr-'):
        s=m['summary']['overall'];primary=s['d_edit'];v=m['generation_validity']
        values=dict(d_edit=primary,f1=s['f1'],seq_recovery=s['seq_recovery'],char_bleu=s['char_bleu'],valid_rate=v['valid']/v['requested'],scored_targets=s['n_scored_by_metric']['d_edit'],total_targets=s['n_pmhc']);count=v['requested'];assert count==(1400 if task=='tcr-benchmark14' else 2000)
        values.update({key:s.get(key) for key in ('diversity','diversity_edit','novelty_vs_conditioning','mean_nn_to_ref')})
    else:
        primary=m['summary']['best_aar']['mean'];values=dict(aar=primary,caar=m['summary']['best_caar']['mean'],liabilities=m['summary']['mean_liabilities']['mean']);count=m['n_attempts'];assert count==292 and m['candidates']==1
    return dict(task=task,name=name,configuration=config,metrics=values,primary=primary,count=count,source=str(path),source_sha256=b.sha(path),origin=origin)


def existing():
    b.verify(BASE);sources={};rows=[]
    proof=b.read(BASE/'FINAL_VERIFIED.json')
    for mode in b.MODES:
        for task in b.TASKS:
            p=BASE/mode/task/'metrics.json';entry=proof['verified'][mode+'/'+task]
            assert b.sha(p)==entry['metrics_sha256']
            assert b.sha(p.parent/'predictions.jsonl')==entry['predictions_sha256']
            sources[str(p)]=b.sha(p);sources[str(p.parent/'predictions.jsonl')]=entry['predictions_sha256']
            config=dict(checkpoint=18000,steps=64,temperature=1.,continuous=mode=='continuous_on',greedy=False,cfg=0)
            rows.append(normalized(task,'existing64_'+mode,p,config,'existing full native V12'))
    verify_artifacts(ONE/'FINAL_VERIFIED.json',sources)
    for task in ('kong','sab23'):
        for mode in b.MODES:
            for decoder in ('argmax','stochastic'):
                p=ONE/mode/decoder/task/'metrics.json'
                config=dict(checkpoint=18000,steps=1,temperature=1.,continuous=mode=='continuous_on',greedy=decoder=='argmax',cfg=0)
                rows.append(normalized(task,'existing1_'+mode+'_'+decoder,p,config,'existing full native V12'))
    verify_artifacts(LOW/'COMPLETE.json',sources)
    for name,on,estimator in [('soft_t01_on',True,'weighted'),('hard_t01_on',True,'argmax'),('t01_off',False,'weighted')]:
        p=LOW/name/'pairing/metrics.json';config=dict(checkpoint=18000,steps=64,temperature=.1,continuous=on,greedy=False,cfg=0,estimator=estimator)
        rows.append(normalized('pairing','existing_'+name,p,config,'existing full native V12'))
    return rows,sources


def choose(rows):
    selected={}
    for task in b.TASKS:
        candidates=[r for r in rows if r['task']==task]
        if task.startswith('tcr-'):
            ordered=sorted(candidates,key=lambda r:(-r['metrics']['scored_targets'],r['primary'] if r['primary'] is not None else float('inf'),-r['metrics']['valid_rate'],r['name']))
            selected[task]=dict(primary=ordered[0],maximum_validity=max(candidates,key=lambda r:(r['metrics']['valid_rate'],r['metrics'].get('diversity') or 0,r['metrics']['seq_recovery'] or 0)))
        elif task in ('kong','sab23'):
            selected[task]=dict(primary=max(candidates,key=lambda r:r['primary']),macro_cdr=max(candidates,key=lambda r:r['metrics']['macro_cdr_aar']))
        elif task=='chimera-imgt':
            selected[task]=dict(primary=max(candidates,key=lambda r:r['primary']),contact_aar=max(candidates,key=lambda r:r['metrics']['caar']))
        else:selected[task]=dict(primary=max(candidates,key=lambda r:r['primary']))
    # The supplementary held20 view reports the benchmark14 choices unchanged.
    selected['tcr-held20']={key:next(r for r in rows if r['task']=='tcr-held20' and r['name']==choice['name'])
                           for key,choice in selected['tcr-benchmark14'].items()}
    return selected


def main(report):
    rows,sources=existing()
    historical=historical_pairing(sources)
    b.write(OUT/'existing_full_inventory.json',dict(rows=rows,historical_pairing=historical,sources=sources,updated_utc=b.now()))
    print('Verified existing full-result rows:',len(rows),flush=True)
    if not report:return
    verify_artifacts(OUT/'FINAL_SEARCH_VERIFIED.json',sources)
    results=b.read(OUT/'full_results.json')['results']
    for result in results:
        config=result['configuration'];path=Path(result['source']);name='search_'+path.parent.name
        if result['task'] in ('kong','sab23'):name='search_'+path.parent.parent.name
        rows.append(normalized(result['task'],name,path,config,'new full native V12 search'))
    # Identical configurations with independent old/new verification may remain as
    # separate provenance rows, but no best-of-candidate reranking is introduced.
    selected=choose(rows)
    replay=b.read(refinement.RUN/'control_replay.json')
    assert replay['status']=='passed'
    for name,entry in replay['controls'].items():
        for run,field in ((pairing.RUN,'old_im'),(refinement.RUN,'new_im')):
            directory=run/'pairing-screen'/name
            assert b.sha(directory/'predictions.jsonl')==entry['predictions_sha256']
            assert b.read(directory/'metrics.json')['gen_immunomatch_mean']==entry[field]
    sources[str(refinement.RUN/'control_replay.json')]=b.sha(refinement.RUN/'control_replay.json')
    best_pair=selected['pairing']['primary']
    close_pairs=[r for r in rows if r['task']=='pairing' and r['source']!=best_pair['source']
                 and abs(r['primary']-best_pair['primary'])<=2*replay['maximum_observed_abs_mean_difference']]
    note='Exploratory benchmark parameter selection. Best verified settings within tested native V12 configurations, not global optimality or independent generalization. CDR primary=H3, macro across all CDRs separately. TCR rank first by scored-target coverage, then lower d_edit; maximum validity also retained. held20 is supplementary, not an independent claim of unseen epitopes. Historical57500 and published baselines remain in canonical task tables with their original protocol labels.'
    b.write(OUT/'comparison.json',dict(model='V12 diffusion',parameter_count=77476073,rows=rows,selected=selected,
            historical_pairing=historical,pairing_difference_from_historical=best_pair['primary']-historical['metrics']['gen_immunomatch_mean'],
            pairing_control_replay=replay,pairing_near_ties_within_twice_observed_replay_difference=close_pairs,
            input_protocols=dict(pairing='Reference light-chain length; p0;500x8;20AA+EOS',cdr='Original fixed masked positions',tcr='Full beta canvas with free EOS and alpha MASK;100+1 per target',chimera='Original IMGT H3 mask, antigen sequence and fixed framework;K1'),
            interpretation=note,sources=sources,updated_utc=b.now()))
    snapshots=b.read(pairing.RUN/'snapshots.json')
    settings={}
    for task,options in selected.items():
        settings[task]={}
        for option,row in options.items():
            snap=snapshots[str(row['configuration']['checkpoint'])]
            settings[task][option]=dict(checkpoint=snap['snapshot'],checkpoint_sha256=snap['files']['model.safetensors'],
                sampler='v12_diffusion.sample',configuration=row['configuration'],verified_metrics=row['source'])
    b.write(OUT/'best_settings.json',dict(model='V12 diffusion',parameter_count=77476073,settings=settings,
            input_protocols=b.read(OUT/'comparison.json')['input_protocols'],interpretation=note,
            adapter_note='Use the existing native evaluation input builders. continuous=false uses SamplingControl; pairing CFG uses GuidedNative with shared latent. TCR retains100 stochastic plus1 separate argmax. Do not substitute inherited model.generate.'))
    columns=['task','name','checkpoint','steps','temperature','continuous','greedy','cfg','estimator','metric','value','origin','source']
    with (OUT/'comparison.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
        for row in rows:
            for metric,value in row['metrics'].items():
                config=row['configuration'];writer.writerow(dict(task=row['task'],name=row['name'],**{k:config.get(k) for k in columns[2:9]},metric=metric,value=value,origin=row['origin'],source=row['source']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(17,17))
    for ax,task in zip(axes.flat,b.TASKS):
        options=[r for r in rows if r['task']==task]
        labels=[];values=[];colors=[]
        for row in options:
            c=row['configuration'];labels.append(f"ck{c['checkpoint']} s{c['steps']} T{c['temperature']:g} {'on' if c['continuous'] else 'off'}"+(' greedy' if c.get('greedy') else '')+(f" CFG{c['cfg']:g}" if c.get('cfg') else '')+(' hard' if c.get('estimator')=='argmax' else '')+(' [new]' if row['origin'].startswith('new') else ''))
            values.append(row['primary'] if row['primary'] is not None else 0)
            colors.append('#2578a8' if row['origin'].startswith('new') else '#aebac1')
        bars=ax.barh(range(len(options)),values,color=colors);ax.set_yticks(range(len(options)),labels,fontsize=7);ax.invert_yaxis()
        if task=='pairing':
            ax.axvline(historical['metrics']['gen_immunomatch_mean'],color='#a75b25',linestyle='--',linewidth=1.4,label='Historical ck57500, s32 CFG1.5 (different model/decoder)')
            ax.legend(loc='lower right',fontsize=6)
        for i,row in enumerate(options):
            label='undefined' if row['primary'] is None else f"{row['primary']:.4f}"
            if task.startswith('tcr-'):label+=f" ({row['metrics']['scored_targets']}/{row['metrics']['total_targets']} targets)"
            ax.text(values[i],i,' '+label,va='center',fontsize=7)
        metric='d_edit (lower; coverage shown)' if task.startswith('tcr-') else 'ImmunoMatch' if task=='pairing' else 'H3 AAR (%)' if task in ('kong','sab23') else 'H3 AAR'
        ax.set_xlabel(metric);ax.set_title(task);ax.margins(x=.25);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Full original generation benchmarks | native V12 inference parameter search',fontsize=15)
    fig.text(.03,.01,'Exploratory benchmark selection; different checkpoints explicitly labeled. Primary metrics, validity and diversity are retained in comparison.csv; full metrics linked in JSON.\nThese sequence metrics do not establish experimental binding. Historical/published baselines remain in canonical task tables.',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.97));fig.savefig(OUT/'full_generation_comparison.pdf');fig.savefig(OUT/'full_generation_comparison.png',dpi=150);plt.close(fig)
    artifacts={str(OUT/f):b.sha(OUT/f) for f in ('comparison.json','comparison.csv','best_settings.json','full_generation_comparison.pdf','full_generation_comparison.png')}
    b.write(OUT/'REPORT_VERIFIED.json',dict(status='passed',artifacts=artifacts,final_verification_sha256=b.sha(OUT/'FINAL_SEARCH_VERIFIED.json'),reporter_sha256=b.sha(Path(__file__)),updated_utc=b.now()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('inventory','report'));args=parser.parse_args();main(args.action=='report')
