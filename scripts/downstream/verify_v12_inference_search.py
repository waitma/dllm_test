"""Activate pllm/protenix_abtcr; run THIS_FILE audit|finalize.

Read-only verification of all three searches. audit reports missing work;
finalize requires full coverage, independently recomputes scores and emits a
single evidence manifest. Does not train, generate, submit or edit result tables.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
from scripts.downstream import search_v12_standard_inference as pairing
from scripts.downstream import search_v12_cdr_inference as cdr
from scripts.downstream import search_v12_conditional_inference as conditional
from scripts.downstream import refine_v12_pairing_inference as refinement
OUT=pairing.RUN/'verification'


def files(proof,evidence):
    for path,digest in proof['artifacts'].items():
        assert b.sha(path)==digest,path
        evidence[path]=digest


def expected():
    cells=[];pending=[]
    for name in pairing.CONFIGS:cells.append(('pairing','screen',pairing.RUN/'pairing-screen'/name,None))
    if (pairing.RUN/'pairing_selection.json').exists():
        selected=b.read(pairing.RUN/'pairing_selection.json');summary=b.read(pairing.RUN/'pairing_screen_summary.json')
        assert selected['screen_summary_sha256']==b.sha(pairing.RUN/'pairing_screen_summary.json')
        names=sorted(summary,key=lambda n:(-summary[n]['gen_immunomatch_mean'],-summary[n]['diversity_mean'],n))[:3]
        assert names==selected['names']
        for name in names:cells.append(('pairing','full',pairing.RUN/'pairing-full'/name,pairing.CONFIGS[name]))
    else:pending.append('pairing full selection')
    for name in cdr.CONFIGS:
        for task in ('kong','sab23'):cells.append((task,'screen',cdr.RUN/'screen'/name/task,None))
    if (cdr.RUN/'selection.json').exists():
        selected=b.read(cdr.RUN/'selection.json');summary=b.read(cdr.RUN/'screen_summary.json')
        assert selected['screen_summary_sha256']==b.sha(cdr.RUN/'screen_summary.json')
        for task in ('kong','sab23'):
            names=sorted(cdr.CONFIGS,key=lambda n:(-summary[n+'/'+task]['selection_macro_aar'],n))[:2]
            h3=sorted(cdr.CONFIGS,key=lambda n:(-summary[n+'/'+task]['modes']['cdrh3']['unrounded_aar_percent'],n))[0]
            if h3 not in names:names.append(h3)
            assert selected['names'][task]==names
            for name in names:cells.append((task,'full',cdr.RUN/'full'/name/task,cdr.CONFIGS[name]))
    else:pending.append('CDR full selection')
    for task in ('tcr-benchmark14','chimera-imgt'):
        for name in conditional.CONFIGS[task]:cells.append((task,'screen',conditional.RUN/'screen'/task/name,None))
    if (conditional.RUN/'selection.json').exists():
        selected=b.read(conditional.RUN/'selection.json');summary=b.read(conditional.RUN/'screen_summary.json')
        assert selected['screen_summary_sha256']==b.sha(conditional.RUN/'screen_summary.json')
        assert selected['names']==conditional.selection(summary)
        for task,names in selected['names'].items():
            for name in names:cells.append((task,'full',conditional.RUN/'full'/task/name,conditional.CONFIGS[task][name]))
    else:pending.append('TCR/CHIMERA full selection')
    for name in refinement.CONFIGS:cells.append(('pairing','screen',refinement.RUN/'pairing-screen'/name,None))
    if (refinement.RUN/'pairing_selection.json').exists():
        selected=b.read(refinement.RUN/'pairing_selection.json');summary=b.read(refinement.RUN/'pairing_screen_summary.json')
        assert selected['screen_summary_sha256']==b.sha(refinement.RUN/'pairing_screen_summary.json')
        names=sorted(summary,key=lambda n:(-summary[n]['gen_immunomatch_mean'],-summary[n]['diversity_mean'],n))[:3]
        assert names==selected['names']
        for name in names:cells.append(('pairing','full',refinement.RUN/'pairing-full'/name,refinement.CONFIGS[name]))
    else:pending.append('pairing CFG2/3 refinement full selection')
    return cells,pending


def recompute(task,out,config,data):
    rows=[json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    m=b.read(out/'metrics.json');assert m['configuration']==config
    snap=b.read(pairing.RUN/'snapshots.json')[str(config['checkpoint'])]
    assert m['checkpoint_sha256']==snap['files']['model.safetensors']
    if task=='pairing':
        from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
        assert [(p['row_index'],p['variant_idx']) for p in rows]==[(i,j) for i in range(500) for j in range(8)]
        for p in rows:
            ref=data['pairing'][p['row_index']]
            assert p['h_sequence']==ref['h_sequence'].replace('-','') and p['raw_l_sequence']==ref['l_sequence'].replace('-','')
        scores=b.read(out/'immunomatch_scores.json')['gen_l_sequence']
        assert len(scores)==len(rows)==m['total_pairs']==4000
        assert abs(statistics.mean(scores)-m['gen_immunomatch_mean'])<1e-10
        assert len(m['detailed_results'])==4000
        for key,field in [('gen_valid_rate','gen_valid'),('overall_chain_match_rate','chain_match')]:
            assert abs(statistics.mean(bool(p[field]) for p in m['detailed_results'])-m[key])<1e-10
        diversity=statistics.mean(independent_diversity([p['gen_l_sequence'] for p in rows if p['row_index']==i]) for i in range(500))
        assert abs(diversity-m['diversity_mean'])<1e-10
        metric={k:m[k] for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean')}
    elif task in ('kong','sab23'):
        ordered=[row for _,batch,_ in b.units(task,data[task]) for row in batch]
        calc=cdr.metrics(ordered,rows,task)
        for k,v in calc.items():assert m[k]==v,k
        metric=dict(modes=m['modes'],selection_macro_aar=m['selection_macro_aar'])
    else:
        calc=conditional.score(task,data[task],rows)
        assert calc['summary']==m['summary'] and calc['selection_metrics']==m['selection_metrics']
        if task.startswith('tcr-'):assert calc['generation_validity']==m['generation_validity']
        metric=dict(summary=m['summary'],selection_metrics=m['selection_metrics'])
        if task.startswith('tcr-'):metric['generation_validity']=m['generation_validity']
    return dict(task=task,configuration=config,metrics=metric,source=str(out/'metrics.json'),predictions=str(out/'predictions.jsonl'))


def main(finalize):
    evidence={}
    for module in (pairing,cdr,conditional,refinement):
        module.verify();evidence[str(module.RUN/'plan.json')]=b.sha(module.RUN/'plan.json')
        proof=b.read(module.RUN/'preflight.json');assert proof['status']=='passed' and proof['plan_sha256']==b.sha(module.RUN/'plan.json')
        evidence[str(module.RUN/'preflight.json')]=b.sha(module.RUN/'preflight.json')
    extra=b.read(refinement.RUN/'new_parameter_preflight.json')
    assert extra['status']=='passed' and extra['plan_sha256']==b.sha(refinement.RUN/'plan.json')
    evidence[str(refinement.RUN/'new_parameter_preflight.json')]=b.sha(refinement.RUN/'new_parameter_preflight.json')
    cells,pending=expected();finished=[];counts={}
    for task,stage,out,config in cells:
        if not (out/'VERIFIED.json').exists():pending.append(str(out));continue
        proof=b.read(out/'VERIFIED.json');assert proof['status']=='passed';files(proof,evidence)
        m=b.read(out/'metrics.json')
        run=pairing.RUN if task=='pairing' else cdr.RUN if task in ('kong','sab23') else conditional.RUN
        if out.is_relative_to(refinement.RUN):run=refinement.RUN
        assert m['plan_sha256']==b.sha(run/'plan.json')
        counts[task+'/'+stage]=counts.get(task+'/'+stage,0)+1
        if stage=='full':finished.append((task,out,config))
    stages=[pairing.RUN/'pairing-screen_COMPLETE.json',pairing.RUN/'pairing-full_COMPLETE.json',
            cdr.RUN/'screen_COMPLETE.json',cdr.RUN/'full_COMPLETE.json',
            conditional.RUN/'screen_COMPLETE.json',conditional.RUN/'full_COMPLETE.json',
            refinement.RUN/'pairing-screen_COMPLETE.json',refinement.RUN/'pairing-full_COMPLETE.json']
    for path in stages:
        if not path.exists():pending.append(str(path))
        else:
            assert b.read(path)['status']=='passed';evidence[str(path)]=b.sha(path)
    audit=dict(status='ready_for_final_verification' if not pending else 'incomplete',counts=counts,pending=pending,
               verified_artifacts=len(evidence),updated_utc=b.now())
    b.write(OUT/'audit.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k!='pending'}),flush=True)
    if not finalize:return
    assert not pending,'Full original task coverage remains incomplete'
    data,_=b.datasets();results=[]
    for task,out,config in finished:
        results.append(recompute(task,out,config,data));print('verified',task,out,flush=True)
    for snap in b.read(pairing.RUN/'snapshots.json').values():
        for name,digest in snap['files'].items():assert b.sha(Path(snap['snapshot'])/name)==digest
    for snap in b.read(refinement.RUN/'snapshots.json').values():
        for name,digest in snap['files'].items():assert b.sha(Path(snap['snapshot'])/name)==digest
    assert {r['task'] for r in results}==set(b.TASKS)
    b.write(OUT/'full_results.json',dict(results=results,limits='Best tested settings after exploratory benchmark tuning; no global-optimality or independent generalization claim. Compare existing verified baselines separately, with original checkpoint/protocol labels.'))
    evidence[str(OUT/'full_results.json')]=b.sha(OUT/'full_results.json')
    b.write(OUT/'FINAL_SEARCH_VERIFIED.json',dict(status='passed',tasks=list(b.TASKS),artifacts=evidence,
            verifier_sha256=b.sha(Path(__file__)),updated_utc=b.now()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('audit','finalize'));args=parser.parse_args();main(args.action=='finalize')
