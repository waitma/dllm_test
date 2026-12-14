"""Recompute CDR paired contrasts and multiplicity-aware confirmation evidence.

Activate pllm; python THIS_FILE --run ABS. Primary round summaries must be
complete/audited. Adds transition confirmation when it has also completed.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import write,sha


def intervals(delta,groups=None,seed=20261029):
    rng=np.random.default_rng(seed);delta=np.array(delta,dtype=float)
    if groups is None:boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
    else:
        labels=sorted(set(groups));sums=np.array([delta[np.array(groups)==k].sum() for k in labels])
        counts=np.array([sum(x==k for x in groups) for k in labels])
        draw=rng.integers(len(labels),size=(10000,len(labels)))
        boot=sums[draw].sum(1)/counts[draw].sum(1)
    return dict(delta_pp=float(delta.mean()),ci95_pp=np.quantile(boot,[.025,.975]).tolist(),
        ci99_pp=np.quantile(boot,[.005,.995]).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);args=p.parse_args();r=args.run
    assert json.loads((r/'audit.json').read_text())['status']=='passed'
    contrasts=[]
    for stage in ['confirm','sab23']:
        by=defaultdict(dict)
        for line in (r/stage/'predictions.jsonl').open():
            row=json.loads(line)
            if row['mode']=='H3':by[row['config']][row['case_id']]=row
        for name,reference in [('selected1','baseline'),('selected1','matched1'),('selected1','cold1' if stage=='sab23' else 'baseline')]:
            keys=sorted(by[name]);delta=[100*(by[name][k]['aar']-by[reference][k]['aar']) for k in keys]
            item=dict(stage=stage,config=name,reference=reference,n=len(keys),**intervals(delta))
            if stage=='sab23':
                groups=[by[name][k]['group'][:4] for k in keys]
                item['pdb_cluster_sensitivity']=dict(clusters=len(set(groups)),**intervals(delta,groups))
            contrasts.append(item)
    folder=r/'round3_transition';transition=None
    if (folder/'independent_replay.json').exists():
        assert json.loads((folder/'independent_replay.json').read_text())['status']=='passed'
        from scripts.downstream.calibrate_cdr_edit_transition import data,matrix,delta_scores
        d=data(folder,'confirmation');choices=json.loads((folder/'calibration_selection.json').read_text())
        deltas={}
        for family,model in choices['models'].items():
            pred=(d['base']+np.einsum('nvf,f->nv',matrix(d,family),np.array(model['coefficients']))).argmax(-1)
            deltas['controller_'+family]=delta_scores(d,pred)*100
        by=defaultdict(dict)
        for line in (folder/'confirmation/predictions.jsonl').open():
            row=json.loads(line);by[row['config']][row['case_id']]=row
        choice=json.loads((folder/'selection.json').read_text())['edit'];keys=sorted(by['baseline'])
        deltas['transition']=np.array([100*(by[choice][k]['aar']-by['baseline'][k]['aar']) for k in keys])
        cross=json.loads((folder/'cross_ratio_confirmation.json').read_text())
        rows=sorted(cross['rows'],key=lambda x:x['case_id'])
        deltas['cross_ratio']=np.array([100*(x['aar']-x['baseline_aar']) for x in rows])
        comparisons=[dict(method=k,reference='baseline',**intervals(v)) for k,v in deltas.items()]
        comparisons.append(dict(method='controller_edit',reference='controller_mask',
            **intervals(deltas['controller_edit']-deltas['controller_mask'])))
        transition=dict(n=512,comparisons=comparisons,successful=[x['method'] for x in comparisons
            if x['reference']=='baseline' and x['ci99_pp'][0]>0],
            correction='five pre-confirmation primary families, paired-record99% intervals; edit-vs-mask secondary contrast also99%')
    write(r/'evidence_summary.json',dict(status='complete',primary_contrasts=contrasts,transition=transition,
        source_sha=sha(__file__),limitation='Inference-use controls and supervised controller calibration cannot establish historical training edit-loss causality'))
    print(json.dumps(dict(primary=contrasts,transition=transition)),flush=True)


if __name__=='__main__':main()
