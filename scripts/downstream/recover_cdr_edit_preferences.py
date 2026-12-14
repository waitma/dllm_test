"""Remove visible-token copy bias using cross-edit probability ratios.

Activate pllm; python THIS_FILE --run ABS --action prepare|select|confirm.
For proposed residues a,b, compare q(a|r)/q(b|r) only in interventions r
different from BOTH a and b. This cancels each intervention's normalizer.
Uses existing caches and no additional model queries or backbone training.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import write,sha


def recover(matrix):
    n=len(matrix);logs=np.log(np.maximum(np.asarray(matrix,dtype=np.float64),1e-20))
    difference=np.zeros((n,n))
    for a in range(n):
        for b in range(a):
            rows=[r for r in range(n) if r not in (a,b)]
            d=(logs[rows,a]-logs[rows,b]).mean()
            difference[a,b]=d;difference[b,a]=-d
    score=difference.mean(1);p=np.exp(score-score.max());return p/p.sum()


def prepare(args):
    folder=args.run/'round3_transition';assert not (folder/'confirmation').exists()
    spec=dict(schema='cdr_cross_edit_ratio_v1',source_sha=sha(__file__),parent_plan_sha=sha(folder/'plan.json'),
        weights=[.5,.7,.8,.9],method='mean log q(a|r)-log q(b|r) over r outside{a,b}; least-squares centered logits; blend with cold prior',
        theory='exact recovery only if off-diagonal q(v|r)=c_r*p(v); neural decoder/context dependencies can violate this',
        select='development512 macro AAR; tie larger cold-prior weight; freeze before confirmation512',
        multiplicity='additional fifth pre-confirmation primary family; final comparison intervals99% for all5 vs baseline',
        claim='pure inference use of edit kernel, not a training edit-loss causal ablation')
    path=folder/'cross_ratio_plan.json'
    if path.exists():assert json.loads(path.read_text())==spec
    else:write(path,spec)
    print('CROSS-RATIO PRECOMMITTED',flush=True)


def evaluate(folder,stage,weights):
    source=folder/stage;by={}
    for line in (source/'predictions.jsonl').open():
        x=json.loads(line)
        if x['config']=='baseline':by[x['case_id']]=x
    result={w:[] for w in weights}
    for path in sorted(source.glob('cache-*.npz')):
        for row in np.load(path,allow_pickle=True)['rows']:
            item=by[row['case_id']];local={}
            for r in row['active']:local[r['position']]=recover(r['matrix'])
            for w in weights:
                prediction=row['prior'].argmax(-1)
                for pos,q in local.items():prediction[pos]=(w*row['prior'][pos]+(1-w)*q).argmax()
                prediction=row['allowed'][prediction].tolist()
                aar=sum(a==b for a,b in zip(prediction,item['truth']))/item['length']
                result[w].append(dict(case_id=row['case_id'],aar=aar,baseline_aar=item['aar'],prediction=prediction))
    assert len(by)==512 and all(len(v)==512 for v in result.values())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--action',choices=['prepare','select','confirm'],required=True);args=p.parse_args()
    if args.action=='prepare':prepare(args);return
    folder=args.run/'round3_transition';plan=json.loads((folder/'cross_ratio_plan.json').read_text())
    assert sha(__file__)==plan['source_sha']
    if args.action=='select':
        assert not (folder/'confirmation').exists()
        result=evaluate(folder,'development',plan['weights'])
        ledger=[dict(weight=w,aar=sum(x['aar'] for x in rs)/512,
            delta_pp=sum(x['aar']-x['baseline_aar'] for x in rs)/512*100) for w,rs in result.items()]
        selected=sorted(ledger,key=lambda r:(-r['aar'],-r['weight']))[0]
        write(folder/'cross_ratio_selection.json',dict(status='frozen_before_confirmation',selected=selected,ledger=ledger,
            plan_sha=sha(folder/'cross_ratio_plan.json'),development_sha=sha(folder/'development/summary.json')))
        print(json.dumps(ledger),flush=True)
    else:
        choice=json.loads((folder/'cross_ratio_selection.json').read_text());weight=choice['selected']['weight']
        rows=evaluate(folder,'confirmation',[weight])[weight]
        delta=np.array([x['aar']-x['baseline_aar'] for x in rows])*100
        rng=np.random.default_rng(20261029);boot=delta[rng.integers(512,size=(10000,512))].mean(1)
        write(folder/'cross_ratio_confirmation.json',dict(status='complete',weight=weight,
            aar=sum(x['aar'] for x in rows)/512,delta_pp=float(delta.mean()),
            adjusted99ci_pp=np.quantile(boot,[.005,.995]).tolist(),rows=rows,
            selection_sha=sha(folder/'cross_ratio_selection.json')))
        print('CROSS RATIO',float(delta.mean()),np.quantile(boot,[.005,.995]).tolist(),flush=True)


if __name__=='__main__':main()
