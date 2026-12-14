"""Fit a small CDR sampling controller using development labels only.

Activate pllm; python THIS_FILE --run ABS --action prepare|fit|confirm.
Uses the transition experiment's cached probabilities; no backbone update.
The controller is supervised calibration, NOT a label-free sampler ablation.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import write,sha
from downstream.cdr_edit_transition import posterior


def prepare(args):
    folder=args.run/'round3_transition'
    assert not (folder/'confirmation').exists(),'Must precommit before confirmation inference'
    spec=dict(schema='cdr_transition_calibration_v1',source_sha=sha(__file__),
        parent_plan_sha=sha(folder/'plan.json'),families=['cold','mask','edit'],
        penalties=[.01,.1,1.,10.],folds=5,iterations=80,
        feature_spec='shared linear residue scores: cold log probability, AA/position bases; mask and edit log-evidence residuals with entropy/length/position interactions',
        selection='deterministic grouped fivefold OOF macro AAR; tie larger L2; independently for cold/mask/edit; freeze all coefficients before confirmation',
        confirm='same untouched512 as transition primary, controller source/coefficients frozen before it is opened; report all3 families',
        claim='supervised downstream calibration from development labels; backbone and all fixed context unchanged; edit-specific evidence requires improvement over matched mask controller',
        success='paired-record 98.75% CI above zero against cold baseline (four exploratory edit hypotheses including transition primary; Bonferroni alpha.05/4); no test tuning')
    path=folder/'calibration_plan.json'
    if path.exists():assert json.loads(path.read_text())==spec
    else:write(path,spec)
    print('CALIBRATION PRECOMMITTED',flush=True)


def verify(args):
    folder=args.run/'round3_transition';spec=json.loads((folder/'calibration_plan.json').read_text())
    assert sha(__file__)==spec['source_sha']
    assert sha(folder/'plan.json')==spec['parent_plan_sha']
    return folder,spec


def feature(row,length,position):
    import numpy as np
    p=np.maximum(row['prior'].astype(np.float64),1e-12);lp=np.log(p)
    def lpq(config):return np.log(np.maximum(posterior(row,config),1e-12))-lp
    n=len(p);relative=position/max(length-1,1)
    # AA-specific intercept and two smooth relative-position bases. These are
    # present in every family, so their benefit is not attributed to edit.
    common=np.concatenate([np.eye(n),np.eye(n)*(relative-.5),np.eye(n)*(relative-.5)**2],axis=1)
    entropy=-float((p*lp).sum())/np.log(n)
    modifiers=np.array([1.,entropy,length/20.,relative-.5])
    mask=lpq(dict(kind='masked',weight=0))[:,None]*modifiers
    evidence=[lpq(dict(kind='offdiagonal',weight=0)),
        lpq(dict(kind='stationary',weight=0,noise=0.)),
        lpq(dict(kind='stationary',weight=0,noise=.5))]
    m=np.maximum(row['matrix'].astype(np.float64),1e-12);a=p.argmax()
    evidence.append(np.log(m[a])-np.log(m[:,a]))
    evidence.append(np.log(m[a])-lp)
    edit=np.concatenate([x[:,None]*modifiers for x in evidence],axis=1)
    return common,mask,edit


def data(folder,stage):
    import numpy as np
    source=folder/stage;summary=json.loads((source/'summary.json').read_text());assert summary['status']=='complete'
    baselines={}
    for line in (source/'predictions.jsonl').open():
        r=json.loads(line)
        if r['config']=='baseline':baselines[r['case_id']]=r
    x=[];base=[];labels=[];owners=[];weights=[];positions=[]
    keys=sorted(baselines);lookup={k:i for i,k in enumerate(keys)}
    lengths=np.array([baselines[k]['length'] for k in keys])
    for path in sorted(source.glob('cache-*.npz')):
        for item in np.load(path,allow_pickle=True)['rows']:
            case=item['case_id'];length=baselines[case]['length'];allowed=item['allowed'].tolist()
            for row in item['active']:
                pos=row['position'];x.append(feature(row,length,pos))
                base.append(np.log(np.maximum(row['prior'],1e-12)))
                labels.append(allowed.index(baselines[case]['truth'][pos]))
                owners.append(lookup[case]);weights.append(1/length);positions.append(pos)
    features=[np.stack([v[j] for v in x]) for j in range(3)]
    return dict(features=features,base=np.stack(base),labels=np.array(labels),owners=np.array(owners),
        weights=np.array(weights),positions=positions,keys=keys,lengths=lengths,baselines=baselines)


def matrix(d,family):
    import numpy as np
    count={'cold':1,'mask':2,'edit':3}[family]
    return np.concatenate(d['features'][:count],axis=-1)


def fit_model(x,base,labels,weights,penalty,iterations):
    import torch
    torch.set_num_threads(4)
    x=torch.tensor(x,dtype=torch.float64);base=torch.tensor(base,dtype=torch.float64)
    labels=torch.tensor(labels);w=torch.tensor(weights,dtype=torch.float64);w/=w.sum()
    theta=torch.zeros(x.shape[-1],dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([theta],lr=1.,max_iter=iterations,line_search_fn='strong_wolfe',tolerance_grad=1e-7)
    def closure():
        optimizer.zero_grad();score=base+torch.einsum('nvf,f->nv',x,theta)
        ce=torch.nn.functional.cross_entropy(score,labels,reduction='none')
        loss=(ce*w).sum()+penalty*theta.square().sum()/2
        loss.backward();return loss
    optimizer.step(closure)
    assert torch.isfinite(theta).all()
    return theta.detach().numpy()


def delta_scores(d,pred):
    import numpy as np
    prior=d['base'].argmax(-1);delta=(pred==d['labels']).astype(float)-(prior==d['labels'])
    return np.bincount(d['owners'],weights=delta*d['weights'],minlength=len(d['keys']))


def fit(args):
    import numpy as np
    folder,spec=verify(args);assert not (folder/'confirmation').exists()
    d=data(folder,'development');assert len(d['keys'])==512
    folds=np.arange(len(d['keys']))%spec['folds'];output={};ledger=[]
    for family in spec['families']:
        x=matrix(d,family);choices=[]
        for penalty in spec['penalties']:
            pred=np.empty(len(x),dtype=np.int64)
            for fold in range(spec['folds']):
                valid=folds[d['owners']]==fold;train=~valid
                theta=fit_model(x[train],d['base'][train],d['labels'][train],d['weights'][train],penalty,spec['iterations'])
                pred[valid]=(d['base'][valid]+np.einsum('nvf,f->nv',x[valid],theta)).argmax(-1)
            delta=float(delta_scores(d,pred).mean())*100
            choice=dict(family=family,penalty=penalty,oof_delta_pp=delta);choices.append(choice);ledger.append(choice)
            print(json.dumps(choice),flush=True)
        best=sorted(choices,key=lambda r:(-r['oof_delta_pp'],-r['penalty']))[0]
        theta=fit_model(x,d['base'],d['labels'],d['weights'],best['penalty'],spec['iterations'])
        output[family]={**best,'coefficients':theta.tolist()}
    write(folder/'calibration_selection.json',dict(status='frozen_before_confirmation',models=output,ledger=ledger,
        plan_sha=sha(folder/'calibration_plan.json'),development_sha=sha(folder/'development/summary.json')))


def confirm(args):
    import numpy as np
    folder,spec=verify(args);selection=json.loads((folder/'calibration_selection.json').read_text())
    assert selection['plan_sha']==sha(folder/'calibration_plan.json')
    d=data(folder,'confirmation');assert len(d['keys'])==512
    rng=np.random.default_rng(20261029);rows=[];deltas={}
    for family,model in selection['models'].items():
        score=d['base']+np.einsum('nvf,f->nv',matrix(d,family),np.array(model['coefficients']))
        delta=delta_scores(d,score.argmax(-1));deltas[family]=delta
        rows.append(dict(family=family,baseline_delta_pp=float(delta.mean()*100)))
    comparisons=[]
    for family,delta in deltas.items():
        for reference in ['baseline','mask']:
            difference=delta if reference=='baseline' else delta-deltas['mask']
            boot=difference[rng.integers(512,size=(10000,512))].mean(1)*100
            comparisons.append(dict(family=family,reference=reference,delta_pp=float(difference.mean()*100),
                adjusted98_75ci_pp=np.quantile(boot,[.00625,.99375]).tolist()))
    baseline=sum(d['baselines'][k]['aar'] for k in d['keys'])/512
    write(folder/'calibration_confirmation.json',dict(status='complete',n=512,baseline_aar=baseline,
        models=rows,comparisons=comparisons,selection_sha=sha(folder/'calibration_selection.json'),
        limitation='Supervised development calibration, not inference-only and not training edit-loss ablation'))
    print(json.dumps(comparisons),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--action',choices=['prepare','fit','confirm'],required=True);args=p.parse_args()
    assert args.run.is_absolute();globals()[args.action](args)


if __name__=='__main__':main()
