"""Run CDR-only multi-round edit search on a pinned latest diffusion snapshot.

Activate pllm; python THIS_FILE --run ABS --action prepare|gate|round1|round2|
confirm|external|diagnose|audit|summarize. The accompanying .sh runs all actions.
Gold is used only after inference for scoring; confirmation is opened only
after selection.json exists. Frozen source/checkpoint files are never edited.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def initial_configs():
    cells={'baseline':dict(kind='baseline'),'linear4':dict(kind='linear',steps=4)}
    for label,mask,edit in [('q',.7,.5),('s',.5,0.)]:
        cells['llada_'+label]=dict(kind='llada',mask=mask,edit=edit,post=4)
        cells['m2t_'+label]=dict(kind='llada',mask=mask,edit=None,post=4)
    cells['direct_edit']=dict(kind='direct_edit',threshold=.2,rounds=4)
    for edited in (False,True):
        tag='edit' if edited else 'noedit'
        common=dict(candidates=4,groups=3,temperature=.7,edit_context=edited)
        for weight in (.5,.8):
            cells[f'ensemble_{tag}_w{weight}']=dict(kind='ensemble',prior_weight=weight,**common)
        for kind in ('rerank','span','perturb'):
            cells[f'{kind}_{tag}']=dict(kind=kind,anchor=.5,width=3,**common)
    return cells


def prepare(args):
    run=args.run;data=json.loads((run/'data_audit.json').read_text())
    assert data['status']=='passed' and data['cohorts_sha']==sha(run/'cohorts.json')
    snapshot=json.loads((run/'snapshot_receipt.json').read_text())
    assert snapshot['model_sha256']==sha(run/'checkpoint/model.safetensors')
    sources=[Path(__file__),ROOT/'downstream/cdr_edit_search.py',run/'bound_diffusion_eval.py',
             ROOT/'scripts/downstream/prepare_cdr_edit_rounds.py',ROOT/'downstream/fixed_chain_eval.py']
    plan=dict(schema='immune.cdr_edit_multiround.v1',snapshot=snapshot,data_audit_sha=sha(run/'data_audit.json'),
        cohorts_sha=sha(run/'cohorts.json'),source_sha={str(p):sha(p) for p in sources},
        round1=initial_configs(),round2='top3 novel families from round1; group3/K8 and LOO/K4, matched edit on/off; pooled development128',
        selection='best pooled development H3 macro AAR; ties lower actual per-case forwards; freeze top2 novel families even if negative as diagnostic candidates; never adopt negative candidates',
        confirmation='128 reserved H3 and H123; first64 reserved records also each H1/H2/L1/L2/L3; baseline/llada_q and selected candidates with exact matched edit switches',
        external='all60 SAb23 antibodies all6 single CDRs, using frozen primary candidate; original baseline2 and llada_q and matched noedit',
        seed=20261029,precision='bf16 for internal; fp32 SAb23',batch_size=16,max_forward_batch=24,
        prior='all target MASK, 20 standard AA; EOS and conditions fixed',
        costs='all oracle sample-forwards billed, including alternatives, masked critics and completed/inactive padded rows if evaluated',
        claims='inference edit-on/off is not a matched training edit-loss ablation; parent comparison changes all diffusion training objectives')
    path=run/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan,'Plan changed'
    else:write(path,plan)
    print('PREPARED',snapshot['step'],len(plan['round1']),flush=True)


def verified(args):
    plan=json.loads((args.run/'plan.json').read_text())
    for path,digest in plan['source_sha'].items():assert sha(path)==digest,path
    assert sha(args.run/'cohorts.json')==plan['cohorts_sha']
    assert sha(args.run/'checkpoint/model.safetensors')==plan['snapshot']['model_sha256']
    return plan


def load(args):
    import torch
    torch.set_num_threads(4)
    plan=verified(args);bridge=module(args.run/'bound_diffusion_eval.py','_cdr_rounds_bound')
    model,identity=bridge.load(args.run/'checkpoint',args.device)
    assert identity['step']==plan['snapshot']['step']
    write(args.run/'identity.json',identity)
    return model,bridge,plan


def cases_for(args,splits,modes):
    rows=json.loads((args.run/'cohorts.json').read_text());cases=[]
    for i,row in enumerate(rows):
        if row['split'] not in splits:continue
        for mode in modes:
            cases.append(dict(**row,mode=mode,case_id=row['key']+':'+mode,seed=20261029+i))
    return cases


def inputs(model,cases,device):
    import torch
    if 'record' in cases[0]:
        from scripts.research.diffusion_continuation_objective import DiffusionEditCollator
        batch=DiffusionEditCollator(model.config)([r['record'] for r in cases])
        gold=batch['input_ids'].clone();target=torch.zeros_like(gold,dtype=torch.bool)
        for row,case in enumerate(cases):
            selected=[1,2,3] if case['mode']=='H123' else [['H1','H2','H3','L1','L2','L3'].index(case['mode'])+1]
            for group in selected:target[row]|=batch['cdr_ids'][row].eq(group)
        features={k:v.clone() for k,v in model.feature_args(batch).items()}
        features['input_ids'].masked_fill_(target|batch['relation_mask'],model.tokenizer.mask_token_id)
    else:
        from scripts.downstream.run_editable_generation import cdr_inputs
        features,target,gold,*_=cdr_inputs(model,cases)
    assert target.any(1).all() and features['input_ids'][target].eq(model.tokenizer.mask_token_id).all()
    return {k:v.to(device) for k,v in features.items()},target.to(device),gold.to(device)


class Oracle:
    """Label-free model interface with context, scored-position and cost audit."""
    def __init__(self,model,features,target,cases,stream,max_batch=24):
        import torch
        self.model,self.features,self.target,self.cases=model,features,target,cases
        self.stream,self.max_batch=stream,max_batch
        self.allowed=torch.tensor(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),device=target.device)
        self.counts=[0]*len(cases);self.calls=0
        self.positions=[t.nonzero().flatten() for t in target]

    def __call__(self,ids,owners,scored=None,purpose=None):
        import torch
        assert owners.shape==(len(ids),)
        mask_id=self.model.tokenizer.mask_token_id
        target=self.target[owners]
        expected=self.features['input_ids'][owners]
        assert torch.equal(ids[~target],expected[~target]),'Condition changed'
        if scored is not None:
            assert not (scored&~target).any() and ids[scored].eq(mask_id).all(),'Self-visible score'
        result=[]
        for offset in range(0,len(ids),self.max_batch):
            group=owners[offset:offset+self.max_batch]
            f={k:v[group] for k,v in self.features.items()};f['input_ids']=ids[offset:offset+self.max_batch]
            logits,_=self.model.denoise(**f)
            scores=logits[...,self.allowed].float();assert torch.isfinite(scores).all()
            p=torch.zeros_like(logits,dtype=torch.float32)
            p[...,self.allowed]=scores.softmax(-1);result.append(p)
            self.calls+=1
        for i,owner in enumerate(owners.tolist()):
            self.counts[owner]+=1
            if self.stream:
                pos=self.positions[owner]
                current=ids[i,pos].tolist()
                mask=[] if scored is None else scored[i,pos].nonzero().flatten().tolist()
                context=ids[i,~self.target[owner]].detach().cpu().numpy().tobytes()
                self.stream.write(json.dumps(dict(case_id=self.cases[owner]['case_id'],config=getattr(self,'config_name','gate'),purpose=purpose,
                    target_ids=current,scored_offsets=mask,context_sha=hashlib.sha256(context).hexdigest()))+'\n')
        return torch.cat(result)


def autocast(args,external=False):
    import torch
    return torch.autocast('cuda',dtype=torch.bfloat16) if args.device.startswith('cuda') and not external else nullcontext()


def execute(args,name,cases,configs,model,bridge,external=False):
    import torch
    from downstream.cdr_edit_search import sample
    folder=args.run/name;folder.mkdir(exist_ok=False)
    write(folder/'cases.json',cases);write(folder/'configs.json',configs)
    scores=defaultdict(list);start=time.time();physical=0
    with (folder/'predictions.jsonl').open('x') as out,(folder/'queries.jsonl').open('x') as queries, \
         bridge.sequence_vocabulary(model),torch.inference_mode(),autocast(args,external):
        for offset in range(0,len(cases),16):
            chunk=cases[offset:offset+16];f,target,gold=inputs(model,chunk,args.device)
            for config_name,config in configs.items():
                oracle=Oracle(model,f,target,chunk,queries)
                oracle.config_name=config_name
                result,report=sample(oracle,f['input_ids'],target,model.tokenizer.mask_token_id,config,[r['seed'] for r in chunk])
                physical+=oracle.calls
                assert torch.equal(result[~target],f['input_ids'][~target])
                for i,case in enumerate(chunk):
                    predicted=result[i,target[i]].tolist();truth=gold[i,target[i]].tolist()
                    correct=sum(a==b for a,b in zip(predicted,truth));length=len(truth)
                    item=dict(case_id=case['case_id'],mode=case['mode'],group=case['group'],config=config_name,
                        prediction=predicted,truth=truth,correct=correct,length=length,aar=correct/length,
                        forwards=oracle.counts[i],decision={k:(v[i] if isinstance(v,list) and len(v)==len(chunk) else v)
                        for k,v in report.items() if k!='decisions'},
                        context_sha=hashlib.sha256(f['input_ids'][i,~target[i]].cpu().numpy().tobytes()).hexdigest())
                    out.write(json.dumps(item)+'\n');scores[config_name,case['mode']].append(item)
            out.flush();queries.flush()
            write(folder/'status.json',dict(phase='running',cases_completed=offset+len(chunk),cases=len(cases)))
            print(name,offset+len(chunk),'/',len(cases),flush=True)
    results=[]
    for (config_name,mode),rs in scores.items():
        results.append(dict(config=config_name,mode=mode,n=len(rs),aar=sum(r['aar'] for r in rs)/len(rs),
            mean_forwards=sum(r['forwards'] for r in rs)/len(rs),correct=sum(r['correct'] for r in rs),tokens=sum(r['length'] for r in rs)))
    summary=dict(status='complete',results=results,elapsed_seconds=time.time()-start,model_calls=physical,
        prediction_sha=sha(folder/'predictions.jsonl'),query_sha=sha(folder/'queries.jsonl'))
    write(folder/'summary.json',summary);write(folder/'status.json',dict(phase='complete'))
    return summary


def gate(args):
    import torch
    from downstream.cdr_edit_search import sample
    model,bridge,plan=load(args)
    cases=cases_for(args,{'round1'},['H3'])[:2]
    f,target,gold=inputs(model,cases,args.device)
    configs=initial_configs();names=['baseline','llada_q','ensemble_edit_w0.8','rerank_edit','span_edit','perturb_edit']
    with bridge.sequence_vocabulary(model),torch.inference_mode(),autocast(args):
        results=[]
        for name in names:
            oracle=Oracle(model,f,target,cases,None)
            a,_=sample(oracle,f['input_ids'],target,model.tokenizer.mask_token_id,configs[name],[42,43])
            assert torch.equal(a[~target],f['input_ids'][~target])
            results.append(dict(config=name,forward_counts=oracle.counts))
    write(args.run/'gate.json',dict(status='passed',target_hidden=True,context_and_eos_preserved=True,
        no_gold_in_oracle=True,scored_residues_masked=True,model_sha=plan['snapshot']['model_sha256'],results=results))
    print('GATE PASSED',flush=True)


def round1(args):
    model,bridge,plan=load(args);assert json.loads((args.run/'gate.json').read_text())['status']=='passed'
    execute(args,'round1',cases_for(args,{'round1'},['H3']),plan['round1'],model,bridge)


def round2(args):
    model,bridge,plan=load(args);first=json.loads((args.run/'round1/summary.json').read_text())
    best={}
    for r in first['results']:
        kind=plan['round1'][r['config']]['kind']
        if kind not in ('ensemble','rerank','span','perturb'):continue
        if kind not in best or r['aar']>best[kind]['aar']:best[kind]=r
    families=sorted(best,key=lambda k:(-best[k]['aar'],best[k]['mean_forwards'],k))[:3]
    configs={k:plan['round1'][k] for k in ['baseline','llada_q','llada_s','m2t_q','m2t_s']}
    for family in families:
        winner=plan['round1'][best[family]['config']]
        for groups,k in [(3,8),('loo',4)]:
            for edited in (False,True):
                name=f'{family}_g{groups}_k{k}_edit{int(edited)}'
                configs[name]={**winner,'groups':groups,'candidates':k,'edit_context':edited}
    write(args.run/'round2_plan.json',dict(source_summary_sha=sha(args.run/'round1/summary.json'),families=families,configs=configs))
    result=execute(args,'round2',cases_for(args,{'round1','round2'},['H3']),configs,model,bridge)
    ranked=sorted([r for r in result['results'] if configs[r['config']]['kind'] in families],
        key=lambda r:(-r['aar'],r['mean_forwards'],r['config']))
    selected=[];seen=set()
    baseline=next(r['aar'] for r in result['results'] if r['config']=='baseline')
    for r in ranked:
        kind=configs[r['config']]['kind']
        if kind in seen:continue
        selected.append(dict(name=r['config'],config=configs[r['config']],development_aar=r['aar'],
                             development_delta=r['aar']-baseline,positive_candidate=r['aar']>baseline))
        seen.add(kind)
        if len(selected)==2:break
    write(args.run/'selection.json',dict(status='frozen_before_confirmation',selected=selected,
        round2_summary_sha=sha(args.run/'round2/summary.json'),frozen_utc=datetime.now(timezone.utc).isoformat()))


def confirm_configs(args):
    verified(args);selection=json.loads((args.run/'selection.json').read_text())
    assert selection['status']=='frozen_before_confirmation'
    configs={k:initial_configs()[k] for k in ['baseline','llada_q']}
    for i,chosen in enumerate(selection['selected']):
        configs[f'selected{i+1}']=chosen['config']
        configs[f'matched{i+1}']={**chosen['config'],'edit_context':not chosen['config']['edit_context']}
    return configs


def confirm(args):
    model,bridge,plan=load(args);configs=confirm_configs(args)
    cases=cases_for(args,{'confirm'},['H3','H123'])
    secondary=cases_for(args,{'confirm'},['H1','H2','L1','L2','L3'])[:64*5]
    execute(args,'confirm',cases+secondary,configs,model,bridge)


def external(args):
    model,bridge,plan=load(args);configs=confirm_configs(args)
    configs={k:v for k,v in configs.items() if k in ['baseline','llada_q','selected1','matched1']}
    evaluator=module(ROOT/'output/downstream_generation/diffusion_cdr_v7_75m_best32500_20261028/airgen_evaluate.py','_cdr_external_rows')
    rows,files=evaluator.records('sab23');cases=[]
    for i,r in enumerate(rows):
        mode=r['mode'][3].upper()+r['mode'][4]
        cases.append({**r,'mode':mode,'group':r['key'],'case_id':'sab23:'+r['key']+':'+mode,'seed':20261029+i})
    write(args.run/'external_files.json',files)
    execute(args,'sab23',cases,configs,model,bridge,external=True)


def diagnose(args):
    import torch
    from downstream.edit_refinement import probabilities
    model,bridge,plan=load(args)
    from dllm.pipelines.immune_llada.fixed_chain.full_token_mlm import FullTokenMLMModel
    parent_path=ROOT/'output/bert_diffusion_edit_v7_from287000_20261019/checkpoint'
    parent=FullTokenMLMModel.from_pretrained(parent_path).to(args.device).eval().requires_grad_(False)
    cases=cases_for(args,{'confirm'},['H3','H123'])
    table=[]
    with bridge.sequence_vocabulary(model),bridge.sequence_vocabulary(parent),torch.inference_mode(),autocast(args):
        for offset in range(0,len(cases),16):
            chunk=cases[offset:offset+16];f,t,gold=inputs(model,chunk,args.device)
            allowed=torch.tensor(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),device=t.device)
            for noise in ('clean','random15','mixed15mask25'):
                ids=f['input_ids'].clone();ids[t]=gold[t]
                for i,c in enumerate(chunk):
                    rng=torch.Generator(device=t.device).manual_seed(c['seed']);pos=t[i].nonzero().flatten()
                    order=pos[torch.randperm(len(pos),generator=rng,device=t.device)]
                    n=round(len(pos)*.15) if noise!='clean' else 0
                    for point in order[:n]:
                        pool=allowed[allowed.ne(gold[i,point])]
                        ids[i,point]=pool[torch.randint(len(pool),(),generator=rng,device=t.device)]
                    if noise=='mixed15mask25':ids[i,order[n:n+round(len(pos)*.25)]]=model.tokenizer.mask_token_id
                for name,which in [('diffusion58000',model),('bert287000',parent)]:
                    logits,_=which.denoise(**{**f,'input_ids':ids});proposal=allowed[logits[...,allowed].argmax(-1)]
                    for i,c in enumerate(chunk):
                        before=ids[i,t[i]];truth=gold[i,t[i]];after=proposal[i,t[i]]
                        wrong=before.ne(truth)&before.ne(model.tokenizer.mask_token_id);right=before.eq(truth)
                        table.append(dict(case_id=c['case_id'],mode=c['mode'],model=name,noise=noise,
                            wrong=int(wrong.sum()),right=int(right.sum()),corrected=int((wrong&after.eq(truth)).sum()),
                            damaged=int((right&after.ne(truth)).sum()),before=before.tolist(),after=after.tolist(),truth=truth.tolist()))
    write(args.run/'training_diagnostics.json',dict(status='complete',rows=table,
        limitation='Parent comparison changes all diffusion objectives; no matched no-edit training checkpoint exists for a causal edit-loss claim'))


def audit(args):
    import numpy as np
    plan=verified(args);reports=[]
    vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text())
    lookup={token:i for i,token in enumerate(vocab)};mask_id=lookup['<mask>']
    # Recover references independently from the frozen source records/spans.
    data=json.loads((args.run/'data_audit.json').read_text())
    raw_path=next(Path(p) for p in data['files'] if p.endswith('/valid/oas-00000.jsonl'))
    assert sha(raw_path)==data['files'][str(raw_path)]
    raw=[json.loads(line) for line in raw_path.read_text().splitlines()]
    for p,digest in json.loads((args.run/'external_files.json').read_text()).items():assert sha(p)==digest,p
    for name in ['round1','round2','confirm','sab23']:
        folder=args.run/name;summary=json.loads((folder/'summary.json').read_text())
        assert sha(folder/'predictions.jsonl')==summary['prediction_sha']
        assert sha(folder/'queries.jsonl')==summary['query_sha']
        rows=[json.loads(l) for l in (folder/'predictions.jsonl').read_text().splitlines()]
        grouped=defaultdict(list);contexts={};baseline={};truth_by_case={}
        for case in json.loads((folder/'cases.json').read_text()):
            if 'record' in case:
                assert case['record']==raw[case['source_row']]
                mode=case['mode'];groups=[1,2,3] if mode=='H123' else [int(mode[1])]
                chain='0' if mode.startswith('H') else '1'
                sequence=''.join(case['record']['regions'][chain]['CDR'+str(group)] for group in groups)
            else:
                sequence=''.join(case['gold_h'][i] for i in case['mask_h'])+''.join(case['gold_l'][i] for i in case['mask_l'])
            truth_by_case[case['case_id']]=[lookup[token] for token in sequence]
        for r in rows:
            assert r['truth']==truth_by_case[r['case_id']]
            assert r['correct']==sum(a==b for a,b in zip(r['prediction'],r['truth']))
            assert abs(r['aar']-r['correct']/r['length'])<1e-12
            grouped[r['config'],r['mode']].append(r);contexts[r['case_id']]=r['context_sha']
            if r['config']=='baseline':baseline[r['case_id']]=r
        queries=defaultdict(int);query_count=0
        for line in (folder/'queries.jsonl').open():
            q=json.loads(line);assert contexts[q['case_id']]==q['context_sha']
            assert all(q['target_ids'][i]==mask_id for i in q['scored_offsets'])
            queries[q['case_id'],q['config']]+=1;query_count+=1
        assert sum(r['forwards'] for r in rows)==query_count
        assert all(r['forwards']==queries[r['case_id'],r['config']] for r in rows)
        comparisons=[];rng=np.random.default_rng(20261029)
        for item in summary['results']:
            rs=grouped[item['config'],item['mode']]
            assert abs(sum(r['aar'] for r in rs)/len(rs)-item['aar'])<1e-12
            delta=np.array([r['aar']-baseline[r['case_id']]['aar'] for r in rs])*100
            boot=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(1)
            comparisons.append(dict(config=item['config'],mode=item['mode'],delta_pp=float(delta.mean()),
                                    paired_record95ci_pp=np.quantile(boot,[.025,.975]).tolist()))
        reports.append(dict(stage=name,status='passed',predictions=len(rows),query_samples=query_count,comparisons=comparisons))
    write(args.run/'audit.json',dict(status='passed',stages=reports,
        limitations='5000 exploratory paired record resamples; no multiplicity adjustment. SAb23 six modes share antibodies; separate per-mode comparisons only.'))
    print('AUDIT PASSED',flush=True)


def summarize(args):
    verified(args);audit_result=json.loads((args.run/'audit.json').read_text());assert audit_result['status']=='passed'
    result=dict(status='complete',snapshot=json.loads((args.run/'snapshot_receipt.json').read_text()),
        selection=json.loads((args.run/'selection.json').read_text()),
        stages={name:json.loads((args.run/name/'summary.json').read_text()) for name in ['round1','round2','confirm','sab23']},
        audit=audit_result,updated_utc=datetime.now(timezone.utc).isoformat())
    write(args.run/'summary.json',result);print('ALL STAGES COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--action',choices=['prepare','gate','round1','round2','confirm','external','diagnose','audit','summarize'],required=True)
    p.add_argument('--device',default='cuda:0');args=p.parse_args()
    assert args.run.is_absolute()
    globals()[args.action](args)


if __name__=='__main__':main()
