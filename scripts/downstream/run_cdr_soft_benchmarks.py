"""Validate fixed soft-feedback samplers on complete Kong and SAb23H2 data.

Activate pllm; bash /project_c20250601/251105016/project/dllm_test/scripts/
downstream/run_cdr_soft_benchmarks.sh. Actions prepare, gate, evaluate, audit,
publish are sequential. Existing committed batches resume without resampling.
No model weights, original study plans, or benchmark defaults are modified.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import load, module, sha, verified, write
from scripts.downstream.run_editable_generation import cdr_inputs, altered_targets
from scripts.downstream.resume_cdr_soft_feedback import BatchedFeedbackOracle
from scripts.downstream.run_cdr_soft_feedback import replay
from downstream.cdr_soft_feedback import sample, configurations, embedding_feedback

HELPER=ROOT/'output/downstream_generation/diffusion_cdr_v7_75m_best32500_20261028/airgen_evaluate.py'
NAMES=['cold1','hard_progressive_s1.0','soft_progressive_t1.0_s1.0','hard_refine_s1.0','soft_refine_t1.0_s1.0']
ANCHOR='cdr62500-soft-benchmarks-20261101'


def utc():return datetime.now(timezone.utc).isoformat()
def digest(data):return hashlib.sha256(data).hexdigest()
def reader():return module(HELPER,'_soft_benchmark_data')


def corpus():
    evaluator=reader();cases=[];files={}
    for dataset in ['sab23','kong']:
        rows,sources=evaluator.records(dataset);files.update(sources)
        modes=['cdrh3','cdrh1','cdrh2'] if dataset=='kong' else evaluator.MODES[dataset]
        rows.sort(key=lambda r:(modes.index(r['mode']),r['fold'],r['row']))
        assert len(rows)==(9381 if dataset=='kong' else 360)
        for row in rows:
            c=dict(row,dataset=dataset,case_id=f'{dataset}:{row["mode"]}:{row["fold"]}:{row["row"]}',group=str(row['key']).split('_')[0].lower())
            assert bool(c['mask_h'])!=bool(c['mask_l'])
            cases.append(c)
    assert len({c['case_id'] for c in cases})==9741
    return cases,files


def prepare(args):
    parent=verified(args);assert parent['snapshot']['step']==62500
    assert not args.output.exists();args.output.mkdir(parents=True)
    cases,files=corpus();write(args.output/'cases.json',cases)
    air=ROOT.parent/'airgen/AirGen-Dev/src/byprot/models/lm'
    sources=[Path(__file__),Path(__file__).with_suffix('.sh'),HELPER,
        ROOT/'scripts/downstream/run_editable_generation.py',ROOT/'downstream/fixed_chain_eval.py',
        ROOT/'scripts/downstream/resume_cdr_soft_feedback.py',ROOT/'scripts/downstream/run_cdr_soft_feedback.py',
        ROOT/'downstream/cdr_soft_feedback.py',air/'dplm_multichain.py',air/'model_utils.py']
    groups=defaultdict(list)
    for c in cases:groups[(c['dataset'],c['mode'],c['fold'])].append(c)
    batches=[]
    for (dataset,mode,fold),rows in groups.items():
        for offset in range(0,len(rows),64):
            batches.append(dict(name=f'{dataset}-{mode}-f{fold}-{offset:04d}',case_ids=[c['case_id'] for c in rows[offset:offset+64]]))
    write(args.output/'plan.json',dict(schema='cdr62500_soft_benchmarks_v1',utc=utc(),model_step=62500,
        model_sha=parent['snapshot']['model_sha256'],parent_plan_sha=sha(args.run/'plan.json'),
        original_soft_plan_sha=sha(args.run/'soft_feedback/plan.json'),cases_sha=sha(args.output/'cases.json'),
        sources={str(p):sha(p) for p in sources},data_files=files,
        configs={k:configurations()[k] for k in NAMES},batch_size=64,batches=batches,
        counts=dict(Counter(c['dataset'] for c in cases)),
        precision={'kong':'bf16_autocast','sab23':'fp32'},embedding_mixture='FP32 embedding arithmetic, including under Kong autocast; onehot equals original native hard input',
        legacy_steps={'kong':1,'sab23':2},
        input='existing fixed_chain airgen_inputs: official Kong coordinates, SAb23 raw design X spans; known length, native trained layout, no antigen input; context and EOS fixed',
        legacy='exact AirGen AST decoder, original max-logit order/ties/EOS penalty and vocabulary; separate contextual reference, not matched probability-order hard4',
        research='same five fixed OAS settings; 20AA only, T1 strength1; progressive original-prior confidence order and frozen accepted posteriors; refine updates all positions',
        aggregation='per-record residue AAR, within-fold mean then unweighted fold mean; SAb23 one fold; also report original AirGen display rounding separately',
        primary='H3: soft progressive/refine vs respective hard4 and cold1 on both datasets, eight fixed comparisons; PDB-cluster paired bootstrap10000 seed20261101, 99.5% intervals (eight-test union bound <=.04); other CDRs descriptive',
        selection='none; all settings fixed before any benchmark query. Prior benchmark exposure retained, no new independent holdout or pretraining-unseen claim.',
        costs='shared initial1+four variants*3=13 research sample-forwards/case; plus exact AirGen1 Kong/2 SAb23; gates and reload separate'))
    print('FROZEN',dict(Counter(c['dataset'] for c in cases)),len(batches),'batches',flush=True)


def verify(args):
    plan=json.loads((args.output/'plan.json').read_text())
    assert sha(args.run/'plan.json')==plan['parent_plan_sha']
    assert verified(args)['snapshot']['model_sha256']==plan['model_sha']
    assert sha(args.run/'soft_feedback/plan.json')==plan['original_soft_plan_sha']
    assert sha(args.output/'cases.json')==plan['cases_sha']
    for path,value in {**plan['sources'],**plan['data_files']}.items():assert sha(path)==value,path
    return plan


def precision(dataset):
    import torch
    return torch.autocast('cuda',dtype=torch.bfloat16) if dataset=='kong' else nullcontext()


def feature_hashes(features,target):
    arrays={k:v.cpu().numpy() for k,v in features.items()};masks=target.cpu().numpy()
    return [digest(b''.join(k.encode()+a[i].tobytes() for k,a in sorted(arrays.items()))+m.tobytes()) for i,m in enumerate(masks)]


class BenchmarkOracle(BatchedFeedbackOracle):
    """Preserve FP32 embedding mixtures while autocasting only model compute."""
    def __call__(self,ids,active=None,weights=None,strength=1.,step=0):
        import torch
        if active is None:active=torch.zeros_like(self.target)
        assert not (active&~self.target).any()
        assert torch.equal(ids[~self.target],self.features['input_ids'][~self.target])
        with ExitStack() as stack:
            if weights is not None:
                # Set up the hook outside AMP; the native forward below still
                # uses the caller's original dataset precision.
                previous_precision=torch.get_float32_matmul_precision()
                try:
                    torch.set_float32_matmul_precision('highest')
                    with torch.autocast('cuda',enabled=False):
                        calls=stack.enter_context(embedding_feedback(self.model,ids,active,weights,strength))
                finally:torch.set_float32_matmul_precision(previous_precision)
            probabilities=self.base(ids,self.owner,purpose=self.config)
            if weights is not None:assert calls==[1]
        all_ids=ids[self.target].cpu().numpy();all_active=active[self.target].cpu().numpy()
        all_p=probabilities[self.target][:,self.allowed].cpu().numpy();all_w=np.zeros_like(all_p)
        if weights is not None:all_w=weights[self.target][:,self.allowed].cpu().numpy()*all_active[:,None]
        cursor=0
        for i,length in enumerate(self.lengths):
            end=cursor+length
            self.events[i].append(dict(config=self.config,step=step,target_ids=all_ids[cursor:end].copy(),active=all_active[cursor:end].copy(),
                weights=all_w[cursor:end].copy(),strength=strength,posterior=all_p[cursor:end].copy(),context_sha=self.contexts[i]))
            cursor=end
        assert cursor==len(all_ids)
        return probabilities


def compute(model,evaluator,cases,plan):
    import torch
    features,target,gold,virtual,vtarget,maps=cdr_inputs(model,cases)
    other,ot,*_=cdr_inputs(model,altered_targets(cases))
    assert torch.equal(target,ot) and all(torch.equal(v,other[k]) for k,v in features.items())
    assert features['input_ids'][target].eq(model.tokenizer.mask_token_id).all()
    hashes=feature_hashes(features,target);truths=[gold[i,target[i]].tolist() for i in range(len(cases))]
    oracle=BenchmarkOracle(model,features,target,cases)
    oracle.base.max_batch=64  # embedding hook receives the entire unchanged batch.
    results=[]
    with torch.inference_mode(),precision(cases[0]['dataset']):
        prior=oracle(features['input_ids'])
        for name,config in plan['configs'].items():
            oracle.config=name;posterior=sample(oracle,features['input_ids'],target,prior,config)
            for i,c in enumerate(cases):
                pred=posterior[i,target[i]].argmax(-1).tolist();truth=truths[i]
                results.append(dict(case_id=c['case_id'],dataset=c['dataset'],mode=c['mode'],fold=c['fold'],row=c['row'],key=c['key'],group=c['group'],
                    config=name,prediction=pred,truth=truth,length=len(truth),correct=sum(a==b for a,b in zip(pred,truth)),
                    aar=sum(a==b for a,b in zip(pred,truth))/len(truth),input_sha=hashes[i],forwards=1 if name=='cold1' else 4))
        assert oracle.base.counts==[13]*len(cases) and not model.backbone.transformer.wte._forward_hooks
        decoder=evaluator.decoder(model,features,maps);net=decoder.net;events=[[] for _ in cases]
        vb={k:v.to(target.device) for k,v in virtual.items()};vm=vtarget.to(target.device)
        contexts=[digest(a[~m].numpy().tobytes()) for a,m in zip(virtual['input_ids'],vtarget)]
        def logged_net(input_ids,chain_ids):
            assert torch.equal(input_ids[~vm],vb['input_ids'][~vm])
            output=net(input_ids,chain_ids)
            logits=output['logits'][vm].float().cpu().numpy();ids=input_ids[vm].cpu().numpy();cursor=0
            for i,mask in enumerate(vtarget):
                end=cursor+int(mask.sum());events[i].append(dict(target_ids=ids[cursor:end].copy(),logits=logits[cursor:end].copy(),context_sha=contexts[i]));cursor=end
            return output
        decoder.net=logged_net;steps=plan['legacy_steps'][cases[0]['dataset']]
        predicted,_=decoder.generate(vb,max_iter=steps,temperature=1.,partial_masks=~vm & vb['input_ids'].ne(decoder.bos_id),sampling_strategy='argmax',cfg_scale=0.)
        assert torch.equal(predicted[~vm],vb['input_ids'][~vm])
        for i,c in enumerate(cases):
            pred=predicted[i,vm[i]].tolist();truth=truths[i];assert len(events[i])==steps
            results.append(dict(case_id=c['case_id'],dataset=c['dataset'],mode=c['mode'],fold=c['fold'],row=c['row'],key=c['key'],group=c['group'],
                config='airgen_original',prediction=pred,truth=truth,length=len(truth),correct=sum(a==b for a,b in zip(pred,truth)),
                aar=sum(a==b for a,b in zip(pred,truth))/len(truth),input_sha=hashes[i],forwards=steps))
    cache=[]
    for i,c in enumerate(cases):
        cache.append(dict(case_id=c['case_id'],allowed=oracle.allowed.cpu().numpy(),events=oracle.events[i],legacy_events=events[i],
            virtual_ids=virtual['input_ids'][i].numpy(),virtual_target=vtarget[i].numpy(),input_sha=hashes[i]))
    return results,cache


def gate(args):
    import torch
    plan=verify(args);model,bridge,_=load(args);evaluator=reader()
    cases=json.loads((args.output/'cases.json').read_text());chosen=[]
    for dataset in ['sab23','kong']:
        modes=list(dict.fromkeys(c['mode'] for c in cases if c['dataset']==dataset))
        chosen.extend(next(c for c in cases if c['dataset']==dataset and c['mode']==mode) for mode in modes)
    chosen.append(next(c for c in cases if c['dataset']=='kong' and not c['light']))
    count=0
    with bridge.sequence_vocabulary(model),torch.inference_mode():
        for dataset in ['sab23','kong']:
            chunk=[c for c in chosen if c['dataset']==dataset]
            f,t,*_=cdr_inputs(model,chunk);oracle=BenchmarkOracle(model,f,t,chunk)
            with precision(dataset):
                p=oracle(f['input_ids']);draft=f['input_ids'].clone();draft[t]=p.argmax(-1)[t]
                hard=oracle(draft);weights=torch.nn.functional.one_hot(draft,p.shape[-1]).float()
                onehot=oracle(draft,t,weights,1.);zero=oracle(draft,t,weights,0.)
            assert torch.equal(hard,onehot) and torch.equal(p,zero),(dataset,float((hard-onehot).abs().max()),float((p-zero).abs().max()))
            assert not model.backbone.transformer.wte._forward_hooks
            count+=4*len(chunk)
        special=dict(mask_id=model.tokenizer.mask_token_id,pad_id=model.tokenizer.pad_token_id,
            bos_id=model.tokenizer.special_id('<prots>'),eos_id=model.tokenizer.special_id('<protd>'),vocab_size=model.tokenizer.vocab_size)
        allowed=set(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'))|{special['eos_id'],model.tokenizer.chain_separator_id()}
        special['special_token_list']=[i for i in range(special['vocab_size']) if i not in allowed]
    write(args.output/'gate.json',dict(status='passed',utc=utc(),plan_sha=sha(args.output/'plan.json'),model_sha=plan['model_sha'],
        all_modes_and_missing_light=True,onehot_matches_hard_exact=True,zero_matches_MASK_exact=True,gate_sample_forwards=count,decoder_tokens=special))
    print('GATE PASSED',count,'sample forwards',flush=True)


def validate_batch(folder):
    receipt=json.loads((folder/'receipt.json').read_text())
    for name,value in receipt['files'].items():assert sha(folder/name)==value,str(folder/name)
    return receipt


def evaluate(args):
    import torch
    plan=verify(args);gate=json.loads((args.output/'gate.json').read_text());assert gate['status']=='passed' and gate['plan_sha']==sha(args.output/'plan.json')
    assert not (args.output/'summary.json').exists()
    model,bridge,_=load(args);evaluator=reader();cases={c['case_id']:c for c in json.loads((args.output/'cases.json').read_text())}
    out=args.output/'batches';out.mkdir(exist_ok=True);started=time.time();completed=0
    with bridge.sequence_vocabulary(model):
        for index,batch in enumerate(plan['batches']):
            folder=out/batch['name'];chunk=[cases[k] for k in batch['case_ids']]
            if (folder/'receipt.json').exists():
                assert validate_batch(folder)['case_ids']==batch['case_ids'];completed+=len(chunk);continue
            if folder.exists():
                archived=folder.with_name(folder.name+'.interrupted-'+str(time.time_ns()));folder.rename(archived)
            folder.mkdir()
            predictions,cache=compute(model,evaluator,chunk,plan)
            write(folder/'predictions.json',predictions)
            np.savez_compressed(folder/'cache.npz',rows=np.array(cache,dtype=object))
            receipt=dict(case_ids=batch['case_ids'],sample_forwards=(13+plan['legacy_steps'][chunk[0]['dataset']])*len(chunk),
                files={name:sha(folder/name) for name in ['predictions.json','cache.npz']})
            write(folder/'receipt.json',receipt);completed+=len(chunk)
            write(args.output/'status.json',dict(status='running',completed=completed,total=len(cases),batch=index+1,batches=len(plan['batches']),elapsed_seconds=time.time()-started,utc=utc()))
            print('BENCHMARK',completed,'/',len(cases),batch['name'],flush=True)
    merge(args,plan)


def metrics(rows):
    cells=defaultdict(lambda:defaultdict(list))
    for r in rows:cells[(r['dataset'],r['mode'],r['config'])][r['fold']].append(r['aar'])
    values=[]
    for (dataset,mode,config),folds in cells.items():
        fold_means={str(k):float(np.mean(v)) for k,v in sorted(folds.items())};raw=100*float(np.mean(list(fold_means.values())))
        values.append(dict(dataset=dataset,mode=mode,config=config,n=sum(len(v) for v in folds.values()),aar_percent=raw,fold_means=fold_means,
            airgen_display_percent=raw if dataset=='kong' else float(np.round(np.mean(folds[0]),4)*100)))
    return values


def merge(args,plan):
    rows=[];forwards=0
    for batch in plan['batches']:
        folder=args.output/'batches'/batch['name'];receipt=validate_batch(folder);forwards+=receipt['sample_forwards']
        rows.extend(json.loads((folder/'predictions.json').read_text()))
    path=args.output/'predictions.jsonl'
    with path.open('x') as stream:
        for r in rows:stream.write(json.dumps(r)+'\n')
    write(args.output/'summary.json',dict(status='complete',utc=utc(),model_sha=plan['model_sha'],cases=9741,predictions=len(rows),
        results=metrics(rows),sample_forwards=forwards,predictions_sha=sha(path)))
    write(args.output/'status.json',dict(status='complete',completed=9741,total=9741,utc=utc()))


def legacy_replay(evaluator,row,tokens,steps):
    import torch
    if not hasattr(evaluator,'_replay_type'):evaluator._replay_type=type('LoggedAirGenReplay',(),evaluator.methods())
    decoder=evaluator._replay_type()
    for key,value in tokens.items():
        if key!='vocab_size':setattr(decoder,key,value)
    initial=torch.from_numpy(row['virtual_ids'].copy())[None];target=torch.from_numpy(row['virtual_target'].copy())[None]
    chain=torch.zeros_like(initial);chain[:,150:]=1;calls=[0]
    def net(input_ids,chain_ids):
        e=row['legacy_events'][calls[0]];calls[0]+=1
        assert np.array_equal(input_ids[target].numpy(),e['target_ids'])
        assert digest(input_ids[~target].numpy().tobytes())==e['context_sha']
        logits=torch.zeros((1,278,tokens['vocab_size']),dtype=torch.float32);logits[target]=torch.from_numpy(e['logits'])
        return dict(logits=logits,last_hidden_state=None)
    decoder.net=net;decoder.forward_encoder=lambda batch:None
    with torch.inference_mode():
        prediction,_=decoder.generate(dict(input_ids=initial,chain_ids=chain),max_iter=steps,temperature=1.,
            partial_masks=~target & initial.ne(decoder.bos_id),sampling_strategy='argmax',cfg_scale=0.)
    assert calls[0]==steps
    return prediction[target].tolist()


def paired(rows,dataset):
    by=defaultdict(dict)
    for r in rows:
        if r['dataset']==dataset and r['mode']=='cdrh3':by[r['config']][r['case_id']]=r
    pairs=[(f'soft_{kind}_t1.0_s1.0',ref) for kind in ['progressive','refine'] for ref in [f'hard_{kind}_s1.0','cold1']]
    keys=sorted(by['cold1']);groups=sorted({by['cold1'][k]['group'] for k in keys});folds=sorted({by['cold1'][k]['fold'] for k in keys})
    gi={k:i for i,k in enumerate(groups)};fi={k:i for i,k in enumerate(folds)}
    counts=np.zeros((len(groups),len(folds)));sums=np.zeros((len(groups),len(folds),len(pairs)))
    for key in keys:
        r=by['cold1'][key];i,j=gi[r['group']],fi[r['fold']];counts[i,j]+=1
        for p,(a,b) in enumerate(pairs):sums[i,j,p]+=100*(by[a][key]['aar']-by[b][key]['aar'])
    observed=(sums.sum(0)/counts.sum(0)[:,None]).mean(0)
    rng=np.random.default_rng(20261101);boots=[]
    for start in range(0,10000,64):
        multiplicity=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=min(64,10000-start))
        denominator=multiplicity@counts;assert (denominator>0).all()
        numerator=(multiplicity@sums.reshape(len(groups),-1)).reshape(-1,len(folds),len(pairs))
        boots.append((numerator/denominator[:,:,None]).mean(1))
    bootstrap=np.concatenate(boots)
    return [dict(config=a,reference=b,n=len(keys),pdb_groups=len(groups),delta_pp=float(observed[i]),
        ci95_pp=np.quantile(bootstrap[:,i],[.025,.975]).tolist(),ci995_pp=np.quantile(bootstrap[:,i],[.0025,.9975]).tolist()) for i,(a,b) in enumerate(pairs)]


def audit(args):
    import torch
    plan=verify(args);cases,files=corpus();assert cases==json.loads((args.output/'cases.json').read_text()) and files==plan['data_files']
    summary=json.loads((args.output/'summary.json').read_text());assert summary['predictions_sha']==sha(args.output/'predictions.jsonl')
    rows=[json.loads(line) for line in (args.output/'predictions.jsonl').read_text().splitlines()]
    assert len(rows)==9741*6==summary['predictions']
    predictions={(r['case_id'],r['config']):r for r in rows};assert len(predictions)==len(rows)
    vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup={v:i for i,v in enumerate(vocab)}
    tokens=json.loads((args.output/'gate.json').read_text())['decoder_tokens'];evaluator=reader();replayed=0
    for batch in plan['batches']:
        folder=args.output/'batches'/batch['name'];validate_batch(folder)
        cache=np.load(folder/'cache.npz',allow_pickle=True)['rows'];assert [r['case_id'] for r in cache]==batch['case_ids']
        for row in cache:
            c=next(c for c in cases if c['case_id']==row['case_id'])
            truth=[lookup[c['gold_h'][p]] for p in c['mask_h']]+[lookup[c['gold_l'][p]] for p in c['mask_l']]
            assert len(row['events'])==13 and len({e['context_sha'] for e in row['events']})==1
            assert row['allowed'].tolist()==sorted(lookup[a] for a in 'ACDEFGHIKLMNPQRSTVWY')
            for name,config in plan['configs'].items():
                x=predictions[row['case_id'],name];assert replay(row,config,name)==x['prediction']
            assert legacy_replay(evaluator,row,tokens,plan['legacy_steps'][c['dataset']])==predictions[c['case_id'],'airgen_original']['prediction']
            for name in [*NAMES,'airgen_original']:
                x=predictions[c['case_id'],name]
                assert x['truth']==truth and x['length']==len(truth) and x['input_sha']==row['input_sha']
                assert x['correct']==sum(a==b for a,b in zip(x['prediction'],truth)) and x['aar']==x['correct']/len(truth)
            replayed+=1
    assert replayed==9741 and metrics(rows)==summary['results']
    comparisons={dataset:paired(rows,dataset) for dataset in ['kong','sab23']}
    # Reload first full batch of each of the nine CDR tasks, not selected by score.
    model,bridge,_=load(args);reload_forwards=0
    with bridge.sequence_vocabulary(model):
        for batch in plan['batches']:
            if not batch['name'].endswith('-f0-0000'):continue
            chunk=[c for c in cases if c['case_id'] in batch['case_ids']]
            assert [c['case_id'] for c in chunk]==batch['case_ids']
            fresh,cache=compute(model,evaluator,chunk,plan)
            folder=args.output/'batches'/batch['name'];assert fresh==json.loads((folder/'predictions.json').read_text())
            old=np.load(folder/'cache.npz',allow_pickle=True)['rows']
            for a,b in zip(cache,old):
                for name in ['events','legacy_events']:
                    for ea,eb in zip(a[name],b[name]):
                        assert set(ea)==set(eb)
                        for key in ea:
                            if isinstance(ea[key],np.ndarray):assert np.array_equal(ea[key],eb[key]),key
                            else:assert ea[key]==eb[key],key
            reload_forwards+=(13+plan['legacy_steps'][chunk[0]['dataset']])*len(chunk)
    write(args.output/'audit.json',dict(status='passed',utc=utc(),cases=replayed,truths_inputs_soft_states_and_all_predictions_replayed=True,
        legacy_original_decoder_replayed=True,first_batch_each_mode_probabilities_exact=True,reload_sample_forwards=reload_forwards,
        comparisons=comparisons,plan_sha=sha(args.output/'plan.json'),summary_sha=sha(args.output/'summary.json')))
    print('AUDIT PASSED',json.dumps(comparisons),flush=True)


def publish(args):
    plan=verify(args);audit=json.loads((args.output/'audit.json').read_text());summary=json.loads((args.output/'summary.json').read_text())
    assert audit['status']=='passed' and audit['summary_sha']==sha(args.output/'summary.json') and audit['plan_sha']==sha(args.output/'plan.json')
    results=ROOT/'downstream/benchmark/RESULTS.md';assert f'id="{ANCHOR}"' not in results.read_text()
    now=utc();text=f'\n\n<a id="{ANCHOR}"></a>\n### Diffusion62500：Kong / SAb23H2 固定软回填验证\n\n{now} 全量Kong每种H CDR3127、SAb23H2每种CDR60；固定62500同一权重，所有方法在本轮查询前冻结。沿用Kong bf16／十折宏平均、SAb23H2 fp32／逐序列平均；下表保留未舍入值，原AirGen四位小数显示另存summary。已知长度、其他CDR／可见链／EOS固定，不输入抗原。主软设置T1、强度1，研究方法仅20AA。原AirGen对照使用实际解码器Kong1／SAb23H2两步，提交顺序／词表／EOS规则与研究hard4有别。全部均为Ours同一模型的推理控制，非外部模型新复跑，不替换历史主榜。\n'
    lookup={(r['dataset'],r['mode'],r['config']):r for r in summary['results']}
    for dataset,modes in [('kong',['cdrh1','cdrh2','cdrh3']),('sab23',['cdrh1','cdrh2','cdrh3','cdrl1','cdrl2','cdrl3'])]:
        text+=f'\n**{dataset}，AAR %**\n\n| 设置 | '+' | '.join(m.upper() for m in modes)+' | NFE |\n|---|'+''.join('---:|' for _ in modes)+'---:|\n'
        for name in ['airgen_original',*NAMES]:
            values=' | '.join(f'{lookup[dataset,m,name]["aar_percent"]:.6f}' for m in modes)
            nfe=plan['legacy_steps'][dataset] if name=='airgen_original' else (1 if name=='cold1' else 4)
            text+=f'| {name} | {values} | {nfe} |\n'
    text+='\n预定H3配对对照，按PDB组重采样并保留十折聚合；8项主比较使用99.5%区间，其他CDR为描述性补充，不选测试winner：\n\n| 数据 | soft − reference | 差 / pp | 99.5%区间 / pp |\n|---|---|---:|---|\n'
    for dataset,items in audit['comparisons'].items():
        for x in items:text+=f'| {dataset} | {x["config"]} − {x["reference"]} | {x["delta_pp"]:+.6f} | [{x["ci995_pp"][0]:+.6f}, {x["ci995_pp"][1]:+.6f}] |\n'
    gate=json.loads((args.output/'gate.json').read_text())
    preflight=plan.get('preflight_amendment',{}).get('completed_forwards',0)
    text+=f'\n全部{summary["predictions"]}条预测、真值、反馈权重与位置状态、实际AirGen逐步logits解码均回放；九模式首批以原精度／原batch形状重载完全一致。主推理{summary["sample_forwards"]}样本前向，真实门禁{gate["gate_sample_forwards"]}，重载{audit["reload_sample_forwards"]}，正式评分前数值门禁／诊断{preflight}；每种研究多步方法独立4次，整套共享13另加AirGen对照。历史benchmark及原预训练暴露边界仍保留，不称新独立测试或edit训练因果证明；默认与权重未改。[summary]({args.output}/summary.json)、[audit]({args.output}/audit.json)、[逐例预测]({args.output}/predictions.jsonl)、[冻结计划]({args.output}/plan.json)。\n'
    results.write_text(results.read_text()+text)
    link=f'{results}#{ANCHOR}'
    process=ROOT/'PROJECT_PROCESS.md';s=process.read_text().replace('soft-benchmark全量验证已冻结，等待真实门禁／评估','soft-benchmark全量验证、逐例解码与九模式重载审计全部完成，结果已发布，默认未改')
    s=re.sub(r'Last updated \(UTC\): [^\n]+','Last updated (UTC): '+now,s,count=1);process.write_text(s)
    for name in ['BIOSEQ_MODEL_PLAN.md','downstream/tasks/AB_CDR_INFILLING.md','downstream/benchmark/EVALUATION_PROCESS.md','downstream/benchmark/PROGRESS.md','docs/EXPERIMENT_LOG.md']:
        p=ROOT/name;p.write_text(p.read_text()+f'\n\n{now} 用户指定Kong／SAb23H2固定soft反馈全量验证及原始解码／九模式重载审计完成，全部预定设置与负向结果保留，无测试选参，默认和权重保持。[唯一数值与证据]({link})。\n')
    write(args.output/'completion_receipt.json',dict(status='complete',utc=now,model_step=62500,model_sha=plan['model_sha'],
        default_changed=False,training_weights_changed=False,artifacts={str(args.output/n):sha(args.output/n) for n in ['plan.json','cases.json','summary.json','audit.json','predictions.jsonl']},results=str(results)))
    print('PUBLISHED',link,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'output/downstream_generation/diffusion_cdr62500_retrieval_20261029')
    p.add_argument('--output',type=Path,default=ROOT/'output/downstream_generation/diffusion_cdr62500_soft_benchmarks_20261101')
    p.add_argument('--action',choices=['prepare','gate','evaluate','audit','publish'],required=True);p.add_argument('--device',default='cuda:0')
    args=p.parse_args();assert args.run.is_absolute() and args.output.is_absolute();globals()[args.action](args)


if __name__=='__main__':main()
