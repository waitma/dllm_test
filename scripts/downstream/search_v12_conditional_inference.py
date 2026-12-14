"""Activate pllm; run THIS_FILE prepare|check|screen|full.

Conventional native inference search for TCR and CHIMERA. No training or
sequence repair. Original readers, target conditions, candidate budgets,
per-batch seeds, ANARCI extraction and published benchmark scorers are reused.
"""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import statistics
import sys
import traceback

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
BASE=ROOT/'output/downstream_generation/v12_diffusion18000_generation_benchmark_20261119'
SHARED=ROOT/'output/downstream_generation/v12_standard_inference_search_20261119'
RUN=ROOT/'output/downstream_generation/v12_conditional_inference_search_20261119'
TCR_CONFIGS={f'ck{ck}_s{s}_t{t:g}_{"on" if on else "off"}':dict(checkpoint=ck,steps=s,temperature=t,continuous=on,greedy=False)
             for ck in (10000,18000,24000) for s in (1,16,64) for t in (.1,1.) for on in (False,True)}
CDR_SETTINGS=[(1,1.,False,True),(1,1.,True,True),(16,.1,True,False),
              (32,.1,True,False),(64,.1,True,False),(64,.1,False,False),
              (64,1.,True,True),(64,1.,True,False)]
CHIMERA_CONFIGS={f'ck{ck}_s{s}_t{t:g}_{"on" if on else "off"}_{"argmax" if greedy else "sample"}':
                 dict(checkpoint=ck,steps=s,temperature=t,continuous=on,greedy=greedy)
                 for ck in (10000,18000,24000) for s,t,on,greedy in CDR_SETTINGS}
CONFIGS={'tcr-benchmark14':TCR_CONFIGS,'tcr-held20':TCR_CONFIGS,'chimera-imgt':CHIMERA_CONFIGS}
PANEL={'tcr-benchmark14':[0,4,8,13],'chimera-imgt':[round(i*291/31) for i in range(32)]}


def datasets():
    from downstream.benchmark.ab_antigen import chimera_h3
    entries=b.read(b.TCR_DATA);data={}
    for category,count in [('benchmark14',14),('held20',20)]:
        data['tcr-'+category]=[dict(key=k,**v) for k,v in entries.items() if v['category']==category]
        assert len(data['tcr-'+category])==count
    data['chimera-imgt'],manifest=chimera_h3.load_dataset(scheme='imgt')
    assert len(data['chimera-imgt'])==292
    assert chimera_h3.official_modules()[3]==manifest['official_source_sha256']
    files=[b.TCR_DATA,chimera_h3.DATA/'imgt.jsonl',chimera_h3.DATA/'imgt.manifest.json']
    return data,{str(p):b.sha(p) for p in files}


def prepare():
    b.verify(BASE);data,hashes=datasets()
    sources=b.read(BASE/'plan.json')['source_sha256'].copy();sources[str(Path(__file__))]=b.sha(Path(__file__))
    for snap in b.read(SHARED/'snapshots.json').values():
        for name,digest in snap['files'].items():assert b.sha(Path(snap['snapshot'])/name)==digest
    plan=dict(configs=CONFIGS,panel=PANEL,sources=sources,data=hashes,snapshots_sha256=b.sha(SHARED/'snapshots.json'),
              input_counts={t:len(rows) for t,rows in data.items()},
              tcr_protocol='Original 100 stochastic + 1 separate argmax per pMHC; batches8 and seeds42+left, argmax142; free EOS full beta canvas, alpha MASK; all failures retained; existing ANARCI and saved-candidate scorer.',
              chimera_protocol='Original K1, per-complex hash seed, full condition and H3-only target; bf16; original official AAR/CAAR scorer.',
              selection='TCR: top2 by scored-target coverage then lowest d_edit then highest valid rate, plus highest-valid setting if distinct. CHIMERA: top2 AAR plus CAAR winner. Deterministic name tie-break. All selected TCR settings evaluated on full14 and supplementary20; held20 never used for selection.',
              limitations='Exploratory benchmark tuning, best tested only. No repair, reranking, length oracle, minimum-length/EOS hacks or alternate sampler. Greedy uses existing non-RNG-consuming argmax_proposals.')
    if (RUN/'plan.json').exists():assert b.read(RUN/'plan.json')==plan
    else:b.write(RUN/'plan.json',plan)


def verify():
    plan=b.read(RUN/'plan.json');assert plan['configs']==CONFIGS and plan['panel']==PANEL
    for group in ('sources','data'):
        for path,digest in plan[group].items():assert b.sha(path)==digest,path
    assert b.sha(SHARED/'snapshots.json')==plan['snapshots_sha256']
    return plan


@contextmanager
def configured_infer(config):
    """Bind the existing runner's inference hook within this single process."""
    import torch
    from downstream.v12_diffusion_eval import SamplingControl
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample
    original=b.infer
    def infer(model,features,scope,mode,seed,*,fp32=False,eos=False,greedy=False,steps=64):
        assert (mode=='continuous_on')==config['continuous']
        device=next(model.parameters()).device
        features={k:v.to(device) for k,v in features.items()};scope=scope.to(device)
        precision=nullcontext() if fp32 else torch.autocast('cuda',dtype=torch.bfloat16)
        with torch.inference_mode(),precision,b.argmax_proposals(greedy or config['greedy']):
            result=sample(SamplingControl(model,config['continuous']),features,scope,steps=config['steps'],
                          seed=seed,temperature=config['temperature'],estimator='weighted',algorithm='entropy',allow_eos=eos)
        assert torch.equal(result['input_ids'][~scope],features['input_ids'][~scope])
        return result['input_ids'].cpu()
    b.infer=infer
    try:yield
    finally:b.infer=original


def generate(model,task,row,index,config):
    with configured_infer(config):
        return b.generate_unit(model,task,[row],'continuous_on' if config['continuous'] else 'continuous_off',42+8*index,index)


def score(task,rows,predictions):
    if task.startswith('tcr-'):
        from downstream.v7_tcr_scoring import score_saved_candidates
        from downstream.benchmark.tcr_generation_bench.scoring import is_valid_cdr3b
        assert [r['pmhc'] for r in predictions]==[r['key'] for r in rows]
        for p in predictions:
            assert p['n_requested']==100 and len(p['candidates'])==100
            assert [c['candidate_index'] for c in p['candidates']]==list(range(100))
            assert p['sequences']==[c['sequence'] for c in p['candidates']]
            assert p['greedy']==p['greedy_raw']['sequence']
            assert p['n_valid']==sum(c['valid'] for c in p['candidates'])
            for c in p['candidates']+[p['greedy_raw']]:
                assert bool(c['sequence'])==bool(c['valid'])
                if c['valid']:assert c['eos_found'] and is_valid_cdr3b(c['sequence'])
        entries={r['key']:{k:v for k,v in r.items() if k!='key'} for r in rows}
        m=score_saved_candidates({p['pmhc']:p['sequences'] for p in predictions},{p['pmhc']:p['greedy'] for p in predictions},entries)
        valid=sum(p['n_valid'] for p in predictions);requested=100*len(rows)
        m['generation_validity']=dict(requested=requested,valid=valid,eos_found=sum(c['eos_found'] for p in predictions for c in p['candidates']))
        m['selection_metrics']=dict(coverage=m['summary']['overall']['n_scored_by_metric']['d_edit'],
                                    d_edit=m['summary']['overall']['d_edit'],valid_rate=valid/requested)
        return m
    from downstream.benchmark.ab_antigen.chimera_h3 import score as official_score
    assert [p['complex_id'] for p in predictions]==[r['complex_id'] for r in rows]
    m=official_score(rows,predictions,candidates=1)
    direct=[]
    for row,p in zip(rows,predictions):
        assert len(p['pred_sequence'])==len(row['native_h3'])
        direct.append(sum(a==b for a,b in zip(p['pred_sequence'],row['native_h3']))/len(row['native_h3']))
    assert abs(statistics.mean(direct)-m['summary']['best_aar']['mean'])<1e-12
    m['selection_metrics']=dict(aar=m['summary']['best_aar']['mean'],caar=m['summary']['best_caar']['mean'])
    return m


def check():
    import torch
    from downstream.v12_diffusion_eval import load
    verify();data,_=datasets();model,identity=load(SHARED/'checkpoints/18000');assert torch.cuda.device_count()==1
    proof={}
    for task in ('tcr-benchmark14','chimera-imgt'):
        for on in (False,True):
            mode='continuous_on' if on else 'continuous_off';config=dict(steps=64,temperature=1.,continuous=on,greedy=False)
            pred=generate(model,task,data[task][0],0,config)
            path=BASE/mode/task/'predictions.jsonl';old=json.loads(path.read_text().splitlines()[0]);assert pred==[old]
            proof[task+'/'+mode]=101 if task.startswith('tcr') else 1
        # Independent scoring replay of all original records, including every failed attempt.
        old=[json.loads(line) for line in (BASE/'continuous_off'/task/'predictions.jsonl').read_text().splitlines()]
        m=score(task,data[task],old);previous=b.read(BASE/'continuous_off'/task/'metrics.json')
        assert m['summary']==previous['summary']
        new=dict(steps=1,temperature=.1,continuous=True,greedy=False)
        assert len(generate(model,task,data[task][0],0,new))==1
    b.write(RUN/'preflight.json',dict(status='passed',identity=identity,exact_replays=proof,full_original_score_replay=True,
                                    new_parameter_cuda_checks=2,plan_sha256=b.sha(RUN/'plan.json'),updated_utc=b.now()))


def selection(summary):
    tcr={name:summary['tcr-benchmark14/'+name]['selection_metrics'] for name in TCR_CONFIGS}
    names=sorted(tcr,key=lambda n:(-tcr[n]['coverage'],tcr[n]['d_edit'] if tcr[n]['d_edit'] is not None else float('inf'),-tcr[n]['valid_rate'],n))[:2]
    valid=sorted(tcr,key=lambda n:(-tcr[n]['valid_rate'],n))[0]
    if valid not in names:names.append(valid)
    chimera={name:summary['chimera-imgt/'+name]['selection_metrics'] for name in CHIMERA_CONFIGS}
    cnames=sorted(chimera,key=lambda n:(-chimera[n]['aar'],n))[:2]
    caar=sorted(chimera,key=lambda n:(-chimera[n]['caar'],n))[0]
    if caar not in cnames:cnames.append(caar)
    return {'tcr-benchmark14':names,'tcr-held20':names,'chimera-imgt':cnames}


def execute(stage):
    import torch
    from downstream.v12_diffusion_eval import load
    verify();assert b.read(RUN/'preflight.json')['plan_sha256']==b.sha(RUN/'plan.json')
    data,_=datasets();chosen=None
    if stage=='full':
        chosen=b.read(RUN/'selection.json');assert chosen['screen_summary_sha256']==b.sha(RUN/'screen_summary.json')
    completed={};model=None;current=None
    for task,configs in CONFIGS.items():
        if stage=='screen' and task=='tcr-held20':continue
        indices=PANEL[task] if stage=='screen' else list(range(len(data[task])))
        for name,config in configs.items():
            if stage=='full' and name not in chosen['names'][task]:continue
            out=RUN/stage/task/name;out.mkdir(parents=True,exist_ok=True)
            if (out/'VERIFIED.json').exists():
                proof=b.read(out/'VERIFIED.json');assert proof['plan_sha256']==b.sha(RUN/'plan.json') and proof['indices']==indices
                for path,digest in proof['artifacts'].items():assert b.sha(path)==digest
                completed[task+'/'+name]=b.read(out/'metrics.json');continue
            if current!=config['checkpoint']:
                if model is not None:del model
                torch.cuda.empty_cache();model,identity=load(SHARED/'checkpoints'/str(config['checkpoint']));current=config['checkpoint']
                b.write(RUN/f'identity_{current}.json',identity)
            predictions=[]
            for count,index in enumerate(indices):
                path=out/'batches'/f'{index:05d}.json'
                if path.exists():
                    saved=b.read(path);assert saved['plan_sha256']==b.sha(RUN/'plan.json');batch=saved['records']
                else:
                    batch=generate(model,task,data[task][index],index,config)
                    b.write(path,dict(records=batch,plan_sha256=b.sha(RUN/'plan.json')))
                predictions.extend(batch)
                b.write(RUN/'status.json',dict(status='running',stage=stage,task=task,config=name,units_completed=count+1,units_total=len(indices),cells_completed=len(completed),updated_utc=b.now()))
                print(stage,task,name,count+1,'/',len(indices),flush=True)
            m=score(task,[data[task][i] for i in indices],predictions)
            m.update(configuration=config,checkpoint_sha256=b.read(SHARED/'snapshots.json')[str(current)]['files']['model.safetensors'],task=task,scope=stage,plan_sha256=b.sha(RUN/'plan.json'))
            (out/'predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in predictions));b.write(out/'metrics.json',m)
            b.write(out/'VERIFIED.json',dict(status='passed',indices=indices,plan_sha256=b.sha(RUN/'plan.json'),
                    artifacts={str(out/f):b.sha(out/f) for f in ('metrics.json','predictions.jsonl')},complete_original_coverage=stage=='full',updated_utc=b.now()))
            completed[task+'/'+name]=m;b.write(RUN/(stage+'_partial_summary.json'),completed)
    verify();b.write(RUN/(stage+'_summary.json'),completed)
    if stage=='screen':b.write(RUN/'selection.json',dict(names=selection(completed),screen_summary_sha256=b.sha(RUN/'screen_summary.json'),updated_utc=b.now()))
    b.write(RUN/(stage+'_COMPLETE.json'),dict(status='passed',cells=list(completed),plan_sha256=b.sha(RUN/'plan.json'),updated_utc=b.now()))
    b.write(RUN/'status.json',dict(status=stage+' complete',updated_utc=b.now()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','check','screen','full'));args=parser.parse_args()
    try:
        if args.action=='prepare':prepare()
        elif args.action=='check':check()
        else:execute(args.action)
    except BaseException:
        b.write(RUN/'failure.json',dict(action=args.action,traceback=traceback.format_exc(),updated_utc=b.now()));raise
