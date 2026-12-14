"""Fixed-protocol CDR curves and checkpoint selection during diffusion training.

Activate pllm. Build the manifest/config with scripts/downstream/
run_diffusion_cdr_monitor.sh. Training uses training.cdr_monitor; the standalone
driver can also evaluate retained historical checkpoints without training.
Test manifests default to observation; explicit benchmark_development selection
relabels their checkpoint comparisons as development results.
"""
from contextlib import nullcontext
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path


MODES={'kong':('cdrh1','cdrh2','cdrh3'),'sab23':('cdrh1','cdrh2','cdrh3','cdrl1','cdrl2','cdrl3')}


def install_retention(path):
    """Patch only the old frozen saver retention block in a NEW source bundle."""
    path=Path(path);source=path.read_text()
    if 'pinned = state.get("cdr_checkpoint_steps", [])' in source:return
    marker='        keep = set(candidates[-2:]) | {output / ("checkpoint-" + str(state["best_step"]))}\n'
    if source.count(marker)!=1:raise ValueError('Unknown checkpoint retention source')
    extra=('        pinned = state.get("cdr_checkpoint_steps", [])\n'
        '        if any(type(step) is not int or step < 0 or step > state["step"] for step in pinned):\n'
        '            raise ValueError("Invalid downstream checkpoint retention step")\n'
        '        keep.update(output / ("checkpoint-" + str(step)) for step in pinned)\n')
    source=source.replace(marker,marker+extra);compile(source,str(path),'exec');path.write_text(source)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temporary.replace(path)


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def load_monitor(spec):
    path=Path(spec['manifest'])
    if not path.is_absolute() or sha(path)!=spec['manifest_sha256']:raise ValueError('CDR monitor manifest changed')
    manifest=json.loads(path.read_text())
    for p,digest in {**manifest['assets'],**manifest['data_files']}.items():
        if not Path(p).is_absolute() or sha(p)!=digest:raise ValueError('CDR monitor dependency changed: '+p)
    rows=json.loads(Path(manifest['rows']).read_text())
    if sha(manifest['rows'])!=manifest['rows_sha256']:raise ValueError('CDR monitor rows changed')
    mode=spec.get('selection_scope','observe_only')
    if mode not in ('observe_only','validation','benchmark_development'):raise ValueError('Invalid CDR selection scope')
    if mode=='validation':
        audit=manifest.get('selection_audit') or {}
        if (manifest['split_role']!='validation' or audit.get('status')!='passed'
                or audit.get('exact_training_overlap')!=0 or audit.get('exact_final_test_overlap')!=0):
            raise ValueError('Validation selection requires an audited separate validation manifest')
    if type(spec['every_steps']) is not int or spec['every_steps']<=0:raise ValueError('Invalid CDR monitor cadence')
    if type(spec['batch_size']) is not int or spec['batch_size']<=0:raise ValueError('Invalid CDR batch size')
    if manifest['steps']!={'kong':1,'sab23':2}:raise ValueError('CDR decoder settings must stay fixed')
    ids=[r['case_id'] for r in rows]
    if len(set(ids))!=len(ids) or dict(Counter(r['dataset'] for r in rows))!=manifest['counts']:raise ValueError('Incomplete CDR rows')
    return manifest,rows


def eligible(step,spec,finished=False):
    return bool(spec) and (step==0 or finished or step%spec['every_steps']==0)


def aggregate(rows,expected):
    """Require exact coverage before equally weighting folds and datasets."""
    if {r['case_id'] for r in rows}!={r['case_id'] for r in expected} or len(rows)!=len(expected):
        raise ValueError('Partial/duplicate CDR evaluation cannot select a checkpoint')
    reference={r['case_id']:r for r in expected};cells=defaultdict(lambda:defaultdict(list))
    for row in rows:
        source=reference[row['case_id']]
        if any(row[k]!=source[k] for k in ('dataset','mode','fold')):raise ValueError('CDR metadata differs')
        if not row['tokens'] or not 0<=row['correct']<=row['tokens']:raise ValueError('Invalid CDR accuracy')
        aar=row['correct']/row['tokens']
        cells[row['dataset'],row['mode']][row['fold']].append(aar)
    values={};fold_means={}
    for dataset,modes in MODES.items():
        for mode in modes:
            folds=cells[dataset,mode];required=set(range(10)) if dataset=='kong' else {0}
            if set(folds)!=required:raise ValueError('Missing CDR fold')
            per_fold={str(k):100*sum(v)/len(v) for k,v in sorted(folds.items())}
            key=dataset+'/'+mode[3:].upper()+'/aar_percent'
            values[key]=sum(per_fold.values())/len(per_fold);fold_means[key]=per_fold
        values[dataset+'/all_cdrs_macro_percent']=sum(values[dataset+'/'+m[3:].upper()+'/aar_percent'] for m in modes)/len(modes)
    values['balanced/H3/aar_percent']=(values['kong/H3/aar_percent']+values['sab23/H3/aar_percent'])/2
    if not all(math.isfinite(v) for v in values.values()):raise ValueError('Nonfinite CDR score')
    return values,fold_means


def evaluate(model,manifest,rows,device,rank=0,world=1,batch_size=64):
    """Restore model mode, target vocabulary and both RNGs, even after failure."""
    import numpy as np
    import torch
    reader=module(manifest['reader'],'_training_cdr_reader')
    reader.AIR=Path(manifest['airgen_root'])
    native=module(manifest['native_inputs'],'_training_cdr_inputs')
    cpu_rng=torch.get_rng_state();np_rng=np.random.get_state();was_training=model.training
    cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None
    original=model.allowed_target.clone();local=[];error=None
    try:
        from dllm.pipelines.immune_llada.fixed_chain.model import RESIDUES
        model.eval();model.allowed_target.zero_()
        model.allowed_target[model.tokenizer.encode_residues(RESIDUES)]=True
        model.allowed_target[model.tokenizer.eos_token_id]=True
        groups=defaultdict(list)
        for i,row in enumerate(rows):
            if i%world==rank:groups[row['dataset'],row['mode'],row['fold']].append(row)
        # Training resumes immediately afterwards. Normal no-grad tensors can
        # safely populate rotary/attention caches used by a later backward.
        with torch.no_grad():
            for (dataset,mode,fold),subset in groups.items():
                for start in range(0,len(subset),batch_size):
                    chunk=subset[start:start+batch_size]
                    f,virtual,gold,target,maps=native.airgen_inputs(model,chunk)
                    changed=[]
                    for row in chunk:
                        other=dict(row)
                        for field,positions in [('heavy','mask_h'),('light','mask_l')]:
                            sequence=list(row[field])
                            for position in row[positions]:sequence[position]='G'
                            other[field]=''.join(sequence)
                        other['gold_h']='G'*len(row['gold_h']);other['gold_l']='G'*len(row['gold_l']);changed.append(other)
                    ff,vv,_,tt,_=native.airgen_inputs(model,changed)
                    if not all(torch.equal(v,ff[k]) for k,v in f.items()) or not torch.equal(target,tt) or not torch.equal(virtual['input_ids'],vv['input_ids']):
                        raise ValueError('Hidden CDR reference changed model inputs')
                    f={k:v.to(device) for k,v in f.items()};virtual={k:v.to(device) for k,v in virtual.items()};target=target.to(device);gold=gold.to(device)
                    decoder=reader.decoder(model,f,maps)
                    precision=torch.autocast('cuda',dtype=torch.bfloat16,enabled=dataset=='kong') if device.type=='cuda' else nullcontext()
                    with precision:
                        predicted,_=decoder.generate(virtual,max_iter=manifest['steps'][dataset],temperature=1.,
                            partial_masks=~target & virtual['input_ids'].ne(decoder.bos_id),sampling_strategy='argmax',cfg_scale=0.)
                    if not torch.equal(predicted[~target],virtual['input_ids'][~target]):raise ValueError('Visible CDR context changed')
                    for i,row in enumerate(chunk):
                        prediction=predicted[i,target[i]].tolist();truth=gold[i,target[i]].tolist()
                        local.append(dict(case_id=row['case_id'],dataset=dataset,mode=mode,fold=fold,
                            prediction=prediction,truth=truth,correct=sum(a==b for a,b in zip(prediction,truth)),tokens=len(truth)))
    except Exception as exc:error=repr(exc)
    finally:
        model.allowed_target.copy_(original);model.train(was_training)
        torch.set_rng_state(cpu_rng);np.random.set_state(np_rng)
        if cuda_rng is not None:torch.cuda.set_rng_state(cuda_rng,device)
    packets=[dict(error=error,rows=local)]
    if world>1:
        packets=[None]*world;torch.distributed.all_gather_object(packets,dict(error=error,rows=local))
    if any(p['error'] for p in packets):raise RuntimeError('CDR monitor failed on a rank: '+repr([p['error'] for p in packets]))
    merged=[r for p in packets for r in p['rows']];merged.sort(key=lambda r:r['case_id'])
    values,folds=aggregate(merged,rows)
    return dict(status='complete',values=values,fold_means=folds,predictions=merged,world_size=world,batch_size=batch_size,
                protocol='fixed_AirGen_Kong1_bf16_SAb23_2_fp32_known_CDR_length',hidden_reference_invariance=True)


def record_selection(state,packet,spec):
    """Keep three objectives separately; an earlier step wins exact ties."""
    import copy
    if packet['status']!='complete':raise ValueError('Incomplete CDR scores')
    signature={k:spec[k] for k in ('manifest_sha256','selection_scope','batch_size')}
    old=state.get('cdr_monitor')
    if old and old['signature']!=signature:raise ValueError('CDR selection protocol changed on resume')
    monitor=copy.deepcopy(old) if old else dict(signature=signature,best={},last_step=-1)
    if state['step']<monitor['last_step']:raise ValueError('CDR history moved backwards')
    for name,key in [('kong','kong/H3/aar_percent'),('sab23','sab23/H3/aar_percent'),('balanced','balanced/H3/aar_percent')]:
        value=float(packet['values'][key])
        if not math.isfinite(value):raise ValueError('Nonfinite selection score')
        current=monitor['best'].get(name)
        if current is None or value>current['score']+1e-12:
            monitor['best'][name]=dict(step=state['step'],score=value,metric=key)
    monitor['last_step']=state['step'];state['cdr_monitor']=monitor
    state['cdr_checkpoint_steps']=(sorted({x['step'] for x in monitor['best'].values()}) if spec['selection_scope']!='observe_only' else [])
    return {'downstream/cdr/'+k:v for k,v in packet['values'].items()}


def save_report(output,state,packet,spec):
    output=Path(output)/'cdr_monitor';output.mkdir(parents=True,exist_ok=True)
    row=dict(step=state['step'],values=packet['values'],fold_means=packet['fold_means'],selection_scope=spec['selection_scope'],
        manifest_sha256=spec['manifest_sha256'],world_size=packet['world_size'],batch_size=packet['batch_size'])
    for key in ('model_sha256','checkpoint','provenance_sha256'):
        if key in packet:row[key]=packet[key]
    path=output/f'step-{state["step"]}.json'
    if path.exists() and json.loads(path.read_text())!=row:raise ValueError('CDR observation changed at the same step')
    write(path,row)
    prediction_path=output/f'predictions-{state["step"]}.jsonl'
    with prediction_path.open('w') as stream:
        for p in packet['predictions']:stream.write(json.dumps(p)+'\n')
    history=sorted((json.loads(p.read_text()) for p in output.glob('step-*.json')),key=lambda x:x['step'])
    write(output/'history.json',history);write(output/'best_scores.json',state['cdr_monitor'])
    render(output,history)


def publish_references(output,state,spec):
    if spec['selection_scope']=='observe_only':return
    output=Path(output);references={}
    for name,point in state['cdr_monitor']['best'].items():
        checkpoint=output/f'checkpoint-{point["step"]}'
        receipt=json.loads((checkpoint/'checkpoint_receipt.json').read_text())
        if receipt['status']!='complete' or receipt['step']!=point['step']:raise ValueError('Uncommitted best CDR checkpoint')
        references[name]=dict(**point,checkpoint=str(checkpoint),model_sha256=receipt['files']['model.safetensors'],
            selection_scope=spec['selection_scope'],selection_used_final_test=spec['selection_scope']=='benchmark_development')
    write(output/'cdr_monitor/best_checkpoints.json',references)


def render(output,history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not history:return
    output=Path(output);steps=[p['step'] for p in history]
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for ax,dataset,title in zip(axes,['kong','sab23'],['Kong H3','SAb23H2 H3']):
        values=[p['values'][dataset+'/H3/aar_percent'] for p in history]
        ax.plot(steps,values,'o-',linewidth=1.8);best=max(range(len(values)),key=lambda i:(values[i],-steps[i]))
        ax.scatter([steps[best]],[values[best]],marker='*',s=150,color='#d97706',zorder=3)
        ax.set_title(title);ax.set_xlabel('Diffusion optimizer step');ax.set_ylabel('H3 AAR (%)');ax.grid(alpha=.25)
    scope=history[-1]['selection_scope'];fig.suptitle('Fixed decoding | '+scope+' | observed checkpoints only',fontsize=11)
    fig.tight_layout();fig.savefig(output/'h3_curves.png',dpi=180);fig.savefig(output/'h3_curves.svg');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for ax,dataset in zip(axes,['kong','sab23']):
        for mode in MODES[dataset]:
            label=mode[3:].upper();ax.plot(steps,[p['values'][dataset+'/'+label+'/aar_percent'] for p in history],'o-',label=label)
        ax.set_title(dataset);ax.set_xlabel('Diffusion optimizer step');ax.set_ylabel('CDR AAR (%)');ax.legend();ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(output/'all_cdr_curves.png',dpi=180);fig.savefig(output/'all_cdr_curves.svg');plt.close(fig)
