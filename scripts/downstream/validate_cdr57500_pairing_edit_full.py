"""Activate pllm/protenix_abtcr; use --run ABS --action prepare/check/driver.

Expand the frozen seven-setting edit diagnostic to all original500 heavies.
Reuse exact verified57500 legacy/corrected16-step baselines. Generate the other
five settings, retaining every failed candidate. Run CPU/CUDA checks first.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
BASE=ROOT/'output/downstream_generation/diffusion_cdr_step57500_pairing_free_eos_20261029'
CORRECTED=ROOT/'output/downstream_generation/cdr57500_pairing_relation_aligned_20261101'
DIAGNOSTIC=ROOT/'output/downstream_generation/cdr57500_pairing_debug_20261101_v3'
DATA=ROOT/'data/oas_previous_clean/splits/holdout_select_500_eval_OAS.csv'
SHARED=ROOT/'scripts/downstream/debug_cdr57500_pairing_edit.py'
POLICIES=('legacy','relation_only','probability','tail_mask','t2t_native','t2t_masktail','remask_masktail')
KEYS=('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean')
sys.path.insert(0,str(ROOT))


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def state(args,phase,**kw):
    write(args.run/'status.json',dict(phase=phase,updated=datetime.now(timezone.utc).isoformat(),**kw))


def shared():
    spec=importlib.util.spec_from_file_location('pairing500_shared',SHARED)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def prepare(args):
    args.run.mkdir(parents=True,exist_ok=True)
    assert not (args.run/'plan.json').exists(),'Use a new output directory'
    with DATA.open() as f:frame=list(csv.DictReader(f))
    assert len(frame)==500 and len({r['h_sequence'] for r in frame})==500
    examples=[]
    for r in frame:
        h,l=r['h_sequence'].replace('-',''),r['l_sequence'].replace('-','')
        assert 3<len(l)<135 and len(h)<167
        assert set(h+l)<=set('LAGVSERTIDPKQNFYMHWCXBUZO')
        examples.append(dict(receptor_key=hashlib.sha256((h+'\0'+l).encode()).hexdigest(),
            record=dict(chains=[h,l],chain_roles=['antibody_heavy','antibody_light'],task_type='antibody',source='pairing_benchmark500')))
    source_paths=[Path(__file__),SHARED,ROOT/'downstream/pairing_edit_diagnostics.py',
        ROOT/'downstream/diffusion_generation_inputs.py',ROOT/'downstream/edit_refinement.py',
        ROOT/'downstream/diffusion_edit_eval.py',ROOT/'scripts/downstream/explore_cdr57500_pairing_eos.py',
        ROOT/'scripts/downstream/explore_diffusion_pairing_eos.py',ROOT/'scripts/downstream/explore_diffusion_pairing.py',
        ROOT/'scripts/downstream/debug_pairing_sampler.py',ROOT/'scripts/downstream/summarize_pairing_sampler_debug.py',
        ROOT/'scripts/downstream/run_cdr57500_pairing_edit_full.sh',
        ROOT/'scripts/downstream/publish_cdr57500_pairing_edit_full.py']
    source_paths+=sorted((ROOT/'downstream/comp_chain/eval_scripts').rglob('*.py'))
    references={str(path):sha(path) for path in [BASE/'plan.json',CORRECTED/'plan.json',DIAGNOSTIC/'plan.json',DIAGNOSTIC/'verification.json']}
    jobs=[]
    for prefix in (0,3):
        for policy in ('legacy','relation_only','t2t_native','t2t_masktail','remask_masktail','probability','tail_mask'):
            source=((BASE if policy=='legacy' else CORRECTED)/f's16_p{prefix}_cfg0') if policy in ('legacy','relation_only') else None
            jobs.append(dict(name=f'p{prefix}_{policy}',prefix=prefix,policy=policy,
                source=str(source) if source else None,dependency=f'p{prefix}_relation_only' if policy.startswith('t2t') or policy.startswith('remask') else None))
    p=dict(schema='immune.pairing57500.full_edit.v1',checkpoint=str(BASE/'checkpoint'),
        checkpoint_sha256=read(BASE/'plan.json')['checkpoint_sha256'],step=57500,
        validation=dict(path=str(DATA),sha256=sha(DATA)),examples=examples,
        sources={str(path):sha(path) for path in source_paths},references=references,
        prefixes=[0,3],policies=list(POLICIES),matrix=jobs,steps=16,candidates=8,
        seed='42+8*original_benchmark_row+variant',total_evaluated_candidates=56000,new_generated_candidates=40000,
        controls=read(DIAGNOSTIC/'plan.json')['controls'],
        scope='All seven previously frozen methods on original500 benchmark heavies, both prefixes. No CFG, reference length or forced EOS. Test-set exploration, no method/threshold selection from test scores.',
        reuse='Copy only independently verified same-weight/same-seed57500 baselines, preserving exact predictions and score hashes. Same corrected draft feeds all three postprocessors.')
    write(args.run/'plan.json',p);state(args,'prepared',cells_total=14)


def plan(args):
    p=read(args.run/'plan.json')
    count=len(p['examples'])*p['candidates']
    assert p['total_evaluated_candidates']==len(p['matrix'])*count==56000
    assert p['new_generated_candidates']==sum(not j['source'] for j in p['matrix'])*count==40000
    for path,digest in {**p['sources'],**p['references']}.items():assert sha(path)==digest,'Source/reference changed: '+path
    assert sha(p['validation']['path'])==p['validation']['sha256']
    assert sha(Path(p['checkpoint'])/'model.safetensors')==p['checkpoint_sha256']
    return p


def check(args):
    p=plan(args)
    state(args,'checking',device=args.device,cells_total=14)
    # Reuse all real-model checks, now over every benchmark heavy/prefix.
    module=shared();module.check(args)
    path=args.run/f'{args.device}_checks.json';result=read(path)
    assert result['status']=='passed' and len(result['training_inference_feature_checks'])==1000
    result.update(cohort='all500 original benchmark heavies',plan_sha256=sha(args.run/'plan.json'))
    write(path,result)


def job(args,p):return next(j for j in p['matrix'] if j['name']==args.cell)


def imported(args):
    p=plan(args);j=job(args,p);source=Path(j['source']);folder=args.run/j['name']
    original=read(source/'identity.json');verified=read(source/'verification.json')
    assert original['model']['step']==57500 and original['model']['model_sha256']==p['checkpoint_sha256']
    assert original['cell']==dict(name=f"s16_p{j['prefix']}_cfg0",steps=16,prefix=j['prefix'],cfg=0.)
    assert verified['status']=='passed' and verified['candidates']==4000 and verified['predictions_sha256']==sha(source/'predictions.jsonl')
    source_plan=read(source.parent/'plan.json')
    assert original['plan_sha256']==sha(source.parent/'plan.json')
    assert source_plan['data_sha256']==p['validation']['sha256'] and source_plan['checkpoint_sha256']==p['checkpoint_sha256']
    if j['policy']=='relation_only':assert 'MASK every relation' in source_plan['relation_input']
    folder.mkdir(exist_ok=False)
    files=('predictions.jsonl','generated.csv','metrics.json','immunomatch_scores.json')
    for name in files:shutil.copy2(source/name,folder/name)
    write(folder/'identity.json',dict(model=original['model'],job=j,plan_sha256=sha(args.run/'plan.json')))
    write(folder/'generation_manifest.json',dict(status='complete',candidates=4000,source=str(source),
        source_files={name:sha(source/name) for name in files},source_verification_sha256=sha(source/'verification.json'),
        predictions_sha256=sha(folder/'predictions.jsonl'),plan_sha256=sha(args.run/'plan.json')))


def generate(args):
    p=plan(args);j=job(args,p);folder=args.run/j['name']
    if (folder/'generation_manifest.json').exists():return
    for device in ('cpu','cuda'):
        gate=read(args.run/f'{device}_checks.json')
        assert gate['status']=='passed' and gate['plan_sha256']==sha(args.run/'plan.json')
    module=shared();model,identity,bridge=module.load(args,p)
    from downstream.diffusion_edit_eval import sequence_vocabulary
    from downstream.diffusion_generation_inputs import hide_relation
    from downstream.pairing_edit_diagnostics import draft,postprocess
    parent=None
    if j['dependency']:
        source=args.run/j['dependency'];assert read(source/'verification.json')['status']=='passed'
        parent=[json.loads(s) for s in (source/'predictions.jsonl').read_text().splitlines()];assert len(parent)==4000
    folder.mkdir(exist_ok=True);rows=[]
    write(folder/'identity.json',dict(model=identity,job=j,plan_sha256=sha(args.run/'plan.json')))
    with sequence_vocabulary(model),(folder/'predictions.jsonl').open('x') as stream:
        for index,row in enumerate(p['examples']):
            h,l=row['record']['chains'];f,t,pos=bridge.eos.inputs(model,h,l[:j['prefix']]);f=hide_relation(model,f)
            for variant in range(8):
                result=(postprocess(model,f,t,pos,parent[index*8+variant]['raw'],mode=j['policy']) if parent is not None else
                    draft(model,f,t,pos,seed=42+8*index+variant,mode=j['policy'],steps=16))
                result['light_start']=int(pos[0])
                item=dict(row_index=index,variant_idx=variant,h_sequence=h,raw_l_sequence=l,
                    gen_l_sequence=result.get('sequence') or '',raw=result)
                stream.write(json.dumps(item)+'\n');rows.append({k:v for k,v in item.items() if k!='raw'})
            stream.flush();write(folder/'progress.json',dict(heavy_completed=index+1,candidates=len(rows),total_heavies=500))
            print(j['name'],index+1,'/500',flush=True)
    with (folder/'generated.csv').open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(folder/'generation_manifest.json',dict(status='complete',candidates=4000,
        predictions_sha256=sha(folder/'predictions.jsonl'),plan_sha256=sha(args.run/'plan.json'),
        parent_predictions_sha256=sha(args.run/j['dependency']/'predictions.jsonl') if parent is not None else None))


def score(args):
    p=plan(args);j=job(args,p);folder=args.run/j['name']
    assert read(folder/'generation_manifest.json')['status']=='complete'
    if (folder/'metrics.json').exists():return
    sys.path.insert(0,str(ROOT/'downstream/comp_chain/eval_scripts'))
    from scripts.downstream.debug_pairing_sampler import score as original_score
    os.chdir(folder);original_score(folder)


def verify_cell(args):
    p=plan(args);j=job(args,p);folder=args.run/j['name'];manifest=read(folder/'generation_manifest.json')
    identity=read(folder/'identity.json')
    assert identity['model']['step']==57500 and identity['model']['model_sha256']==p['checkpoint_sha256']
    assert identity['plan_sha256']==manifest['plan_sha256']==sha(args.run/'plan.json')
    assert manifest['predictions_sha256']==sha(folder/'predictions.jsonl')
    if j['source']:
        for name,digest in manifest['source_files'].items():assert sha(folder/name)==sha(Path(j['source'])/name)==digest
    records=[json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
    with (folder/'generated.csv').open() as stream:frame=list(csv.DictReader(stream))
    parent=[json.loads(s) for s in (args.run/j['dependency']/'predictions.jsonl').read_text().splitlines()] if j['dependency'] else None
    vocabulary=read(Path(p['checkpoint'])/'vocabulary.json');token_id={v:i for i,v in enumerate(vocabulary)}
    mask,eos=token_id['<mask>'],token_id['<eos>'];groups=defaultdict(list)
    assert len(records)==len(frame)==4000
    for index,(r,c) in enumerate(zip(records,frame)):
        h,l=p['examples'][index//8]['record']['chains']
        assert (r['row_index'],r['variant_idx'])==(index//8,index%8)
        assert (r['h_sequence'],r['raw_l_sequence'],r['gen_l_sequence'])==(h,l,c['gen_l_sequence'])
        assert c['h_sequence']==h and c['raw_l_sequence']==l
        raw=r['raw'];tokens=raw['raw_light_token_ids'];assert len(tokens)==135 and mask not in tokens
        assert tokens[:j['prefix']]==[token_id[a] for a in l[:j['prefix']]]
        assert raw['conditions_unchanged'] and raw['length_condition']=='none' and raw['cfg_scale']==0
        expected=''.join(vocabulary[t] for t in tokens[:tokens.index(eos)]) if eos in tokens and tokens.index(eos)>0 else ''
        assert r['gen_l_sequence']==expected
        if parent is not None:
            initial=parent[index]['raw']['raw_light_token_ids'];refinement=raw['refinement']
            if refinement.get('skipped'):
                assert tokens==initial
            else:
                assert raw['draft_tokens']==initial
                end=initial.index(eos);assert len(r['gen_l_sequence'])==len(parent[index]['gen_l_sequence'])
                replay=initial.copy()
                for step in refinement['trace']:
                    for position,old,new in zip(step['positions'],step['before'],step['after']):
                        offset=position-raw['light_start'];assert j['prefix']<=offset<end and replay[offset]==old
                        replay[offset]=new
                assert replay==tokens and tokens[end:]==initial[end:]
        elif j['policy'] in ('probability','tail_mask'):
            replay=[mask]*135;replay[:j['prefix']]=tokens[:j['prefix']]
            for step in raw['trace']:
                assert replay.count(mask)==step['pending_before']
                for position,token in zip(step['positions'],step['tokens']):
                    offset=position-raw['light_start'];assert j['prefix']<=offset<135 and replay[offset]==mask;replay[offset]=token
                assert replay.count(mask)==step['pending_after']
            assert replay==tokens
        groups[h].append(r['gen_l_sequence'])
    metrics=read(folder/'metrics.json');scores=read(folder/'immunomatch_scores.json')['gen_l_sequence'];details=metrics['detailed_results']
    assert len(scores)==len(details)==metrics['total_pairs']==4000 and all(0<=v<=1 for v in scores)
    assert [d['gen_length'] for d in details]==[len(r['gen_l_sequence']) for r in records]
    helper=ROOT/'scripts/downstream/summarize_pairing_sampler_debug.py'
    spec=importlib.util.spec_from_file_location('full_pairing_independent',helper);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    values=[sum(scores)/4000,sum(bool(d['gen_valid']) for d in details)/4000,
        sum(bool(d['chain_match']) for d in details)/4000,sum(module.independent_diversity(g) for g in groups.values())/len(groups)]
    for key,value in zip(KEYS,values):assert abs(value-metrics[key])<1e-10,(j['name'],key)
    write(folder/'verification.json',dict(status='passed',candidates=4000,job=j,plan_sha256=sha(args.run/'plan.json'),
        predictions_sha256=sha(folder/'predictions.jsonl'),metrics_sha256=sha(folder/'metrics.json'),scores_sha256=sha(folder/'immunomatch_scores.json'),
        checks='Native membership/EOS/prefix, shared draft and full edit/draft trace replay, copied baseline hashes, saved scorer aggregation and independent diversity.'))


def summarize(args):
    import numpy as np
    p=plan(args);results=[];hashes={}
    for prefix in p['prefixes']:
        base=np.asarray(read(args.run/f'p{prefix}_relation_only/immunomatch_scores.json')['gen_l_sequence'])
        old=np.asarray(read(args.run/f'p{prefix}_legacy/immunomatch_scores.json')['gen_l_sequence'])
        for policy in p['policies']:
            folder=args.run/f'p{prefix}_{policy}';v=read(folder/'verification.json');assert v['status']=='passed'
            for name,key in [('predictions.jsonl','predictions_sha256'),('metrics.json','metrics_sha256'),('immunomatch_scores.json','scores_sha256')]:assert sha(folder/name)==v[key]
            m=read(folder/'metrics.json');scores=np.asarray(read(folder/'immunomatch_scores.json')['gen_l_sequence'])
            delta=(scores-base).reshape(500,8).mean(1);rng=np.random.default_rng(20261101)
            boot=delta[rng.integers(0,500,size=(10000,500))].mean(1)
            results.append(dict(prefix=prefix,policy=policy,**{k:m[k] for k in KEYS},delta_im=float(delta.mean()),
                paired_heavy_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),delta_im_vs_unfixed_legacy=float((scores-old).mean())))
            hashes[folder.name]=sha(folder/'verification.json')
    write(args.run/'summary.json',dict(status='complete',plan_sha256=sha(args.run/'plan.json'),results=results,
        candidates=56000,generated_candidates=40000,reused_candidates=16000,
        scope=p['scope']+' Intervals describe500-heavy variation under a fixed seed allocation; multiple comparisons exploratory.'))
    write(args.run/'verification.json',dict(status='passed',plan_sha256=sha(args.run/'plan.json'),
        summary_sha256=sha(args.run/'summary.json'),cells=hashes,candidates=56000))


def ready(args,j):
    if j['source']:return (Path(j['source'])/'verification.json').exists()
    return not j['dependency'] or (args.run/j['dependency']/'verification.json').exists()


def driver(args):
    p=plan(args)
    for device in ('cpu','cuda'):assert read(args.run/f'{device}_checks.json')['status']=='passed'
    with (args.run/'driver.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            remaining=[j for j in p['matrix'] if not (args.run/j['name']/'verification.json').exists()]
            if not remaining:break
            candidates=[j for j in remaining if ready(args,j)]
            if not candidates:
                assert read(CORRECTED/'status.json')['phase']!='failed','Corrected baseline upstream failed'
                state(args,'waiting_for_verified_baseline',cells_completed=14-len(remaining),cells_total=14)
                time.sleep(10);continue
            j=candidates[0]
            actions=('imported','verify_cell') if j['source'] else ('generate','score','verify_cell')
            for action in actions:
                state(args,action,cell=j['name'],cells_completed=14-len(remaining),cells_total=14)
                with (args.run/f"{j['name']}_{action}.log").open('a') as stream:
                    subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--run',str(args.run),
                        '--action',action,'--cell',j['name']],stdout=stream,stderr=subprocess.STDOUT,check=True)
        summarize(args)
        subprocess.run([sys.executable,'-B',str(ROOT/'scripts/downstream/publish_cdr57500_pairing_edit_full.py'),'--run',str(args.run)],check=True)
        state(args,'complete',cells_completed=14,cells_total=14,candidates=56000,new_generated_candidates=40000)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--action',choices=('prepare','check','driver','generate','score','verify_cell','imported','summarize'),required=True)
    parser.add_argument('--cell');parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('Absolute output path required')
    try:globals()[args.action](args)
    except Exception as exc:
        if args.run.exists():state(args,'failed',action=args.action,cell=args.cell,error=repr(exc))
        raise


if __name__=='__main__':main()
