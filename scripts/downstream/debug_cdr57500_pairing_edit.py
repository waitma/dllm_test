"""Debug checkpoint57500 free-EOS pairing using frozen internal OAS validation.

Activate pllm/protenix_abtcr; use --run ABS --action prepare/check/run/score/verify.
Run check on CPU and CUDA before run. The shell entrypoint runs all stages in
a local tmux. No training, CFG, test-set tuning, or historical output rewriting.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
BASE = ROOT/'output/downstream_generation/diffusion_cdr_step57500_pairing_free_eos_20261029'
TRAIN = ROOT/'output/diffusion_bert287000_cdr_4gpu_wandbfix_20261026/launch/plan.json'
POLICIES = ('legacy', 'relation_only', 'probability', 'tail_mask', 't2t_native', 't2t_masktail', 'remask_masktail')
sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def state(args, phase, **extra):
    write(args.run/'status.json', dict(phase=phase, updated=datetime.now(timezone.utc).isoformat(), **extra))


def prepare(args):
    args.run.mkdir(exist_ok=True, parents=True)
    assert not (args.run/'plan.json').exists(), 'Use a new output directory'
    train = read(TRAIN)
    assert sha(train['data_index']) == train['data_index_sha256']
    reference = read(train['data_index'])['files']['token_valid']
    assert sha(reference['path']) == reference['sha256']
    samples = [json.loads(s) for s in Path(reference['path']).read_text().splitlines()]
    assert len(samples) == reference['records']
    with (ROOT/'data/oas_previous_clean/splits/holdout_select_500_eval_OAS.csv').open() as f:
        test = list(csv.DictReader(f))
    test_h = {r['h_sequence'].replace('-', '') for r in test}
    seen = set(); examples = []
    eligible = [r for r in samples if r['source_group'] == 'oas'
        and r['record']['chain_roles'] == ['antibody_heavy', 'antibody_light']
        and all(set(c) <= set('ACDEFGHIKLMNPQRSTVWY') for c in r['record']['chains'])
        and len(r['record']['chains'][0]) < 167 and len(r['record']['chains'][1]) < 135
        and r['record']['chains'][0] not in test_h]
    eligible.sort(key=lambda r: hashlib.sha256(('pairing57500-debug-v1:'+r['receptor_key']).encode()).hexdigest())
    for r in eligible:
        h = r['record']['chains'][0]
        group = r['record']['metadata'].get('ab_cluster_key', r['receptor_key'])
        if h in seen or group in seen:
            continue
        seen.update([h, group]); examples.append(r)
        if len(examples) == 32:
            break
    assert len(examples) == 32
    sources = [Path(__file__), ROOT/'downstream/pairing_edit_diagnostics.py',
        ROOT/'downstream/edit_refinement.py', ROOT/'downstream/diffusion_edit_eval.py',
        ROOT/'downstream/diffusion_generation_inputs.py',
        ROOT/'scripts/downstream/explore_cdr57500_pairing_eos.py',
        ROOT/'scripts/downstream/explore_diffusion_pairing_eos.py',
        ROOT/'scripts/downstream/explore_diffusion_pairing.py',
        ROOT/'scripts/downstream/debug_pairing_sampler.py',
        ROOT/'scripts/downstream/summarize_pairing_sampler_debug.py',
        ROOT/'scripts/downstream/run_cdr57500_pairing_debug.sh']
    sources += sorted((ROOT/'downstream/comp_chain/eval_scripts').rglob('*.py'))
    p = dict(schema='immune.pairing57500.debug.v1', created=datetime.now(timezone.utc).isoformat(),
        checkpoint=str(BASE/'checkpoint'), checkpoint_sha256=read(BASE/'plan.json')['checkpoint_sha256'],
        validation=reference, training_plan_sha256=sha(TRAIN), examples=examples,
        sources={str(s):sha(s) for s in sources}, prefixes=[0,3], steps=16, candidates=8,
        seed='42+8*validation_order+variant', policies=list(POLICIES),
        protocol='CFG0; native167/135; no reference length/forced EOS; failed drafts retained',
        controls=dict(legacy='original visible <unknown> relation; diagnostic historical control only',
            relation_only='only hide relation as actual training corruption; same original Gumbel schedule',
            probability='hidden relation; same Gumbel proposal, rank by unperturbed sampled-token probability',
            tail_mask='same RNG/ranking/schedule; reset input slots after first committed generated EOS to MASK',
            t2t='same legacy drafts; p>.2, gain>log2, up to10% AA/round, at most4 forwards; EOS/prefix fixed',
            remask='same legacy drafts, tail reset; remask10% least-confident AA,2 rounds/4 forwards; EOS/prefix fixed'),
        selection='Seven settings frozen after a feature-parity gate found visible <unknown> vs training MASK, before quality inference; no best-setting selection or formal benchmark claim',
        limitations='32 internal validation heavies, previously available to training validation; exclude exact benchmark heavies. Not independent new test performance.')
    write(args.run/'plan.json',p);state(args,'prepared')


def plan(args):
    p=read(args.run/'plan.json')
    for path,digest in p['sources'].items():
        assert sha(path)==digest, 'Source changed: '+path
    assert sha(Path(p['checkpoint'])/'model.safetensors')==p['checkpoint_sha256']
    assert sha(p['validation']['path'])==p['validation']['sha256']
    return p


def load(args, p):
    import torch
    torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location('cdr57500_debug_bridge', ROOT/'scripts/downstream/explore_cdr57500_pairing_eos.py')
    bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
    model,identity,_=bridge.load(read(BASE/'plan.json'),args.device)
    assert identity['step']==57500 and identity['model_sha256']==p['checkpoint_sha256']
    return model,identity,bridge


def move(model, features):
    return {k:v.to(next(model.parameters()).device).clone() for k,v in features.items()}


def check(args):
    import torch
    p=plan(args);model,identity,bridge=load(args,p)
    from downstream.diffusion_edit_eval import sequence_vocabulary
    from downstream.pairing_edit_diagnostics import draft,postprocess,tail_mask
    from downstream.diffusion_generation_inputs import hide_relation
    from scripts.research.diffusion_continuation_objective import DiffusionEditCollator,corrupt
    from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
    gates=[];parity=[]
    with sequence_vocabulary(model),torch.inference_mode():
        for row in p['examples']:
            h,l=row['record']['chains']
            batch=DiffusionEditCollator(model.config)([row['record']])
            corrupted=corrupt(batch,model.tokenizer,torch.Generator().manual_seed(991),model.recipe,
                mode='first_to_second',ratio=1.,edit=False,mask_scope='chain',paired=False)
            expected=model.feature_args(corrupted)
            for prefix in (0,3):
                f,t,pos=bridge.eos.inputs(model,h,l[:prefix])
                expect={k:v.clone() for k,v in expected.items()}
                expect['input_ids'][0,pos[:prefix]]=torch.tensor(model.tokenizer.encode_residues(l[:prefix]),dtype=torch.long)
                mismatch=f['input_ids'].ne(expect['input_ids'])
                assert int(mismatch.sum())==1
                assert f['input_ids'][mismatch].item()==model.tokenizer.special_id('<unknown>')
                assert expect['input_ids'][mismatch].item()==model.tokenizer.mask_token_id
                f=hide_relation(model,f)
                # target_slot_mask is an output vocabulary gate, not a hidden-state input.
                differing=[k for k in f if not torch.equal(f[k],expect[k])]
                assert set(differing)<= {'target_slot_mask'}, differing
                assert not f['input_ids'][t].eq(model.tokenizer.eos_token_id).any()
                assert not (f['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy'])&t).any()
                gates.append(dict(key=row['receptor_key'],prefix=prefix,feature_differences_after_fix=differing,
                    original_relation_mismatch_positions=mismatch[0].nonzero().flatten().tolist()))
        for prefix in (0,3):
            with (BASE/f's16_p{prefix}_cfg0/predictions.jsonl').open() as f:
                historical=json.loads(next(f))
            h,l=historical['h_sequence'],historical['raw_l_sequence']
            f,t,pos=bridge.eos.inputs(model,h,l[:prefix])
            old=bridge.eos.decode(model,f,t,pos,seed=42,steps=16)
            now=draft(model,f,t,pos,seed=42)
            assert now['raw_light_token_ids']==old['raw_light_token_ids']
            if args.device.startswith('cuda'):
                assert now['raw_light_token_ids']==historical['raw']['raw_light_token_ids'], 'Historical CUDA sample mismatch'
            assert now==draft(model,f,t,pos,seed=42)
            aligned=hide_relation(model,f)
            corrected=draft(model,aligned,t,pos,seed=42)
            for policy in p['policies'][1:]:
                result=(corrected if policy=='relation_only' else
                        draft(model,aligned,t,pos,seed=42,mode=policy) if policy in ('probability','tail_mask') else
                        postprocess(model,aligned,t,pos,corrected,mode=policy))
                assert result['raw_light_token_ids'][:prefix]==model.tokenizer.encode_residues(l[:prefix])
                assert result['conditions_unchanged']
            parity.append(dict(prefix=prefix,legacy_exact=True,historical_cuda_exact=args.device.startswith('cuda')))
        # Check that changing only post-EOS garbage has no effect on isolated queries.
        ids=torch.tensor([[4,5,2,6,7,8]])
        changed=ids.clone();changed[0,3:]=9
        assert torch.equal(tail_mask(ids,torch.arange(6),2,3),tail_mask(changed,torch.arange(6),2,3))
        # Numeric and target-slot gate parity on real inputs (all allowed symbols).
        row=p['examples'][0];h,l=row['record']['chains'];f,t,pos=bridge.eos.inputs(model,h,l[:3]);f=move(model,hide_relation(model,f))
        full={**f,'target_slot_mask':f['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy'])|f['target_slot_mask']}
        a=model.denoise(**f)[0];b=model.denoise(**full)[0]
        legal=model.allowed_target.nonzero().flatten()
        assert torch.equal(a[:,:,legal],b[:,:,legal])
        numeric={'target_slot_gate_logit_exact':True}
        if args.device.startswith('cuda'):
            with torch.autocast('cuda',dtype=torch.bfloat16):bf=model.denoise(**f)[0]
            fp=a[0,pos][:,legal].float().softmax(-1);bp=bf[0,pos][:,legal].float().softmax(-1)
            numeric.update(bf16_fp32_mean_abs_probability_difference=float((fp-bp).abs().mean()),
                bf16_fp32_argmax_agreement=float(fp.argmax(-1).eq(bp.argmax(-1)).float().mean()))
    write(args.run/f'{args.device.split(":")[0]}_checks.json',dict(status='passed',identity=identity,
        training_inference_feature_checks=gates,parity=parity,numeric=numeric,
        tail_isolation_invariant=True,post_edit_preserves_eos_and_conditions=True))
    print('CHECK PASSED',args.device,flush=True)


@__import__('torch').inference_mode()
def probes(args,model,p):
    """Measure actual trained random-replacement repair and clean-token damage."""
    import torch
    from scripts.research.diffusion_continuation_objective import DiffusionEditCollator,corrupt
    from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
    rows=[]
    for index,row in enumerate(p['examples']):
        batch=DiffusionEditCollator(model.config)([row['record']])
        for edit in (False,True):
            for rate in (.15,.5):
                noised=corrupt(batch,model.tokenizer,torch.Generator().manual_seed(44001+index),model.recipe,
                    mode='first_to_second',ratio=rate,edit=edit,paired=False,mask_scope='chain')
                f=move(model,model.feature_args(noised));truth=batch['input_ids'].to(args.device)
                precision=torch.autocast('cuda',dtype=torch.bfloat16) if args.device.startswith('cuda') else nullcontext()
                with precision:logits=model.denoise(**f)[0]
                pred=logits.argmax(-1)
                target=(batch['residue_mask']&batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light'])).to(args.device)
                selected=noised['noise_kind'].to(args.device).eq(2 if edit else 1)&target
                kept=noised['noise_kind'].to(args.device).eq(3)&target
                rows.append(dict(key=row['receptor_key'],edit=edit,rate=rate,changed_count=int(selected.sum()),
                    recovered=int((pred.eq(truth)&selected).sum()),kept_count=int(kept.sum()),
                    kept_damaged=int((pred.ne(truth)&kept).sum())))
    groups=[]
    for edit in (False,True):
        for rate in (.15,.5):
            subset=[r for r in rows if (r['edit'],r['rate'])==(edit,rate)]
            sums={k:sum(r[k] for r in subset) for k in ('changed_count','recovered','kept_count','kept_damaged')}
            groups.append(dict(edit=edit,rate=rate,**sums,recovery_rate=sums['recovered']/sums['changed_count'],
                keep_damage_rate=sums['kept_damaged']/sums['kept_count'] if sums['kept_count'] else None))
    write(args.run/'training_noise_probes.json',dict(status='complete',groups=groups,rows=rows,
        scope='Actual native training corruption; random substitution repair does not establish own-draft correction or ImmunoMatch improvement.'))


def run(args):
    p=plan(args)
    for device in ('cpu','cuda'):
        gate=read(args.run/f'{device}_checks.json')
        assert gate['status']=='passed' and gate['identity']['model_sha256']==p['checkpoint_sha256']
    model,identity,bridge=load(args,p)
    from downstream.diffusion_edit_eval import sequence_vocabulary
    from downstream.pairing_edit_diagnostics import draft,postprocess
    from downstream.diffusion_generation_inputs import hide_relation
    assert not (args.run/'generation_manifest.json').exists()
    folders={};handles={};records=defaultdict(list)
    try:
        for prefix in p['prefixes']:
            for policy in p['policies']:
                key=f'p{prefix}_{policy}';folder=args.run/key;folder.mkdir(exist_ok=False)
                folders[key]=folder;handles[key]=(folder/'predictions.jsonl').open('x')
        with sequence_vocabulary(model):
            probes(args,model,p)
            for index,row in enumerate(p['examples']):
                h,l=row['record']['chains']
                for prefix in p['prefixes']:
                    f,t,pos=bridge.eos.inputs(model,h,l[:prefix])
                    aligned=hide_relation(model,f)
                    for variant in range(p['candidates']):
                        seed=42+8*index+variant
                        baseline=draft(model,aligned,t,pos,seed=seed)
                        for policy in p['policies']:
                            result=(draft(model,f,t,pos,seed=seed) if policy=='legacy' else baseline if policy=='relation_only' else
                                draft(model,aligned,t,pos,seed=seed,mode=policy) if policy in ('probability','tail_mask') else
                                postprocess(model,aligned,t,pos,baseline,mode=policy))
                            item=dict(row_index=index,variant_idx=variant,key=row['receptor_key'],
                                h_sequence=h,raw_l_sequence=l,gen_l_sequence=result.get('sequence') or '',raw=result)
                            key=f'p{prefix}_{policy}';handles[key].write(json.dumps(item)+'\n')
                            records[key].append({k:v for k,v in item.items() if k!='raw'})
                for handle in handles.values():handle.flush()
                state(args,'generating',heavies_completed=index+1,heavies_total=len(p['examples']))
                print('GENERATED',index+1,'/',len(p['examples']),flush=True)
        for key,folder in folders.items():
            with (folder/'generated.csv').open('x') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[key][0]));writer.writeheader();writer.writerows(records[key])
        write(args.run/'generation_manifest.json',dict(status='complete',identity=identity,plan_sha256=sha(args.run/'plan.json'),
            cells={key:dict(candidates=len(records[key]),predictions_sha256=sha(folder/'predictions.jsonl')) for key,folder in folders.items()}))
        state(args,'generated')
    finally:
        for handle in handles.values():handle.close()


def score(args):
    p=plan(args);assert read(args.run/'generation_manifest.json')['status']=='complete'
    sys.path.insert(0,str(ROOT/'downstream/comp_chain/eval_scripts'))
    from scripts.downstream.debug_pairing_sampler import score as existing_score
    for prefix in p['prefixes']:
        for policy in p['policies']:
            folder=args.run/f'p{prefix}_{policy}'
            if (folder/'metrics.json').exists():continue
            state(args,'scoring',cell=folder.name);os.chdir(folder);existing_score(folder)
    state(args,'scored')


def verify(args):
    import numpy as np
    from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
    p=plan(args);manifest=read(args.run/'generation_manifest.json')
    assert manifest['plan_sha256']==sha(args.run/'plan.json')
    results=[];hashes={};baseline_scores={};baselines={}
    for prefix in p['prefixes']:
        baselines[prefix]=[json.loads(s) for s in (args.run/f'p{prefix}_relation_only/predictions.jsonl').read_text().splitlines()]
        baseline_scores[prefix]=np.asarray(read(args.run/f'p{prefix}_relation_only/immunomatch_scores.json')['gen_l_sequence'])
        unfixed=np.asarray(read(args.run/f'p{prefix}_legacy/immunomatch_scores.json')['gen_l_sequence'])
        for policy in p['policies']:
            key=f'p{prefix}_{policy}';folder=args.run/key
            assert sha(folder/'predictions.jsonl')==manifest['cells'][key]['predictions_sha256']
            rows=[json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
            with (folder/'generated.csv').open() as f:csv_rows=list(csv.DictReader(f))
            assert len(rows)==len(csv_rows)==256
            groups=defaultdict(list)
            for i,(r,c,b) in enumerate(zip(rows,csv_rows,baselines[prefix])):
                assert (r['row_index'],r['variant_idx'])==(i//8,i%8)
                assert r['key']==p['examples'][i//8]['receptor_key']
                assert r['h_sequence']==p['examples'][i//8]['record']['chains'][0]
                assert r['raw_l_sequence']==p['examples'][i//8]['record']['chains'][1]
                assert r['gen_l_sequence']==c['gen_l_sequence']
                assert r['raw']['conditions_unchanged'] and r['raw']['length_condition']=='none' and r['raw']['cfg_scale']==0
                if r['gen_l_sequence']:assert r['gen_l_sequence'][:prefix]==r['raw_l_sequence'][:prefix]
                if policy in ('t2t_native','t2t_masktail','remask_masktail') and b['raw']['status']=='ok':
                    assert r['raw']['draft_tokens']==b['raw']['raw_light_token_ids']
                    assert len(r['gen_l_sequence'])==len(b['gen_l_sequence'])
                    raw=b['raw']['raw_light_token_ids'].copy();end=r['raw']['eos_offset']
                    # Replay full-layout edit positions back into the light canvas.
                    committed=sorted(pos for step in b['raw']['trace'] for pos in step['positions'])
                    assert len(committed)==135-prefix and committed==list(range(committed[0],committed[0]+135-prefix))
                    light_start=committed[0]-prefix
                    for step in r['raw']['refinement']['trace']:
                        for pos,old,new in zip(step['positions'],step['before'],step['after']):
                            offset=pos-light_start
                            assert prefix<=offset<end and raw[offset]==old
                            raw[offset]=new
                    assert raw==r['raw']['raw_light_token_ids']
                    assert r['raw']['raw_light_token_ids'][end:]==raw[end:]
                    assert r['raw']['raw_light_token_ids'][:prefix]==raw[:prefix]
                groups[r['h_sequence']].append(r['gen_l_sequence'])
            metrics=read(folder/'metrics.json');values=np.asarray(read(folder/'immunomatch_scores.json')['gen_l_sequence'])
            assert len(values)==metrics['total_pairs']==256
            assert np.isfinite(values).all() and ((values>=0)&(values<=1)).all()
            details=metrics['detailed_results']
            assert abs(values.mean()-metrics['gen_immunomatch_mean'])<1e-10
            assert abs(sum(bool(d['gen_valid']) for d in details)/256-metrics['gen_valid_rate'])<1e-10
            assert abs(sum(bool(d['chain_match']) for d in details)/256-metrics['overall_chain_match_rate'])<1e-10
            assert abs(sum(independent_diversity(g) for g in groups.values())/len(groups)-metrics['diversity_mean'])<1e-10
            delta=(values-baseline_scores[prefix]).reshape(32,8).mean(1)
            rng=np.random.default_rng(20261101)
            boot=delta[rng.integers(0,32,size=(10000,32))].mean(1)
            info=dict(prefix=prefix,policy=policy,**{k:metrics[k] for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean')},
                delta_im=float(delta.mean()),paired_heavy_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),
                delta_im_vs_unfixed_legacy=float((values-unfixed).mean()),
                sequence_changed=sum(r['gen_l_sequence']!=b['gen_l_sequence'] for r,b in zip(rows,baselines[prefix])),
                statuses=dict(Counter(r['raw']['status'] for r in rows)),
                post_edits=sum(r['raw'].get('refinement',{}).get('edits',0) for r in rows))
            results.append(info);hashes[key]=dict(predictions=sha(folder/'predictions.jsonl'),metrics=sha(folder/'metrics.json'),scores=sha(folder/'immunomatch_scores.json'))
    write(args.run/'summary.json',dict(status='complete',results=results,training_noise=read(args.run/'training_noise_probes.json')['groups'],
        limitations=p['limitations']+' Intervals measure heavy-chain variation for one fixed seed allocation; multiple comparisons exploratory.'))
    write(args.run/'verification.json',dict(status='passed',plan_sha256=sha(args.run/'plan.json'),
        summary_sha256=sha(args.run/'summary.json'),hashes=hashes,checks='Candidate membership, shared drafts, EOS/prefix preservation, saved scorer aggregation and independent diversity; neural scores not recomputed by verifier.'))
    state(args,'complete',cells=14,candidates=3584)
    print(json.dumps(results,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--action',choices=('prepare','check','run','score','verify'),required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('Absolute output path required')
    try:globals()[args.action](args)
    except Exception as exc:
        if args.run.exists():state(args,'failed',action=args.action,error=repr(exc))
        raise


if __name__=='__main__':main()
