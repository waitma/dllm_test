"""Explore edit training/inference alignment on internal validation, not tests.

Activate pllm; python THIS_FILE --run /absolute/new_output --action check|run|verify.
Run check before run. Fixed OAS validation is split by receptor key into equal
calibration/confirmation halves before inference; no training or test tuning.
All tasks use known residue spans and immutable true EOS, with canonical20AA.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
BASE = ROOT / 'output/downstream_generation/diffusion_cdr_v7_75m_best32500_20261028'
TRAIN_PLAN = ROOT / 'output/diffusion_bert287000_cdr_4gpu_wandbfix_20261026/launch/plan.json'
sys.path.insert(0, str(ROOT))
from downstream.edit_refinement import RefineConfig

POLICIES = dict(
    baseline=None,
    post_p50=RefineConfig(),
    post_p20=RefineConfig(threshold=.2),
    post_margin_cap=RefineConfig(threshold=.2, log_odds=math.log(2), fraction=.1),
    post_sequential=RefineConfig(threshold=.2, log_odds=math.log(2), per_round=1),
    remask_control=RefineConfig(remask=True, fraction=.1, rounds=2),
    joint_m2t=None,
    joint_edit=None)
TASKS = ('H3', 'H123', 'light')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(2**20), b''):
            h.update(data)
    return h.hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def precision(device):
    import torch
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.startswith('cuda') else nullcontext()


def load(args):
    import torch
    torch.set_num_threads(4)
    spec = importlib.util.spec_from_file_location('_edit_alignment_bound', BASE / 'bound_diffusion_eval.py')
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    model, identity = bridge.load(BASE / 'checkpoint', args.device)
    from scripts.research.bert_mlm_eval import read_samples
    from scripts.research.diffusion_cdr_tasks import cdr_spans
    train = json.loads(TRAIN_PLAN.read_text())
    assert sha(train['data_index']) == train['data_index_sha256']
    index = json.loads(Path(train['data_index']).read_text())
    samples = read_samples(index['files']['token_valid'])
    amino = set('ACDEFGHIKLMNPQRSTVWY')
    selected = [r for r in samples if r['source_group'] == 'oas'
                and len(cdr_spans(r['record'])) == 6
                and tuple(r['record']['chain_roles']) == ('antibody_heavy', 'antibody_light')
                and all(set(s) <= amino for s in r['record']['chains'])]
    selected.sort(key=lambda r: hashlib.sha256(('edit-alignment-v1:' + r['receptor_key']).encode()).hexdigest())
    assert len(selected) >= 64 and len({r['receptor_key'] for r in selected}) == len(selected)
    # Grouping avoids putting an identical OAS cluster pair in both halves.
    cluster_sets = []
    for split in (selected[:len(selected)//2], selected[len(selected)//2:]):
        cluster_sets.append({r['record']['metadata']['ab_cluster_key'] for r in split})
    assert not cluster_sets[0].intersection(cluster_sets[1])
    sources = [Path(__file__), ROOT / 'downstream/edit_refinement.py',
               ROOT / 'downstream/editable_sampling.py', BASE / 'bound_diffusion_eval.py']
    plan = dict(schema='immune.edit_alignment.validation.v1', model=identity,
        parent=str(train['parent_checkpoint']), parent_sha=train['parent_model_sha256'],
        validation=index['files']['token_valid'], training_plan_sha=sha(TRAIN_PLAN),
        source_sha={str(p): sha(p) for p in sources},
        sample_order=[r['receptor_key'] for r in selected], calibration_count=len(selected)//2,
        confirmation_count=len(selected)-len(selected)//2, cluster_pairs_disjoint=True,
        tasks=list(TASKS), policies={k: asdict(v) if v else None for k,v in POLICIES.items()},
        drafting='greedy linear confidence, H3/H123=1 forward, light=16; 20AA',
        joint='M2T threshold=.5 with or without greedy T2T threshold=0; post<=4',
        selection='per-task largest calibration sequence-macro AAR, ties fewer mean forwards; baseline eligible',
        perturbations=['clean', 'uniform15', 'uniform50', 'mixed15_mask25', 'own_draft'],
        seed=20261028, mask_id=model.tokenizer.mask_token_id, allowed_ids=model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),
        eos='given length, EOS immutable and excluded from target/vocabulary',
        scope='internal validation diagnostics; checkpoint previously selected on this validation; '
              'confirmation tests sampler selection only, not a new external/generalization benchmark')
    args.run.mkdir(parents=True, exist_ok=True)
    if (args.run / 'plan.json').exists():
        assert json.loads((args.run / 'plan.json').read_text()) == plan, 'Plan changed; use a new run'
    else:
        write(args.run / 'plan.json', plan)
    return model, bridge, train, samples, selected, plan


def inputs(model, rows, task, device):
    from scripts.research.diffusion_continuation_objective import DiffusionEditCollator
    from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
    import torch
    batch = DiffusionEditCollator(model.config)([r['record'] for r in rows])
    truth = batch['input_ids'].clone()
    if task == 'H3':
        target = batch['cdr_ids'].eq(3)
    elif task == 'H123':
        target = batch['cdr_ids'].ge(1) & batch['cdr_ids'].le(3)
    else:
        target = batch['residue_mask'] & batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light'])
    assert target.any(1).all() and not (target & batch['terminal_mask']).any()
    features = {k: v.clone().to(device) for k,v in model.feature_args(batch).items()}
    relation = batch['relation_mask'].to(device)
    features['input_ids'].masked_fill_(relation, model.tokenizer.mask_token_id)
    heavy = (batch['residue_mask'] & batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy'])).to(device)
    return features, target.to(device), truth.to(device), heavy


def planted(model, features, truth, target, keys, fraction, masked_fraction=0.):
    import torch
    result = truth.clone()
    # Copy immutable hidden relation and every non-target condition exactly.
    result[~target] = features['input_ids'][~target]
    allowed = model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')
    lookup = {token: offset for offset,token in enumerate(allowed)}
    for row,key in enumerate(keys):
        rng = torch.Generator().manual_seed(int(key[:8],16) + 20261028)
        positions = target[row].nonzero().flatten().cpu()
        order = positions[torch.randperm(len(positions), generator=rng)]
        nwrong = round(len(positions) * fraction)
        nmask = round(len(positions) * masked_fraction)
        for pos in order[:nwrong].tolist():
            old = lookup[int(truth[row,pos])]
            new = int(torch.randint(len(allowed)-1, (), generator=rng))
            new += new >= old
            result[row,pos] = allowed[new]
        result[row,order[nwrong:nwrong+nmask].to(result.device)] = model.tokenizer.mask_token_id
    return result


def draft(model, features, target, steps):
    import torch
    from downstream.edit_refinement import probabilities
    ids = features['input_ids'].masked_fill(target, model.tokenizer.mask_token_id)
    allowed = torch.tensor(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),device=ids.device)
    length = target.sum(1)
    for step in range(steps):
        proposal, confidence, _, _ = probabilities(model, features, ids, allowed)
        pending = target & ids.eq(model.tokenizer.mask_token_id)
        for row in range(len(ids)):
            remaining = int(length[row]) * (steps-step-1)//steps
            count = int(pending[row].sum()) - remaining
            if count > 0:
                pos = confidence[row].masked_fill(~pending[row], -torch.inf).topk(count).indices
                ids[row,pos] = proposal[row,pos]
    assert not ids[target].eq(model.tokenizer.mask_token_id).any()
    assert torch.equal(ids[~target],features['input_ids'][~target])
    return ids


def key_fields(row, task, split):
    return dict(key=row['receptor_key'], task=task, split=split)


def outcome(row, task, split, policy, before, after, gold, positions, calls, trace):
    return dict(**key_fields(row,task,split), policy=policy,
        before=before.tolist(), after=after.tolist(), truth=gold.tolist(),
        target_positions=positions.tolist(),forward_calls=calls, trace=trace)


def diagnostic(stream, model, name, features, noisy, target, truth, rows, task, splits, noise):
    import torch
    from downstream.edit_refinement import probabilities
    allowed = torch.tensor(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),device=noisy.device)
    proposal, confidence, current, probs = probabilities(model,features,noisy,allowed)
    for i,row in enumerate(rows):
        t=target[i]
        stream.write(json.dumps(dict(**key_fields(row,task,splits[i]), model=name,noise=noise,
            before=noisy[i,t].tolist(), after=proposal[i,t].tolist(), truth=truth[i,t].tolist(),
            confidence=confidence[i,t].tolist(),current_probability=current[i,t].tolist(),
            mask_id=model.tokenizer.mask_token_id))+'\n')
    return probs


def training_audit(model,samples):
    import torch
    from scripts.research.diffusion_continuation_objective import DiffusionEditCollator,corrupt
    collator=DiffusionEditCollator(model.config)
    counts=defaultdict(lambda:dict(tokens=0,weight_sum=0.))
    cdr_edit=0
    rng=torch.Generator().manual_seed(20261028)
    for offset in range(0,len(samples),8):
        batch=collator([r['record'] for r in samples[offset:offset+8]])
        noisy=corrupt(batch,model.tokenizer,rng,model.recipe)
        for kind,label in [(1,'masked'),(2,'replaced'),(3,'kept'),(4,'relation')]:
            positions=noisy['noise_kind'].eq(kind)
            counts[label]['tokens']+=int(positions.sum())
            counts[label]['weight_sum']+=float(noisy['loss_weights'][positions].double().sum())
        cdr_edit+=int((noisy['mask_scope'].ne(0)&noisy['edit_task']).sum())
    existing=ROOT/'output/diffusion_bert287000_cdr_4gpu_wandbfix_20261026/train/validation_step32500.json'
    old=json.loads(existing.read_text())
    return dict(recipe=model.recipe,counts=dict(counts),cdr_edit_views=cdr_edit,
        example_population='all 885 internal validation records; one seeded resample of training corruption',
        edit_target_population_has_masks=False, train_errors='uniform other AA/EOS, not model generated errors',
        checkpoint_validation={mode:old['modes'][mode]['sources']['oas'] for mode in ('edit15','edit50')},
        validation_snapshot=str(existing),validation_sha=sha(existing))


@__import__('torch').inference_mode()
def check(args):
    import torch
    from downstream.edit_refinement import refine
    model,bridge,train,samples,selected,plan=load(args)
    allowed=model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')
    reports=[]
    with bridge.sequence_vocabulary(model),precision(args.device):
        for task in TASKS:
            features,target,truth,_=inputs(model,selected[:2],task,args.device)
            x=draft(model,features,target,1)
            for policy,config in POLICIES.items():
                if config is None: continue
                result,trace=refine(model,{**features,'input_ids':x},target,allowed_ids=allowed,config=config)
                assert torch.equal(result[~target],features['input_ids'][~target])
                reports.append(dict(task=task,policy=policy,context_and_eos_preserved=True))
    write(args.run/'checks.json',dict(status='passed',device=args.device,reports=reports))
    print('CHECK PASSED',flush=True)


@__import__('torch').inference_mode()
def run(args):
    import torch
    from downstream.edit_refinement import refine,probabilities
    from downstream.editable_sampling import sample,EditSamplingConfig
    model,bridge,train,samples,selected,plan=load(args)
    assert json.loads((args.run/'checks.json').read_text())['status']=='passed'
    from dllm.pipelines.immune_llada.fixed_chain.full_token_mlm import FullTokenMLMModel
    assert sha(Path(plan['parent'])/'model.safetensors')==plan['parent_sha']
    parent=FullTokenMLMModel.from_pretrained(Path(plan['parent'])).to(args.device).eval().requires_grad_(False)
    write(args.run/'training_audit.json',training_audit(model,samples))
    allowed=model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')
    condition=[]
    with (args.run/'outcomes.jsonl').open('x') as out,(args.run/'diagnostics.jsonl').open('x') as diag, \
         bridge.sequence_vocabulary(model),bridge.sequence_vocabulary(parent),precision(args.device):
        for task in TASKS:
            for offset in range(0,len(selected),16):
                rows=selected[offset:offset+16]
                splits=['calibration' if i<plan['calibration_count'] else 'confirmation'
                        for i in range(offset,offset+len(rows))]
                f,target,truth,heavy=inputs(model,rows,task,args.device)
                steps=16 if task=='light' else 1
                initial=draft(model,f,target,steps)
                for policy,config in POLICIES.items():
                    if policy=='baseline':
                        ids,trace=initial,dict(rows=[dict(forward_calls=0,trace=[]) for _ in rows])
                    elif policy.startswith('joint'):
                        hidden={**f,'input_ids':f['input_ids'].masked_fill(target,model.tokenizer.mask_token_id)}
                        ids,trace=sample(model,hidden,target,allowed_ids=allowed,seeds=[42]*len(rows),
                            config=EditSamplingConfig(mask_threshold=.5,edit_threshold=0. if policy=='joint_edit' else None,
                                                      max_post_steps=4))
                    else:
                        ids,trace=refine(model,{**f,'input_ids':initial},target,allowed_ids=allowed,config=config)
                    assert torch.equal(ids[~target],f['input_ids'][~target])
                    for i,row in enumerate(rows):
                        cost=trace['rows'][i]['forward_calls']+(0 if policy.startswith('joint') else steps)
                        item=outcome(row,task,splits[i],policy,initial[i,target[i]],ids[i,target[i]],
                                     truth[i,target[i]],target[i].nonzero().flatten(),cost,trace['rows'][i])
                        out.write(json.dumps(item)+'\n')
                keys=[r['receptor_key'] for r in rows]
                noisy_cases={'clean':planted(model,f,truth,target,keys,0.),
                    'uniform15':planted(model,f,truth,target,keys,.15),
                    'uniform50':planted(model,f,truth,target,keys,.5),
                    'mixed15_mask25':planted(model,f,truth,target,keys,.15,.25),'own_draft':initial}
                for name,which in [('diffusion32500',model),('bert287000',parent)]:
                    for noise,noisy in noisy_cases.items():
                        diagnostic(diag,which,name,f,noisy,target,truth,rows,task,splits,noise)
                if task=='light':
                    allowed_tensor=torch.tensor(allowed,device=target.device)
                    for state,ids in [('masked',f['input_ids'].masked_fill(target,model.tokenizer.mask_token_id)),
                                      ('draft',initial)]:
                        cp,_,_,pc=probabilities(model,f,ids,allowed_tensor)
                        dropped=ids.masked_fill(heavy,model.tokenizer.mask_token_id)
                        up,_,_,pu=probabilities(model,f,dropped,allowed_tensor)
                        mapping={token:i for i,token in enumerate(allowed)}
                        for i,row in enumerate(rows):
                            t=target[i]
                            labels=torch.tensor([mapping[int(x)] for x in truth[i,t]],device=target.device)
                            c,u=pc[i,t].clamp_min(1e-30),pu[i,t].clamp_min(1e-30)
                            ce_c=-c.gather(1,labels[:,None]).log().mean()
                            ce_u=-u.gather(1,labels[:,None]).log().mean()
                            condition.append(dict(**key_fields(row,task,splits[i]),state=state,
                                conditional_ce=float(ce_c),heavy_masked_ce=float(ce_u),
                                context_ce_gain=float(ce_u-ce_c),
                                changed_argmax_fraction=float(cp[i,t].ne(up[i,t]).float().mean()),
                                mean_kl=float((c*(c.log()-u.log())).sum(-1).mean())))
                out.flush();diag.flush()
                write(args.run/'status.json',dict(phase='running',task=task,records_completed=offset+len(rows),
                      updated_utc=datetime.now(timezone.utc).isoformat()))
                print(task,offset+len(rows),'/',len(selected),flush=True)
    write(args.run/'conditioning.json',condition)
    verify(args)


def mean(values):
    return sum(values)/len(values) if values else None


def verify(args):
    plan=json.loads((args.run/'plan.json').read_text())
    for path,digest in plan['source_sha'].items():assert sha(path)==digest,path
    assert sha(plan['validation']['path'])==plan['validation']['sha256']
    assert sha(Path(plan['model']['checkpoint'])/'model.safetensors')==plan['model']['model_sha256']
    rows=[json.loads(x) for x in (args.run/'outcomes.jsonl').read_text().splitlines()]
    assert len(rows)==len(plan['sample_order'])*len(TASKS)*len(POLICIES)
    group=defaultdict(list)
    for row in rows:
        before,after,gold=row['before'],row['after'],row['truth']
        assert len(before)==len(after)==len(gold)>0
        state=dict(zip(row['target_positions'], [plan['mask_id']]*len(before)
                       if row['policy'].startswith('joint') else before))
        for step in row['trace']['trace']:
            assert len(step['positions'])==len(set(step['positions']))
            for pos,old,new in zip(step['positions'],step['before'],step['after']):
                assert pos in state and state[pos]==old and new in plan['allowed_ids']
                state[pos]=new
        assert [state[p] for p in row['target_positions']]==after
        actual=sum(a==g for a,g in zip(after,gold))/len(gold)
        baseline=sum(a==g for a,g in zip(before,gold))/len(gold)
        changed=sum(a!=b for a,b in zip(before,after))
        corrected=sum(a!=g and b==g for a,b,g in zip(before,after,gold))
        damaged=sum(a==g and b!=g for a,b,g in zip(before,after,gold))
        assert sum(a==g for a,g in zip(after,gold))-sum(a==g for a,g in zip(before,gold))==corrected-damaged
        group[(row['task'],row['split'],row['policy'])].append(dict(aar=actual,baseline=baseline,
            corrected=corrected,damaged=damaged,changed=changed,calls=row['forward_calls']))
    table=[]
    for (task,split,policy),rs in group.items():
        table.append(dict(task=task,split=split,policy=policy,n=len(rs),
            aar=mean([r['aar'] for r in rs]),baseline_aar=mean([r['baseline'] for r in rs]),
            mean_forward_calls=mean([r['calls'] for r in rs]),
            **{key:sum(r[key] for r in rs) for key in ('corrected','damaged','changed')}))
    selected={}
    for task in TASKS:
        options=[r for r in table if r['task']==task and r['split']=='calibration']
        best=sorted(options,key=lambda r:(-r['aar'],r['mean_forward_calls'],r['policy']))[0]
        selected[task]=dict(selected_by_calibration=best,
            confirmation=next(r for r in table if r['task']==task and r['split']=='confirmation' and r['policy']==best['policy']))
    diagnostics=defaultdict(list)
    for line in (args.run/'diagnostics.jsonl').read_text().splitlines():
        r=json.loads(line);b,a,g=r['before'],r['after'],r['truth']
        wrong=[i for i,x in enumerate(b) if x!=g[i] and x!=r['mask_id']]
        right=[i for i,x in enumerate(b) if x==g[i]]
        diagnostics[(r['model'],r['task'],r['split'],r['noise'])].append(dict(
            before_aar=sum(x==y for x,y in zip(b,g))/len(g),
            argmax_aar=sum(x==y for x,y in zip(a,g))/len(g),wrong=len(wrong),right=len(right),
            corrected=sum(a[i]==g[i] for i in wrong),damaged=sum(a[i]!=g[i] for i in right)))
    diagnostic_table=[]
    for (model,task,split,noise),rs in diagnostics.items():
        totals={k:sum(x[k] for x in rs) for k in ('wrong','right','corrected','damaged')}
        diagnostic_table.append(dict(model=model,task=task,split=split,noise=noise,n=len(rs),
            before_aar=mean([r['before_aar'] for r in rs]),argmax_aar=mean([r['argmax_aar'] for r in rs]),
            correction_rate=totals['corrected']/totals['wrong'] if totals['wrong'] else None,
            harm_rate=totals['damaged']/totals['right'] if totals['right'] else None,**totals))
    conditions=json.loads((args.run/'conditioning.json').read_text())
    condition_table=[]
    for split in ('calibration','confirmation'):
        for state in ('masked','draft'):
            rs=[r for r in conditions if r['split']==split and r['state']==state]
            condition_table.append(dict(split=split,state=state,n=len(rs),**{k:mean([r[k] for r in rs])
                for k in ('context_ce_gain','changed_argmax_fraction','mean_kl')}))
    summary=dict(status='complete',results=table,selection=selected,diagnostics=diagnostic_table,
        conditioning=condition_table,scope=plan['scope'],
        updated_utc=datetime.now(timezone.utc).isoformat())
    write(args.run/'summary.json',summary)
    write(args.run/'verification.json',dict(status='passed',outcome_rows=len(rows),
        source_data_model_sha=True,score_and_edit_counts_recomputed=True,
        artifacts={p:sha(args.run/p) for p in ['plan.json','outcomes.jsonl','diagnostics.jsonl','conditioning.json','training_audit.json']}))
    write(args.run/'status.json',dict(phase='complete',updated_utc=summary['updated_utc']))
    print(json.dumps(dict(status='complete',selection=selected)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--action',choices=['check','run','verify'],required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if not args.run.is_absolute():parser.error('Run must be absolute')
    globals()[args.action](args)


if __name__=='__main__':main()
