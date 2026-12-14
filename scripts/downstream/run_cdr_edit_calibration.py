"""Test loss-aware T2T calibration against raw T2T and masked repair.

Activate pllm; python THIS_FILE --run ABS --action prepare|development|select|
confirmation|audit. Uses original development512 and 1024 untouched groups.
Frozen62500 snapshot; no model weight updates and no target-letter features.
"""
import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import verified, load, inputs, Oracle, write, sha
from scripts.downstream.prepare_cdr_edit_rounds import receptor_key
from scripts.downstream.run_cdr_edit_continuation_control import digest
from downstream.cdr_edit_calibration import configurations, decode
from downstream.cdr_edit_search import masked_distribution

HISTORICAL = ROOT/'output/downstream_generation/diffusion_cdr58000_edit_rounds_20261029'


def fresh_groups(run):
    audit = json.loads((HISTORICAL/'data_audit.json').read_text())
    assert audit['exclusions']['exact_pair_seen_in_training'] == 0
    source = next(Path(p) for p in audit['files'] if p.endswith('/valid/oas-00000.jsonl'))
    oldfile = next(Path(p) for p in audit['files'] if p.endswith('/token_valid_disjoint.jsonl'))
    assert sha(source) == audit['files'][str(source)] and sha(oldfile) == audit['files'][str(oldfile)]
    old = [json.loads(line)['record'] for line in oldfile.read_text().splitlines()]
    old_h = {x['chains'][x['chain_roles'].index('antibody_heavy')] for x in old if 'antibody_heavy' in x['chain_roles']}
    old_h3 = {x['regions']['0']['CDR3'] for x in old if x.get('source') == 'oas_paired' and 'regions' in x}
    candidates = {}
    alphabet = set('ACDEFGHIKLMNPQRSTVWY');regions = ['FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4']
    for i,line in enumerate(source.read_text().splitlines()):
        x = json.loads(line)
        if x['chain_roles'] != ['antibody_heavy','antibody_light']:continue
        h,l = x['chains']
        if len(h) >= 167 or len(l) >= 135 or not set(h+l) <= alphabet:continue
        if not all(x.get('regions',{}).get(str(c),{}).get(n) for c in (0,1) for n in regions):continue
        if h in old_h or x['regions']['0']['CDR3'] in old_h3:continue
        k = receptor_key(x);candidates[k] = dict(key=k, record=x, source_row=i)
    assert len(candidates) == audit['candidate_records']
    parent = {k:k for k in candidates};seen = {}
    def find(k):
        while parent[k] != k:parent[k] = parent[parent[k]];k = parent[k]
        return k
    for k,c in candidates.items():
        x = c['record'];cluster = ast.literal_eval(x['metadata']['ab_cluster_key'])[0]
        for tag in ['h:'+x['chains'][0], 'h3:'+x['regions']['0']['CDR3'], 'cluster:'+cluster]:
            if tag in seen:parent[find(k)] = find(seen[tag])
            else:seen[tag] = k
    groups = defaultdict(list)
    for k in sorted(candidates):groups[find(k)].append(k)
    assert len(groups) == audit['heavy_groups']
    previous = [HISTORICAL/'cohorts.json', HISTORICAL/'round3_transition/cohorts.json',
        HISTORICAL/'continuation_control/heldout.json', HISTORICAL/'extended_1024/continuation_control/heldout.json',
        run/'retrieval_search/confirmation.json', run/'profile_replication_2048/cases.json']
    used = {x['group'] for p in previous for x in json.loads(p.read_text())};assert len(used) == 4864
    selected = []
    for members in groups.values():
        group = digest('|'.join(sorted(members)))
        if group in used:continue
        k = min(members, key=lambda k:digest('cdr-loss-calibration-representative-20261031:'+k))
        selected.append(dict(**candidates[k], group=group, mode='H3', case_id=k+':H3', seed=20261031))
    selected.sort(key=lambda x:digest('cdr-loss-calibration-confirmation-20261031:'+x['group']))
    assert len(selected) >= 1024
    bindings = {str(p):sha(p) for p in previous+[source, oldfile, HISTORICAL/'data_audit.json']}
    return selected[:1024], bindings


def prepare(args):
    parent = verified(args);out = args.run/'edit_loss_calibration';out.mkdir(exist_ok=False)
    held, bindings = fresh_groups(args.run);write(out/'confirmation.json', held)
    devpath = HISTORICAL/'round3_transition/cohorts.json'
    development = [x for x in json.loads(devpath.read_text()) if x['split'] == 'development']
    assert len(development) == 512;write(out/'development.json', development)
    paths = [Path(__file__), ROOT/'downstream/cdr_edit_calibration.py',
        ROOT/'scripts/research/diffusion_continuation_objective.py', ROOT/'scripts/downstream/summarize_cdr_edit_evidence.py', devpath]
    plan = dict(schema='cdr_edit_loss_calibration_v1', utc=datetime.now(timezone.utc).isoformat(),
        model_sha=parent['snapshot']['model_sha256'], model_step=62500,
        sources={str(p):sha(p) for p in paths}, data_bindings=bindings,
        development_sha=sha(out/'development.json'), confirmation_sha=sha(out/'confirmation.json'),
        configs=configurations(), precision='fp32', batch=16, n_development=512, n_confirmation=1024,
        correction='at fixed assumed noise t, replace loss weight=1/(t+.05), keep=.1/(1-t+.05); multiply observed-token posterior mass by (1-t+.05)/(.1*(t+.05)) then renormalize; fixed gains2.5/5/10/20 or case-level t=clip(1-mean cold top1,.05,.95)',
        selection='best development macro AAR calibrated edit and MASK control; tie higher cold anchor, gain nearer1 then name; also freeze same-anchor raw edit control; no confirmation tuning',
        success='new1024 grouped H3; three primary99% paired-record bootstrap contrasts calibrated vs cold1, same-anchor raw, best MASK; 10000 draws seed20261029; no optional stopping',
        costs='shared cold1+visible edit1+masked disjoint3=5 sample-forwards/case; standalone calibrated/raw2, mask4, cold1; bill audit reload separately',
        caveat='posterior inversion is exact only in fixed-noise weighted-posterior toy; real noise is latent, contexts differ from training whole-chain edit and normalization may depend on record; inference heuristic, no training edit-loss causality')
    write(out/'plan.json',plan);print('FROZEN EDIT CALIBRATION',len(plan['configs']),flush=True)


def verify(args):
    out=args.run/'edit_loss_calibration';plan=json.loads((out/'plan.json').read_text())
    assert verified(args)['snapshot']['model_sha256'] == plan['model_sha']
    for p,d in {**plan['sources'],**plan['data_bindings']}.items():assert sha(p) == d,p
    for stage in ['development','confirmation']:assert sha(out/(stage+'.json')) == plan[stage+'_sha']
    return out,plan


def execute(args,stage):
    import torch
    out,plan=verify(args);rows=json.loads((out/(stage+'.json')).read_text())
    cases=[{**c,'mode':'H3','case_id':c['key']+':H3'} for c in rows]
    assert len(cases) == plan['n_'+stage]
    configs=plan['configs']
    if stage == 'confirmation':
        selection=json.loads((out/'selection.json').read_text());assert selection['plan_sha'] == sha(out/'plan.json')
        configs={k:configs[k] for k in ['baseline']+selection['selected']}
        write(out/'confirmation_open.json',dict(utc=datetime.now(timezone.utc).isoformat(),selection_sha=sha(out/'selection.json')))
    result=out/stage;result.mkdir(exist_ok=False);write(result/'configs.json',configs)
    model,_,_=load(args);allowed=torch.tensor(sorted(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')),device=args.device)
    stats=defaultdict(list);start=time.time();physical=0
    with (result/'predictions.jsonl').open('x') as stream,(result/'queries.jsonl').open('x') as queries,torch.inference_mode():
        for offset in range(0,len(cases),16):
            chunk=cases[offset:offset+16];f,target,gold=inputs(model,chunk,args.device)
            oracle=Oracle(model,f,target,chunk,queries);oracle.config_name='loss_calibration_shared'
            owners=torch.arange(len(chunk),device=args.device)
            p0=oracle(f['input_ids'],owners,purpose='cold_prior')
            draft=f['input_ids'].clone();draft[target]=p0.argmax(-1)[target]
            edit=oracle(draft,owners,purpose='visible_edit')
            masked=masked_distribution(oracle,draft,target,owners,model.tokenizer.mask_token_id,3)
            physical+=oracle.calls;cache=[]
            for i,c in enumerate(chunk):
                row=dict(case_id=c['case_id'],allowed=allowed.cpu().numpy(),
                    prior=p0[i,target[i]][:,allowed].cpu().numpy(),edit=edit[i,target[i]][:,allowed].cpu().numpy(),
                    masked=masked[i,target[i]][:,allowed].cpu().numpy(),keep_weight=model.recipe['keep_weight'],
                    reciprocal_offset=model.recipe['reciprocal_offset'])
                cache.append(row);truth=gold[i,target[i]].tolist()
                for name,config in configs.items():
                    pred=row['allowed'][decode(row,config)].tolist();correct=sum(a==b for a,b in zip(pred,truth))
                    x=dict(case_id=c['case_id'],group=c['group'],config=name,prediction=pred,truth=truth,
                        correct=correct,length=len(truth),aar=correct/len(truth),shared_forwards=oracle.counts[i])
                    stream.write(json.dumps(x)+'\n');stats[name].append(x['aar'])
            np.savez_compressed(result/f'cache-{offset:04d}.npz',rows=np.array(cache,dtype=object))
            stream.flush();queries.flush();write(result/'status.json',dict(status='running',completed=offset+len(chunk),total=len(cases)))
            if (offset+len(chunk))%128 == 0:print(stage,offset+len(chunk),'/',len(cases),flush=True)
    write(result/'summary.json',dict(status='complete',n=len(cases),results={k:float(np.mean(v)) for k,v in stats.items()},
        shared_sample_forwards=5*len(cases),physical_calls=physical,elapsed_seconds=time.time()-start,
        prediction_sha=sha(result/'predictions.jsonl'),query_sha=sha(result/'queries.jsonl')))


def select(args):
    out,plan=verify(args);summary=json.loads((out/'development/summary.json').read_text());choices={}
    for kind in ['calibrated_edit','masked']:
        names=[k for k,c in plan['configs'].items() if c['kind'] == kind]
        def tie(k):
            c=plan['configs'][k];gain=c.get('gain',1.);gain=10. if gain == 'adaptive' else gain
            return (-summary['results'][k],-c['anchor'],abs(gain-1),k)
        choices[kind]=min(names,key=tie)
    matched='raw_a'+str(plan['configs'][choices['calibrated_edit']]['anchor'])
    selection=dict(status='frozen_before_confirmation',plan_sha=sha(out/'plan.json'),
        selected=[choices['calibrated_edit'],choices['masked'],matched],choices=choices,matched_raw=matched,
        development_aar={k:summary['results'][k] for k in [choices['calibrated_edit'],choices['masked'],matched,'baseline']},
        development_sha=sha(out/'development/summary.json'),utc=datetime.now(timezone.utc).isoformat())
    write(out/'selection.json',selection);print(json.dumps(selection),flush=True)


def audit(args):
    import torch
    from scripts.downstream.summarize_cdr_edit_evidence import intervals
    out,plan=verify(args);held,bindings=fresh_groups(args.run)
    assert held == json.loads((out/'confirmation.json').read_text()) and bindings == plan['data_bindings']
    selection=json.loads((out/'selection.json').read_text());reports={}
    vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup={v:i for i,v in enumerate(vocab)}
    for stage in ['development','confirmation']:
        result=out/stage;summary=json.loads((result/'summary.json').read_text())
        assert summary['prediction_sha'] == sha(result/'predictions.jsonl') and summary['query_sha'] == sha(result/'queries.jsonl')
        cases={c['key']+':H3':c for c in json.loads((out/(stage+'.json')).read_text())};by=defaultdict(dict)
        configs=json.loads((result/'configs.json').read_text())
        for line in (result/'predictions.jsonl').open():
            x=json.loads(line);c=cases[x['case_id']];truth=[lookup[a] for a in c['record']['regions']['0']['CDR3']]
            assert x['truth'] == truth and x['group'] == c['group'] and x['length'] == len(truth)
            assert x['correct'] == sum(a==b for a,b in zip(x['prediction'],truth)) and x['aar'] == x['correct']/len(truth)
            assert x['case_id'] not in by[x['config']];by[x['config']][x['case_id']]=x
        cached={}
        for path in sorted(result.glob('cache-*.npz')):
            for row in np.load(path,allow_pickle=True)['rows']:
                key=row['case_id'];assert key not in cached;cached[key]=row
                assert row['allowed'].tolist() == sorted(lookup[a] for a in 'ACDEFGHIKLMNPQRSTVWY')
                for name,config in configs.items():assert row['allowed'][decode(row,config)].tolist() == by[name][key]['prediction']
        assert set(cached) == set(cases) and all(set(v) == set(cases) for v in by.values())
        query=defaultdict(list)
        for line in (result/'queries.jsonl').open():query[json.loads(line)['case_id']].append(json.loads(line))
        for k,qs in query.items():
            assert len(qs) == 5 and len({q['context_sha'] for q in qs}) == 1
            assert set(qs[0]['target_ids']) == {lookup['<mask>']}
            draft=cached[k]['allowed'][cached[k]['prior'].argmax(-1)].tolist();assert qs[1]['target_ids'] == draft
            scored=[]
            for q in qs[2:]:
                scored.extend(q['scored_offsets'])
                for j,token in enumerate(q['target_ids']):assert token == (lookup['<mask>'] if j in q['scored_offsets'] else draft[j])
            assert sorted(scored) == list(range(len(draft)))
        assert set(query) == set(cases)
        comparisons=[];name=selection['choices']['calibrated_edit'];keys=sorted(cases)
        for reference in ['baseline',selection['matched_raw'],selection['choices']['masked']]:
            delta=[100*(by[name][k]['aar']-by[reference][k]['aar']) for k in keys]
            comparisons.append(dict(config=name,reference=reference,**intervals(delta)))
        reports[stage]=dict(status='passed',n=len(cases),comparisons=comparisons,source_truths_cache_context_and_masked_queries_replayed=True)
    # Reload all three query types for a full first batch, independently of cached arrays.
    cases=json.loads((out/'confirmation.json').read_text())[:16]
    cases=[{**c,'mode':'H3','case_id':c['key']+':H3'} for c in cases]
    model,_,_=load(args);f,t,_=inputs(model,cases,args.device);allowed=torch.tensor(sorted(model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')),device=args.device)
    with (out/'reload_queries.jsonl').open('w') as stream,torch.inference_mode():
        oracle=Oracle(model,f,t,cases,stream);owner=torch.arange(len(cases),device=args.device)
        p=oracle(f['input_ids'],owner);draft=f['input_ids'].clone();draft[t]=p.argmax(-1)[t]
        q=oracle(draft,owner);m=masked_distribution(oracle,draft,t,owner,model.tokenizer.mask_token_id,3)
        for i,c in enumerate(cases):
            for name,values in [('prior',p),('edit',q),('masked',m)]:assert np.array_equal(values[i,t[i]][:,allowed].cpu().numpy(),cached[c['case_id']][name])
    passed=[c['ci99_pp'][0]>0 for c in reports['confirmation']['comparisons']]
    write(out/'audit.json',dict(status='passed',stages=reports,successful_vs_cold1=passed[0],successful_vs_all_three=all(passed),
        fp32_reload_first16_all_five_queries_exact=True,audit_sample_forwards=80))
    print(json.dumps(reports['confirmation']),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--action',choices=['prepare','development','select','confirmation','audit'],required=True)
    args=p.parse_args();assert args.run.is_absolute()
    if args.action in ['development','confirmation']:execute(args,args.action)
    else:globals()[args.action](args)


if __name__ == '__main__':main()
