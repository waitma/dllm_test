"""Prepare train-only H3 context bank and a fresh grouped confirmation.

Activate pllm; python THIS_FILE --run ABS_CDR58000_RUN. No model inference,
benchmark predictions or outcome-based data selection are performed.
"""
import argparse
import ast
from collections import defaultdict,Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import sha,write
from scripts.downstream.run_cdr_edit_continuation_control import digest
from scripts.downstream.prepare_cdr_edit_rounds import receptor_key
from downstream.cdr_retrieval import encode_visible,ALPHABET,REGIONS


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);args=p.parse_args();r=args.run
    out=r/'retrieval_search';out.mkdir(exist_ok=False)
    audit=json.loads((r/'data_audit.json').read_text());assert audit['exclusions']['exact_pair_seen_in_training']==0
    source=next(Path(p) for p in audit['files'] if p.endswith('/valid/oas-00000.jsonl'))
    oldfile=next(Path(p) for p in audit['files'] if p.endswith('/token_valid_disjoint.jsonl'))
    assert sha(source)==audit['files'][str(source)] and sha(oldfile)==audit['files'][str(oldfile)]
    valid=[json.loads(l) for l in source.read_text().splitlines()]
    old=[json.loads(l)['record'] for l in oldfile.read_text().splitlines()]
    old_h={x['chains'][x['chain_roles'].index('antibody_heavy')] for x in old if 'antibody_heavy' in x['chain_roles']}
    old_h3={x['regions']['0']['CDR3'] for x in old if x.get('source')=='oas_paired' and 'regions' in x}
    candidates={}
    for i,x in enumerate(valid):
        if x['chain_roles']!=['antibody_heavy','antibody_light']:continue
        h,l=x['chains']
        if len(h)>=167 or len(l)>=135 or not set(h+l)<=set(ALPHABET):continue
        if not all(x.get('regions',{}).get(str(c),{}).get(n) for c in (0,1) for n in REGIONS):continue
        if h in old_h or x['regions']['0']['CDR3'] in old_h3:continue
        k=receptor_key(x);candidates[k]=dict(key=k,record=x,source_row=i)
    assert len(candidates)==audit['candidate_records']
    parent={k:k for k in candidates};seen={}
    def find(k):
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    for k,item in candidates.items():
        x=item['record'];cluster=ast.literal_eval(x['metadata']['ab_cluster_key'])[0]
        for tag in ['h:'+x['chains'][0],'h3:'+x['regions']['0']['CDR3'],'cluster:'+cluster]:
            if tag in seen:parent[find(k)]=find(seen[tag])
            else:seen[tag]=k
    groups=defaultdict(list)
    for k in sorted(candidates):groups[find(k)].append(k)
    previous=[]
    for path in [r/'cohorts.json',r/'round3_transition/cohorts.json',r/'continuation_control/heldout.json',r/'extended_1024/continuation_control/heldout.json']:
        previous.extend(json.loads(path.read_text()))
    used={x['group'] for x in previous};assert len(used)==2304
    selected=[]
    for members in groups.values():
        group=digest('|'.join(sorted(members)))
        if group in used:continue
        k=min(members,key=lambda k:digest('cdr-retrieval-representative-v1:'+k))
        selected.append(dict(**candidates[k],group=group,mode='H3',case_id=k+':H3',seed=20261029))
    selected.sort(key=lambda x:digest('cdr-retrieval-confirmation-v1:'+x['group']));selected=selected[:512]
    assert len(selected)==512 and not {x['group'] for x in selected}&used
    write(out/'confirmation.json',selected)
    development=[x for x in json.loads((r/'round3_transition/cohorts.json').read_text()) if x['split']=='development']
    write(out/'development.json',development)
    forbidden_h={x['chains'][0] for x in valid};forbidden_h3={x['regions']['0']['CDR3'] for x in valid}
    forbidden_cluster={ast.literal_eval(x['metadata']['ab_cluster_key'])[0] for x in valid}
    for x in json.loads((r/'sab23/cases.json').read_text()):
        forbidden_h.add(x['gold_h'])
        if x['mode']=='H3':forbidden_h3.add(''.join(x['gold_h'][i] for i in x['mask_h']))
    control=json.loads((r/'continuation_control/plan.json').read_text());train=Path(control['train_source'])
    assert sha(train)==control['train_source_sha']
    bank={};reasons=Counter()
    with train.open() as stream:
        for i,line in enumerate(stream):
            if i>=65536:break
            x=json.loads(line)
            if x['chain_roles']!=['antibody_heavy','antibody_light']:reasons['roles']+=1;continue
            h,l=x['chains'];h3=x.get('regions',{}).get('0',{}).get('CDR3');cluster=ast.literal_eval(x['metadata']['ab_cluster_key'])[0]
            if not h3 or len(h)>=167 or len(l)>=135 or not set(h+l)<=set(ALPHABET):reasons['format']+=1;continue
            regions=x['regions']['0']
            if not all(regions.get(n) for n in REGIONS) or ''.join(regions[n] for n in REGIONS)!=h:
                reasons['incomplete_heavy_annotation']+=1;continue
            if h in forbidden_h:reasons['heldout_heavy']+=1;continue
            if h3 in forbidden_h3:reasons['heldout_h3']+=1;continue
            if cluster in forbidden_cluster:reasons['heldout_heavy_cluster']+=1;continue
            key=receptor_key(x)
            if key in bank:reasons['duplicate_pair']+=1;continue
            a,b=encode_visible(x);bank[key]=dict(key=key,source_row=i,heavy=a,light=b,loop=h3)
    bank=[bank[k] for k in sorted(bank)];assert bank
    np.savez_compressed(out/'bank.npz',keys=np.array([x['key'] for x in bank]),source_rows=np.array([x['source_row'] for x in bank]),
        heavy=np.stack([x['heavy'] for x in bank]),light=np.stack([x['light'] for x in bank]),
        loops=np.array([x['loop'] for x in bank]),lengths=np.array([len(x['loop']) for x in bank]))
    write(out/'data_audit.json',dict(status='passed',bank_records=len(bank),exclusions=dict(reasons),
        bank_sha=sha(out/'bank.npz'),train_source=str(train),train_sha=sha(train),valid_source=str(source),valid_sha=sha(source),
        development_sha=sha(out/'development.json'),confirmation_sha=sha(out/'confirmation.json'),source_sha=sha(__file__),
        prior_groups_excluded=2304,confirmation_records=512,query_features='only visible region AAs; explicit H3 length; no target letters/gene calls',
        bank_cleanup='all valid full-heavy/exactH3/heavy-OAS-cluster plus SAb23 full-heavy/exactH3 excluded; no claim of homology-unseen pretraining',
        parent_pool_audit_sha=sha(r/'data_audit.json')))
    print('BANK PREPARED',len(bank),dict(reasons),flush=True)


if __name__=='__main__':main()
