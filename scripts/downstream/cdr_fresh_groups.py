"""Reusable untouched OAS connected-group sampler; imported by CDR studies.

Activate pllm; import select_groups(run, count, salt). No model or prediction
files are read. Rebuilds the original pool and excludes every prior cohort.
"""
import ast
from collections import defaultdict
import json
from pathlib import Path

from scripts.downstream.run_cdr_edit_rounds import sha
from scripts.downstream.prepare_cdr_edit_rounds import receptor_key
from scripts.downstream.run_cdr_edit_continuation_control import digest

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
HISTORICAL=ROOT/'output/downstream_generation/diffusion_cdr58000_edit_rounds_20261029'


def select_groups(run,count,salt):
    audit=json.loads((HISTORICAL/'data_audit.json').read_text())
    assert audit['exclusions']['exact_pair_seen_in_training']==0
    source=next(Path(p) for p in audit['files'] if p.endswith('/valid/oas-00000.jsonl'))
    oldfile=next(Path(p) for p in audit['files'] if p.endswith('/token_valid_disjoint.jsonl'))
    assert sha(source)==audit['files'][str(source)] and sha(oldfile)==audit['files'][str(oldfile)]
    old=[json.loads(line)['record'] for line in oldfile.read_text().splitlines()]
    old_h={x['chains'][x['chain_roles'].index('antibody_heavy')] for x in old if 'antibody_heavy' in x['chain_roles']}
    old_h3={x['regions']['0']['CDR3'] for x in old if x.get('source')=='oas_paired' and 'regions' in x}
    candidates={};alphabet=set('ACDEFGHIKLMNPQRSTVWY');regions=['FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4']
    for i,line in enumerate(source.read_text().splitlines()):
        x=json.loads(line)
        if x['chain_roles']!=['antibody_heavy','antibody_light']:continue
        h,l=x['chains']
        if len(h)>=167 or len(l)>=135 or not set(h+l)<=alphabet:continue
        if not all(x.get('regions',{}).get(str(c),{}).get(n) for c in (0,1) for n in regions):continue
        if h in old_h or x['regions']['0']['CDR3'] in old_h3:continue
        k=receptor_key(x);candidates[k]=dict(key=k,record=x,source_row=i)
    assert len(candidates)==audit['candidate_records']
    parent={k:k for k in candidates};seen={}
    def find(k):
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    for k,c in candidates.items():
        x=c['record'];cluster=ast.literal_eval(x['metadata']['ab_cluster_key'])[0]
        for tag in ['h:'+x['chains'][0],'h3:'+x['regions']['0']['CDR3'],'cluster:'+cluster]:
            if tag in seen:parent[find(k)]=find(seen[tag])
            else:seen[tag]=k
    groups=defaultdict(list)
    for k in sorted(candidates):groups[find(k)].append(k)
    assert len(groups)==audit['heavy_groups']
    prior=[HISTORICAL/'cohorts.json',HISTORICAL/'round3_transition/cohorts.json',
        HISTORICAL/'continuation_control/heldout.json',HISTORICAL/'extended_1024/continuation_control/heldout.json',
        run/'retrieval_search/confirmation.json',run/'profile_replication_2048/cases.json',run/'edit_loss_calibration/confirmation.json']
    used={x['group'] for p in prior for x in json.loads(p.read_text())};assert len(used)==5888
    selected=[]
    for members in groups.values():
        group=digest('|'.join(sorted(members)))
        if group in used:continue
        k=min(members,key=lambda k:digest(salt+'representative:'+k))
        selected.append(dict(**candidates[k],group=group,mode='H3',case_id=k+':H3',seed=int(k[:8],16)))
    selected.sort(key=lambda x:digest(salt+x['group']));assert len(selected)>=count
    return selected[:count],{str(p):sha(p) for p in prior+[source,oldfile,HISTORICAL/'data_audit.json']}
