"""Rebuild and verify the preselected transition cohorts without outcomes.

Activate pllm; python THIS_FILE --run ABS. Reuses the parent whole-pool
training-key audit only after checking its exact-pair overlap count is zero.
"""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.prepare_cdr_edit_rounds import receptor_key,sha
from scripts.downstream.run_cdr_edit_rounds import write


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    r=args.run;assert r.is_absolute();audit=json.loads((r/'data_audit.json').read_text())
    assert audit['status']=='passed' and audit['exclusions']['exact_pair_seen_in_training']==0
    linked=json.loads((r/'round3_transition/data_audit.json').read_text())
    assert sha(r/'data_audit.json')==linked['prior_data_audit_sha']
    raw=next(Path(x) for x in audit['files'] if x.endswith('/valid/oas-00000.jsonl'))
    previous=next(Path(x) for x in audit['files'] if x.endswith('/token_valid_disjoint.jsonl'))
    assert sha(raw)==audit['files'][str(raw)] and sha(previous)==audit['files'][str(previous)]
    old=[json.loads(l)['record'] for l in previous.read_text().splitlines()]
    h={x['chains'][x['chain_roles'].index('antibody_heavy')] for x in old if 'antibody_heavy' in x['chain_roles']}
    h3={x['regions']['0']['CDR3'] for x in old if x.get('source')=='oas_paired' and 'regions' in x}
    candidates={}
    for i,line in enumerate(raw.read_text().splitlines()):
        x=json.loads(line)
        if x['chain_roles']!=['antibody_heavy','antibody_light']:continue
        heavy,light=x['chains']
        if len(heavy)>=167 or len(light)>=135 or not set(heavy+light)<=set('ACDEFGHIKLMNPQRSTVWY'):continue
        if not all(x.get('regions',{}).get(str(c),{}).get(n) for c in (0,1) for n in ('FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4')):continue
        if heavy in h or x['regions']['0']['CDR3'] in h3:continue
        key=receptor_key(x);candidates[key]=dict(key=key,record=x,source_row=i)
    assert len(candidates)==audit['candidate_records']
    parent={k:k for k in candidates};seen={}
    def find(k):
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    for key,item in candidates.items():
        x=item['record'];cluster=ast.literal_eval(x['metadata']['ab_cluster_key'])[0]
        for tag in ['heavy:'+x['chains'][0],'h3:'+x['regions']['0']['CDR3'],'cluster:'+cluster]:
            if tag in seen:parent[find(key)]=find(seen[tag])
            else:seen[tag]=key
    groups=defaultdict(list)
    for key in sorted(candidates):groups[find(key)].append(key)
    prior={x['group'] for x in json.loads((r/'cohorts.json').read_text())};chosen=[]
    digest=lambda s:hashlib.sha256(s.encode()).hexdigest()
    for members in groups.values():
        group=digest('|'.join(sorted(members)))
        if group in prior:continue
        key=min(members,key=lambda k:digest('cdr-transition-v1:'+k))
        chosen.append(dict(**candidates[key],group=group))
    chosen.sort(key=lambda x:digest('cdr-transition-split-v1:'+x['group']))
    chosen=chosen[:1024]
    for i,item in enumerate(chosen):item.update(split='development' if i<512 else 'confirmation',seed=2026102900+i)
    actual=json.loads((r/'round3_transition/cohorts.json').read_text());assert actual==chosen
    assert sha(r/'round3_transition/cohorts.json')==linked['cohorts_sha']
    write(r/'round3_transition/cohort_replay.json',dict(status='passed',records=len(actual),
        prior_groups_disjoint=not prior&{x['group'] for x in actual},raw_replayed=True,
        deterministic_selection_replayed=True,parent_train_pool_zero_overlap_reused=True,
        source_sha=sha(__file__),cohorts_sha=linked['cohorts_sha'],limitations=linked['scope']))
    print('COHORT REPLAY PASSED',flush=True)


if __name__=='__main__':main()
