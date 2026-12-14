"""Activate pllm; python THIS_FILE --out ABS_SNAPSHOTTED_CDR_RUN.

Prepare fresh grouped OAS validation cohorts for two exploration rounds and a
reserved confirmation. Does not read predictions or benchmark scores.
"""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

ROOT=Path('/project_c20250601/251105016/project/dllm_test')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def receptor_key(row):
    parts=sorted(zip(row['chain_roles'],row['chains']))
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();out=args.out
    assert out.is_absolute() and (out/'snapshot_receipt.json').exists()
    source=ROOT/'data/prepared/immune_v7_from_v5_no_negative_design_slots167_135_mhc_completed_20261015/valid/oas-00000.jsonl'
    previous=ROOT/'output/diffusion_bert287000_cdr_20261026/launch/token_valid_disjoint.jsonl'
    audit=ROOT/'output/diffusion_data_audit_20261026/verified/summary.json'
    old=[json.loads(l)['record'] for l in previous.read_text().splitlines()]
    old_h={r['chains'][r['chain_roles'].index('antibody_heavy')] for r in old if 'antibody_heavy' in r['chain_roles']}
    old_h3={r['regions']['0']['CDR3'] for r in old if r.get('source')=='oas_paired' and 'regions' in r}
    candidates={};reasons=Counter()
    for i,line in enumerate(source.read_text().splitlines()):
        r=json.loads(line)
        if r['chain_roles']!=['antibody_heavy','antibody_light']:reasons['roles']+=1;continue
        h,l=r['chains']
        if len(h)>=167 or len(l)>=135 or not set(h+l)<=set('ACDEFGHIKLMNPQRSTVWY'):
            reasons['capacity_or_noncanonical']+=1;continue
        if not all(r.get('regions',{}).get(str(c),{}).get(n) for c in (0,1) for n in ('FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4')):
            reasons['missing_regions']+=1;continue
        if h in old_h or r['regions']['0']['CDR3'] in old_h3:reasons['previous_internal_heavy_or_h3']+=1;continue
        key=receptor_key(r)
        candidates[key]=dict(key=key,record=r,source_row=i)
    held=set(candidates);exposed=set();files={str(source):sha(source),str(previous):sha(previous),str(audit):sha(audit)}
    report=json.loads(audit.read_text());assert report['status']=='complete'
    assert all(not item['error_examples'] for item in report['results'])
    for item in report['results']:
        if item['split']!='train':continue
        keyfile=Path(item['receptor_keys']);digest=hashlib.sha256()
        with keyfile.open('rb') as f:
            for line in f:
                digest.update(line);key=line.decode().strip()
                if key in held:exposed.add(key)
        files[str(keyfile)]=digest.hexdigest()
    for key in exposed:candidates.pop(key)
    reasons['exact_pair_seen_in_training']=len(exposed)
    # Connected components prevent repeated heavy sequences, H3 strings and
    # heavy OAS cluster IDs across the three cohorts.
    keys=sorted(candidates);parent={k:k for k in keys};seen={}
    def find(k):
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    for key,item in candidates.items():
        r=item['record'];h=r['chains'][0];h3=r['regions']['0']['CDR3']
        cluster=ast.literal_eval(r['metadata']['ab_cluster_key'])[0]
        for tag in ('heavy:'+h,'h3:'+h3,'cluster:'+cluster):
            if tag in seen:parent[find(key)]=find(seen[tag])
            else:seen[tag]=key
    groups=defaultdict(list)
    for key in keys:groups[find(key)].append(key)
    selected=[]
    for members in groups.values():
        group=hashlib.sha256('|'.join(sorted(members)).encode()).hexdigest()
        chosen=min(members,key=lambda k:hashlib.sha256(('cdr-edit-rounds-v1:'+k).encode()).hexdigest())
        selected.append(dict(**candidates[chosen],group=group))
    selected.sort(key=lambda r:hashlib.sha256(('cdr-edit-split-v1:'+r['group']).encode()).hexdigest())
    assert len(selected)>=256,len(selected)
    selected=selected[:256]
    for i,row in enumerate(selected):row['split']='round1' if i<64 else 'round2' if i<128 else 'confirm'
    for field in ['group']:
        assert len({r[field] for r in selected})==len(selected)
    (out/'cohorts.json').write_text(json.dumps(selected,indent=2)+'\n')
    result=dict(status='passed',candidate_records=len(candidates),heavy_groups=len(groups),
        split_counts=dict(Counter(r['split'] for r in selected)),exclusions=dict(reasons),
        files=files,cohorts_sha=sha(out/'cohorts.json'),preparer_sha=sha(__file__),
        grouping='same full heavy, exact H3, or heavy OAS cluster connected components; one representative per component',
        scope='Fresh prepared valid OAS, exact paired receptor absent from all training-key audits; '
              'prior internal128 full-heavy/H3 excluded; no claim of chain-level/homology pretraining decontamination',
        confirmation='reserved until both exploration rounds are completed and selected policies are frozen')
    (out/'data_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','candidate_records','heavy_groups','split_counts','exclusions']}),flush=True)


if __name__=='__main__':main()
