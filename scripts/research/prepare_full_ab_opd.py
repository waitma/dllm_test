"""In pllm run python -m scripts.research.prepare_full_ab_opd --out /absolute/run/data.

Visit every original antibody record at its frozen byte offset. Reserve exact evaluation
receptors, retain provenance masks and write a complete-epoch training index and audit.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.research.bert_mlm_data import sha, write_json
from scripts.research.gdpa1_reference import DATA
from scripts.research.train_ab_opd_simple_v1 import ALL_AB_SOURCES, V11_INDEX_PATH, V141_BERT_77M_DEFAULT

ROLES = ('antibody_heavy', 'antibody_light')
REFERENCE = Path(__file__).resolve().parents[2] / 'output/diagnostics/bert_onestep_opd_conditioned_20261203/audit_all.json'


def receptor_key(roles, seqs):
    by_role = dict(zip(roles, seqs))
    return hashlib.sha256('|'.join(by_role.get(role, '') for role in ROLES).encode()).hexdigest()


def rows(shard):
    assert sha(shard['index']) == shard['index_sha256']
    offsets = np.load(shard['index'], mmap_mode='r')
    assert len(offsets) == shard['records']
    with open(shard['path'],'rb') as f:
        for offset in offsets:
            if f.tell() != offset:
                f.seek(int(offset))
            yield offset, json.loads(f.readline())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--index',type=Path,default=V11_INDEX_PATH)
    ap.add_argument('--parent',type=Path,default=V141_BERT_77M_DEFAULT)
    args = ap.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    index=json.loads(args.index.read_text())
    cfg=json.loads((args.parent/'immune_config.json').read_text())
    caps=dict(zip(ROLES,[cfg['first_chain_capacity'],cfg['second_chain_capacity']]))
    shards=[s for s in index['shards'] if s['source'] in ALL_AB_SOURCES]
    holdout=json.loads(REFERENCE.read_text())['fresh_hashes']
    held_set=set(holdout)
    held_records={}
    valid_keys=set()
    for s in shards:
        if s['split']=='valid':
            for _, row in rows(s):
                roles,seqs=row['chain_roles'],row['chains']
                key=receptor_key(roles,seqs)
                valid_keys.add(key)
                if tuple(roles)==ROLES and key in held_set and key not in held_records:
                    metadata=row.get('chain_metadata',{})
                    if not any(any(meta.get('synthetic_residue_mask',[])) for meta in metadata.values()):
                        held_records[key]=row
    assert len(held_records)==len(holdout)==512
    with DATA.open() as f:
        bench={receptor_key(ROLES,[r['vh_protein_sequence'].strip(),r['vl_protein_sequence'].strip()]) for r in csv.DictReader(f)}
    write_json(out/'heldout_512.json',[held_records[k] for k in holdout])
    updated=[]
    totals=Counter()
    by_source={}
    for idx,s in enumerate(shards):
        if s['split']!='train':
            updated.append(s)
            continue
        assert sha(s['path']) == s['sha256'],s['path']
        counts=by_source.setdefault(s['source'],Counter())
        offsets=[]
        for offset,row in rows(s):
            roles,seqs=row['chain_roles'],row['chains']
            receptor=[(i,r,q) for i,(r,q) in enumerate(zip(roles,seqs)) if r in ROLES]
            if not receptor or len(set(r for _,r,_ in receptor))!=len(receptor):
                raise ValueError(f'Invalid antibody roles in {s["path"]} at {offset}')
            if any(len(q)+1>caps[r] for _,r,q in receptor):
                raise ValueError(f'Antibody exceeds parent capacity in {s["path"]} at {offset}')
            key=receptor_key(roles,seqs)
            counts['input']+=1
            if key in valid_keys or key in bench:
                counts['reserved']+=1
                counts['matches_valid']+=int(key in valid_keys)
                counts['matches_gdpa1']+=int(key in bench)
            else:
                offsets.append(offset)
                counts['retained']+=1
                counts['paired' if len(receptor)==2 else 'single']+=1
        if len(offsets)!=s['records']:
            path=out/f'train_{idx}.npy'
            np.save(path,np.asarray(offsets,dtype=np.uint64))
            s=dict(s,index=str(path),index_sha256=sha(path),records=len(offsets))
        if s['records']:
            updated.append(s)
    for counts in by_source.values(): totals.update(counts)
    assert totals['input']==totals['retained']+totals['reserved']
    sub=dict(index,shards=updated,records={'train':totals['retained'],'valid':sum(s['records'] for s in shards if s['split']=='valid')})
    write_json(out/'index.json',sub)
    write_json(out/'audit.json',dict(original_index_sha256=sha(args.index),train_index_sha256=sha(out/'index.json'),
               counts=totals,by_source=by_source,heldout_pairs=len(holdout),
               heldout_sha256=sha(out/'heldout_512.json'),gdpa1_sha256=sha(DATA),parent=str(args.parent)))
    print(json.dumps(totals),flush=True)


if __name__=='__main__':
    main()
