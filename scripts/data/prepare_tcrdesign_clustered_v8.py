"""Keep original junction80 representatives, remove only the 2M training cap.

Activate pllm; from /project_c20250601/251105016/project/dllm_test run:
  USE_TF=0 python -m scripts.data.prepare_tcrdesign_clustered_v8 --workers 12
Builds a child of the accepted alpha release. Never reads unclustered training rows.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.data import prepare_tcrdesign_single_v8 as b
from scripts.research.bert_mlm_data import sha,write_json
from scripts.research.bert_mlm_v8_data import release_binding

ROOT=b.ROOT
WORK=ROOT/'output/tcrdesign_clustered_v8_20261028'
OUTPUT=ROOT/'data/prepared/immune_v8_tcrdesign_clustered_20261028'
CLUSTER=ROOT/'data/tcr_repertoire_junc80/work'
REPORT=ROOT/'data/tcr_repertoire_junc80/dataset/build_report.json'

def setup():
    b.setup('beta')
    b.WORK=WORK;b.OUTPUT=OUTPUT;b.RAW=CLUSTER
    b.BETA_SOURCE='tcrdesign_beta_repertoire_clustered'
    WORK.mkdir(parents=True,exist_ok=True)

def bucket(j):
    return int(hashlib.sha1(('42|junc80|'+j).encode()).hexdigest(),16)%1000000

def candidates(workers):
    if (WORK/'candidates.json').exists():return
    release_binding(b.PARENT)
    protect=b.protection(workers)
    blocked=set((CLUSTER/'blocked_cores.txt').read_text().splitlines())
    old_valid=set((CLUSTER/'valid_reps.txt').read_text().splitlines())
    old_holdout=set((CLUSTER/'holdout_reps.txt').read_text().splitlines())
    old_sample=set((CLUSTER/'train_reps.txt').read_text().splitlines())
    assert len(old_sample)==2000000
    excluded=protect['valid']['cdr3b']|{b.raw_core(s) for s in old_valid|old_holdout}
    banks=json.loads(b.BANKS.read_text());refs=set(blocked)
    for bank in banks.values():
        refs.update(bank.get('cdr3b',[]))
        refs.update(s.split('|')[1] for s in bank.get('ab',[]))
        refs.update(s.split('|')[0] for s in bank.get('bp',[]))
    refs={s for s in refs if s and set(s)<=b.AA}
    (WORK/'references.txt').write_text('\n'.join(sorted(refs))+'\n')
    peps=set().union(*(set(x.get('peptide',[])) for x in banks.values()))
    (WORK/'peptide_references.txt').write_text('\n'.join(sorted(peps))+'\n')
    counts=Counter();chunks=[];handle=None;seen=set();unique_junctions=set()
    with (CLUSTER/'kept_junctions.txt').open() as src,(WORK/'queries.txt').open('w') as queries:
        for i,line in enumerate(src):
            j=line.strip();core=b.raw_core(j);counts['cluster_representatives']+=1
            assert j not in unique_junctions;unique_junctions.add(j)
            assert j and set(j)<=b.AA and len(core)>=4
            if core in blocked:counts['legacy_exact_blocked']+=1;continue
            slot=bucket(j)
            if slot<5000:
                assert j in old_valid;old_valid.remove(j);counts['original_valid']+=1;continue
            if slot<10000:
                assert j in old_holdout;old_holdout.remove(j);counts['original_holdout']+=1;continue
            counts['train_before_cap']+=1;old_sample.discard(j)
            if core in excluded:counts['held_out_core']+=1;continue
            if core in seen:counts['exact_duplicate_core']+=1;continue
            seen.add(core)
            if core in protect['train']['cdr3b']:counts['already_observed_parent_train']+=1;continue
            r=dict(j=j,core=core,file='kept_junctions.txt',row=i,ep='',mhc='',label='',split='train')
            if counts['candidate']%100000==0:
                if handle:handle.close()
                path=WORK/f'candidates-{len(chunks):05d}.jsonl';chunks.append(str(path));handle=path.open('w')
            handle.write(json.dumps(r,separators=(',',':'))+'\n');queries.write(core+'\n');counts['candidate']+=1
    if handle:handle.close()
    assert not old_valid and not old_holdout and not old_sample
    assert counts['cluster_representatives']==4373090 and counts['train_before_cap']==4329261
    paths=[CLUSTER/n for n in ('kept_junctions.txt','train_reps.txt','valid_reps.txt','holdout_reps.txt','blocked_cores.txt')]+[REPORT]
    write_json(WORK/'candidates.json',dict(counts=dict(counts),chunks={p:sha(p) for p in chunks},raw_sha256={str(p):sha(p) for p in paths},
        parent_index_sha256=sha(b.PARENT_INDEX),banks_sha256=sha(b.BANKS),protection_sha256=sha(b.BASE/'parent_protection.pkl'),
        query_sha256=sha(WORK/'queries.txt'),references_sha256=sha(WORK/'references.txt'),peptide_references_sha256=sha(WORK/'peptide_references.txt'),
        test_rule='integer global Levenshtein distance * 5 <= max lengths; anchor-free CDR3',
        no_clustering=False,clustering='existing full-junction length-bucketed 80% Hamming Hobohm-1 representatives, unchanged',
        no_train_cap=True,old_sample_is_subset=True,original_valid_holdout_exactly_reproduced=True,extra_beta_VJ_added=False))
    print('CLUSTERED CANDIDATES',dict(counts),flush=True)

def audit():
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein
    c=json.loads((WORK/'candidates.json').read_text());s=json.loads((WORK/'selection.json').read_text())
    for p,h in c['raw_sha256'].items():assert sha(p)==h
    def records():
        for p,h in c['chunks'].items():
            assert sha(p)==h
            with open(p) as f:
                for line in f:yield json.loads(line)
    iterator=iter(records());current=next(iterator,None);n=0
    with (CLUSTER/'kept_junctions.txt').open() as f:
        for i,line in enumerate(f):
            if current is not None and current['row']==i:
                j=line.strip();assert current['j']==j and current['core']==b.raw_core(j)
                assert current['file']=='kept_junctions.txt' and current['split']=='train' and bucket(j)>=10000
                n+=1;current=next(iterator,None)
    assert current is None and n==c['counts']['candidate']
    assert sha(WORK/'flags.bin')==s['flags_sha256']
    flags=np.fromfile(WORK/'flags.bin',dtype='u1');assert len(flags)==n
    picks=set(np.linspace(0,n-1,min(n,1024),dtype=int).tolist());queries=[];expected=[]
    with (WORK/'queries.txt').open() as f:
        for i,line in enumerate(f):
            if i in picks:queries.append(line.strip());expected.append(flags[i])
    refs=(WORK/'references.txt').read_text().splitlines();lengths=np.asarray(list(map(len,refs)));actual=[]
    for i in range(0,len(queries),128):
        q=queries[i:i+128];dist=process.cdist(q,refs,scorer=Levenshtein.distance,dtype=np.int16,workers=8)
        actual.extend((5*dist<=np.maximum(np.asarray(list(map(len,q)))[:,None],lengths[None,:])).any(1))
    assert np.array_equal(expected,actual)
    write_json(WORK/'cluster_provenance_audit.json',dict(status='passed',candidate_records=n,all_candidates_from_original_representatives=True,
        original_split_preserved=True,old_sample_is_subset=True,no_extra_unclustered_beta_or_beta_VJ=True,
        filter_spread_sample=len(queries),integer_distance_mismatches=0,candidates_sha256=sha(WORK/'candidates.json'),selection_sha256=sha(WORK/'selection.json')))
    print('CLUSTER PROVENANCE PASSED',n,flush=True)

def export(workers):
    b.export(workers)
    # Bind the retained clustering policy explicitly before acceptance is created.
    path=OUTPUT/'dataset_manifest.json';manifest=json.loads(path.read_text());exp=manifest['single_chain_expansion']
    if 'cluster_policy' not in exp:
        assert not (OUTPUT/'verification.json').exists()
        exp['cluster_policy']=dict(representatives=str(CLUSTER/'kept_junctions.txt'),representatives_sha256=sha(CLUSTER/'kept_junctions.txt'),
            train_representatives_before_test_filter=4329261,retain_original_valid_holdout=True,no_train_cap=True,
            extra_beta_VJ_added=False,source=b.BETA_SOURCE)
        write_json(path,manifest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=12)
    p.add_argument('--stage',choices=['all','candidates','filter','export','verify','index','audit'],default='all');args=p.parse_args();setup()
    if (OUTPUT/'SUPERSEDED.json').exists():
        raise SystemExit('This clustered release is now V9. Use scripts.data.publish_tcrdesign_v9 and its V9 index.')
    for name,fn in [('candidates',candidates),('filter',b.filter_candidates),('audit',lambda _:audit()),('export',export),('verify',b.verify),('index',b.index)]:
        if args.stage in ('all',name):fn(args.workers)
