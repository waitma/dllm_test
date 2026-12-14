"""Independently qualify VHH cleanup and candidate representative exports.

Activate /project_c20250601/251105016/conda/envs/pllm; from the repository run:
  USE_TF=0 python -m scripts.data.verify_vhh_next
Rechecks frozen inputs, every clean candidate's original CSV record, every CDR
cluster membership, exported records and sampled global edit-distance guards.
Produces final_qualification.json; it does not launch training or publish a
mixed-data training index.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from scripts.data.rebuild_v7_from_v5 import ROOT, sha, write
from scripts.data.audit_vhh_next import WORK, INPUT, REGIONS, quality, normalize_reference


def read(name):
    return json.loads((WORK/name).read_text())


def verify_origins(frame):
    columns=['vhh_seq','cleaned_seq','source']+list(REGIONS)
    count=0
    for path,subset in frame.groupby('annotation_parent_path',sort=False):
        assert Path(path).is_absolute()
        subset=subset.set_index('annotation_parent_row',verify_integrity=True)
        row_numbers=np.sort(subset.index.to_numpy(dtype=np.int64))
        start=2
        for batch in pd.read_csv(path,chunksize=200000,keep_default_na=False):
            selected=row_numbers[(row_numbers>=start)&(row_numbers<start+len(batch))]
            if len(selected):
                actual=batch.iloc[selected-start][columns].reset_index(drop=True)
                expected=subset.loc[selected,columns].reset_index(drop=True)
                assert actual.equals(expected), (path,start)
                count+=len(selected)
            start+=len(batch)
        assert not len(row_numbers) or row_numbers[-1]<start
    assert count==len(frame)
    return count


def verify_cluster(mode,identity):
    values=(WORK/(mode+'_cluster_input.txt')).read_text().splitlines()
    assert values==sorted(set(values))
    mapping=np.fromfile(WORK/f'{mode}_{identity}.u32',dtype=np.uint32)
    receipt=read(f'{mode}_{identity}.json')
    assert receipt['identity']['input_sha256']==sha(WORK/(mode+'_cluster_input.txt'))
    assert receipt['identity']['binary_sha256']==sha(WORK/'cluster_vhh_cdr')
    assert receipt['mapping_sha256']==sha(WORK/f'{mode}_{identity}.u32')
    assert len(mapping)==len(values)
    assert np.array_equal(mapping[mapping],mapping)
    parts=[s.split('|') for s in values]
    loops=len(parts[0])
    assert loops==(1 if mode=='h3' else 3)
    for k in range(loops):
        strings=[s[k] for s in parts]
        lengths=np.fromiter(map(len,strings),dtype=np.uint16,count=len(strings))
        width=max(lengths)
        encoded=np.asarray(strings,dtype=f'S{width}').view(np.uint8).reshape(len(strings),width)
        for start in range(0,len(strings),100000):
            end=min(start+100000,len(strings)); chosen=mapping[start:end]
            assert np.array_equal(lengths[start:end],lengths[chosen])
            distances=(encoded[start:end]!=encoded[chosen]).sum(axis=1)
            assert bool(np.all(100*distances<=(100-identity)*lengths[start:end]))
    representatives=int((mapping==np.arange(len(mapping))).sum())
    assert representatives==receipt['representatives']
    return dict(mode=mode,identity_percent=identity,input_strings=len(mapping),
                representatives=representatives,every_membership_verified=True)


def verify_guard():
    references=(WORK/'protected_h3.txt').read_text().splitlines()
    queries=(WORK/'candidate_h3.txt').read_text().splitlines()
    flags=np.fromfile(WORK/'protected_h3_flags.u8',dtype=np.uint8)
    receipt=read('near_guard.json')
    assert receipt['identity']['reference_sha256']==sha(WORK/'protected_h3.txt')
    assert receipt['identity']['query_sha256']==sha(WORK/'candidate_h3.txt')
    assert receipt['flags_sha256']==sha(WORK/'protected_h3_flags.u8')
    assert receipt['identity']['binary_sha256']==sha(WORK/'edit80_filter')
    assert len(flags)==len(queries)
    buckets=defaultdict(list)
    for value in references: buckets[len(value)].append(value)
    rng=np.random.default_rng(4205)
    picked=[]
    for label in (0,1):
        positions=np.flatnonzero(flags==label)
        picked.extend(rng.choice(positions,min(128,len(positions)),replace=False).tolist())
    for i in picked:
        query=queries[i];n=len(query);hit=False
        for m,values in buckets.items():
            k=max(n,m)//5
            if abs(n-m)<=k and process.extractOne(query,values,scorer=Levenshtein.distance,score_cutoff=k) is not None:
                hit=True;break
        assert hit==bool(flags[i]),i
    return dict(all_unique_query_h3=len(queries),protected_reference_h3=len(references),
                independent_exhaustive_samples=len(picked),distance_library='RapidFuzz Levenshtein by exact reference length')


def verify_reader(frame):
    import torch
    from dllm.pipelines.immune_llada.data.records import BioSeqChain,BioSeqRecord,CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
    from dllm.pipelines.immune_llada.fixed_chain.v9_bert import V9Collator,corrupt
    index=json.loads((ROOT/'output/immune_v9_all_benchmarks_exact_20261103/data/index.json').read_text())
    config=FixedChainConfig(**json.loads((Path(index['data_dir'])/'immune_config.json').read_text()))
    family=json.loads(Path(index['family_spec']).read_text())
    collator=V9Collator(config,family_spec=family)
    picked=frame.groupby('source',sort=True).head(4)
    extremes=frame.loc[[frame.cleaned_seq.str.len().idxmin(),frame.cleaned_seq.str.len().idxmax()]]
    picked=pd.concat([picked,extremes]).drop_duplicates('candidate_id')
    rows=[BioSeqRecord([BioSeqChain(r.cleaned_seq,'nanobody_vhh',regions={k:getattr(r,k) for k in REGIONS})],
                      'nanobody','vhh_candidate','train',metadata={'relation_supervised':False})
          for r in picked.itertuples(index=False)]
    torch.set_num_threads(2)
    batch=collator(rows)
    noisy=corrupt(batch,collator.tokenizer,torch.Generator().manual_seed(4205))
    assert not batch['explicit_relation_mask'].any()
    assert not batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light']).any()
    assert noisy['labels'].ne(-100).any()
    for i,row in enumerate(rows):
        assert int(batch['receptor_residue_mask'][i].sum())==len(row.chains[0].sequence)
    return dict(status='passed',samples=len(rows),actual_v9_collator=True,
                single_vhh_no_light_chain=True,unlabeled_has_no_binding_target=True,
                original_config_sha256=sha(Path(index['data_dir'])/'immune_config.json'))


def main():
    print('VERIFY inputs',flush=True)
    inv,prep,clean=read('inventory.json'),read('preparation.json'),read('cleaning.json')
    for receipt in (inv,read('references.json'),read('supplement_inputs.json')):
        for path,digest in receipt.get('inputs',{}).items(): assert sha(path)==digest,path
    assert sha(INPUT)==inv['input_sha256']
    for path,digest in inv['outputs'].items(): assert sha(path)==digest,path
    for path,digest in prep['outputs'].items(): assert sha(path)==digest,path
    for path,digest in read('existing_binding_controls.json').items(): assert sha(path)==digest,path
    from scripts.downstream.audit_v9_all_benchmarks import verify_banks
    registry=verify_banks()
    assert prep['before_exact_dedup']==prep['exact_unique_sequences']+prep['removed_exact_duplicate_observations']
    assert prep['exact_unique_sequences']==prep['quarantined_ambiguous_camelid_only']+prep['exact_protected_sequences']+prep['exact_clean_candidates']
    assert clean['before_near_guard']==clean['clean_sequences']+clean['excluded_near_protected_h3']==prep['exact_clean_candidates']
    assert sha(WORK/'exact_clean_candidates.parquet')==clean['exact_candidates_sha256']
    assert sha(WORK/'clean_candidates.parquet')==clean['clean_candidates_sha256']
    frame=pd.read_parquet(WORK/'clean_candidates.parquet')
    assert len(frame)==clean['clean_sequences'] and frame.cleaned_seq.is_unique
    assert frame.candidate_id.is_unique and frame.vhh_identity_tier.eq('source_declared_vhh').all()
    protected=set(pd.read_parquet(WORK/'protected_sequences.parquet').normalized_sequence)
    query_values=(WORK/'candidate_h3.txt').read_text().splitlines()
    flags=np.fromfile(WORK/'protected_h3_flags.u8',dtype=np.uint8)
    blocked={s for s,v in zip(query_values,flags) if v}
    assert not frame.CDR3.isin(blocked).any()
    for start in range(0,len(frame),100000):
        chunk=frame.iloc[start:start+100000]
        assert all(mask.all() for mask in quality(chunk).values())
        assert not chunk.cleaned_seq.map(normalize_reference).isin(protected).any()
        assert all(domain in raw for domain,raw in zip(chunk.cleaned_seq,chunk.vhh_seq))
    print('VERIFY original CSV records',len(frame),flush=True)
    origins=verify_origins(frame)
    reader=verify_reader(frame)
    print('VERIFY global edit guard',flush=True)
    guard=verify_guard()
    comparisons=[]
    for mode in ('h3','three_cdr'):
        for identity in (95,90,80):
            result=verify_cluster(mode,identity);comparisons.append(result)
            print('VERIFY clusters',mode,identity,result['representatives'],flush=True)
    source=frame.set_index('candidate_id',verify_integrity=True)
    exports=read('candidate_exports.json')
    policy=read('processing_policy.json')
    primary_key=exports['recommended_primary']
    assert primary_key==policy['training_redundancy']['primary']
    assert primary_key not in policy['training_redundancy']['alternatives']
    primary=[spec for spec in exports['datasets']
             if f"{spec['mode']}_{spec['identity_percent']}"==primary_key]
    assert len(primary)==1
    primary=primary[0]
    export_checks=[]
    for spec in exports['datasets']:
        assert sha(spec['path'])==spec['sha256']
        selected=pd.read_parquet(spec['path'])
        assert len(selected)==spec['records']
        columns=list(frame.columns)
        expected=source.loc[selected.candidate_id,columns if 'candidate_id' not in columns else [c for c in columns if c!='candidate_id']]
        actual=selected[[c for c in columns if c!='candidate_id']]
        assert expected.reset_index(drop=True).equals(actual.reset_index(drop=True))
        keys=selected.CDR3 if spec['mode']=='h3' else selected.CDR1+'|'+selected.CDR2+'|'+selected.CDR3
        assert keys.is_unique and list(keys)==list(selected.cluster_representative_key)
        export_checks.append(dict(mode=spec['mode'],identity_percent=spec['identity_percent'],records=len(selected),all_records_unchanged=True))
    control=read('full_length_control.json')
    assert sha(WORK/'full_length_input.fasta')==control['input_sha256']
    assert sha(WORK/'full95_cluster.tsv')==control['cluster_tsv_sha256']
    digest=hashlib.sha256()
    for i,seq in enumerate(frame.cleaned_seq): digest.update(f'>s{i}\n{seq}\n'.encode())
    assert digest.hexdigest()==control['input_sha256']
    labeled=read('labeled_audit.json')
    assert sha(labeled['original_index'])==labeled['original_index_sha256']
    assert sha(WORK/'labeled_vhh_candidate_kept.jsonl')==labeled['kept_sha256']
    assert sha(WORK/'labeled_vhh_candidate_removed.jsonl')==labeled['ledger_sha256']
    retained=0
    queries=(WORK/'labeled_h3_queries.txt').read_text().splitlines()
    label_flags=np.fromfile(WORK/'labeled_h3_guard.u8',dtype=np.uint8)
    label_flags=dict(zip(queries,label_flags))
    reference_buckets=defaultdict(list)
    for h3 in (WORK/'protected_h3.txt').read_text().splitlines(): reference_buckets[len(h3)].append(h3)
    label_index=json.loads(Path(labeled['original_index']).read_text())
    with (WORK/'labeled_vhh_candidate_kept.jsonl').open('rb') as target:
        for spec in label_index['shards']:
            if spec['source'] not in ('avida_hil6','avida_htnfa','inferred_antigen_nb'): continue
            assert sha(spec['path'])==spec['sha256']
            with open(spec['path'],'rb') as parent:
                for raw in parent:
                    row=json.loads(raw)
                    chains=dict(zip(row['chain_roles'],row['chains']))
                    h3=row['identifiers']['heavy_h3_core']
                    blocked=bool(label_flags[h3]) or normalize_reference(chains['nanobody_vhh']) in protected
                    if blocked: continue
                    assert target.readline()==raw
                    n=len(h3)
                    for m,values in reference_buckets.items():
                        k=max(n,m)//5
                        if abs(n-m)<=k:
                            assert process.extractOne(h3,values,scorer=Levenshtein.distance,score_cutoff=k) is None
                    retained+=1
        assert not target.read(1)
    assert retained==labeled['kept'] and labeled['records']==labeled['kept']+labeled['removed']
    # Delivery binds this report; exclude it to avoid a circular hash dependency.
    artifacts=[p for p in WORK.glob('*.json')
               if p.name not in ('final_qualification.json','delivery_verification.json')]
    artifacts += [Path(x['path']) for x in exports['datasets']]
    artifacts += [ROOT/'scripts/data/audit_vhh_next.py',ROOT/'scripts/data/annotate_vhh_next.py',
                  ROOT/'scripts/data/cluster_vhh_cdr.cpp',Path(__file__),
                  ROOT/'scripts/tests/immune_llada/test_vhh_next.py']
    artifacts += [WORK/n for n in ('supplement_annotated.csv','unresolved_references_annotated.csv',
                  'protected_h3.txt','candidate_h3.txt','protected_h3_flags.u8',
                  'protected_region_projection.parquet','unresolved_references.csv')]
    result=dict(status='passed',timestamp=datetime.now(timezone.utc).isoformat(),
        candidate_records=len(frame),all_candidate_original_rows_verified=origins,
        benchmark_sources_rehashed=len(registry['inputs']),guard=guard,native_reader=reader,
        cluster_memberships=comparisons,exports=export_checks,
        primary_selection=dict(key=primary_key,mode=primary['mode'],
            identity_percent=primary['identity_percent'],records=primary['records'],
            path=primary['path'],sha256=primary['sha256'],policy_consistent=True),
        strict_labeled_kept=retained,old_bindings_preserved=True,training_started=False,
        limits=['Exact Hamming clustering compares equal-length loops. Global-edit80 reference filtering handles indels separately.',
          'Existing source-declared VHH identity and existing numbering were checked, not replaced with an experimentally validated VHH classifier.',
          'References with missing/failed heavy-domain numbering have exact sequence protection only unless explicit observed CDR3 is available.',
          'This is a verified candidate pool, not a published mixed-data training release or a certified joint future train/validation split.'],
        artifacts={str(p):sha(p) for p in artifacts})
    write(WORK/'final_qualification.json',result)
    print('PASSED',len(frame),'clean candidate records',flush=True)


if __name__=='__main__': main()
