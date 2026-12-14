"""Build an indel-aware VHH candidate child with the legacy full-heavy95 guard.

Activate /project_c20250601/251105016/conda/envs/pllm; from the repository run:
  USE_TF=0 python -m scripts.data.audit_vhh_indel run
Stages: freeze, full95, cluster, export, verify. Parent candidates/receipts and
existing V9/V10 bindings are immutable. No mixed training index is published.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from scripts.data.rebuild_v7_from_v5 import ROOT, sha, write
from scripts.data.audit_vhh_next import WORK as PARENT, normalize_reference

WORK = ROOT/'output/vhh_indel_full95_20261105'
MMSEQS = Path('/project_c20250601/251105016/conda/envs/flow/bin/mmseqs')
PRIMARY = 'full95_guard_three_cdr_edit80'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(name):
    return json.loads((WORK/name).read_text())


def check_files(files):
    for path,digest in files.items():
        assert Path(path).is_absolute() and sha(path)==digest,path


def freeze():
    WORK.mkdir(parents=True,exist_ok=True)
    if (WORK/'binding.json').exists():
        check_files(read('binding.json')['inputs'])
        return
    qualification=json.loads((PARENT/'final_qualification.json').read_text())
    delivery=json.loads((PARENT/'delivery_verification.json').read_text())
    assert qualification['status']=='passed'
    assert sha(PARENT/'final_qualification.json')==delivery['final_qualification_sha256']
    check_files(qualification['artifacts'])
    controls=json.loads((PARENT/'existing_binding_controls.json').read_text())
    check_files(controls)
    inputs={str(PARENT/name):sha(PARENT/name) for name in (
        'final_qualification.json','delivery_verification.json','cleaning.json',
        'clean_candidates.parquet','references.json','protected_sequences.parquet',
        'protected_h3.txt','existing_binding_controls.json','full_length_control.json')}
    write(WORK/'binding.json',dict(status='passed',timestamp=stamp(),parent=str(PARENT),
        inputs=inputs,existing_binding_controls=controls,parent_records=qualification['candidate_records']))
    policy=dict(schema='immune.vhh_candidates.indel_full95.v1',timestamp=stamp(),
        parent=str(PARENT),primary=PRIMARY,
        inherited='All parent source/QC/exact/H3-global-edit80 heldout protections are retained.',
        full95_guard=dict(target='Protected source/benchmark receptor sequences, independent of antigen/label',
            algorithm='Frozen joint MMseqs2 easy-linclust with query and protected sequences',
            identity=0.95,coverage=0.8,coverage_mode=0,cluster_mode=1,
            decision='Exclude each candidate in a cluster containing any protected sequence.',
            limitation='Operational cluster membership, not an exhaustive pairwise identity certificate.'),
        training_redundancy=dict(metric='Global normalized Levenshtein',identity_percent=80,
            integer_rule='5*distance <= max(query_length,representative_length)',
            regions=['CDR1','CDR2','CDR3'],combination='ALL three loop comparisons must pass to absorb a member.',
            different_lengths_compared=True,algorithm='Deterministic lexicographic Hobohm-1 with lossless segment indexes',
            limitation='Representative-centered clusters do not certify a future joint mixed-data train/validation split.'),
        internal_full95_dedup=False,
        internal_full95_note='The parent full-domain95 experiment is a redundancy control, not the heldout guard and not applied here as a second internal representative filter.',
        label_policy='Unlabeled domains remain unlabeled. Parent labeled VHH candidates remain separate and are not requalified by this child.',
        training_started=False,existing_bindings_unchanged=True,
        future_gate='New mixed-data index, joint train/validation checks and train-only family fitting are still required.')
    write(WORK/'processing_policy.json',policy)
    print('FROZEN',qualification['candidate_records'],'parent candidates',flush=True)


def full95():
    binding=read('binding.json');check_files(binding['inputs'])
    receipt=WORK/'full95_guard.json'
    if receipt.exists():
        check_files(read(receipt.name)['outputs']);return
    frame=pd.read_parquet(PARENT/'clean_candidates.parquet')
    queries=frame.cleaned_seq.map(normalize_reference)
    refs=pd.read_parquet(PARENT/'protected_sequences.parquet').normalized_sequence
    # With bidirectional coverage80, references outside this length window
    # cannot have a qualifying alignment to any current candidate.
    lower=(4*queries.str.len().min()+4)//5;upper=5*queries.str.len().max()//4
    eligible=refs[refs.str.len().between(lower,upper)]
    references=set(eligible)
    sequences=sorted(set(queries)|references)
    text=WORK/'full95_joint_sequences.txt';fasta=WORK/'full95_joint.fasta'
    text.write_text('\n'.join(sequences)+'\n')
    with fasta.open('w') as handle:
        for i,seq in enumerate(sequences):handle.write(f'>s{i}\n{seq}\n')
    prefix=WORK/'full95_joint'
    command=[str(MMSEQS),'easy-linclust',str(fasta),str(prefix),str(WORK/'full95_tmp'),
        '--min-seq-id','0.95','-c','0.8','--cov-mode','0','--cluster-mode','1',
        '--threads','16','--remove-tmp-files','1']
    started=time.monotonic()
    print('FULL95 joint sequences',len(sequences),'protected references',len(references),flush=True)
    with (WORK/'full95_mmseqs.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    tsv=WORK/'full95_joint_cluster.tsv'
    mapping=np.full(len(sequences),-1,dtype=np.int32)
    with tsv.open() as handle:
        for line in handle:
            rep,member=line.rstrip().split('\t');i,j=int(rep[1:]),int(member[1:])
            assert mapping[j]==-1;mapping[j]=i
    assert bool(np.all(mapping>=0)) and np.array_equal(mapping[mapping],mapping)
    protected_groups={}
    for i,seq in enumerate(sequences):
        if seq in references:protected_groups.setdefault(int(mapping[i]),seq)
    lookup=dict(zip(sequences,mapping.tolist()))
    groups=queries.map(lookup)
    blocked=groups.isin(protected_groups)
    removed=frame.loc[blocked].copy()
    removed['full95_cluster_representative']=groups[blocked].map(lambda i:f's{i}')
    removed['protected_cluster_member']=groups[blocked].map(protected_groups)
    frame.loc[~blocked].to_parquet(WORK/'full95_kept.parquet',index=False)
    removed.to_parquet(WORK/'full95_removed.parquet',index=False)
    blocked.to_numpy(dtype=np.uint8).tofile(WORK/'full95_flags.u8')
    np.save(WORK/'full95_joint_mapping.npy',mapping)
    outputs={str(WORK/name):sha(WORK/name) for name in (
        'full95_joint_sequences.txt','full95_joint.fasta','full95_joint_cluster.tsv',
        'full95_joint_mapping.npy','full95_flags.u8','full95_kept.parquet','full95_removed.parquet')}
    write(receipt,dict(status='passed',timestamp=stamp(),input_candidates=len(frame),
        protected_sequences_total=len(refs),protected_length_eligible=len(references),
        protected_length_window=[int(lower),int(upper)],joint_unique_sequences=len(sequences),
        removed=int(blocked.sum()),kept=int((~blocked).sum()),
        command=command,binary_sha256=sha(MMSEQS),elapsed_seconds=time.monotonic()-started,
        outputs=outputs,scope=read('processing_policy.json')['full95_guard']))
    print('FULL95 kept',int((~blocked).sum()),'removed',int(blocked.sum()),flush=True)


def cluster():
    guard=read('full95_guard.json');check_files(guard['outputs'])
    receipt=WORK/'three_cdr_edit80.json'
    if receipt.exists():
        check_files(read(receipt.name)['outputs']);return
    frame=pd.read_parquet(WORK/'full95_kept.parquet',columns=['CDR1','CDR2','CDR3'])
    values=sorted(set(frame.CDR1+'|'+frame.CDR2+'|'+frame.CDR3))
    inp=WORK/'three_cdr_edit80_input.txt';inp.write_text('\n'.join(values)+'\n')
    binary=WORK/'cluster_vhh_cdr_edit'
    compile_command=['g++','-O3','-std=c++17','-fopenmp',str(ROOT/'scripts/data/cluster_vhh_cdr_edit.cpp'),'-o',str(binary)]
    subprocess.run(compile_command,check=True)
    out=WORK/'three_cdr_edit80.u32';command=[str(binary),str(inp),'80',str(out),'16']
    started=time.monotonic()
    print('CDR EDIT80 input tuples',len(values),flush=True)
    with (WORK/'three_cdr_edit80.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    mapping=np.fromfile(out,dtype=np.uint32)
    assert len(mapping)==len(values) and bool(np.all(mapping<=np.arange(len(mapping))))
    assert np.array_equal(mapping[mapping],mapping)
    count=int((mapping==np.arange(len(mapping))).sum())
    write(receipt,dict(status='passed',timestamp=stamp(),input_domains=len(frame),input_tuples=len(values),
        representatives=count,command=command,compile_command=compile_command,
        elapsed_seconds=time.monotonic()-started,source_sha256=sha(ROOT/'scripts/data/cluster_vhh_cdr_edit.cpp'),
        outputs={str(path):sha(path) for path in (inp,binary,out)}))
    print('CDR EDIT80 representatives',count,flush=True)


def export():
    receipt=WORK/'candidate_exports.json'
    if receipt.exists():
        check_files(read(receipt.name)['outputs']);return
    check_files(read('three_cdr_edit80.json')['outputs'])
    frame=pd.read_parquet(WORK/'full95_kept.parquet').sort_values('cleaned_seq',kind='stable')
    values=(WORK/'three_cdr_edit80_input.txt').read_text().splitlines()
    mapping=np.fromfile(WORK/'three_cdr_edit80.u32',dtype=np.uint32)
    keys=frame.CDR1+'|'+frame.CDR2+'|'+frame.CDR3
    reps={values[i] for i in np.flatnonzero(mapping==np.arange(len(mapping)))}
    selected=frame.loc[keys.isin(reps)].copy()
    selected['cluster_representative_key']=keys[keys.isin(reps)]
    selected=selected.drop_duplicates('cluster_representative_key',keep='first')
    assert len(selected)==len(reps)==read('three_cdr_edit80.json')['representatives']
    path=WORK/'vhh_full95_guard_three_cdr_edit80_representatives.parquet'
    selected.to_parquet(path,index=False)
    spec=dict(key=PRIMARY,path=str(path),records=len(selected),sha256=sha(path),
        source_counts=selected.source.value_counts().to_dict())
    write(receipt,dict(status='passed',timestamp=stamp(),primary=PRIMARY,dataset=spec,
        outputs={str(path):spec['sha256']},training_started=False,existing_bindings_unchanged=True))
    print('EXPORTED',len(selected),flush=True)


def verify():
    print('VERIFY inherited qualification and controls',flush=True)
    binding=read('binding.json');check_files(binding['inputs']);check_files(binding['existing_binding_controls'])
    parent_q=json.loads((PARENT/'final_qualification.json').read_text());check_files(parent_q['artifacts'])
    refs_receipt=json.loads((PARENT/'references.json').read_text());check_files(refs_receipt['inputs'])
    from scripts.downstream.audit_v9_all_benchmarks import verify_banks
    registry=verify_banks()
    guard=read('full95_guard.json');check_files(guard['outputs']);assert sha(MMSEQS)==guard['binary_sha256']
    cluster_receipt=read('three_cdr_edit80.json');check_files(cluster_receipt['outputs'])
    exports=read('candidate_exports.json');check_files(exports['outputs'])
    engineering=read('engineering_checks.json')
    assert engineering['status']=='passed' and engineering['failures']==0
    check_files(engineering['outputs']);check_files(engineering['sources'])
    policy=read('processing_policy.json');assert policy['primary']==exports['primary']==PRIMARY
    frame=pd.read_parquet(PARENT/'clean_candidates.parquet')
    sequences=(WORK/'full95_joint_sequences.txt').read_text().splitlines()
    assert sequences==sorted(set(sequences))
    refs=set(pd.read_parquet(PARENT/'protected_sequences.parquet').normalized_sequence)
    compatible={s for s in refs if guard['protected_length_window'][0]<=len(s)<=guard['protected_length_window'][1]}
    assert len(compatible)==guard['protected_length_eligible']
    queries=frame.cleaned_seq.map(normalize_reference)
    assert sequences==sorted(set(queries)|compatible)
    mapping=np.load(WORK/'full95_joint_mapping.npy')
    replay=np.full(len(sequences),-1,dtype=np.int32)
    with (WORK/'full95_joint_cluster.tsv').open() as handle:
        for line in handle:
            rep,member=line.rstrip().split('\t');i,j=int(rep[1:]),int(member[1:])
            assert replay[j]==-1;replay[j]=i
    assert bool(np.all(replay>=0)) and np.array_equal(replay,mapping)
    protected={int(mapping[i]) for i,s in enumerate(sequences) if s in compatible}
    lookup=dict(zip(sequences,mapping.tolist()))
    expected_flags=queries.map(lookup).isin(protected).to_numpy()
    assert np.array_equal(expected_flags,np.fromfile(WORK/'full95_flags.u8',dtype=np.uint8).astype(bool))
    kept=pd.read_parquet(WORK/'full95_kept.parquet')
    assert kept.equals(frame.loc[~expected_flags].reset_index(drop=True))
    removed=pd.read_parquet(WORK/'full95_removed.parquet')
    assert removed[list(frame)].equals(frame.loc[expected_flags].reset_index(drop=True))
    assert guard['removed']==int(expected_flags.sum()) and guard['kept']==len(kept)
    del frame,mapping,replay,lookup,sequences
    print('VERIFY every CDR membership',flush=True)
    values=(WORK/'three_cdr_edit80_input.txt').read_text().splitlines()
    assert values==sorted(set(kept.CDR1+'|'+kept.CDR2+'|'+kept.CDR3))
    mapping=np.fromfile(WORK/'three_cdr_edit80.u32',dtype=np.uint32)
    assert np.array_equal(mapping[mapping],mapping) and bool(np.all(mapping<=np.arange(len(mapping))))
    parts=[s.split('|') for s in values]
    changed_lengths=0
    for i,j in enumerate(mapping):
        changed_lengths+=any(len(a)!=len(b) for a,b in zip(parts[i],parts[j]))
        assert all(5*Levenshtein.distance(a,b)<=max(len(a),len(b)) for a,b in zip(parts[i],parts[j])),i
    reps=np.flatnonzero(mapping==np.arange(len(mapping)))
    assert len(reps)==cluster_receipt['representatives']
    # Exhaustive comparison against every earlier representative for real
    # sampled tuples independently tests that the candidate index misses no hit.
    rng=np.random.default_rng(5405)
    samples=rng.choice(len(values),min(128,len(values)),replace=False)
    rep_strings=[[parts[i][k] for i in reps] for k in range(3)]
    rep_lengths=[np.fromiter(map(len,strings),dtype=np.int16,count=len(reps)) for strings in rep_strings]
    for i in samples:
        positions=np.flatnonzero(reps<i)
        for k in range(3):
            if not len(positions):break
            q=parts[i][k]
            strings=[rep_strings[k][j] for j in positions]
            distances=process.cdist([q],strings,scorer=Levenshtein.distance,dtype=np.int16,workers=4)[0]
            positions=positions[5*distances<=np.maximum(len(q),rep_lengths[k][positions])]
        assert bool(len(positions))==bool(mapping[i]!=i),int(i)
    print('VERIFY exported original records and native reader',flush=True)
    selected=pd.read_parquet(exports['dataset']['path'])
    source=kept.set_index('candidate_id',verify_integrity=True)
    columns=[c for c in kept.columns if c!='candidate_id']
    assert source.loc[selected.candidate_id,columns].reset_index(drop=True).equals(selected[columns].reset_index(drop=True))
    keys=selected.CDR1+'|'+selected.CDR2+'|'+selected.CDR3
    assert set(keys)=={values[i] for i in reps} and list(keys)==list(selected.cluster_representative_key)
    assert keys.is_unique and len(selected)==exports['dataset']['records']
    expected=kept.sort_values('cleaned_seq',kind='stable').copy()
    expected['cluster_representative_key']=expected.CDR1+'|'+expected.CDR2+'|'+expected.CDR3
    expected=expected[expected.cluster_representative_key.isin(set(keys))].drop_duplicates('cluster_representative_key')
    assert selected.equals(expected.reset_index(drop=True))
    assert selected.source.value_counts().to_dict()==exports['dataset']['source_counts']
    from scripts.data.verify_vhh_next import verify_reader
    reader=verify_reader(selected)
    check_files(binding['existing_binding_controls'])
    artifacts=[p for p in WORK.glob('*.json') if p.name not in ('final_qualification.json','delivery_verification.json')]
    artifacts += [ROOT/'scripts/data/audit_vhh_indel.py',ROOT/'scripts/data/cluster_vhh_cdr_edit.cpp',
                  ROOT/'scripts/tests/immune_llada/test_vhh_indel.py',Path(exports['dataset']['path'])]
    result=dict(status='passed',timestamp=stamp(),primary=exports['dataset'],
        parent_qualification=str(PARENT/'final_qualification.json'),
        original_row_qualification_inherited_by_unchanged_parent_hash=True,
        full95_candidates_replayed=guard['input_candidates'],full95_removed=guard['removed'],full95_kept=len(kept),
        every_cdr_membership_verified=len(mapping),representatives=len(reps),
        different_length_members=int(changed_lengths),real_exhaustive_greedy_samples=len(samples),
        benchmark_sources_rehashed=len(registry['inputs']),native_reader=reader,
        old_bindings_preserved=True,training_started=False,
        limits=[policy['full95_guard']['limitation'],policy['training_redundancy']['limitation'],
                policy['internal_full95_note'],policy['label_policy']],
        artifacts={str(p):sha(p) for p in artifacts})
    write(WORK/'final_qualification.json',result)
    print('PASSED',len(selected),'indel-aware representatives',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','full95','cluster','export','verify','run'])
    args=parser.parse_args()
    stages={'freeze':freeze,'full95':full95,'cluster':cluster,'export':export,'verify':verify}
    if args.stage=='run':
        for stage in stages.values():stage()
    else:stages[args.stage]()


if __name__=='__main__':main()
