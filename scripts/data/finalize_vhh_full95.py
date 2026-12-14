"""Apply the frozen full-domain95 redundancy clusters after per-CDR edit80.

Activate /project_c20250601/251105016/conda/envs/pllm; from the repository run:
  USE_TF=0 python -m scripts.data.finalize_vhh_full95
Requires the indel-aware base candidate qualification to pass first. Exports
one original observed domain per inherited full95 cluster, preserves a removal
ledger and verifies every output row. Does not alter any parent or train index.
"""
from __future__ import annotations

from datetime import datetime,timezone
from pathlib import Path
import json

import numpy as np
import pandas as pd

from scripts.data.rebuild_v7_from_v5 import ROOT,sha,write
from scripts.data.audit_vhh_indel import WORK as BASE,PARENT,check_files

WORK = BASE/'combined95'
KEY = 'full95_protected_three_cdr_edit80_full95_reduced'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    if (WORK/'final_qualification.json').exists():
        existing=json.loads((WORK/'final_qualification.json').read_text())
        binding=json.loads((WORK/'binding.json').read_text())
        assert existing['status']=='passed'
        check_files(existing['artifacts']);check_files(binding['inputs'])
        check_files(binding['existing_binding_controls'])
        print(json.dumps(dict(status='passed',cached=True,retained=existing['retained'])),flush=True)
        return
    qualification=json.loads((BASE/'final_qualification.json').read_text())
    assert qualification['status']=='passed'
    check_files(qualification['artifacts'])
    controls=json.loads((PARENT/'existing_binding_controls.json').read_text());check_files(controls)
    control=json.loads((PARENT/'full_length_control.json').read_text())
    assert sha(PARENT/'full95_cluster.tsv')==control['cluster_tsv_sha256']
    assert sha(PARENT/'full_length_input.fasta')==control['input_sha256']
    parent=pd.read_parquet(PARENT/'clean_candidates.parquet',columns=['candidate_id','cleaned_seq'])
    assert parent.candidate_id.is_unique
    mapping=np.full(len(parent),-1,dtype=np.int32)
    with (PARENT/'full95_cluster.tsv').open() as handle:
        for line in handle:
            representative,member=line.rstrip().split('\t');i,j=int(representative[1:]),int(member[1:])
            assert mapping[j]==-1;mapping[j]=i
    assert bool(np.all(mapping>=0)) and np.array_equal(mapping[mapping],mapping)
    assert len(np.unique(mapping))==control['representatives']
    base_path=Path(qualification['primary']['path'])
    assert sha(base_path)==qualification['primary']['sha256']
    frame=pd.read_parquet(base_path)
    positions=pd.Series(np.arange(len(parent)),index=parent.candidate_id)
    selected_positions=positions.loc[frame.candidate_id].to_numpy()
    assert list(frame.cleaned_seq)==list(parent.iloc[selected_positions].cleaned_seq)
    frame['full95_cluster_id']=[f'parent_full95_s{i}' for i in mapping[selected_positions]]
    frame=frame.sort_values('cleaned_seq',kind='stable').reset_index(drop=True)
    keep=~frame.full95_cluster_id.duplicated(keep='first')
    kept=frame.loc[keep].reset_index(drop=True)
    removed=frame.loc[~keep].copy()
    representatives=kept.set_index('full95_cluster_id').candidate_id
    removed['retained_candidate_id']=removed.full95_cluster_id.map(representatives)
    removed=removed.reset_index(drop=True)
    path=WORK/'vhh_three_cdr_edit80_full95_representatives.parquet'
    ledger=WORK/'full95_internal_removed.parquet'
    kept.to_parquet(path,index=False);removed.to_parquet(ledger,index=False)
    # Re-read every row and independently replay the one-per-cluster choice.
    actual=pd.read_parquet(path);actual_removed=pd.read_parquet(ledger)
    assert actual.equals(kept) and actual_removed.equals(removed)
    assert actual.full95_cluster_id.is_unique and actual.candidate_id.is_unique
    assert len(actual)==frame.full95_cluster_id.nunique()
    assert set(actual.candidate_id).isdisjoint(set(actual_removed.candidate_id))
    assert set(actual.candidate_id)|set(actual_removed.candidate_id)==set(frame.candidate_id)
    base=pd.read_parquet(base_path).set_index('candidate_id',verify_integrity=True)
    columns=[c for c in base.columns]
    assert actual[columns].equals(base.loc[actual.candidate_id,columns].reset_index(drop=True))
    assert actual_removed[columns].equals(base.loc[actual_removed.candidate_id,columns].reset_index(drop=True))
    retained_clusters=actual.set_index('candidate_id').full95_cluster_id
    for chunk in np.array_split(actual_removed,64):
        if len(chunk):
            peers=retained_clusters.loc[chunk.retained_candidate_id]
            assert list(peers)==list(chunk.full95_cluster_id)
    from scripts.data.verify_vhh_next import verify_reader
    reader=verify_reader(actual)
    check_files(controls)
    binding={str(BASE/'final_qualification.json'):sha(BASE/'final_qualification.json'),
             str(base_path):sha(base_path),str(PARENT/'clean_candidates.parquet'):sha(PARENT/'clean_candidates.parquet'),
             str(PARENT/'full_length_control.json'):sha(PARENT/'full_length_control.json'),
             str(PARENT/'full95_cluster.tsv'):sha(PARENT/'full95_cluster.tsv'),
             str(PARENT/'full_length_input.fasta'):sha(PARENT/'full_length_input.fasta')}
    policy=dict(schema='immune.vhh_candidates.combined95.v1',timestamp=stamp(),
        primary=KEY,base_qualification=str(BASE/'final_qualification.json'),
        order=['Inherited source/QC/exact/H3-edit80 protections',
               'Full-heavy95 identity/80% bidirectional coverage protected-cluster exclusion',
               'Global edit80 separately in all three CDRs, including different lengths',
               'One observed original domain per frozen full-domain95 redundancy cluster'],
        full95_internal=dict(identity=0.95,coverage=0.9,coverage_mode=0,cluster_mode=2,
            original_parent_domains=len(parent),original_parent_clusters=control['representatives'],
            selection='From qualified CDR representatives, retain the lexicographically first observed domain in each original full-domain95 cluster.',
            reason='User recalled the historical whole-domain95 redundancy filter; report and apply it separately from heldout protection.',
            limitation='Frozen MMseqs cluster representatives, not an exhaustive guarantee of <95% identity between every retained pair. Cluster membership is not recomputed on a reduced set.'),
        combination='Both redundancy constraints are applied sequentially, never an intersection of independent cluster IDs that can split a full95 cluster.',
        source_semantics='Unlabeled single observed VHH domains, no antigen or binding labels inferred.',
        training_started=False,existing_bindings_unchanged=True,
        future_gate='A future mixed-data release still requires joint train/validation checks, a new index and train-only family fit.')
    write(WORK/'processing_policy.json',policy)
    write(WORK/'binding.json',dict(status='passed',timestamp=stamp(),inputs=binding,existing_binding_controls=controls))
    spec=dict(key=KEY,path=str(path),records=len(actual),sha256=sha(path),
        source_counts=actual.source.value_counts().to_dict())
    write(WORK/'candidate_exports.json',dict(status='passed',timestamp=stamp(),primary=KEY,dataset=spec,
        before_full95_internal=len(frame),removed_full95_internal=len(removed),
        ledger=str(ledger),ledger_sha256=sha(ledger),training_started=False))
    artifacts=[WORK/name for name in ('processing_policy.json','binding.json','candidate_exports.json')]
    artifacts += [path,ledger,Path(__file__)]
    write(WORK/'final_qualification.json',dict(status='passed',timestamp=stamp(),primary=spec,
        parent_full95_mapping_members_replayed=len(parent),input_cdr_representatives=len(frame),
        removed_full95_internal=len(removed),retained=len(actual),all_final_rows_replayed=len(actual),
        all_removed_rows_replayed=len(removed),one_observed_domain_per_frozen_full95_cluster=True,
        base_cdr_and_protection_qualification_inherited=True,native_reader=reader,
        old_bindings_preserved=True,training_started=False,
        limits=[policy['full95_internal']['limitation'],policy['future_gate']],
        artifacts={str(p):sha(p) for p in artifacts}))
    print(json.dumps(dict(status='passed',before=len(frame),removed=len(removed),retained=len(actual),
                         primary=str(path)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
