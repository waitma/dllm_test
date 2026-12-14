"""Activate pllm; USE_TF=0 python -B -m pytest scripts/tests/test_negative_expansion.py -q.

Check traceability and identity boundaries that can silently corrupt negative data.
"""
from copy import deepcopy

from dllm.pipelines.immune_llada.data.records import BioSeqRecord, BioSeqChain
from scripts.data.collect_negative_expansion import interaction_identity, normalized_vhh
from scripts.data.build_negative_expansion import positive_guard_key, swap_receptor
from scripts.research.bert_mlm_data import receptor_key, ROLES


def tcr(mhc='ACDE', label='binding'):
    return BioSeqRecord([BioSeqChain(mhc, 'mhc'), BioSeqChain('ACDEFGHIK', 'peptide'),
        BioSeqChain('ASSLGQ', 'tcr_beta', {'CDR3':'ASSLGQ'})], 'tcr_pmhc', 'fixture',
        'train', labels={'relation':label}).to_dict()


def test_exact_interaction_keeps_mhc_but_positive_guard_is_conservative():
    a,b=tcr(),tcr('LMNP')
    assert interaction_identity(a) != interaction_identity(b)
    assert positive_guard_key(a) == positive_guard_key(b)


def test_vhh_receptor_index_does_not_collapse_every_nanobody():
    a=BioSeqRecord([BioSeqChain('ACDE','antigen'),BioSeqChain('FGHI','nanobody_vhh')],
                   'nanobody_antigen','fixture').to_dict()
    b=deepcopy(a); b['chains'][1]='KLMN'
    roles=ROLES+('nanobody_vhh',)
    assert receptor_key(a,roles)!=receptor_key(b,roles)
    old=tcr()
    assert receptor_key(old,roles)==receptor_key(old)


def test_source_vhh_representation_matching_handles_two_published_trims():
    core='QVQLACDEFWGQGT'
    tagged='MKYLLPTAAAGLLLLAAQPAMA'+core+'QVTVSSHHHHHH'
    assert normalized_vhh(tagged)==normalized_vhh(core)==normalized_vhh(core+'QVTVSS')


def test_inferred_pair_preserves_mhc_peptide_and_receptor_metadata():
    context=tcr(); donor=tcr()
    donor['chains'][-1]='ASSPGQ';donor['regions']={'2':{'CDR3':'ASSPGQ'}}
    donor['chain_metadata']={'2':{'sequence_scope':'core','synthetic_residue_mask':[0]*6}}
    donor['identifiers']={'epitope':'OLDPEPTIDE','pair_key':'OLDPAIR','cdr3b_core|epitope':'OLDPAIR'}
    snapshot=deepcopy((context,donor))
    row=swap_receptor(context,donor,{'path':'context','row':0},{'path':'donor','row':1})
    assert (context,donor)==snapshot
    assert row['chains'][:2]==context['chains'][:2]
    assert row['chains'][-1]==donor['chains'][-1]
    assert row['chain_metadata']['2']==donor['chain_metadata']['2']
    assert row['metadata']['assumed_negative'] and row['labels']['relation']=='nonbinding'
    assert row['identifiers']['epitope']==context['chains'][1]
    assert row['identifiers']['pair_key']=='ASSPGQ|'+context['chains'][1]
    assert row['identifiers']['cdr3b_core|epitope']==row['identifiers']['pair_key']
