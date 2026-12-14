"""Activate pllm; USE_TF=0 python -m pytest scripts/tests/immune_llada/test_tcrdesign_clustered.py."""
import json
import pytest
from scripts.data import prepare_tcrdesign_clustered_v8 as clustered
from scripts.data import prepare_tcrdesign_single_v8 as b
from scripts.research.bert_mlm_v8_data import release_binding


def test_unclustered_release_rejected_and_alpha_retained():
    with pytest.raises(ValueError,match='Superseded'):
        release_binding(b.ROOT/'data/prepared/immune_v8_tcrdesign_full_20261028')
    bound=release_binding(b.ROOT/'data/prepared/immune_v8_tcrdesign_alpha_20261028')
    assert bound['records']=={'train':7318807,'valid':79399}


def test_clustered_selection_keeps_original_split_and_source():
    clustered.setup()
    try:
        c=json.loads((clustered.WORK/'candidates.json').read_text())
        assert c['counts']['cluster_representatives']==4373090
        assert c['counts']['train_before_cap']==4329261
        assert c['counts']['original_valid']==22121
        assert c['counts']['original_holdout']==21708
        assert not c['no_clustering'] and c['no_train_cap'] and not c['extra_beta_VJ_added']
        with open(next(iter(c['chunks']))) as f:r=json.loads(f.readline())
        assert clustered.bucket(r['j'])>=10000
        row=b.make_record(r,b.modal_profile());b.assert_row(row,r)
        assert row['source']=='tcrdesign_beta_repertoire_clustered'
        assert row['metadata']['raw_file']==str(clustered.CLUSTER/'kept_junctions.txt')
    finally:
        b.BETA_SOURCE='tcrdesign_beta_repertoire_full'
        b.RAW=b.ROOT/'data/tcr_papers/raw/tcrdesign2026'
        b.setup('alpha')
