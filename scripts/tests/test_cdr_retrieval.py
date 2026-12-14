"""Activate pllm; python -m pytest -q THIS_FILE."""
import numpy as np
from downstream.cdr_retrieval import encode_visible,nearest,profile,decode,REGIONS


def record(h3):
    return dict(regions={c:{n:(h3 if c=='0' and n=='CDR3' else 'AC') for n in REGIONS} for c in ['0','1']},metadata={'h_d_call':h3})


def test_query_target_letters_and_gene_metadata_are_not_features():
    a=encode_visible(record('AAA'));b=encode_visible(record('YYY'))
    assert all(np.array_equal(x,y) for x,y in zip(a,b))


def test_nearest_uses_visible_context_length_and_unique_bank_loops():
    h,l=encode_visible(record('AAA'))
    bank=dict(heavy=np.stack([h,h,h+1,h]),light=np.stack([l,l,l,l]),
        lengths=np.array([3,3,3,4]),loops=np.array(['AAA','AAA','YYY','CCCC']))
    ids,dist=nearest(bank,h,l,3);assert ids.tolist()==[0,2] and dist[0]==0


def test_profile_normalizes_and_missing_bank_keeps_model_prediction():
    p=profile(['AAA','YYY'],[0.,1.],3,2,1.)
    np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
    assert p[0,0]>p[0,19]
    prior=np.array([[.8,.2],[.3,.7]])
    assert decode(dict(prior=prior,available=False),dict(kind='profile',weight=.4)).tolist()==[0,1]


def test_observed_light_does_not_require_complete_region_annotations():
    r=record('AAA');r['chains']=['unused','ACDE'];del r['regions']['1']['CDR2']
    _,light=encode_visible(r);assert light[:4].tolist()==[0,1,2,3] and (light[4:]==255).all()


def test_gate_keeps_confident_model_and_rejects_distant_neighbors():
    p=np.array([[.52,.48],[.8,.2]]);q=np.array([[.02,.98],[.02,.98]])
    row=dict(prior=p,available=True,profiles={'64:4.0':q},distances=[2.])
    config=dict(kind='profile_gate',k=64,temperature=4.,weight=.4,maximum_distance=20.,maximum_prior_gap=.2,minimum_confidence_advantage=.1)
    assert decode(row,config).tolist()==[1,0]
    row['distances']=[100.];assert decode(row,config).tolist()==[0,0]
