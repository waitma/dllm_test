"""Activate pllm, then use protenix_abtcr Python -m pytest ABS_PATH.

Protect global validation-only selection, original test/checkpoint identity,
and the boundary between tiny engineering checks and formal benchmark scoring.
"""
import copy

import numpy as np
import pytest

from scripts.downstream.explore_v8_binding_blocks import TASKS
from scripts.downstream.run_v8_binding_full_benchmark import (
    select_recipes,evaluation_binding,evaluate_fit,
)


def confirmation():
    configs={name:dict(kind='token',pool='mask',block_lr=1e-4) for name in ('a','b')}
    aggregate={}
    for name in configs:
        aggregate[name]={}
        for i,task in enumerate(TASKS):
            auc=(.9 if i==0 else .6) if name=='a' else .72
            values=[dict(fold=f,seed=s,auroc=auc,ce=.65) for f in (1,2) for s in (1,2,3)]
            aggregate[name][task]={'values':values}
    return dict(status='complete',selection={'configs':configs},aggregate=aggregate,
                tests={'a':{'auroc':.99},'b':{'auroc':.4}})


def test_global_choice_uses_all_confirmation_rows_and_ignores_test_scores():
    selected=select_recipes(confirmation())
    assert selected['selected']=='b' and selected['control']=='a'
    assert len(selected['ranking'])==2


def test_requires_complete_confirmed_fold_seed_membership():
    report=confirmation();report['aggregate']['a'][TASKS[0]]['values'][0]['seed']=2
    with pytest.raises(ValueError,match='fold/seed'):select_recipes(report)
    report=confirmation();report['status']='running'
    with pytest.raises(ValueError,match='incomplete'):select_recipes(report)


def test_cannot_select_mlp_as_a_two_token_improvement():
    report=confirmation();report['selection']['configs']['a']['kind']='mlp'
    with pytest.raises(ValueError,match='two-token'):select_recipes(report)


def test_test_membership_checkpoint_and_recipe_are_bound_to_saved_scores():
    case=dict(indices={'train':np.array([1,2]),'valid':np.array([3,4]),'test':np.array([5,6])},
              source_rows={p:np.array([0,1]) for p in ('train','valid','test')},
              labels={p:np.array([0,1]) for p in ('train','valid','test')})
    data={'fingerprint':{'model_sha256':'base'},'case':case};fit={'best_sha256':'fit-A'}
    before=evaluation_binding(data,fit,'selection-A')
    assert set(before['test_membership'])=={'test'}
    changed=copy.deepcopy(data);changed['case']['labels']['test']=np.array([1,0])
    assert before!=evaluation_binding(changed,fit,'selection-A')
    assert before!=evaluation_binding(data,{'best_sha256':'fit-B'},'selection-A')
    assert before!=evaluation_binding(data,fit,'selection-B')


def test_engineering_and_incomplete_fits_are_rejected_before_model_loading(tmp_path):
    data={'fingerprint':{'engineering_only':True}}
    with pytest.raises(ValueError,match='incomplete'):
        evaluate_fit(None,None,data,{'status':'running'},tmp_path,'selection')
    fit={'status':'complete','inference_has_mlp':False}
    with pytest.raises(ValueError,match='Engineering'):
        evaluate_fit(None,None,data,fit,tmp_path,'selection')
    fit['inference_has_mlp']=True
    with pytest.raises(ValueError,match='MLP'):
        evaluate_fit(None,None,data,fit,tmp_path,'selection')
