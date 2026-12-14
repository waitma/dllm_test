"""Activate pllm; run protenix_abtcr/bin/python -m pytest ABS_PATH.

Guard validation-only global choice, missing-weight honesty, and the shared
full-forward path for raw and physically exported calibrated token heads.
"""
import copy

import numpy as np
import pytest
import torch

from scripts.downstream import evaluate_v8_binding_rank_benchmark as rank


def rows(score):
    return [dict(task=t,fold=f,seed=s,valid=dict(auroc=score,ce=.7),test_auroc=1-score)
            for t in rank.blocks.TASKS for f in (1,2) for s in (1,2,3)]


def configs():
    return {name:dict(kind='token',pool='mask',block_lr=1e-4) for name in ('a','b')}


def test_global_rank_choice_uses_confirmation_validation_ignoring_test_fields():
    values={'a':rows(.61),'b':rows(.64)}
    result=rank.choose_rank_recipe(configs(),values)
    assert result['selected']=='b' and result['control']=='a'
    for group in values.values():
        for row in group:row['test_auroc']=1-row['test_auroc']
    assert rank.choose_rank_recipe(configs(),values)==result


def test_missing_duplicate_seed_nonfinite_or_mlp_are_rejected():
    values={'a':rows(.61),'b':rows(.64)}
    duplicate=copy.deepcopy(values);duplicate['a'][0]['seed']=2
    with pytest.raises(ValueError,match='coverage'):rank.choose_rank_recipe(configs(),duplicate)
    bad=copy.deepcopy(values);bad['b'][0]['valid']['auroc']=float('nan')
    with pytest.raises(ValueError,match='Invalid'):rank.choose_rank_recipe(configs(),bad)
    wrong=configs();wrong['a']['kind']='mlp'
    with pytest.raises(ValueError,match='MLP'):rank.choose_rank_recipe(wrong,values)


def test_missing_historical_weights_cannot_silently_become_best_checkpoint():
    epoch=dict(epoch=9,valid=dict(auroc=.7,ce=.8))
    record=dict(matches_best_known_auroc=True,auroc_selected=epoch,
                best_known_from_history=epoch,retained_epochs=[3,9])
    assert rank.require_coverage(record)==epoch
    missed=copy.deepcopy(record);missed['matches_best_known_auroc']=False
    with pytest.raises(ValueError,match='missed'):rank.require_coverage(missed)
    stale=copy.deepcopy(record);stale['best_known_from_history']['epoch']=10
    with pytest.raises(ValueError,match='disagree'):rank.require_coverage(stale)


class Student:
    def __init__(self,head,model):
        self.head=head;self.model=model;self.config=dict(kind='token',pool='mask')
        self.device=torch.device('cpu');self.calls=0

    def predict_pairs(self,protocol,pairs,batch_size):
        self.calls+=1
        x=torch.tensor(pairs,dtype=torch.float32)
        with torch.inference_mode():logits=self.head(x)
        return (logits[:,1]-logits[:,0]).numpy()


def test_actual_calibrated_head_shares_forward_and_hooks_are_removed():
    model=object();head=torch.nn.Linear(3,2);cal=torch.nn.Linear(3,2)
    a,b=.4,.2
    with torch.no_grad():
        direction=a*(head.weight[1]-head.weight[0]);offset=a*(head.bias[1]-head.bias[0])+b
        cal.weight.copy_(torch.stack([-direction/2,direction/2]));cal.bias.copy_(torch.stack([-offset/2,offset/2]))
    student=Student(head,model);calibrated=Student(cal,model)
    raw,values=rank.predict_two_heads(student,calibrated,None,[[1,2,3],[-2,1,3]])
    np.testing.assert_allclose(values,a*raw+b,atol=1e-6)
    assert student.calls==1 and calibrated.calls==0 and not head._forward_hooks


def test_forward_failure_also_removes_hook_and_mlp_is_rejected():
    model=object();student=Student(torch.nn.Linear(3,2),model);other=Student(torch.nn.Linear(3,2),model)
    with pytest.raises(RuntimeError):rank.predict_two_heads(student,other,None,[[1,2]])
    assert not student.head._forward_hooks
    other.config['kind']='mlp'
    with pytest.raises(ValueError,match='two vocabulary'):rank.predict_two_heads(student,other,None,[[1,2,3]])


def test_engineering_records_cannot_enter_formal_analysis(tmp_path):
    with pytest.raises(ValueError,match='Engineering'):
        rank.analyze_snapshot(None,None,{'fingerprint':{'engineering_only':True}},
                              tmp_path,tmp_path/'out','selection',score_tests=True)
