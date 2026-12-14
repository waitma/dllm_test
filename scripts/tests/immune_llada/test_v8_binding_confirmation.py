"""Activate pllm; run this file with protenix_abtcr Python -m pytest.

Protect global validation selection and prevent MLP controls from being
mistaken for improvements to the two-token student architecture.
"""
import json

import pytest

from scripts.downstream.confirm_v8_binding_tokens import choose_recipes
from scripts.downstream.explore_v8_binding_blocks import TASKS


def prepare(root, hidden_mlp=False):
    configs={
        'balanced_raw':{'kind':'token','block_lr':.0001},
        'global_token':{'kind':'token','block_lr':.0001},
        'mlp_control':{'kind':'mlp','block_lr':.0001},
    }
    (root/'gpu_plan.json').write_text(json.dumps({'configs':configs}))
    values={'balanced_raw':[.60,.72,.60],'global_token':[.70,.68,.62],'mlp_control':[.99,.99,.99]}
    tasks={task:{name:dict(full_valid={'auroc':values[name][i],'ce':.65},
                          inference_has_mlp=name=='mlp_control' or (hidden_mlp and name=='global_token'))
                 for name in configs} for i,task in enumerate(TASKS)}
    (root/'full_inference_audit').mkdir()
    (root/'confirmation').mkdir()
    (root/'full_inference_audit/summary.json').write_text(json.dumps({'status':'complete','tasks':tasks}))


def test_selects_one_global_token_recipe_and_excludes_high_scoring_mlp(tmp_path):
    prepare(tmp_path)
    selection,_=choose_recipes(tmp_path)
    assert selection['selected']=='global_token'
    assert selection['control']=='balanced_raw'
    assert set(selection['configs'])=={'global_token','balanced_raw'}
    assert all(v['name']!='mlp_control' for v in selection['ranking'])
    # A rerun reuses the exact frozen choice rather than silently replacing it.
    assert choose_recipes(tmp_path)[0]==selection


def test_rejects_a_token_recipe_that_actually_contains_an_mlp(tmp_path):
    prepare(tmp_path,hidden_mlp=True)
    with pytest.raises(AssertionError):choose_recipes(tmp_path)
