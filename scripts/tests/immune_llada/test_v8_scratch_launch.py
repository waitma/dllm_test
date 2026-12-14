"""Activate pllm; run USE_TF=0 python -B -m pytest THIS_FILE -q.

Ensure scratch launches cannot silently inherit weights or bypass parent checks.
"""
from copy import deepcopy
import pytest
from scripts.research.launch_bert_unbinding_v8 import verify_initialization


def scratch():
    return dict(initialization='random_weights; fresh_optimizer_scheduler_sampler_rng',
                objective='binding_mlm_nonbinding_relation_only_vhh',
                training=dict(max_steps=300000), target_pretraining_step=300000)


def test_explicit_scratch_needs_no_parent_files(monkeypatch):
    def forbidden(plan):
        raise AssertionError('Scratch must not read parent checkpoint')
    monkeypatch.setattr('scripts.research.run_bert_mlm.verify_initial_checkpoint', forbidden)
    assert verify_initialization(scratch())['step'] == 0


@pytest.mark.parametrize('extra', [dict(parent_checkpoint='/missing'), dict(parent_step=287000),
    dict(parent_model_sha256='old'), dict(resume_checkpoint='/missing'),
    dict(target_pretraining_step=587000), dict(objective='receptor_aa')])
def test_scratch_rejects_inherited_state(extra):
    plan = deepcopy(scratch()); plan.update(extra)
    with pytest.raises(ValueError, match='Scratch plan'):
        verify_initialization(plan)


def test_non_scratch_still_uses_parent_verification(monkeypatch):
    def rejected(plan):
        raise ValueError('parent verification required')
    monkeypatch.setattr('scripts.research.run_bert_mlm.verify_initial_checkpoint', rejected)
    with pytest.raises(ValueError, match='parent verification required'):
        verify_initialization({})
