"""Activate pllm; USE_TF=0 python -B -m pytest /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v13_versions.py -q.

Verify V13's ESMC-style bias-free final norm and untied 4-layer lm_head,
exact parameter budgets (77M / 300M), trainer dispatch, and strict checkpoint
isolation from V12.
"""
from dataclasses import asdict
import json

import pytest
import torch

from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Model
from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import (
    ARCHITECTURE,
    INPUT_FEATURES,
    OBJECTIVE,
    RECIPE,
    SCHEMA,
    V13Collator,
    V13Model,
    corrupt,
    model_dimensions,
    parameter_count,
    swiglu_hidden_size,
)
from scripts.research.bert_mlm_objectives import components, for_model
from scripts.research.run_bert_mlm import data_model_for_plan, expected_parameter_count
from scripts.tests.immune_llada.test_v10_airgen import records
from scripts.tests.immune_llada.test_v10_airgen_qk_swiglu_bias import config


def test_v13_esmc_head_structure_parity_and_dispatch():
    torch.set_num_threads(2)
    torch.manual_seed(93)
    v12 = V12Model(config())
    v13 = V13Model(config())
    assert v13.backbone.transformer.ln_f.bias is None
    assert not hasattr(v13.backbone, 'lm_bias')
    assert len(v13.backbone.lm_head) == 4
    assert v13.backbone.lm_head[3].weight.data_ptr() != v13.backbone.transformer.wte.weight.data_ptr()
    # Map V12 weights into V13 (with zeroed V12 ln_f.bias) to confirm exact backbone + head parity.
    with torch.no_grad():
        v12.backbone.transformer.ln_f.bias.zero_()
        v12_sd = v12.state_dict()
        mapped = {k: v for k, v in v12_sd.items()
                  if k not in ('backbone.transformer.ln_f.bias', 'backbone.lm_dense.weight',
                               'backbone.lm_dense.bias', 'backbone.lm_norm.weight',
                               'backbone.lm_norm.bias', 'backbone.lm_bias')}
        mapped['backbone.lm_head.0.weight'] = v12_sd['backbone.lm_dense.weight']
        mapped['backbone.lm_head.0.bias'] = v12_sd['backbone.lm_dense.bias']
        mapped['backbone.lm_head.2.weight'] = v12_sd['backbone.lm_norm.weight']
        mapped['backbone.lm_head.2.bias'] = v12_sd['backbone.lm_norm.bias']
        mapped['backbone.lm_head.3.weight'] = v12_sd['backbone.transformer.wte.weight'].clone()
        mapped['backbone.lm_head.3.bias'] = v12_sd['backbone.lm_bias']
        v13.load_state_dict(mapped, strict=True)
    c = V13Collator(config())
    batch = corrupt(c(records()), c.tokenizer, torch.Generator().manual_seed(95))
    assert v13.variant == ARCHITECTURE and v13.options['model_version'] == 'V13'
    assert set(v13.feature_args(batch)) == set(INPUT_FEATURES)
    before, after = v12(**batch), v13(**batch)
    assert torch.allclose(before['logits'], after['logits'], atol=1e-6)
    assert torch.allclose(before['loss_sum'], after['loss_sum'], atol=1e-6)
    assert for_model(v13)[1] is V13Model
    assert components(OBJECTIVE, None, ARCHITECTURE)[1] is V13Model
    assert sum(p.numel() for p in v13.parameters()) == parameter_count(config())
    with pytest.raises(ValueError):
        components(OBJECTIVE, {}, ARCHITECTURE)


def test_v13_checkpoint_roundtrip_and_v12_isolation(tmp_path):
    model = V13Model(config())
    directory = tmp_path / 'v13'
    model.save_pretrained(directory)
    settings = json.loads((directory / 'research_config.json').read_text())
    assert settings['schema'] == SCHEMA and settings['options']['model_version'] == 'V13'
    restored = V13Model.from_pretrained(directory)
    assert restored.variant == ARCHITECTURE
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items())
    with pytest.raises(ValueError):
        V12Model.from_pretrained(directory)
    previous = tmp_path / 'v12'
    V12Model(config()).save_pretrained(previous)
    with pytest.raises(ValueError):
        V13Model.from_pretrained(previous)


def test_v13_77m_and_300m_parameter_budgets():
    reference = FixedChainConfig()
    legacy = dict(asdict(reference), d_model=768, n_layers=8, n_heads=12, mlp_hidden_size=3072)
    for size, expected in (('77m', 77538793), ('300m', 304794382)):
        current = dict(legacy, **model_dimensions(size))
        plan = dict(architecture=ARCHITECTURE, model_version='V13', model_size=size,
                    objective=OBJECTIVE, recipe=RECIPE, model=current, data_model=legacy,
                    input_features=list(INPUT_FEATURES),
                    parameter_budget=dict(parameters=expected, reference_parameters=75755753))
        assert data_model_for_plan(plan) == legacy
        assert expected_parameter_count(plan) == expected
        with torch.device('meta'):
            model = V13Model(FixedChainConfig(**current))
        assert sum(p.numel() for p in model.parameters()) == expected


def test_two_stage_const_scheduler_curve():
    from scripts.research.run_bert_mlm import make_scheduler
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=1e-3, betas=(0.9, 0.98))
    sched = make_scheduler(
        opt,
        total=50000,
        warmup=500,
        schedule=dict(type='two_stage_const', mid_lr=1e-4, floor_lr=5e-5,
                      stage1_end_step=10336, stage2_end_step=20672),
    )
    def lr_at(step):
        sched.last_epoch = step - 1
        sched.step()
        return opt.param_groups[0]['lr']

    assert lr_at(0) == pytest.approx(0.0)
    assert lr_at(250) == pytest.approx(5e-4)
    assert lr_at(500) == pytest.approx(1e-3)
    assert lr_at(10336) == pytest.approx(1e-4)
    assert lr_at(20672) == pytest.approx(5e-5)
    assert lr_at(45000) == pytest.approx(5e-5)
