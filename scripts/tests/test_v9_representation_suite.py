"""Check costly job boundaries without GPUs: activate pllm; pytest -q THIS_FILE."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
spec = importlib.util.spec_from_file_location('v9_repr_suite', ROOT / 'scripts/downstream/run_v9_representation_suite.py')
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def plan_at(tmp_path):
    plan = dict(tasks=list(suite.TASKS), generation_enabled=False, gpu_workers=4,
                code_sha256={}, data_sha256={}, step=220000, model_sha256='weights')
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    return plan


@pytest.mark.parametrize('task', ['cdr-kong', 'pairing-reference', 'tcr-held20', 'ag-chimera', 't2a'])
def test_disallowed_task_cannot_enter_frozen_plan(tmp_path, task):
    plan = plan_at(tmp_path)
    plan['tasks'].append(task)
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='representation-only'):
        suite.assets(tmp_path)


def test_four_eval_gpus_accept_original_eight_rank_checkpoint(tmp_path, monkeypatch):
    plan_at(tmp_path)
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    receipt = dict(status='complete', step=220000, world_size=8,
                   rank_parameter_sha256=['identical'] * 8,
                   files={n: 'weights' for n in suite.INFERENCE_FILES})
    (checkpoint / 'checkpoint_receipt.json').write_text(json.dumps(receipt))
    monkeypatch.setattr(suite, 'sha', lambda _: 'weights')
    assert suite.assets(tmp_path)['gpu_workers'] == 4
    receipt['rank_parameter_sha256'][7] = 'different'
    (checkpoint / 'checkpoint_receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='eight-rank'):
        suite.assets(tmp_path)


def test_device_assignment_preserves_container_uuid_mask():
    mask = 'GPU-a,GPU-c,GPU-e,GPU-g'
    assert suite.assigned_devices(mask, 4) == mask.split(',')
    assert suite.assigned_devices('', 4) == ['0', '1', '2', '3']
    for wrong_mask, count in [('0,1', 2), ('0,0,2,3', 4), ('-1', 0), ('0,1,2,3,4', 5)]:
        with pytest.raises(ValueError, match='four distinct'):
            suite.assigned_devices(wrong_mask, count)


def test_completion_from_another_checkpoint_is_never_skipped(tmp_path):
    plan_at(tmp_path)
    out = tmp_path / 'specificity'
    out.mkdir()
    (out / 'completion.json').write_text(json.dumps(dict(status='success', plan_sha256='other',
                                                       model_sha256='other')))
    with pytest.raises(ValueError, match='another plan/model'):
        suite.completed(tmp_path, 'specificity')
