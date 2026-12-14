"""Activate pllm; use the downstream Python: python -B -m pytest THIS_FILE -q.

Protect costly V12 representation dispatch and checkpoint/schema boundaries.
"""
import json
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, '/project_c20250601/251105016/project/dllm_test')
from scripts.downstream import run_v12_representation_suite as suite
from downstream import v12_airgen_eval as adapter


@pytest.mark.parametrize('task', suite.TASKS)
def test_all_representation_tasks_use_their_established_handler(tmp_path, monkeypatch, task):
    import torch
    plan = dict(step=82688, model_sha256='v12')
    monkeypatch.setattr(suite, 'verify', lambda _: plan)
    monkeypatch.setattr(suite, 'load', lambda _: (SimpleNamespace(parameters=lambda: []), plan))
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    called = []

    def handler(name):
        def run(root, task, model, identity):
            called.append(name)
            (root / task / 'metrics.json').write_text('{}')
        return run

    core_tasks = ('specificity', 'gdp_a1', 'm396', 't1-cdr3b', 't1-others_cdr3b',
                  't1-cdr3ab', 't1-others_longab', 'uptcr')
    fake = SimpleNamespace(CORE_TASKS=core_tasks, core=handler('core'),
                           paper=handler('paper'), abag=handler('abag'))
    monkeypatch.setattr(suite, 'suite_for_v12', lambda: fake)
    (tmp_path / 'plan.json').write_text('{}')
    suite.worker(tmp_path, task)
    expected = 'core' if task in core_tasks else 'paper' if task.endswith('-paper') else 'abag'
    assert called == [expected]
    assert json.loads((tmp_path / task / 'completion.json').read_text())['model_sha256'] == 'v12'


@pytest.mark.parametrize('change', [dict(generation_enabled=True), dict(concurrent_processes=2),
                                  dict(tasks=[*suite.TASKS, 'cdr-kong'])])
def test_invalid_or_nonsequential_plan_is_rejected(tmp_path, change):
    plan = dict(tasks=list(suite.TASKS), sequential_v12_driver=True, generation_enabled=False,
                concurrent_processes=1, code_sha256={}, data_sha256={})
    (tmp_path / 'plan.json').write_text(json.dumps(dict(plan, **change)))
    with pytest.raises(ValueError, match='representation-only'):
        suite.verify(tmp_path)


def test_changed_numerical_training_source_is_rejected(tmp_path, monkeypatch):
    rel = 'dllm/pipelines/immune_llada/fixed_chain/v12_airgen.py'
    source = tmp_path / rel
    source.parent.mkdir(parents=True)
    source.write_text('modified_numerical_code = True\n')
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    provenance = dict(source_root='/historical/bundle/source',
                      sources={'/historical/bundle/source/' + rel: 'original_digest'})
    (checkpoint / 'run_provenance.json').write_text(json.dumps(provenance))
    monkeypatch.setattr(adapter, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='differs from training'):
        adapter.audit_training_source(checkpoint)
