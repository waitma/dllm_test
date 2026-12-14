"""Activate pllm; python -m pytest scripts/tests/immune_llada/test_bert_wandb_resume.py."""
from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pytest

from scripts.research import bert_wandb_resume as runtime


@pytest.fixture
def context(tmp_path, monkeypatch):
    credential = tmp_path / 'key'
    credential.write_text('test-credential')
    spec = dict(credential_file=str(credential), username='selected', entity='team',
                project='project', run_id='original', name='original-name')
    run = SimpleNamespace(id='original', entity='team', project='project',
                          url='https://wandb.ai/team/project/runs/original', finish=Mock())
    api = SimpleNamespace(viewer={'username': 'selected'}, run=Mock(return_value=run))
    sdk = SimpleNamespace(Api=Mock(return_value=api), setup=Mock(), Settings=Mock(side_effect=dict),
                          teardown=Mock(), init=Mock(return_value=run), __version__='test')
    monkeypatch.setitem(sys.modules, 'wandb', sdk)
    monkeypatch.setattr(runtime.time, 'sleep', Mock())
    monkeypatch.setattr(runtime.os, 'environ', {})
    return spec, sdk, api, tmp_path


def test_timeout_restarts_service_and_keeps_destination(context):
    spec, sdk, api, output = context
    sdk.Api.side_effect = [RuntimeError('service process is busy and did not respond in time'), api]
    runtime.os.environ['WANDB_SERVICE'] = 'inherited-launcher-service'
    result = runtime.verify(spec, output)
    assert result['run_id'] == 'original'
    assert sdk.Api.call_count == 2
    assert sdk.Api.call_args.kwargs['timeout'] == 120
    assert sdk.teardown.call_count == 2
    assert runtime.os.environ['WANDB_MODE'] == 'online'
    assert 'WANDB_SERVICE' not in runtime.os.environ
    sdk.init.assert_not_called()


def test_identity_mismatch_is_not_retried(context):
    spec, sdk, api, output = context
    api.viewer = {'username': 'wrong'}
    with pytest.raises(ValueError, match='identity differs'):
        runtime.verify(spec, output)
    assert sdk.Api.call_count == 1
    api.run.assert_not_called()


def test_retries_are_bounded_and_do_not_disable_wandb(context):
    spec, sdk, _, output = context
    sdk.Api.side_effect = TimeoutError('service timeout')
    with pytest.raises(TimeoutError):
        runtime.verify(spec, output)
    assert sdk.Api.call_count == 3
    assert runtime.os.environ['WANDB_MODE'] == 'online'
    sdk.init.assert_not_called()


def test_resume_init_preserves_run_and_retries_timeout(context):
    spec, sdk, _, output = context
    run = sdk.init.return_value
    sdk.init.side_effect = [TimeoutError('initialization timed out'), run]
    plan = dict(wandb=spec, model={}, training={}, data_index_sha256='data-sha', source_root='/frozen')
    assert runtime.start(plan, {'recipe': 'frozen-recipe'}, output, '/checkpoint-40000') is run
    assert sdk.init.call_count == 2
    assert sdk.init.call_args.kwargs['resume'] == 'must'
    assert sdk.init.call_args.kwargs['id'] == 'original'
    assert sdk.init.call_args.kwargs['settings']['init_timeout'] == 180
    assert sdk.init.call_args.kwargs['config']['recipe'] == 'frozen-recipe'
    assert (output / 'wandb_run.json').is_file()


def test_wrong_destination_fails_before_initializing(context):
    spec, sdk, api, output = context
    api.run.return_value.id = 'different-run'
    with pytest.raises(ValueError, match='destination differs'):
        runtime.verify(spec, output)
    assert sdk.Api.call_count == 1
    sdk.init.assert_not_called()


def test_fresh_training_starts_new_run_with_bounded_timeouts(context):
    from scripts.research.bert_wandb_start import start_training
    spec,sdk,_,output=context
    plan=dict(wandb=spec,model={},training={},data_index_sha256='data-sha',source_root='/frozen')
    assert start_training(plan,{'recipe':'new-recipe'},output,None) is sdk.init.return_value
    assert sdk.init.call_args.kwargs['resume']=='never'
    assert sdk.init.call_args.kwargs['settings']['init_timeout']==180
    assert sdk.init.call_args.kwargs['config']['recipe']=='new-recipe'
    assert (output/'wandb_run.json').exists()


def test_fresh_training_retries_readonly_identity_before_initialization(context):
    from scripts.research.bert_wandb_start import start_training
    spec,sdk,api,output=context
    sdk.Api.side_effect=[TimeoutError('temporary timeout'),api]
    plan=dict(wandb=spec,model={},training={},data_index_sha256='data-sha',source_root='/frozen')
    start_training(plan,{'recipe':'new-recipe'},output,None)
    assert sdk.Api.call_count==2
    assert sdk.init.call_count==1


def test_topology_continuation_has_separate_resumable_log_identity(context):
    from scripts.research.bert_wandb_start import start_training
    spec, sdk, _, output = context
    origin = dict(wandb_run_id='previous-sixteen-gpu-run', resume_step=10336)
    plan = dict(wandb=spec, model={}, training={}, data_index_sha256='data-sha',
                source_root='/frozen', resume_origin=origin)
    start_training(plan, {'recipe': 'same-recipe'}, output, '/checkpoint-10336')
    assert sdk.init.call_args.kwargs['resume'] == 'allow'
    assert sdk.init.call_args.kwargs['id'] == spec['run_id']
    assert sdk.init.call_args.kwargs['config']['resume_origin'] == origin
    # Smoke still requires a fresh log; metadata alone cannot imply model resume.
    start_training(plan, {'recipe': 'same-recipe'}, output, None)
    assert sdk.init.call_args.kwargs['resume'] == 'never'
