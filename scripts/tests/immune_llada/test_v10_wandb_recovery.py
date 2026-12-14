"""Activate pllm; python -m pytest THIS_FILE -q. No network or GPUs used."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pytest

from scripts.research import recover_bert_v10_wandb as recovery


def test_archives_startup_without_touching_frozen_plan(tmp_path):
    run=tmp_path/'run';run.mkdir()
    (run/'bundle').mkdir();(run/'bundle/plan.json').write_text('frozen')
    (run/'profile').mkdir();(run/'profile/profile.json').write_text('passed')
    (run/'smoke').mkdir();(run/'smoke/run_provenance.json').write_text('no steps')
    archive=run/'attempt_history/failed'
    assert recovery.archive_startup(run,archive)==str(archive)
    assert (archive/'profile/profile.json').read_text()=='passed'
    assert (archive/'smoke/run_provenance.json').read_text()=='no steps'
    assert (run/'bundle/plan.json').read_text()=='frozen'
    assert not (run/'profile').exists() and not (run/'smoke').exists()
    assert len(json.loads((archive/'archive.json').read_text())['original_files_sha256'])==2


def test_never_resets_existing_formal_training(tmp_path):
    (tmp_path/'train').mkdir();(tmp_path/'train/latest.json').write_text('checkpoint')
    (tmp_path/'smoke').mkdir()
    with pytest.raises(ValueError,match='refuse a fresh restart'):
        recovery.archive_startup(tmp_path,tmp_path/'history')
    assert (tmp_path/'train/latest.json').read_text()=='checkpoint'
    assert (tmp_path/'smoke').exists()


def test_preflight_is_readonly_and_preserves_online_destination(tmp_path,monkeypatch):
    from scripts.research import bert_wandb_resume as runtime
    sdk=SimpleNamespace(teardown=Mock(),__version__='test',init=Mock())
    monkeypatch.setitem(sys.modules,'wandb',sdk)
    monkeypatch.setattr(runtime,'configure',Mock(return_value='secret'))
    api=SimpleNamespace(project=Mock(return_value=SimpleNamespace(name='project')))
    monkeypatch.setattr(runtime,'identity',Mock(return_value=(api,'selected')))
    monkeypatch.setattr(runtime,'retry',lambda _,operation,stage:operation())
    plan=dict(wandb=dict(entity='team',project='project'))
    result=recovery.online_preflight(plan,tmp_path)
    assert result['mode']=='online' and result['run_created'] is False
    api.project.assert_called_once_with('project',entity='team')
    sdk.init.assert_not_called();sdk.teardown.assert_called_once()


def test_auth_failure_is_sanitized_and_does_not_disable_online_mode(tmp_path,monkeypatch):
    from scripts.research import bert_wandb_resume as runtime
    sdk=SimpleNamespace(teardown=Mock(),__version__='test')
    monkeypatch.setitem(sys.modules,'wandb',sdk)
    monkeypatch.setattr(runtime,'configure',Mock(return_value='secret'))
    monkeypatch.setattr(runtime,'identity',Mock(side_effect=RuntimeError('403 secret credential')))
    monkeypatch.setattr(runtime,'retry',lambda _,operation,stage:operation())
    with pytest.raises(RuntimeError,match='before GPU startup') as exc:
        recovery.online_preflight(dict(wandb={}),tmp_path)
    assert 'secret' not in str(exc.value)
    receipt=json.loads((tmp_path/'online_preflight.json').read_text())
    assert receipt['mode']=='online' and receipt['run_created'] is False
