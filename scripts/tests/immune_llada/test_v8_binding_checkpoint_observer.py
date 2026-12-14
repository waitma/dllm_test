"""Activate pllm; run with protenix_abtcr Python -m pytest ABS_PATH.

Check missing-epoch honesty, CE/AUROC packet separation, and correct snapshots
when a trainer atomically replaces last.pt while it is being read.
"""
import hashlib
import json

import torch

from scripts.downstream import observe_v8_binding_checkpoints as observer


def source(epoch,auc):
    record=lambda e,a,ce:dict(epoch=e,valid=dict(auroc=a,ce=ce))
    history=[record(1,.9,.8),record(2,.6,.65),record(3,.7,.7)]
    if epoch==4:history.append(record(4,auc,.72))
    head=dict(mean=torch.zeros(3),std=torch.ones(3),weight=torch.zeros(2,3))
    state=dict(block={'weight':torch.eye(3)},head=head)
    return dict(binding=dict(data={'model_sha256':'model-A'},helper_sha256=observer.original.sha(observer.controls.__file__),
                config=dict(kind='token',pool='mask',block_lr=.0001)),
                epoch=epoch,history=history,best=history[1],current=state,best_state=state)


def test_missing_historical_best_is_reported_then_retained_when_surpassed(tmp_path,monkeypatch):
    ref=tmp_path/'ref';ref.mkdir();(ref/'plan.json').write_text(json.dumps({'model_sha256':'model-A'}))
    monkeypatch.setattr(observer.original,'REFERENCE',ref)
    run=tmp_path/'run';fit=run/'gpu/task/recipe';fit.mkdir(parents=True);out=tmp_path/'observed'
    path=fit/'last.pt';torch.save(source(3,.7),path)
    first,_=observer.observe(path,run,out)
    assert first['auroc_selected']['epoch']==3 and first['ce_reference']['epoch']==2
    assert first['history_epochs_never_seen']==[1]
    assert not first['matches_best_known_auroc']
    torch.save(source(4,.95),path)
    second,_=observer.observe(path,run,out,first)
    assert second['matches_best_known_auroc'] and second['auroc_selected']['epoch']==4
    ce=observer.original.read(out/'gpu/task/recipe/ce_reference/metrics.json')
    rank=observer.original.read(out/'gpu/task/recipe/valid_auroc/metrics.json')
    assert ce['best']['epoch']==2 and rank['best']['epoch']==4
    assert rank['training_was_not_modified'] and rank['checkpoint_export_only']


def test_mlp_controls_cannot_be_exported_as_token_students(tmp_path):
    run=tmp_path/'run';fit=run/'gpu/task/recipe';fit.mkdir(parents=True)
    value=source(3,.7);value['binding']['config']['kind']='mlp';path=fit/'last.pt';torch.save(value,path)
    result,_=observer.observe(path,run,tmp_path/'out')
    assert result is None and not (tmp_path/'out').exists()


def test_reader_hashes_the_open_checkpoint_even_when_path_is_replaced(tmp_path,monkeypatch):
    path=tmp_path/'last.pt';replacement=tmp_path/'new.pt'
    torch.save({'a':torch.tensor([1])},path);torch.save({'b':torch.tensor([2])},replacement)
    expected=hashlib.sha256(path.read_bytes()).hexdigest();inode=path.stat().st_ino
    load=torch.load
    def replace_after_load(stream,**kwargs):
        value=load(stream,**kwargs);replacement.replace(path);return value
    monkeypatch.setattr(observer.torch,'load',replace_after_load)
    value,digest,stamp=observer.read_atomic(path)
    assert value['a'].item()==1 and digest==expected and stamp[0]==inode
    assert hashlib.sha256(path.read_bytes()).hexdigest()!=expected
