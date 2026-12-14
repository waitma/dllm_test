"""Activate pllm; python -m pytest -q THIS_FILE.

Check fold/dataset weighting, best-model ties, honest split roles, interruption
state restoration, immutable manifests and real checkpoint pruning with pins.
"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.research import diffusion_cdr_monitor as monitor


def config(scope='validation'):
    return dict(manifest='/unused',manifest_sha256='data-v1',selection_scope=scope,every_steps=2500,batch_size=64)


def scores(kong,sab):
    return dict(status='complete',values={'kong/H3/aar_percent':kong,'sab23/H3/aar_percent':sab,'balanced/H3/aar_percent':(kong+sab)/2})


def test_separate_winners_equal_dataset_weight_and_earlier_ties():
    state={'step':10};monitor.record_selection(state,scores(40,30),config())
    state['step']=20;monitor.record_selection(state,scores(41,29),config())
    assert state['cdr_monitor']['best']['balanced']['step']==10
    state['step']=30;monitor.record_selection(state,scores(41,32),config())
    best=state['cdr_monitor']['best']
    assert best['kong']['step']==20 and best['sab23']['step']==best['balanced']['step']==30
    assert state['cdr_checkpoint_steps']==[20,30]


def test_observation_does_not_pin_test_selected_checkpoints():
    state={'step':10};monitor.record_selection(state,scores(40,30),config('observe_only'))
    assert state['cdr_checkpoint_steps']==[] and state['cdr_monitor']['best']['kong']['step']==10


def test_failure_is_atomic_and_resume_protocol_cannot_change():
    state={'step':10};monitor.record_selection(state,scores(40,30),config());before=copy.deepcopy(state)
    with pytest.raises(ValueError,match='Nonfinite'):monitor.record_selection(state,scores(50,float('nan')),config())
    assert state==before
    changed=config();changed['manifest_sha256']='different-data'
    with pytest.raises(ValueError,match='protocol changed'):monitor.record_selection(state,scores(50,40),changed)


def fixture_rows():
    rows=[]
    for dataset,modes in monitor.MODES.items():
        for mode in modes:
            for fold in (range(10) if dataset=='kong' else [0]):
                count=3 if fold==1 and dataset=='kong' else 1
                for i in range(count):
                    rows.append(dict(case_id=f'{dataset}:{mode}:{fold}:{i}',dataset=dataset,mode=mode,fold=fold,
                        correct=int(fold==0),tokens=1))
    return rows


def test_unequal_fold_sizes_and_equal_dataset_weights():
    rows=fixture_rows();values,folds=monitor.aggregate(rows,rows)
    assert values['kong/H3/aar_percent']==10. and values['sab23/H3/aar_percent']==100.
    assert values['balanced/H3/aar_percent']==55.
    assert folds['kong/H3/aar_percent']['1']==0


def test_partial_or_duplicate_scores_cannot_select():
    rows=fixture_rows()
    with pytest.raises(ValueError,match='Partial/duplicate'):monitor.aggregate(rows[:-1],rows)
    with pytest.raises(ValueError,match='Partial/duplicate'):monitor.aggregate(rows+[rows[0]],rows)


def test_history_writer_creates_new_parents_and_preserves_exact_observations(tmp_path):
    rows=fixture_rows();values,folds=monitor.aggregate(rows,rows)
    packet=dict(status='complete',values=values,fold_means=folds,predictions=rows,world_size=1,batch_size=64)
    state={'step':10};spec=config('observe_only');monitor.record_selection(state,packet,spec)
    output=tmp_path/'new_parent/history';monitor.save_report(output,state,packet,spec)
    assert (output/'cdr_monitor/h3_curves.png').exists()
    assert json.loads((output/'cdr_monitor/history.json').read_text())[0]['values']==values


def test_test_manifest_requires_explicit_development_scope(tmp_path):
    rows=tmp_path/'rows.json';monitor.write(rows,[dict(case_id='one',dataset='kong')])
    path=tmp_path/'manifest.json';manifest=dict(assets={},data_files={},rows=str(rows),rows_sha256=monitor.sha(rows),
        steps={'kong':1,'sab23':2},counts={'kong':1},split_role='test')
    monitor.write(path,manifest);spec={**config(), 'manifest':str(path),'manifest_sha256':monitor.sha(path)}
    with pytest.raises(ValueError,match='separate validation'):monitor.load_monitor(spec)
    spec['selection_scope']='benchmark_development';monitor.load_monitor(spec)
    rows.write_text('[]')
    with pytest.raises(ValueError,match='rows changed'):monitor.load_monitor(spec)


def test_mode_vocabulary_and_rng_restored_after_native_forward_failure(monkeypatch):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.register_buffer('allowed_target',torch.ones(50,dtype=torch.bool))
            self.tokenizer=SimpleNamespace(encode_residues=lambda s:[1],eos_token_id=2)
    def fail(*args):
        torch.rand(7);np.random.rand(4);raise ValueError('simulated native failure')
    monkeypatch.setattr(monitor,'module',lambda path,name:SimpleNamespace(airgen_inputs=fail))
    model=Toy().train();old=model.allowed_target.clone();cpu=torch.get_rng_state();nr=np.random.get_state()
    with pytest.raises(RuntimeError,match='simulated native failure'):
        monitor.evaluate(model,dict(reader='/unused',airgen_root='/unused',native_inputs='/unused'),
            [dict(dataset='kong',mode='cdrh3',fold=0)],torch.device('cpu'))
    assert model.training and torch.equal(old,model.allowed_target) and torch.equal(cpu,torch.get_rng_state())
    after=np.random.get_state();assert nr[0]==after[0] and np.array_equal(nr[1],after[1]) and nr[2:]==after[2:]


def test_frozen_saver_patch_is_idempotent_and_rejects_unknown_source(tmp_path):
    path=tmp_path/'saver.py'
    original=Path('/project_c20250601/251105016/project/dllm_test/output/research/diffusion_cdr_monitor_20261101/code_before/run_bert_mlm.py')
    path.write_text(original.read_text());monitor.install_retention(path);first=path.read_text();monitor.install_retention(path)
    assert path.read_text()==first and 'cdr_checkpoint_steps' in first
    path.write_text('def other(): pass\n')
    with pytest.raises(ValueError,match='Unknown'):monitor.install_retention(path)


def test_actual_checkpoint_pruning_preserves_full_downstream_winners(tmp_path):
    from scripts.research.run_bert_mlm import save_checkpoint
    from safetensors.torch import save_file
    class Toy(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.ones(2))
        def save_pretrained(self,path):save_file(self.state_dict(),str(path/'model.safetensors'))
    init=tmp_path/'gloo';torch.distributed.init_process_group('gloo',init_method='file://'+str(init),rank=0,world_size=1)
    try:
        model=Toy();optimizer=torch.optim.AdamW(model.parameters());scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:1.)
        noise=torch.Generator().manual_seed(3);out=tmp_path/'checkpoints';out.mkdir()
        for step in range(1,6):
            state=dict(step=step,best_step=step,cdr_checkpoint_steps=[1,2] if step>=2 else [1])
            save_checkpoint(out,model,optimizer,scheduler,noise,state,{'run':'test'},0,1)
        assert {p.name for p in out.glob('checkpoint-*')}=={'checkpoint-1','checkpoint-2','checkpoint-4','checkpoint-5'}
        for step in [1,2]:
            folder=out/f'checkpoint-{step}';receipt=json.loads((folder/'checkpoint_receipt.json').read_text())
            assert {'model.safetensors','optimizer.pt','scheduler.pt','rng_rank0.pt','state.json'}<=set(receipt['files'])
            assert all(monitor.sha(folder/name)==h for name,h in receipt['files'].items())
        save_checkpoint(out,model,optimizer,scheduler,noise,dict(step=6,best_step=6,cdr_checkpoint_steps=[2]),{'run':'test'},0,1)
        assert not (out/'checkpoint-1').exists() and (out/'checkpoint-2').exists()
    finally:torch.distributed.destroy_process_group()
