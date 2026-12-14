"""Activate pllm; USE_TF=0 python -B -m pytest THIS_FILE -q.

Check model sizes, fixed-topology batching, launch argv and real two-rank snapshot replay.
The CPU ranks simulate topology metadata; they do not certify inter-node NCCL/GPU memory.
"""
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch
import torch.multiprocessing as mp

from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import (
    ARCHITECTURE, OBJECTIVE, RECIPE, INPUT_FEATURES, model_dimensions, parameter_count, V12Model)
from scripts.research.run_bert_mlm import data_model_for_plan, save_checkpoint, load_checkpoint
from scripts.research.v12_distributed import (
    topology, validate_runtime, profile_candidates, shared_storage_gate, resolve_resume, write_entrypoint)
from scripts.tests.immune_llada.test_bert_checkpoint_selection import training, advance


def plan(size='300m'):
    data = dict(asdict(FixedChainConfig()), d_model=768, n_layers=8, n_heads=12, mlp_hidden_size=3072)
    model = dict(data, **model_dimensions(size))
    return dict(architecture=ARCHITECTURE, model_size=size, objective=OBJECTIVE, recipe=RECIPE,
                input_features=list(INPUT_FEATURES), model=model, data_model=data,
                parameter_budget=dict(parameters=parameter_count(FixedChainConfig(**model)), reference_parameters=75755753),
                distributed=topology(2, 8), training=dict(global_batch=512, requested_micro_batch=32))


def test_300m_actual_module_count_and_dimension_contract():
    p = plan()
    assert data_model_for_plan(p) == p['data_model']
    with torch.device('meta'):
        model = V12Model(FixedChainConfig(**p['model']))
    assert len(model.backbone.transformer.blocks) == 12
    assert sum(x.numel() for x in model.parameters()) == 304731662
    assert parameter_count(FixedChainConfig(**plan('77m')['model'])) == 77476073
    bad = deepcopy(p)
    bad['model']['n_layers'] = 11
    with pytest.raises(ValueError):
        data_model_for_plan(bad)
    bad = deepcopy(p)
    bad['model']['max_length'] += 1
    with pytest.raises(ValueError):
        data_model_for_plan(bad)


@pytest.mark.parametrize('nodes,gpus,micro,total,accum', [(1,8,32,512,2),(2,8,32,512,1),(4,8,32,1024,1),(2,4,4,32,1)])
def test_batch_topology(nodes,gpus,micro,total,accum):
    world = nodes*gpus
    p = dict(distributed=topology(nodes,gpus),training=dict(global_batch=total,requested_micro_batch=micro))
    env = dict(RANK=str(world-1), WORLD_SIZE=str(world), LOCAL_RANK=str(gpus-1), LOCAL_WORLD_SIZE=str(gpus))
    assert validate_runtime(p,env,gpus) == (world-1,world,gpus-1)
    assert profile_candidates(p['training'],world) == [micro]
    assert total//world//micro == accum


def test_invalid_world_and_batch_are_rejected():
    for settings, world in [(dict(global_batch=512,requested_micro_batch=32),32),
                             (dict(global_batch=31),8),(dict(global_batch=512,requested_micro_batch=0),8)]:
        with pytest.raises(ValueError):
            profile_candidates(settings,world)
    assert profile_candidates(dict(global_batch=32),16) == [2,1]
    with pytest.raises(ValueError):
        validate_runtime(plan(),dict(RANK='0',WORLD_SIZE='8',LOCAL_RANK='0',LOCAL_WORLD_SIZE='8'),8)


def test_profile_honors_requested_batch_and_global_total(tmp_path, monkeypatch):
    import scripts.research.profile_bert_mlm as profiler
    import scripts.research.run_bert_mlm as trainer
    p = plan()
    p.update(output_dir=str(tmp_path))
    p['training']['global_batch'] = 1024
    calls = []
    def attempt(config, micro, length, device):
        calls.append(micro)
        return dict(status='passed',micro_batch=micro)
    monkeypatch.setattr(profiler,'attempt',attempt)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda device:'mock')
    monkeypatch.setattr(torch.distributed,'all_gather_object',lambda target,value:target.__setitem__(slice(None),[value]*len(target)))
    def barrier():
        for rank in range(1,16):
            (tmp_path/f'profile_rank{rank}.json').write_text((tmp_path/'profile_rank0.json').read_text())
    monkeypatch.setattr(torch.distributed,'barrier',barrier)
    monkeypatch.setattr(trainer,'rank_zero',lambda operation,rank:operation())
    profiler.main(p,torch.device('cpu'),0,16)
    report = json.loads((tmp_path/'profile.json').read_text())
    assert calls == [32]
    assert (report['micro_batch'],report['grad_accum'],report['global_batch']) == (32,2,1024)
    def oom(*args):
        calls.append(args[1])
        raise torch.cuda.OutOfMemoryError()
    monkeypatch.setattr(profiler,'attempt',oom)
    with pytest.raises(RuntimeError,match='No safe microbatch'):
        profiler.main(p,torch.device('cpu'),0,16)
    assert calls == [32,32]


def test_prepared_300m_plan_has_consistent_batch_and_new_budget(tmp_path):
    from scripts.research.prepare_bert_v12 import build_plan, REFERENCE
    from dllm.pipelines.immune_llada.release_versions import DATA_INDEX
    if not REFERENCE.exists() or not DATA_INDEX.exists():
        pytest.skip('Local immutable preparation inputs unavailable')
    reference = json.loads(REFERENCE.read_text())
    index = json.loads(DATA_INDEX.read_text())
    data = json.loads((Path(index['data_dir'])/'immune_config.json').read_text())
    p = build_plan(reference,tmp_path,tmp_path/'source',index,data,
                   model_size='300m',nodes=2,gpus_per_node=8,micro_batch=32,global_batch=512)
    assert p['training']['grad_accum'] == 1
    assert p['parameter_budget']['parameters'] == 304731662
    assert p['budget']['seen_records'] > 0
    assert len(p['smoke_indices']) == 1536


def test_multinode_shell_argv_and_network_preservation(tmp_path,monkeypatch):
    import scripts.research.v12_distributed as module
    executable = tmp_path/'fake python'
    executable.write_text('#!/usr/bin/env python3\nimport json,sys,os\nprint(json.dumps(dict(argv=sys.argv[1:],nic=os.environ.get("NCCL_SOCKET_IFNAME"),ib=os.environ.get("NCCL_IB_DISABLE"))))\n')
    executable.chmod(0o755)
    monkeypatch.setattr(module.sys,'executable',str(executable))
    path = write_entrypoint(tmp_path,tmp_path/'frozen source',topology(2,8))
    subprocess.run(['bash','-n',str(path)],check=True)
    env = dict(os.environ,NODE_RANK='1',MASTER_ADDR='10.1.2.3',MASTER_PORT='29501',NCCL_SOCKET_IFNAME='eth0',NCCL_IB_DISABLE='0')
    result = subprocess.run(['bash',str(path),'--phase','train','--resume','latest'],env=env,capture_output=True,text=True,check=True)
    report = json.loads(result.stdout)
    assert report['nic'] == 'eth0' and report['ib'] == '0'
    assert '--nnodes=2' in report['argv'] and '--node_rank=1' in report['argv']
    assert '--standalone' not in report['argv'] and report['argv'][-4:] == ['--phase','train','--resume','latest']
    result = subprocess.run(['bash',str(path)],env=dict(env,MASTER_ADDR='127.0.0.1'),capture_output=True)
    assert result.returncode != 0


def distributed_worker(rank,root):
    root = Path(root)
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo',init_method='file://'+str(root/'gloo'),rank=rank,world_size=2)
    try:
        shared_storage_gate(root,rank,2,'test_plan_hash')
        model,opt,sched,noise,state,provenance = training()
        provenance['distributed'] = topology(2,1)
        noise.manual_seed(100+rank)
        advance(model,opt,sched,state,1)
        snapshot = save_checkpoint(root,model,opt,sched,noise,state,provenance,rank,2)
        expected = torch.rand(8,generator=noise)
        advance(model,opt,sched,state,2)
        expected_weights = deepcopy(model.state_dict())
        state = load_checkpoint(snapshot,model,opt,sched,noise,provenance,rank)
        assert torch.equal(torch.rand(8,generator=noise),expected)
        advance(model,opt,sched,state,2)
        assert all(torch.equal(v,expected_weights[k]) for k,v in model.state_dict().items())
        wrong = deepcopy(provenance)
        wrong['distributed'] = topology(1,2)
        with pytest.raises(RuntimeError,match='Resume recipe/code/data differs'):
            load_checkpoint(snapshot,model,opt,sched,noise,wrong,rank)
    finally:
        torch.distributed.destroy_process_group()


def test_two_rank_global_writer_rng_and_optimizer_replay(tmp_path):
    mp.spawn(distributed_worker,args=(str(tmp_path),),nprocs=2,join=True)
    receipt = json.loads((tmp_path/'checkpoint-1/checkpoint_receipt.json').read_text())
    assert receipt['world_size'] == 2
    assert {'rng_rank0.pt','rng_rank1.pt'} <= set(receipt['files'])


def test_resume_rejects_branch_and_incomplete_snapshot(tmp_path):
    train = tmp_path/'train'
    snapshot = train/'checkpoint-5'
    snapshot.mkdir(parents=True)
    (train/'latest.json').write_text(json.dumps(dict(checkpoint=str(snapshot),step=5)))
    (snapshot/'checkpoint_receipt.json').write_text(json.dumps(dict(status='complete',step=5)))
    assert resolve_resume(tmp_path,'latest') == str(snapshot)
    with pytest.raises(ValueError):
        resolve_resume(tmp_path,str(train/'checkpoint-4'))
    (snapshot/'checkpoint_receipt.json').write_text(json.dumps(dict(status='incomplete',step=5)))
    with pytest.raises(ValueError):
        resolve_resume(tmp_path,'latest')
