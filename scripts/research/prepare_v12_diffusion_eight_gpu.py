"""Activate pllm; run this file prepare/verify --run ABS [--source-run ABS].

Expand a stopped four-rank V12 run to eight ranks with immutable state snapshots.
Only new ranks receive fresh independent RNG streams; training math is unchanged.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    Path(p).write_text(json.dumps(value, indent=2)+'\n')


def prov(p):
    return dict(p, phase='train', world_size=p['training']['world_size'],
                device_type='cuda', normalization=p['normalization'])


def imports(run):
    sys.path.insert(0, str(run/'source'))
    from scripts.research.train_v12_diffusion import read_plan
    from scripts.research.resume_bert_v10_four_gpu import validate
    return read_plan, validate


def prepare(oldrun, run):
    assert oldrun.is_absolute() and run.is_absolute() and not run.exists()
    assert (oldrun/'STOP').is_file(), 'Source must remain disabled'
    read_plan, validate = imports(oldrun)
    old = read_plan(oldrun, full_data=True)
    assert old['training']['world_size'] == 4
    assert old['training']['global_batch'] == 1024 and old['training']['micro_views'] == 16
    pointer = read(oldrun/'train/latest.json')
    source_ck = Path(pointer['checkpoint'])
    state = validate(source_ck, prov(old), sha, 4)
    assert pointer == dict(checkpoint=str(source_ck), **state)
    run.mkdir()
    for name, digest in old['sources'].items():
        target = run/'source'/Path(name).relative_to(old['source_root'])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
        assert sha(target) == digest
    shutil.copyfile(__file__, run/'source/scripts/research/prepare_v12_diffusion_eight_gpu.py')
    shutil.copyfile(oldrun/'verify_nccl_runtime.py', run/'verify_nccl_runtime.py')
    (run/'runtime').mkdir()
    shutil.copyfile(old['nccl_runtime']['library'], run/'runtime/libnccl.so.2')
    shutil.copyfile(oldrun/'plan.json', run/'origin_plan.json')
    p = deepcopy(old)
    p.update(run=str(run), source_root=str(run/'source'),
             sources={str(f):sha(f) for f in (run/'source').rglob('*') if f.is_file()},
             initialization='full_diffusion_model_optimizer_scheduler_cursor_resume; topology_4_to_8')
    p['training']['world_size'] = 8
    p['nccl_runtime']['library'] = str(run/'runtime/libnccl.so.2')
    seeds = {str(r): 42 + state['step']*100 + r for r in range(4,8)}
    p['resume_origin'] = dict(source_run=str(oldrun), source_checkpoint=str(source_ck),
        source_plan_sha256=sha(oldrun/'plan.json'), source_receipt_sha256=sha(source_ck/'checkpoint_receipt.json'),
        resume_step=state['step'], source_world_size=4, world_size=8,
        preserved_rng_ranks=[0,1,2,3], new_rank_rng_seeds=seeds,
        weights_optimizer_scheduler_and_data_cursor_unchanged=True,
        global_batch_unchanged=True, bitwise_equivalent_to_source_trajectory=False)
    write(run/'plan.json', p)
    write(run/'plan_receipt.json', dict(sha256=sha(run/'plan.json')))
    snapshot = run/'parent_snapshots'/source_ck.name
    snapshot.parent.mkdir()
    shutil.copytree(source_ck, snapshot, copy_function=os.link)
    # Also retain the previous best snapshot if it differs from latest.
    best = oldrun/'train'/('checkpoint-'+str(state['best_step']))
    if best != source_ck:
        assert best.is_dir()
        shutil.copytree(best, snapshot.parent/best.name, copy_function=os.link)
    target = run/'train'/source_ck.name
    target.mkdir(parents=True)
    receipt = read(snapshot/'checkpoint_receipt.json')
    for name in receipt['files']:
        if name not in ('run_provenance.json', 'topology_transition.json'):
            os.link(snapshot/name, target/name)
    import numpy as np
    import torch
    for rank in range(4,8):
        seed = seeds[str(rank)]
        rng = dict(python=random.Random(seed).getstate(), numpy=np.random.RandomState(seed).get_state(),
            cpu=torch.Generator().manual_seed(seed).get_state(),
            corruption=torch.Generator().manual_seed(seed+10000).get_state(),
            cuda=torch.Generator(device='cuda').manual_seed(seed).get_state().cpu())
        torch.save(rng, target/f'rng_rank{rank}.pt')
    write(target/'run_provenance.json', prov(p))
    write(target/'topology_transition.json', p['resume_origin'])
    write(target/'checkpoint_receipt.json', dict(status='complete', step=state['step'], world_size=8,
        rank_parameter_sha256=[receipt['rank_parameter_sha256'][0]]*8,
        files={f.name:sha(f) for f in target.iterdir()}))
    write(target.parent/'latest.json', dict(checkpoint=str(target), **state))
    write(target.parent/'run_provenance.json', prov(p))
    (target.parent/'metrics.jsonl').touch()
    launcher = (oldrun/'launch_zenith.sh').read_text().replace(str(oldrun),str(run))
    launcher = launcher.replace('four GPUs','eight GPUs').replace('four-GPU','eight-GPU').replace('Four-GPU','Eight-GPU')
    launcher = launcher.replace('prepare_v12_diffusion_four_gpu.py','prepare_v12_diffusion_eight_gpu.py')
    launcher = launcher.replace('"$MLP_WORKER_GPU" == 4','"$MLP_WORKER_GPU" == 8').replace('--expected-gpus 4','--expected-gpus 8')
    launcher = launcher.replace('exec 9>', f'[[ -f {oldrun}/STOP ]] || {{ echo "Source four-GPU run is not disabled" >&2; exit 3; }}\nexec 9>')
    (run/'launch_zenith.sh').write_text(launcher)
    (run/'launch_zenith.sh').chmod(0o755)
    write(run/'preparation.json', dict(plan_sha256=sha(run/'plan.json'),
        launcher_sha256=sha(run/'launch_zenith.sh'), runtime_verifier_sha256=sha(run/'verify_nccl_runtime.py'),
        world_size=8, global_batch_records=1024, global_batch_views=2048, micro_views=16,
        gradient_accumulation=16, resume_step=state['step'], gpu_qualification='pending'))
    validate(target, prov(p), sha, 8)
    print(json.dumps({'prepared':str(run),'resume_step':state['step']}), flush=True)


def verify(run):
    read_plan, validate = imports(run)
    p = read_plan(run, full_data=True)
    prep = read(run/'preparation.json')
    for name,key in [('plan.json','plan_sha256'),('launch_zenith.sh','launcher_sha256'),('verify_nccl_runtime.py','runtime_verifier_sha256')]:
        assert sha(run/name) == prep[key]
    assert not (run/'STOP').exists()
    origin=p['resume_origin']; old=read(run/'origin_plan.json')
    assert sha(run/'origin_plan.json') == origin['source_plan_sha256']
    assert (Path(origin['source_run'])/'STOP').is_file()
    snap=run/'parent_snapshots'/Path(origin['source_checkpoint']).name
    assert sha(snap/'checkpoint_receipt.json') == origin['source_receipt_sha256']
    oldstate=validate(snap,prov(old),sha,4)
    ptr=read(run/'train/latest.json'); ck=Path(ptr['checkpoint'])
    assert ck.parent == run/'train'
    state=validate(ck,prov(p),sha,8)
    assert ptr == dict(checkpoint=str(ck),**state) and state['step']>=oldstate['step']
    if state['step']==oldstate['step']:
        for name in ['model.safetensors','optimizer.pt','scheduler.pt','state.json']+[f'rng_rank{r}.pt' for r in range(4)]:
            assert sha(ck/name)==sha(snap/name),name
        import torch
        streams=[torch.load(ck/f'rng_rank{r}.pt',map_location='cpu',weights_only=False) for r in range(8)]
        for key in ['cpu','cuda','corruption']:
            digests=[hashlib.sha256(s[key].numpy().tobytes()).hexdigest() for s in streams]
            assert len(set(digests[4:]))==4 and not set(digests[4:]) & set(digests[:4]),key
    report=dict(status='passed',step=state['step'],epoch=state['epoch'],next_batch=state['next_batch'],
        seen_records=state['seen_records'],world_size=8,global_batch_records=1024,gradient_accumulation=16,
        checkpoint=str(ck),model_optimizer_scheduler_cursor_preserved=True,
        original_rng_ranks_preserved=[0,1,2,3],new_rank_rng_seeds=origin['new_rank_rng_seeds'],
        gpu_restore_and_smoke='required_before_training')
    write(run/'resume_preflight.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['prepare','verify']);ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--source-run',type=Path)
    args=ap.parse_args()
    if args.action=='prepare': prepare(args.source_run,args.run)
    else: verify(args.run)
