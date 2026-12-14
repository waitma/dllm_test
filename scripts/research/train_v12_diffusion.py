"""Prepare, qualify, train, and resume V12 CADD diffusion from BERT82688.

Activate pllm; run the absolute scripts/research/run_v12_diffusion.sh entrypoint.
Preparation freezes source and parent/data hashes. The launch first qualifies
maximum-length memory and checkpoint replay on its actual torchrun topology.
No platform submission is performed by this module.
"""
import argparse
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import (
    DiffusionRecipe, V12Collator, V12DiffusionModel, corrupt)
from dllm.pipelines.immune_llada.release_versions import DATA_INDEX, DATA_INDEX_SHA256, verify_local_data
from dllm.pipelines.llada.models.configuration_llada import ActivationCheckpointingStrategy
from scripts.research.bert_mlm_data import CompleteEpochBatchSampler, IndexedPreparedDataset, sha, write_json
from scripts.research.immune_v10_data import verify_release
from scripts.research.run_bert_mlm import (
    rank_zero, capture_rng, restore_rng, save_checkpoint, load_checkpoint)
from scripts.research.v12_distributed import shared_storage_gate

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
PARENT = ROOT/'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'
DEFAULT_RUN = ROOT/'output/v12_diffusion_cadd_from82688_20261115'


def verify_parent(parent):
    parent = Path(parent)
    receipt = json.loads((parent/'checkpoint_receipt.json').read_text())
    if receipt.get('status') != 'complete' or receipt.get('step') != 82688:
        raise ValueError('This stage must initialize from complete V12 BERT step82688')
    files = ('model.safetensors', 'immune_config.json', 'research_config.json', 'vocabulary.json', 'state.json')
    for name in files:
        if sha(parent/name) != receipt['files'][name]:
            raise ValueError('Changed parent file: '+name)
    settings = json.loads((parent/'research_config.json').read_text())
    from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import SCHEMA
    if settings.get('schema') != SCHEMA or json.loads((parent/'state.json').read_text())['step'] != 82688:
        raise ValueError('Parent is not the requested V12 BERT')
    return dict(path=str(parent.resolve()), step=82688, receipt_sha256=sha(parent/'checkpoint_receipt.json'),
                files={name: receipt['files'][name] for name in files})


def prepare(args):
    if not args.run.is_absolute() or not args.parent.is_absolute():
        raise ValueError('Use absolute run and checkpoint paths')
    if args.run.exists():
        raise FileExistsError('Run already exists; train/resume its frozen plan: '+str(args.run))
    if (min(args.gpus, args.micro_views, args.global_batch, args.max_steps, args.eval_every) < 1
            or args.global_batch % args.gpus or args.micro_views % 2
            or not 0 <= args.warmup_steps < args.max_steps or args.learning_rate <= 0):
        raise ValueError('Invalid training settings; micro-views must be even')
    parent = verify_parent(args.parent)
    verify_local_data()
    gate = verify_release(DATA_INDEX, full_hash=True)
    config = json.loads((args.parent/'immune_config.json').read_text())
    recipe = DiffusionRecipe(**json.loads(args.recipe.read_text())) if args.recipe else DiffusionRecipe()
    source = args.run/'source'
    # Keep imports self-contained; do not import mutable live trainer modules.
    for directory in ('dllm', 'scripts', 'downstream'):
        for path in (ROOT/directory).rglob('*.py'):
            destination = source/path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
    launcher = Path('scripts/research/run_v12_diffusion.sh')
    shutil.copyfile(ROOT/launcher, source/launcher)
    plan = dict(schema='immune.v12_cadd_training.v1', parent=parent, model=config,
        recipe=recipe.to_dict(), data_index=str(DATA_INDEX), data_index_sha256=DATA_INDEX_SHA256,
        data_gate=gate, source_root=str(source), sources={str(p):sha(p) for p in source.rglob('*') if p.is_file()},
        run=str(args.run), training=dict(world_size=args.gpus, global_batch=args.global_batch,
            micro_views=args.micro_views, max_steps=args.max_steps, warmup_steps=args.warmup_steps,
            learning_rate=args.learning_rate, weight_decay=.01, gradient_clip=1., seed=42,
            eval_every=args.eval_every, validation_records=256, loader_workers=2,
            activation_checkpointing=True, bf16=True),
        initialization='V12_BERT82688_weights; fresh_optimizer_scheduler_step_rng',
        normalization='global_mean_of_record_views; sequence_sum_divided_by_supervised_target_population; separate_relation_mean',
        task_policy='choose complete target regions first; share time across targets; keep conditions clean; no edit branch')
    write_json(args.run/'plan.json', plan)
    write_json(args.run/'plan_receipt.json', dict(sha256=sha(args.run/'plan.json')))
    print(json.dumps(dict(status='prepared', plan=str(args.run/'plan.json'), parent=parent['path'],
                          parent_step=82688, model_layers=config['n_layers']), indent=2))


def read_plan(run, *, full_data=False):
    path = run/'plan.json'
    if sha(path) != json.loads((run/'plan_receipt.json').read_text())['sha256']:
        raise ValueError('Frozen plan changed')
    plan = json.loads(path.read_text())
    if plan['schema'] != 'immune.v12_cadd_training.v1' or Path(plan['run']) != run:
        raise ValueError('Run identity differs')
    for name, expected in plan['sources'].items():
        if sha(name) != expected:
            raise ValueError('Frozen source changed: '+name)
    if verify_parent(plan['parent']['path']) != plan['parent']:
        raise ValueError('Parent identity differs')
    if sha(plan['data_index']) != plan['data_index_sha256']:
        raise ValueError('Data index differs')
    if full_data and verify_release(plan['data_index'], full_hash=True) != plan['data_gate']:
        raise ValueError('Data release changed')
    DiffusionRecipe(**plan['recipe'])
    return plan


def scheduler_for(optimizer, settings):
    def multiplier(step):
        if step < settings['warmup_steps']:
            return (step+1)/max(1, settings['warmup_steps'])
        progress = min(1., (step-settings['warmup_steps'])/max(1, settings['max_steps']-settings['warmup_steps']))
        return .1 + .9*.5*(1+math.cos(math.pi*progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def update(ddp, batch, optimizer, scheduler, micro, *, bf16=True, gradient_clip=1.):
    """Exactly one global mean over views, independent of microbatch boundaries."""
    device = next(ddp.parameters()).device
    count = torch.tensor(len(batch['input_ids']), device=device, dtype=torch.long)
    dist.all_reduce(count)
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(batch['input_ids']), micro):
        last = start+micro >= len(batch['input_ids'])
        with nullcontext() if last else ddp.no_sync():
            part = {key:value[start:start+micro].to(device) for key,value in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                result = ddp(**part)
                loss = result['loss_sum'] * dist.get_world_size() / count
            loss.backward()
            totals += torch.stack([result[key].detach().double() for key in ('loss_sum','ce_sum','tokens','correct')])
    norm = torch.nn.utils.clip_grad_norm_(ddp.parameters(), gradient_clip, error_if_nonfinite=True)
    lr = optimizer.param_groups[0]['lr']
    optimizer.step()
    scheduler.step()
    dist.all_reduce(totals)
    return dict(loss=float(totals[0]/count), ce=float(totals[1]/totals[2].clamp_min(1)),
                accuracy=float(totals[3]/totals[2].clamp_min(1)), tokens=int(totals[2]),
                record_views=int(count), learning_rate=lr, grad_norm=float(norm))


def maximum_length_batch(config, count, collator_class=V12Collator):
    collator = collator_class(config)
    residues = 'ACDEFGHIKLMNPQRSTVWY'*20
    record = BioSeqRecord([BioSeqChain('ACDEFGHIKLMNPQRSTVWY', 'antigen'),
        BioSeqChain(residues[:config.first_chain_capacity-1], 'antibody_heavy'),
        BioSeqChain(residues[:config.second_chain_capacity-1], 'antibody_light')],
        'antibody_antigen', 'v12_diffusion_profile')
    extra = config.max_length-collator([record])['input_ids'].shape[1]
    if extra < 0:
        raise ValueError('Invalid profile length')
    record = replace(record, chains=[replace(record.chains[0], sequence='A'*(20+extra)), *record.chains[1:]])
    batch = collator([record]*count)
    assert batch['input_ids'].shape[1] == config.max_length
    return batch


@torch.no_grad()
def evaluate(model, plan, device, rank, world, collator_class=V12Collator, corrupt_views=corrupt):
    index = json.loads(Path(plan['data_index']).read_text())
    rows = [json.loads(line)['record'] for line in Path(index['files']['token_valid']['path']).read_text().splitlines()]
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(1701))[:plan['training']['validation_records']]
    collator = collator_class(model.config)
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    training = model.training
    model.eval()
    try:
        for idx in order[rank::world].tolist():
            raw = collator([rows[idx]])
            batch = corrupt_views(raw, model.tokenizer, torch.Generator().manual_seed(7000+idx), model.diffusion_recipe)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=plan['training']['bf16'] and device.type=='cuda'):
                result = model(**{key:value.to(device) for key,value in batch.items()})
            totals[:4] += torch.stack([result[key].double() for key in ('loss_sum','ce_sum','tokens','correct')])
            totals[4] += len(batch['input_ids'])
        dist.all_reduce(totals)
        return dict(loss=float(totals[0]/totals[4].clamp_min(1)), ce=float(totals[1]/totals[2].clamp_min(1)),
                    accuracy=float(totals[3]/totals[2].clamp_min(1)), tokens=int(totals[2]))
    finally:
        model.train(training)


def run(plan, phase, device, rank, world, resume=None, *, from_parent=V12DiffusionModel.from_parent,
        collator_class=V12Collator, corrupt_views=corrupt):
    settings = plan['training']
    if world != settings['world_size']:
        raise ValueError('Runtime world size differs from frozen plan')
    out = Path(plan['run'])/phase
    if phase=='train':
        qualification = json.loads((Path(plan['run'])/'smoke/COMPLETE.json').read_text())
        if (qualification.get('status') != 'passed'
                or qualification.get('device_type') != device.type
                or qualification['plan_sha256'] != sha(Path(plan['run'])/'plan.json')
                or qualification['world_size'] != world):
            raise ValueError('Missing matching maximum-length / resume qualification')
    rank_zero(lambda: out.mkdir(parents=True, exist_ok=bool(resume)), rank)
    shared_storage_gate(out, rank, world, sha(Path(plan['run'])/'plan.json'))
    random.seed(settings['seed']+rank)
    np.random.seed(settings['seed']+rank)
    torch.manual_seed(settings['seed'])
    model = from_parent(plan['parent']['path'], DiffusionRecipe(**plan['recipe'])).to(device)
    if settings['activation_checkpointing']:
        model.backbone.set_activation_checkpointing(ActivationCheckpointingStrategy.whole_layer)
    ddp = DDP(model, device_ids=[device.index] if device.type=='cuda' else None,
              broadcast_buffers=False, gradient_as_bucket_view=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    scheduler = scheduler_for(optimizer, settings)
    noise = torch.Generator().manual_seed(settings['seed']+10000+rank)
    provenance = dict(plan, phase=phase, world_size=world, device_type=device.type,
                      normalization=plan['normalization'])
    state = dict(step=0, epoch=0, next_batch=0, seen_records=0, best_step=0, best_loss=None)
    if resume:
        latest = Path(json.loads((out/'latest.json').read_text())['checkpoint'])
        checkpoint = latest if resume=='latest' else Path(resume)
        if checkpoint != latest or checkpoint.parent != out:
            raise ValueError('Resume must use this run latest checkpoint')
        state = load_checkpoint(checkpoint, model, optimizer, scheduler, noise, provenance, rank)
    bf16 = settings['bf16'] and device.type=='cuda'
    def take_step(batch):
        return update(ddp, batch, optimizer, scheduler, settings['micro_views'], bf16=bf16,
                      gradient_clip=settings['gradient_clip'])
    if phase=='smoke':
        raw = maximum_length_batch(model.config, settings['micro_views']//2, collator_class)
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device)
        first = take_step(corrupt_views(raw, model.tokenizer, noise, model.diffusion_recipe, scope='chain', chain_task='joint'))
        state.update(step=1, best_step=1)
        save_checkpoint(out, model, optimizer, scheduler, noise, state, provenance, rank, world)
        checkpoint = out/'checkpoint-1'
        second_batch = corrupt_views(raw, model.tokenizer, noise, model.diffusion_recipe, scope='chain', chain_task='joint')
        second = take_step(second_batch)
        expected = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        state = load_checkpoint(checkpoint, model, optimizer, scheduler, noise, provenance, rank)
        replay_batch = corrupt_views(raw, model.tokenizer, noise, model.diffusion_recipe, scope='chain', chain_task='joint')
        if any(not torch.equal(value, replay_batch[key]) for key,value in second_batch.items()):
            raise RuntimeError('Corruption RNG replay differs')
        replay = take_step(replay_batch)
        error = max(float((value.detach().cpu()-expected[key]).abs().max()) for key,value in model.state_dict().items())
        if error > 2e-6 or abs(second['loss']-replay['loss']) > 2e-5:
            raise RuntimeError('Next optimizer update does not replay')
        memory = dict(peak_allocated=0, peak_reserved=0)
        if device.type=='cuda':
            memory = dict(peak_allocated=torch.cuda.max_memory_allocated(device), peak_reserved=torch.cuda.max_memory_reserved(device))
            if memory['peak_reserved'] > .92*torch.cuda.get_device_properties(device).total_memory:
                raise RuntimeError('Maximum-length batch lacks memory headroom')
        reports = [None]*world
        dist.all_gather_object(reports, dict(rank=rank, first=first, second=second, replay=replay, max_parameter_error=error, **memory))
        rank_zero(lambda: write_json(out/'COMPLETE.json', dict(status='passed', world_size=world, device_type=device.type,
            plan_sha256=sha(Path(plan['run'])/'plan.json'), reports=reports)), rank)
        return
    dataset = IndexedPreparedDataset(plan['data_index'])
    collator = collator_class(model.config)
    def log(value):
        if rank==0:
            with (out/'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(value, allow_nan=False)+'\n')
            print(json.dumps(value), flush=True)
    rank_zero(lambda: write_json(out/'run_provenance.json', provenance), rank)
    while state['step'] < settings['max_steps']:
        sampler = CompleteEpochBatchSampler(len(dataset), settings['global_batch'], rank, world,
            settings['seed'], state['epoch'], state['next_batch'], settings['max_steps']-state['step'])
        epoch_batches = math.ceil(len(dataset)/settings['global_batch'])
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collator,
            num_workers=settings['loader_workers'], generator=torch.Generator().manual_seed(4000+state['epoch']))
        for raw in loader:
            metrics = take_step(corrupt_views(raw, model.tokenizer, noise, model.diffusion_recipe))
            state['step'] += 1
            state['next_batch'] += 1
            state['seen_records'] += metrics['record_views']//(2 if model.diffusion_recipe.complementary else 1)
            if state['next_batch'] == epoch_batches:
                state['epoch'] += 1
                state['next_batch'] = 0
            log(dict(step=state['step'], **metrics))
            stopping = rank_zero(lambda: (Path(plan['run'])/'STOP').exists(), rank)
            if state['step'] % settings['eval_every']==0 or state['step']==settings['max_steps'] or stopping:
                rng = capture_rng(noise)
                try:
                    validation = evaluate(model, plan, device, rank, world, collator_class, corrupt_views)
                finally:
                    restore_rng(rng, noise)
                log(dict(step=state['step'], **{'valid/'+key:value for key,value in validation.items()}))
                if state['best_loss'] is None or validation['loss'] < state['best_loss']:
                    state.update(best_loss=validation['loss'], best_step=state['step'])
                save_checkpoint(out, model, optimizer, scheduler, noise, state, provenance, rank, world)
            if stopping or state['step'] >= settings['max_steps']:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='phase', required=True)
    preparation = commands.add_parser('prepare', help='Freeze source, data and stage settings once')
    preparation.add_argument('--run', type=Path, default=DEFAULT_RUN)
    preparation.add_argument('--parent', type=Path, default=PARENT)
    preparation.add_argument('--recipe', type=Path, help='Optional JSON overrides for DiffusionRecipe')
    preparation.add_argument('--gpus', type=int, default=8)
    preparation.add_argument('--global-batch', type=int, default=1024)
    preparation.add_argument('--micro-views', type=int, default=16)
    preparation.add_argument('--max-steps', type=int, default=200000)
    preparation.add_argument('--warmup-steps', type=int, default=2000)
    preparation.add_argument('--learning-rate', type=float, default=2e-5)
    preparation.add_argument('--eval-every', type=int, default=1000)
    for phase in ('verify', 'smoke', 'train'):
        command = commands.add_parser(phase)
        command.add_argument('--run', type=Path, default=DEFAULT_RUN)
        if phase != 'verify':
            command.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    command.add_argument('--resume', help='latest, or the absolute latest checkpoint of this run')
    args = parser.parse_args()
    if args.phase=='prepare':
        prepare(args)
        return
    if args.phase=='verify':
        read_plan(args.run, full_data=True)
        print('Frozen source, BERT82688 parent and complete V10 data verification passed.')
        return
    rank, world, local = (int(os.environ.get(key, default)) for key,default in
                          (('RANK','0'),('WORLD_SIZE','1'),('LOCAL_RANK','0')))
    device = torch.device(args.device, local) if args.device=='cuda' else torch.device('cpu')
    if device.type=='cuda':
        torch.cuda.set_device(device)
    dist.init_process_group(backend='nccl' if device.type=='cuda' else 'gloo', timeout=timedelta(minutes=30))
    try:
        plan = rank_zero(lambda: read_plan(args.run, full_data=True), rank)
        if Path(__file__).resolve() != Path(plan['source_root'])/'scripts/research/train_v12_diffusion.py':
            raise ValueError('Execute the frozen trainer, not a mutable live source')
        run(plan, args.phase, device, rank, world, getattr(args, 'resume', None))
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
