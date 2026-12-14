"""V14.1 BERT multi-node DDP pretraining: anti-collapse, zero-mask-sink real-pad + anti-overfitting 6-domain weights.

Key P0 upgrades over V14 BERT:
  1. `V141Backbone` removes per-block `type_feature_gate` broadcast (prevents H->L rank-1 collapse).
  2. `V141BERTCollator` converts ALL post-`<eos>` trailing slots to real `<pad>` (`attention_mask=0`),
     eliminating attended unsupervised `<mask>` sinks on full-length chains.
  3. `V141_DOMAIN_WEIGHTS` (ab_full=30% / tcr_full=33% / nb_vhh=20% / tcr_short=15% / complex=1.8% / nb_vnar=0.2%)
     keeps small complex & VNAR domains <= 0.7x instead of 5-6x oversampling.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import model_dimensions
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import (
    BERT_ARCHITECTURE,
    BERT_SCHEMA,
    V141BERTCollator,
    V141BERTModel,
    parameter_count,
    v141_bert_corrupt,
)
from dllm.pipelines.immune_llada.release_versions import DATA_INDEX as V10_DATA_INDEX
from scripts.research.bert_mlm_data import (
    CompleteEpochBatchSampler,
    IndexedPreparedDataset,
    V141_DOMAIN_WEIGHTS,
    V141_V11_DOMAIN_WEIGHTS,
    WeightedDomainBatchSampler,
    write_json,
)

V11_DATA_INDEX = Path('/project_c20250601/251105016/project/dllm_test/output/immune_v11_unified_20261130/data/index.json')
from scripts.research.bert_mlm_eval import token_validation
from scripts.research.run_bert_mlm import make_scheduler
from scripts.research.v13_wandb import (
    DEFAULT_ENTITY,
    DEFAULT_PROJECT,
    format_eval_metrics,
    format_train_metrics,
    init_wandb_run,
    safe_finish,
    safe_log,
)
from scripts.research.v13_zeroshot_eval import zeroshot_validation


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', init_method='env://')
        return rank, world, local_rank, torch.device('cuda', local_rank)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    return 0, 1, 0, device


def save_full_checkpoint(
    out_dir: Path,
    model: V141BERTModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    state: dict,
    rank: int,
    world: int,
) -> Path:
    ckpt_dir = out_dir / 'checkpoints' / f"checkpoint-{state['step']}"
    if rank == 0:
        tmp = ckpt_dir.with_name(ckpt_dir.name + '.tmp')
        if tmp.exists():
            shutil.rmtree(tmp)
        model.save_pretrained(tmp)
        torch.save(optimizer.state_dict(), tmp / 'optimizer.pt')
        torch.save(scheduler.state_dict(), tmp / 'scheduler.pt')
        write_json(tmp / 'state.json', state)
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        tmp.replace(ckpt_dir)
        write_json(out_dir / 'latest_checkpoint.json', dict(step=state['step'], path=str(ckpt_dir)))
    if world > 1:
        dist.barrier()
    return ckpt_dir


def prune_checkpoints(out_dir: Path, keep_steps: set[int], rank: int) -> None:
    if rank != 0:
        return
    ckpt_root = out_dir / 'checkpoints'
    if not ckpt_root.exists():
        return
    for d in sorted(ckpt_root.glob('checkpoint-*')):
        try:
            s = int(d.name.split('-')[1])
        except (IndexError, ValueError):
            continue
        if s not in keep_steps:
            shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-index', type=Path, default=V11_DATA_INDEX)
    parser.add_argument('--name', type=str, default='v14_1_bert_77m_v11_gb1024')
    parser.add_argument('--model-size', type=str, default='77m', choices=('77m', '300m'))
    parser.add_argument('--sampler', type=str, default='balanced', choices=('balanced', 'epoch'))
    parser.add_argument('--global-batch', type=int, default=1024)
    parser.add_argument('--micro-batch', type=int, default=32)
    parser.add_argument('--lr-schedule', type=str, default='cosine', choices=('cosine', 'two_stage_const'))
    parser.add_argument('--peak-lr', type=float, default=3e-4)
    parser.add_argument('--min-lr-ratio', type=float, default=0.05)
    parser.add_argument('--mid-lr', type=float, default=1e-4)
    parser.add_argument('--floor-lr', type=float, default=5e-5)
    parser.add_argument('--warmup-steps', type=int, default=5000)
    parser.add_argument('--stage1-end-step', type=int, default=10336)
    parser.add_argument('--stage2-end-step', type=int, default=20672)
    parser.add_argument('--max-steps', type=int, default=150000)
    parser.add_argument('--beta2', type=float, default=0.98)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--activation-checkpointing', action='store_true')
    parser.add_argument('--skip-zeroshot', action='store_true')
    parser.add_argument('--no-wandb', action='store_true')
    parser.add_argument('--wandb-entity', type=str, default=DEFAULT_ENTITY)
    parser.add_argument('--wandb-project', type=str, default=DEFAULT_PROJECT)
    parser.add_argument('--wandb-run-id', type=str, default=None)
    args = parser.parse_args()

    if not args.output.is_absolute():
        raise ValueError('Use an absolute --output directory')

    rank, world, local_rank, device = setup_distributed()
    if args.global_batch % (world * args.micro_batch) != 0:
        raise ValueError(f'global_batch={args.global_batch} not divisible by world*micro={world*args.micro_batch}')
    grad_accum = args.global_batch // (world * args.micro_batch)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    data_index_path = args.data_index if args.data_index.exists() else V10_DATA_INDEX
    index = json.loads(data_index_path.read_text())
    domain_weights = V141_V11_DOMAIN_WEIGHTS if index.get('release_label') == 'V11' else V141_DOMAIN_WEIGHTS
    base_cfg = FixedChainConfig(**json.loads((Path(index['data_dir']) / 'immune_config.json').read_text()))
    cfg = replace(base_cfg, **model_dimensions(args.model_size))

    dataset = IndexedPreparedDataset(data_index_path, split='train')
    steps_per_epoch = math.ceil(len(dataset) / args.global_batch)

    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    model = V141BERTModel(cfg).to(device)
    actual_params = sum(p.numel() for p in model.parameters())
    expected_params = parameter_count(cfg)
    if actual_params != expected_params:
        raise ValueError(f'Parameter count mismatch: {actual_params} != {expected_params}')
    if args.activation_checkpointing:
        model.backbone.set_activation_checkpointing('whole_layer')
    if device.type == 'cuda':
        for blk in model.backbone.transformer.blocks:
            blk.sdpa_backend = 'efficient'

    ddp = DistributedDataParallel(
        model, device_ids=[local_rank], broadcast_buffers=False,
        find_unused_parameters=False, gradient_as_bucket_view=True,
    ) if world > 1 else model

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.peak_lr,
        betas=(0.9, args.beta2),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    if args.lr_schedule == 'cosine':
        lr_schedule = dict(type='cosine', min_lr_ratio=args.min_lr_ratio)
        def _cos_mult(step: int) -> float:
            if step < args.warmup_steps:
                return (step + 1) / max(1, args.warmup_steps)
            progress = min(1.0, (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps))
            return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cos_mult)
    else:
        lr_schedule = dict(
            type='two_stage_const',
            mid_lr=args.mid_lr,
            floor_lr=args.floor_lr,
            stage1_end_step=args.stage1_end_step,
            stage2_end_step=args.stage2_end_step,
        )
        scheduler = make_scheduler(optimizer, args.max_steps, args.warmup_steps, schedule=lr_schedule)

    state = dict(step=0, epoch=0, next_batch=0, seen_records=0, best_checkpoints=[])
    latest_ptr = args.output / 'latest_checkpoint.json'
    resumed = False
    if latest_ptr.exists():
        ckpt_dir = Path(json.loads(latest_ptr.read_text())['path'])
        if (ckpt_dir / 'model.safetensors').exists():
            from safetensors.torch import load_file
            model.load_state_dict(load_file(str(ckpt_dir / 'model.safetensors')), strict=True)
            optimizer.load_state_dict(torch.load(ckpt_dir / 'optimizer.pt', map_location=device, weights_only=False))
            scheduler.load_state_dict(torch.load(ckpt_dir / 'scheduler.pt', map_location='cpu', weights_only=False))
            state = json.loads((ckpt_dir / 'state.json').read_text())
            resumed = True
            if rank == 0:
                print(f"RESUMED from {ckpt_dir} at step={state['step']} next_batch={state['next_batch']}", flush=True)

    run_config = dict(
        name=args.name,
        architecture=BERT_ARCHITECTURE,
        schema=BERT_SCHEMA,
        data_index=str(data_index_path),
        data_release=index.get('release_label', 'V10'),
        model_size=args.model_size,
        sampler=args.sampler,
        domain_weights=domain_weights if args.sampler == 'balanced' else None,
        parameters=actual_params,
        vocab_size=model.tokenizer.vocab_size,
        world_size=world,
        global_batch=args.global_batch,
        micro_batch=args.micro_batch,
        grad_accum=grad_accum,
        peak_lr=args.peak_lr,
        lr_schedule=lr_schedule,
        warmup_steps=args.warmup_steps,
        beta2=args.beta2,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        max_steps=args.max_steps,
        steps_per_epoch=steps_per_epoch,
        train_records=len(dataset),
        eval_every=args.eval_every,
        zeroshot_eval=not args.skip_zeroshot,
        activation_checkpointing=args.activation_checkpointing,
        seed=args.seed,
        device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        started_utc=datetime.now(timezone.utc).isoformat(),
    )
    if rank == 0:
        write_json(args.output / 'train_config.json', run_config)
        print('CONFIG ' + json.dumps(run_config), flush=True)

    wandb_run = None
    if rank == 0 and not args.no_wandb:
        tags = ['v14_1', 'bert', args.model_size, args.sampler, 'v12lr', f'{world}gpu']
        wandb_run = init_wandb_run(
            args.output,
            name=args.name,
            config=run_config,
            entity=args.wandb_entity,
            project=args.wandb_project,
            run_id=args.wandb_run_id,
            prefix='v14_1_bert',
            tags=tags,
            strict=False,
        )

    collator = V141BERTCollator(cfg)
    train_log = (args.output / 'train_log.jsonl').open('a') if rank == 0 else None
    eval_log = (args.output / 'eval_log.jsonl').open('a') if rank == 0 else None
    t_start = time.time()

    def run_eval_and_save() -> None:
        t0 = time.time()
        tokens = token_validation(model, index, device, rank=rank, world=world, batch_size=32)
        zs = None
        if not args.skip_zeroshot:
            zs = zeroshot_validation(model, device, rank=rank, world=world, batch_size=64)
        val_loss = float(tokens['all']['loss'])
        all_m = tokens['all']
        entry = dict(
            step=state['step'],
            epoch=state['epoch'],
            epoch_equiv=round(state['step'] / steps_per_epoch, 4),
            lr=float(optimizer.param_groups[0]['lr']),
            val_loss=val_loss,
            mask_acc=float(all_m.get('mask_accuracy', 0.0)),
            receptor_aa_loss=float(all_m.get('receptor_aa_loss', 0.0)),
            receptor_aa_acc=float(all_m.get('receptor_aa_accuracy', 0.0)),
            cdr_span_loss=float(all_m.get('cdr_span_loss', 0.0)),
            cdr_span_acc=float(all_m.get('cdr_span_accuracy', 0.0)),
            relation_loss=float(all_m.get('relation_loss', 0.0)),
            relation_acc=float(all_m.get('relation_accuracy', 0.0)),
            eval_seconds=round(time.time() - t0, 2),
            elapsed_seconds=round(time.time() - t_start, 1),
        )
        if zs is not None:
            entry.update(zs['flat'])

        best = [x for x in state['best_checkpoints'] if x['step'] != state['step']]
        best.append(dict(step=state['step'], val_loss=val_loss))
        best.sort(key=lambda x: (x['val_loss'], x['step']))
        state['best_checkpoints'] = best[:3]

        save_full_checkpoint(args.output, model, optimizer, scheduler, state, rank, world)
        keep = {x['step'] for x in state['best_checkpoints']} | {state['step']}
        prune_checkpoints(args.output, keep, rank)

        if rank == 0:
            write_json(args.output / f"validation_step{state['step']}.json", tokens)
            if zs is not None:
                write_json(args.output / f"zeroshot_step{state['step']}.json", zs)
            eval_log.write(json.dumps(entry) + '\n')
            eval_log.flush()
            safe_log(wandb_run, format_eval_metrics(entry))
            print('EVAL ' + json.dumps(entry), flush=True)

    if not resumed:
        run_eval_and_save()

    model.train()
    window_loss = 0.0
    window_steps = 0
    t_window = time.time()

    def _run_loader(loader):
        nonlocal window_loss, window_steps, t_window
        for raw_batch in loader:
            if state['step'] >= args.max_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            noise_gen = torch.Generator().manual_seed(args.seed * 1000000 + state['step'] * 128 + rank)
            noisy = v141_bert_corrupt(raw_batch, collator.tokenizer, noise_gen)
            n_rows = noisy['input_ids'].shape[0]
            local_tokens = noisy['labels'].ne(-100).sum()
            batch_counts = torch.stack((local_tokens, local_tokens.new_tensor(n_rows))).to(device)
            if world > 1:
                dist.all_reduce(batch_counts)
            global_tokens, global_rows = batch_counts.tolist()
            denom = max(1, global_tokens)

            local_loss_sum = 0.0
            for start in range(0, n_rows, args.micro_batch):
                end = min(start + args.micro_batch, n_rows)
                is_last = (end >= n_rows)
                mb = {k: v[start:end].to(device, non_blocking=True) for k, v in noisy.items()}
                sync_ctx = nullcontext() if (world == 1 or is_last) else ddp.no_sync()
                with sync_ctx:
                    with torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext():
                        out = ddp(**mb)
                        loss = out['loss_sum'] * (float(world) / denom)
                    loss.backward()
                local_loss_sum += float(out['loss_sum'].detach().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
            lr_used = float(optimizer.param_groups[0]['lr'])
            optimizer.step()
            scheduler.step()

            loss_t = torch.tensor(local_loss_sum, dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(loss_t)
            step_loss = float(loss_t.item()) / denom

            state['step'] += 1
            state['next_batch'] += 1
            state['seen_records'] += global_rows
            window_loss += step_loss
            window_steps += 1

            if rank == 0 and (state['step'] % args.log_every == 0 or state['step'] == 1 or state['step'] == args.max_steps):
                dt = max(1e-6, time.time() - t_window)
                rec = dict(
                    step=state['step'],
                    epoch=state['epoch'],
                    epoch_equiv=round(state['step'] / steps_per_epoch, 4),
                    lr=lr_used,
                    train_loss=round(window_loss / max(1, window_steps), 5),
                    last_step_loss=round(step_loss, 5),
                    grad_norm=round(grad_norm, 4),
                    steps_per_sec=round(window_steps / dt, 3),
                    elapsed_seconds=round(time.time() - t_start, 1),
                )
                train_log.write(json.dumps(rec) + '\n')
                train_log.flush()
                safe_log(wandb_run, format_train_metrics(rec))
                print('TRAIN ' + json.dumps(rec), flush=True)
                window_loss = 0.0
                window_steps = 0
                t_window = time.time()

            if state['step'] % args.eval_every == 0 or state['step'] == args.max_steps:
                run_eval_and_save()
                model.train()

    if args.sampler == 'balanced':
        if state['step'] < args.max_steps:
            sampler = WeightedDomainBatchSampler(
                dataset,
                global_batch=args.global_batch,
                rank=rank,
                world_size=world,
                seed=args.seed,
                num_batches=args.max_steps,
                start_batch=state['step'],
                domain_weights=domain_weights,
            )
            loader = DataLoader(
                dataset,
                batch_sampler=sampler,
                collate_fn=collator,
                num_workers=args.num_workers,
                pin_memory=(device.type == 'cuda'),
                persistent_workers=False,
            )
            _run_loader(loader)
    else:
        while state['step'] < args.max_steps:
            sampler = CompleteEpochBatchSampler(
                len(dataset), args.global_batch, rank, world,
                args.seed, state['epoch'], start_batch=state['next_batch'],
            )
            loader = DataLoader(
                dataset,
                batch_sampler=sampler,
                collate_fn=collator,
                num_workers=args.num_workers,
                pin_memory=(device.type == 'cuda'),
                persistent_workers=False,
            )
            _run_loader(loader)
            if state['step'] < args.max_steps:
                state['epoch'] += 1
                state['next_batch'] = 0

    if rank == 0:
        train_log.close()
        eval_log.close()
        safe_finish(wandb_run)
        (args.output / 'TRAINING_COMPLETE_MARKER').write_text(json.dumps(state, indent=2) + '\n')
        print('TRAINING_COMPLETE ' + json.dumps(state), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
