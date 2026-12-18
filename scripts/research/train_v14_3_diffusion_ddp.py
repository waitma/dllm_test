"""V14.3 77M/300M CADD Diffusion DDP trainer: unified all-token diffusion (no region/chain-task split; all special & target tokens diffused).

Activate pllm, then launch on 8 GPUs:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    torchrun --standalone --nproc_per_node=8 \
    /project_c20250601/251105016/project/dllm_test/scripts/research/train_v14_3_diffusion_ddp.py \
    --output /abs/output/dir --model-size 77m --global-batch 1024 --micro-views 32 --sampler balanced

Changes relative to V14.2 Diffusion:
  1. `V143DiffusionCollator` + `corrupt_views_v143`: removes all region/CDR and chain-task branching.
     Every attended non-relation token in the sequence (receptor AA, receptor primary & trailing `<eos>`,
     target-context AA `antigen`/`peptide`/`mhc`, and ALL grammar/special tokens `<prots>`, `<protd>`,
     `<ab>`, `<nb>`, `<tcr>`, `<pep>`, `<null>`, `.`, `<unknown>`, `<cdr3>`) co-diffuses at one shared
     noise time `t` with complementary two-view CADD corruption.
  2. `V143DiffusionModel`: preserves exact V14.2 backbone (`V13ESMCOutputBackbone` with per-layer
     `type_feature_gate`; 77,541,354 / 304,796,943 params), allows predicting all vocab tokens except
     `<pad>` and `<mask>`, and permits CADD continuous states on any attended `<mask>` slot.
  3. Explicit relation tokens (`<binding>`, `<nonbinding>`) stay 100% discrete-masked with zero
     continuous noise; nonbinding records remain relation-only supervised via `eligible_mask`.
  4. Optional `--init-from /abs/path/to/ckpt` supports warm-starting from V14.2 BERT/Diffusion or V14.3.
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
from dllm.pipelines.immune_llada.fixed_chain.v14_3 import (
    DIFF_ARCHITECTURE,
    DIFF_OBJECTIVE,
    DIFF_OPTIONS,
    DIFF_SCHEMA,
    DynamicV143MicrobatchCollator,
    V143DiffusionCollator,
    V143DiffusionModel,
    V143DiffusionRecipe,
    corrupt_views_v143,
    parameter_count,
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
from scripts.research.v13_wandb import (
    DEFAULT_ENTITY,
    DEFAULT_PROJECT,
    format_eval_metrics,
    format_train_metrics,
    init_wandb_run,
    safe_finish,
    safe_log,
)
from scripts.research.v14_diffusion_gen_eval import generative_validation

V11_DATA_INDEX = Path('/project_c20250601/251105016/project/dllm_test/output/immune_v11_unified_20261130/data/index.json')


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


def make_cosine_scheduler(optimizer, max_steps: int, warmup_steps: int, min_ratio: float = 0.05):
    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


@torch.no_grad()
def diffusion_validation(
    model: V143DiffusionModel,
    index: dict,
    device: torch.device,
    rank: int,
    world: int,
    max_records: int = 256,
    trailing_eos_total_weight: float = 2.0,
) -> dict:
    rows = [json.loads(line)['record'] for line in Path(index['files']['token_valid']['path']).read_text().splitlines() if line.strip()]
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(1701))[:max_records]
    collator = V143DiffusionCollator(model.config)
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    was_training = model.training
    model.eval()
    try:
        for idx in order[rank::world].tolist():
            raw = collator([rows[idx]])
            batch = corrupt_views_v143(
                raw, model.tokenizer, torch.Generator().manual_seed(7000 + idx), model.diffusion_recipe,
                trailing_eos_total_weight=trailing_eos_total_weight,
            )
            with torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext():
                res = model(**{k: v.to(device) for k, v in batch.items()})
            totals[0] += res['loss_sum'].double()
            totals[1] += res['ce_sum'].double()
            totals[2] += res['tokens'].double()
            totals[3] += res['correct'].double()
            totals[4] += len(batch['input_ids'])
        if world > 1:
            dist.all_reduce(totals)
        return dict(
            val_loss=float(totals[0] / totals[4].clamp_min(1)),
            val_ce=float(totals[1] / totals[2].clamp_min(1)),
            val_acc=float(totals[3] / totals[2].clamp_min(1)),
            val_tokens=int(totals[2]),
        )
    finally:
        model.train(was_training)


def save_full_checkpoint(
    out_dir: Path,
    model: V143DiffusionModel,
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


def sync_runtime_eval_every(
    out_dir: Path,
    current_eval_every: int,
    device: torch.device,
    rank: int,
    world: int,
) -> int:
    val = current_eval_every
    if rank == 0:
        override_path = out_dir / 'runtime_overrides.json'
        if override_path.is_file():
            try:
                data = json.loads(override_path.read_text())
                cand = int(data.get('eval_every', current_eval_every))
                if cand >= 1:
                    val = cand
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
    if world > 1:
        buf = torch.tensor([val], dtype=torch.int64, device=device)
        dist.broadcast(buf, src=0)
        val = int(buf.item())
    return val


def write_gen_board(board_path: Path, eval_log_path: Path, title: str) -> None:
    rows = []
    if eval_log_path.exists():
        for ln in eval_log_path.read_text().splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    lines = [
        f'# {title} Generative Evaluation Board (CADD All-Token Diffusion)',
        '',
        f'Last updated (UTC): {datetime.now(timezone.utc).isoformat()}',
        '',
        '| Step | `val_loss` | `val_ce` | `val_acc` | `Ab H3 AAR` | `Ab 6-CDR` | `H->L EOS / LenErr / AAR` | `L->H EOS / LenErr / AAR` | `TCR β3 / α3` |',
        '| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for r in rows:
        lines.append(
            f"| **{r['step']}** | {r['val_loss']:.4f} | {r['val_ce']:.4f} | {r['val_acc']*100:.2f}% "
            f"| {r.get('gen/ab_cdrh3_aar', 0)*100:.2f}% "
            f"| {r.get('gen/ab_6cdr_macro_aar', 0)*100:.2f}% "
            f"| {r.get('gen/ab_h2l_eos_rate', 0)*100:.0f}% / {r.get('gen/ab_h2l_len_err', 0):.1f} / {r.get('gen/ab_h2l_aar', 0)*100:.1f}% "
            f"| {r.get('gen/ab_l2h_eos_rate', 0)*100:.0f}% / {r.get('gen/ab_l2h_len_err', 0):.1f} / {r.get('gen/ab_l2h_aar', 0)*100:.1f}% "
            f"| {r.get('gen/tcr_cdr_beta3_aar', 0)*100:.2f}% / {r.get('gen/tcr_cdr_alpha3_aar', 0)*100:.2f}% |"
        )
    tmp = board_path.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(board_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-index', type=Path, default=V11_DATA_INDEX)
    parser.add_argument('--init-from', type=Path, default=None,
                        help='Optional compatible V14.2 BERT/Diffusion or V14.3 checkpoint for warm-start.')
    parser.add_argument('--name', type=str, default='v14_3_77m_diffusion_v11_gb1024')
    parser.add_argument('--model-size', type=str, default='77m', choices=('77m', '300m'))
    parser.add_argument('--sampler', type=str, default='balanced', choices=('balanced', 'uniform'))
    parser.add_argument('--global-batch', type=int, default=1024)
    parser.add_argument('--micro-views', type=int, default=32)
    parser.add_argument('--stratified-ranks', action=argparse.BooleanOptionalAction, default=True,
                        help='Evenly stratify each domain bucket across DDP ranks to eliminate straggler imbalance.')
    parser.add_argument('--dynamic-microbatch', action=argparse.BooleanOptionalAction, default=True,
                        help='Sort each rank batch by length and dynamically trim padding per micro-batch.')
    parser.add_argument('--max-tokens-per-microbatch', type=int, default=32768,
                        help='Token budget (views * padded_len) per dynamic micro-batch.')
    parser.add_argument('--max-views-per-microbatch', type=int, default=128,
                        help='Hard cap on views per dynamic micro-batch.')
    parser.add_argument('--max-len-ratio', type=float, default=1.25,
                        help='Maximum max_len/min_len ratio allowed inside one dynamic micro-batch.')
    parser.add_argument('--max-len-gap', type=int, default=48,
                        help='Absolute token length gap allowance inside one dynamic micro-batch.')
    parser.add_argument('--peak-lr', type=float, default=3e-4)
    parser.add_argument('--min-lr-ratio', type=float, default=0.05)
    parser.add_argument('--warmup-steps', type=int, default=5000)
    parser.add_argument('--max-steps', type=int, default=150000)
    parser.add_argument('--lr-schedule-steps', type=int,
                        help='Cosine schedule horizon when stopping before the original run would end.')
    parser.add_argument('--beta2', type=float, default=0.98)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--trailing-eos-weight', type=float, default=V143DiffusionRecipe.trailing_eos_total_weight)
    parser.add_argument('--focal-gamma', type=float, default=V143DiffusionRecipe.focal_gamma)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--val-records', type=int, default=256)
    parser.add_argument('--gen-steps', type=int, default=32)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--activation-checkpointing', action='store_true')
    parser.add_argument('--skip-gen-eval', action='store_true')
    parser.add_argument('--no-wandb', action='store_true')
    parser.add_argument('--wandb-entity', type=str, default=DEFAULT_ENTITY)
    parser.add_argument('--wandb-project', type=str, default=DEFAULT_PROJECT)
    parser.add_argument('--wandb-run-id', type=str, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    if not args.output.is_absolute():
        raise ValueError('Use an absolute --output directory')

    rank, world, local_rank, device = setup_distributed()
    if args.global_batch % world != 0:
        raise ValueError(f'global_batch={args.global_batch} not divisible by world={world}')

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
    recipe = V143DiffusionRecipe(
        focal_gamma=args.focal_gamma,
        trailing_eos_total_weight=args.trailing_eos_weight,
    )
    dataset = IndexedPreparedDataset(data_index_path, split='train')

    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    if args.init_from is not None:
        model = V143DiffusionModel.from_parent(args.init_from, recipe=recipe).to(device)
        if model.config != cfg:
            raise ValueError(f'Parent config mismatch: {model.config} != {cfg}')
    else:
        model = V143DiffusionModel(cfg, recipe).to(device)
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
    schedule_steps = args.lr_schedule_steps if args.lr_schedule_steps is not None else args.max_steps
    scheduler = make_cosine_scheduler(optimizer, schedule_steps, args.warmup_steps, min_ratio=args.min_lr_ratio)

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
                print(f"RESUMED from {ckpt_dir} at step={state['step']}", flush=True)

    run_config = dict(
        name=args.name,
        architecture=DIFF_ARCHITECTURE,
        schema=DIFF_SCHEMA,
        objective=DIFF_OBJECTIVE,
        noising_scope=DIFF_OPTIONS['noising_scope'],
        special_token_diffusion=DIFF_OPTIONS['special_token_diffusion'],
        target_context_diffusion=DIFF_OPTIONS['target_context_diffusion'],
        init_from=str(args.init_from) if args.init_from is not None else None,
        data_index=str(data_index_path),
        data_release=index.get('release_label', 'V10'),
        model_size=args.model_size,
        parameters=actual_params,
        vocab_size=model.tokenizer.vocab_size,
        sampler=args.sampler,
        domain_weights=domain_weights if args.sampler == 'balanced' else None,
        trailing_eos_total_weight=args.trailing_eos_weight,
        world_size=world,
        global_batch=args.global_batch,
        micro_views=args.micro_views,
        stratified_ranks=bool(args.stratified_ranks),
        dynamic_microbatch=bool(args.dynamic_microbatch),
        max_tokens_per_microbatch=args.max_tokens_per_microbatch if args.dynamic_microbatch else None,
        max_views_per_microbatch=args.max_views_per_microbatch if args.dynamic_microbatch else None,
        max_len_ratio=args.max_len_ratio if args.dynamic_microbatch else None,
        max_len_gap=args.max_len_gap if args.dynamic_microbatch else None,
        activation_checkpointing=bool(args.activation_checkpointing),
        peak_lr=args.peak_lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        lr_schedule_steps=schedule_steps,
        beta2=args.beta2,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        eval_every=args.eval_every,
        val_records=args.val_records,
        gen_steps=args.gen_steps,
        recipe=recipe.to_dict(),
        seed=args.seed,
        device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        started_utc=datetime.now(timezone.utc).isoformat(),
    )
    if rank == 0:
        write_json(args.output / 'train_config.json', run_config)
        print('CONFIG ' + json.dumps(run_config), flush=True)

    wandb_run = None
    if rank == 0 and not args.no_wandb:
        wandb_run = init_wandb_run(
            args.output,
            name=args.name,
            config=run_config,
            entity=args.wandb_entity,
            project=args.wandb_project,
            run_id=args.wandb_run_id,
            prefix='v14_3_diff',
            tags=['v14_3', 'diffusion', 'all_token', args.model_size, args.sampler, index.get('release_label', 'V10').lower()],
            strict=False,
        )

    collator = V143DiffusionCollator(cfg)
    train_log = (args.output / 'train_log.jsonl').open('a') if rank == 0 else None
    eval_log_path = args.output / 'eval_log.jsonl'
    eval_log = eval_log_path.open('a') if rank == 0 else None
    board_path = args.output / 'AUTO_GEN_BOARD.md'
    t_start = time.time()

    def run_eval_and_save() -> None:
        t0 = time.time()
        val_m = diffusion_validation(
            model, index, device, rank, world,
            max_records=args.val_records,
            trailing_eos_total_weight=args.trailing_eos_weight,
        )
        gen_m = None
        if not args.skip_gen_eval:
            gen_m = generative_validation(model, device, rank=rank, world=world, steps=args.gen_steps)
        entry = dict(
            step=state['step'],
            lr=float(optimizer.param_groups[0]['lr']),
            **val_m,
            eval_seconds=round(time.time() - t0, 2),
            elapsed_seconds=round(time.time() - t_start, 1),
        )
        if gen_m is not None:
            entry.update(gen_m['flat'])

        best = [x for x in state['best_checkpoints'] if x['step'] != state['step']]
        best.append(dict(step=state['step'], val_loss=val_m['val_loss']))
        best.sort(key=lambda x: (x['val_loss'], x['step']))
        state['best_checkpoints'] = best[:3]

        save_full_checkpoint(args.output, model, optimizer, scheduler, state, rank, world)
        keep = {x['step'] for x in state['best_checkpoints']} | {state['step']}
        prune_checkpoints(args.output, keep, rank)

        if rank == 0:
            if gen_m is not None and (eval_every >= 200 or state['step'] == 0 or state['step'] % 1000 == 0 or state['step'] == args.max_steps):
                write_json(args.output / f"gen_eval_step{state['step']}.json", gen_m)
            eval_log.write(json.dumps(entry) + '\n')
            eval_log.flush()
            safe_log(wandb_run, format_eval_metrics(entry))
            write_gen_board(board_path, eval_log_path, title=f'V14.3 {args.model_size.upper()} Diffusion')
            print('EVAL ' + json.dumps(entry), flush=True)

    eval_every = sync_runtime_eval_every(args.output, args.eval_every, device, rank, world)
    if not resumed:
        run_eval_and_save()

    model.train()
    window_loss, window_ce, window_acc, window_pad_ratio, window_mbs, window_steps = 0.0, 0.0, 0.0, 0.0, 0.0, 0
    t_window = time.time()

    loader_collate_fn = (
        DynamicV143MicrobatchCollator(
            collator,
            views_per_record=2 if recipe.complementary else 1,
            max_tokens_per_microbatch=args.max_tokens_per_microbatch,
            max_views_per_microbatch=args.max_views_per_microbatch,
            max_len_ratio=args.max_len_ratio,
            max_len_gap=args.max_len_gap,
        )
        if args.dynamic_microbatch
        else collator
    )

    def make_loader():
        if args.sampler == 'balanced':
            sampler = WeightedDomainBatchSampler(
                dataset, args.global_batch, rank, world, args.seed,
                num_batches=args.max_steps, start_batch=state['step'],
                domain_weights=domain_weights,
                stratified_ranks=args.stratified_ranks,
            )
        else:
            sampler = CompleteEpochBatchSampler(
                len(dataset), args.global_batch, rank, world,
                args.seed, state['epoch'], start_batch=state['next_batch'],
            )
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=loader_collate_fn,
            num_workers=args.num_workers,
            pin_memory=(device.type == 'cuda'),
            persistent_workers=False,
        )

    while state['step'] < args.max_steps:
        loader = make_loader()
        for batch_item in loader:
            if state['step'] >= args.max_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            noise_gen = torch.Generator().manual_seed(args.seed * 1000000 + state['step'] * 128 + rank)
            views_per_rec = 2 if recipe.complementary else 1

            if args.dynamic_microbatch:
                raw_microbatches = batch_item
                local_records = sum(int(mb['input_ids'].shape[0]) for mb in raw_microbatches)
                n_views = local_records * views_per_rec
                real_tok = sum(int(mb['attention_mask'].sum().item()) for mb in raw_microbatches)
                pad_tok = sum(int(mb['input_ids'].numel()) for mb in raw_microbatches)
                step_mbs = len(raw_microbatches)
            else:
                raw_batch = batch_item
                local_records = int(raw_batch['input_ids'].size(0))
                noisy = corrupt_views_v143(
                    raw_batch, collator.tokenizer, noise_gen, recipe,
                    trailing_eos_total_weight=args.trailing_eos_weight,
                )
                n_views = int(noisy['input_ids'].shape[0])
                real_tok = int(raw_batch['attention_mask'].sum().item())
                pad_tok = int(raw_batch['input_ids'].numel())
                step_mbs = math.ceil(n_views / args.micro_views)

            batch_counts = torch.tensor([n_views, local_records], dtype=torch.int64, device=device)
            if world > 1:
                dist.all_reduce(batch_counts)
            global_views, global_records = batch_counts.tolist()
            denom = max(1, global_views)

            totals = torch.zeros(4, device=device, dtype=torch.float64)
            if args.dynamic_microbatch:
                for mb_idx, mb_raw in enumerate(raw_microbatches):
                    noisy_mb = corrupt_views_v143(
                        mb_raw, collator.tokenizer, noise_gen, recipe,
                        trailing_eos_total_weight=args.trailing_eos_weight,
                    )
                    is_last = (mb_idx == len(raw_microbatches) - 1)
                    mb = {k: v.to(device, non_blocking=True) for k, v in noisy_mb.items()}
                    sync_ctx = nullcontext() if (world == 1 or is_last) else ddp.no_sync()
                    with sync_ctx:
                        with torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext():
                            out = ddp(**mb)
                            loss = out['loss_sum'] * (float(world) / denom)
                        loss.backward()
                    totals[0] += out['loss_sum'].detach().double()
                    totals[1] += out['ce_sum'].detach().double()
                    totals[2] += out['tokens'].detach().double()
                    totals[3] += out['correct'].detach().double()
            else:
                for start in range(0, n_views, args.micro_views):
                    end = min(start + args.micro_views, n_views)
                    is_last = (end >= n_views)
                    mb = {k: v[start:end].to(device, non_blocking=True) for k, v in noisy.items()}
                    sync_ctx = nullcontext() if (world == 1 or is_last) else ddp.no_sync()
                    with sync_ctx:
                        with torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext():
                            out = ddp(**mb)
                            loss = out['loss_sum'] * (float(world) / denom)
                        loss.backward()
                    totals[0] += out['loss_sum'].detach().double()
                    totals[1] += out['ce_sum'].detach().double()
                    totals[2] += out['tokens'].detach().double()
                    totals[3] += out['correct'].detach().double()

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
            lr_used = float(optimizer.param_groups[0]['lr'])
            optimizer.step()
            scheduler.step()

            if world > 1:
                dist.all_reduce(totals)
            step_loss = float(totals[0] / denom)
            step_ce = float(totals[1] / totals[2].clamp_min(1))
            step_acc = float(totals[3] / totals[2].clamp_min(1))
            step_pad_ratio = float(pad_tok / max(1, real_tok))

            state['step'] += 1
            state['next_batch'] += 1
            state['seen_records'] += global_records
            window_loss += step_loss
            window_ce += step_ce
            window_acc += step_acc
            window_pad_ratio += step_pad_ratio
            window_mbs += step_mbs
            window_steps += 1

            if rank == 0 and (state['step'] % args.log_every == 0 or state['step'] == 1 or state['step'] == args.max_steps):
                dt = max(1e-6, time.time() - t_window)
                rec = dict(
                    step=state['step'],
                    lr=lr_used,
                    train_loss=round(window_loss / max(1, window_steps), 5),
                    train_ce=round(window_ce / max(1, window_steps), 5),
                    train_acc=round(window_acc / max(1, window_steps), 5),
                    grad_norm=round(grad_norm, 4),
                    pad_ratio=round(window_pad_ratio / max(1, window_steps), 3),
                    microbatches=round(window_mbs / max(1, window_steps), 1),
                    steps_per_sec=round(window_steps / dt, 3),
                    elapsed_seconds=round(time.time() - t_start, 1),
                )
                train_log.write(json.dumps(rec) + '\n')
                train_log.flush()
                safe_log(wandb_run, format_train_metrics(rec))
                print('TRAIN ' + json.dumps(rec), flush=True)
                window_loss = window_ce = window_acc = window_pad_ratio = window_mbs = 0.0
                window_steps = 0
                t_window = time.time()

            if state['step'] % 50 == 0:
                new_eval_every = sync_runtime_eval_every(args.output, eval_every, device, rank, world)
                if new_eval_every != eval_every:
                    if rank == 0:
                        print(f"RUNTIME_OVERRIDE step={state['step']} eval_every {eval_every} -> {new_eval_every}", flush=True)
                    eval_every = new_eval_every

            if state['step'] % eval_every == 0 or state['step'] == args.max_steps:
                run_eval_and_save()
                model.train()

        if args.sampler == 'uniform' and state['step'] < args.max_steps:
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
