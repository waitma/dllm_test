"""Single-GPU V13 77M LR & scheduler sweep on a deterministic 10% V10 training subset.

Activate pllm, then run:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/research/run_v13_lr_sweep.py \
    --output /abs/output/dir --peak-lr 6e-4 --floor-lr 1e-4 --schedule epoch_decay_const

Supports:
  - epoch_decay_const: linear warmup -> cosine decay over 1 subset epoch -> constant floor_lr
  - const: linear warmup -> constant peak_lr
  - cosine: linear warmup -> cosine decay over max_steps -> floor_lr
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset

from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import (
    ARCHITECTURE,
    SCHEMA,
    V13Collator,
    V13Model,
    corrupt,
    model_dimensions,
    parameter_count,
)
from dllm.pipelines.immune_llada.release_versions import DATA_INDEX
from scripts.research.bert_mlm_data import IndexedPreparedDataset, write_json
from scripts.research.bert_mlm_eval import token_validation


def make_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    schedule: str,
    peak_lr: float,
    floor_lr: float,
    warmup_steps: int,
    decay_end_step: int,
    max_steps: int,
    mid_lr: float | None = None,
    stage2_end_step: int | None = None,
) -> torch.optim.lr_scheduler.LambdaLR:
    if schedule not in ('epoch_decay_const', 'two_stage_const', 'const', 'cosine'):
        raise ValueError(f'Unknown schedule: {schedule}')
    if peak_lr <= 0 or floor_lr < 0 or floor_lr > peak_lr:
        raise ValueError(f'Invalid peak_lr={peak_lr}, floor_lr={floor_lr}')
    floor_ratio = floor_lr / peak_lr
    mid_ratio = (mid_lr / peak_lr) if mid_lr is not None else floor_ratio
    s2_end = stage2_end_step if stage2_end_step is not None else (decay_end_step * 2)

    def multiplier(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-4, (step + 1) / warmup_steps)
        if schedule == 'const':
            return 1.0
        if schedule == 'two_stage_const':
            if step < decay_end_step:
                span = max(1, decay_end_step - warmup_steps)
                p = min(1.0, max(0.0, (step - warmup_steps) / span))
                return mid_ratio + (1.0 - mid_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
            if step < s2_end:
                span = max(1, s2_end - decay_end_step)
                p = min(1.0, max(0.0, (step - decay_end_step) / span))
                return floor_ratio + (mid_ratio - floor_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
            return floor_ratio
        end = decay_end_step if schedule == 'epoch_decay_const' else max_steps
        if step >= end:
            return floor_ratio
        span = max(1, end - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / span))
        return floor_ratio + (1.0 - floor_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def build_subset_indices(total_size: int, fraction: float, seed: int) -> list[int]:
    subset_size = max(1, int(round(total_size * fraction)))
    perm = torch.randperm(total_size, generator=torch.Generator().manual_seed(seed))
    return perm[:subset_size].tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--name', type=str, default='v13_lr_sweep')
    parser.add_argument('--model-size', type=str, default='77m', choices=('77m', '300m'))
    parser.add_argument('--schedule', type=str, default='epoch_decay_const',
                        choices=('epoch_decay_const', 'two_stage_const', 'const', 'cosine'))
    parser.add_argument('--peak-lr', type=float, required=True)
    parser.add_argument('--mid-lr', type=float, default=None)
    parser.add_argument('--floor-lr', type=float, default=1e-4)
    parser.add_argument('--warmup-steps', type=int, default=200)
    parser.add_argument('--decay-end-step', type=int, default=0,
                        help='0 = auto 1 epoch of the subset')
    parser.add_argument('--stage2-end-step', type=int, default=0,
                        help='0 = auto 2 epochs of the subset (for two_stage_const)')
    parser.add_argument('--final-repr-eval', action='store_true',
                        help='At final step, save V13 checkpoint and run Ab+TCR zeroshot + repr probes')
    parser.add_argument('--beta2', type=float, default=0.98)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--global-batch', type=int, default=1024)
    parser.add_argument('--micro-batch', type=int, default=32)
    parser.add_argument('--max-steps', type=int, default=4000)
    parser.add_argument('--data-fraction', type=float, default=0.10)
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--num-workers', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--subset-seed', type=int, default=20261125)
    parser.add_argument('--activation-checkpointing', action='store_true')
    args = parser.parse_args()

    if not args.output.is_absolute():
        raise ValueError('Use an absolute --output directory')
    if args.global_batch % args.micro_batch != 0:
        raise ValueError('global_batch must be divisible by micro_batch')
    grad_accum = args.global_batch // args.micro_batch

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    index = json.loads(DATA_INDEX.read_text())
    base_cfg = FixedChainConfig(**json.loads((Path(index['data_dir']) / 'immune_config.json').read_text()))
    cfg = replace(base_cfg, **model_dimensions(args.model_size))

    full_dataset = IndexedPreparedDataset(DATA_INDEX, split='train')
    subset_indices = build_subset_indices(len(full_dataset), args.data_fraction, args.subset_seed)
    subset = Subset(full_dataset, subset_indices)
    steps_per_epoch = math.ceil(len(subset) / args.global_batch)
    decay_end_step = args.decay_end_step if args.decay_end_step > 0 else steps_per_epoch

    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    model = V13Model(cfg).to(device)
    expected_params = parameter_count(cfg)
    actual_params = sum(p.numel() for p in model.parameters())
    assert actual_params == expected_params, f'Param mismatch: {actual_params} != {expected_params}'
    if args.activation_checkpointing:
        model.backbone.set_activation_checkpointing('whole_layer')
    if device.type == 'cuda':
        for block in model.backbone.transformer.blocks:
            block.sdpa_backend = 'efficient'

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.peak_lr,
        betas=(0.9, args.beta2),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    stage2_end_step = args.stage2_end_step if args.stage2_end_step > 0 else (steps_per_epoch * 2)
    scheduler = make_lr_scheduler(
        optimizer,
        schedule=args.schedule,
        peak_lr=args.peak_lr,
        floor_lr=args.floor_lr,
        warmup_steps=args.warmup_steps,
        decay_end_step=decay_end_step,
        max_steps=args.max_steps,
        mid_lr=args.mid_lr,
        stage2_end_step=stage2_end_step,
    )

    collator = V13Collator(cfg)
    config_dump = dict(
        name=args.name,
        architecture=ARCHITECTURE,
        schema=SCHEMA,
        model_size=args.model_size,
        parameters=actual_params,
        schedule=args.schedule,
        peak_lr=args.peak_lr,
        floor_lr=args.floor_lr,
        warmup_steps=args.warmup_steps,
        decay_end_step=decay_end_step,
        steps_per_subset_epoch=steps_per_epoch,
        beta2=args.beta2,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        global_batch=args.global_batch,
        micro_batch=args.micro_batch,
        grad_accum=grad_accum,
        max_steps=args.max_steps,
        data_fraction=args.data_fraction,
        subset_records=len(subset),
        full_train_records=len(full_dataset),
        eval_every=args.eval_every,
        seed=args.seed,
        subset_seed=args.subset_seed,
        device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        started_utc=datetime.now(timezone.utc).isoformat(),
    )
    write_json(args.output / 'sweep_config.json', config_dump)
    print(json.dumps(config_dump), flush=True)

    train_log = (args.output / 'train_log.jsonl').open('a')
    val_log = (args.output / 'val_log.jsonl').open('a')

    val_history = []
    best_val_loss = float('inf')
    best_val_step = -1

    def run_val(step_idx: int, elapsed_s: float) -> float:
        nonlocal best_val_loss, best_val_step
        t0 = time.time()
        val_res = token_validation(model, index, device, rank=0, world=1, batch_size=32)
        all_m = val_res['all']
        val_loss = float(all_m['loss'])
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_step = step_idx
        row = dict(
            step=step_idx,
            epoch_equiv=round(step_idx / steps_per_epoch, 4),
            lr=float(optimizer.param_groups[0]['lr']),
            val_loss=val_loss,
            mask_acc=float(all_m.get('mask_accuracy', 0.0)),
            receptor_aa_loss=float(all_m.get('receptor_aa_loss', 0.0)),
            receptor_aa_acc=float(all_m.get('receptor_aa_accuracy', 0.0)),
            cdr_span_loss=float(all_m.get('cdr_span_loss', 0.0)),
            cdr_span_acc=float(all_m.get('cdr_span_accuracy', 0.0)),
            relation_loss=float(all_m.get('relation_loss', 0.0)),
            relation_acc=float(all_m.get('relation_accuracy', 0.0)),
            val_seconds=round(time.time() - t0, 2),
            elapsed_seconds=round(elapsed_s, 1),
        )
        val_history.append(row)
        val_log.write(json.dumps(row) + '\n')
        val_log.flush()
        print('VAL ' + json.dumps(row), flush=True)
        return val_loss

    t_start = time.time()
    epoch = 0
    step = 0
    ckpt_path = args.output / 'latest_ckpt.pt'
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        step = int(ckpt['step'])
        epoch = int(ckpt['epoch'])
        best_val_loss = float(ckpt.get('best_val_loss', best_val_loss))
        best_val_step = int(ckpt.get('best_val_step', best_val_step))
        val_history = list(ckpt.get('val_history', []))
        print(f'RESUMED from {ckpt_path} at step={step} epoch={epoch}', flush=True)
    else:
        run_val(0, 0.0)

    model.train()

    def save_ckpt(cur_step: int, cur_epoch: int) -> None:
        tmp = ckpt_path.with_suffix('.pt.tmp')
        torch.save(dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            step=cur_step,
            epoch=cur_epoch,
            best_val_loss=best_val_loss,
            best_val_step=best_val_step,
            val_history=val_history,
        ), tmp)
        tmp.replace(ckpt_path)

    def epoch_loader(ep: int) -> DataLoader:
        gen = torch.Generator().manual_seed(args.seed + ep * 10007)
        return DataLoader(
            subset,
            batch_size=args.micro_batch,
            shuffle=True,
            generator=gen,
            num_workers=args.num_workers,
            pin_memory=(device.type == 'cuda'),
            persistent_workers=False,
            drop_last=True,
            collate_fn=collator,
        )

    loader_iter = iter(epoch_loader(epoch))
    # Advance within current epoch if resuming mid-epoch
    skip_batches = (step % steps_per_epoch) * grad_accum if step > 0 else 0
    for _ in range(skip_batches):
        try:
            next(loader_iter)
        except StopIteration:
            epoch += 1
            loader_iter = iter(epoch_loader(epoch))
            next(loader_iter)
    window_loss = 0.0
    window_steps = 0
    t_window = time.time()

    while step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        step_tokens = 0
        for micro_idx in range(grad_accum):
            try:
                raw_batch = next(loader_iter)
            except StopIteration:
                epoch += 1
                loader_iter = iter(epoch_loader(epoch))
                raw_batch = next(loader_iter)

            noise_gen = torch.Generator().manual_seed(args.seed * 100000 + step * 1024 + micro_idx)
            noisy = corrupt(raw_batch, collator.tokenizer, noise_gen)
            batch = {k: v.to(device, non_blocking=True) for k, v in noisy.items()}
            n_tok = int(batch['labels'].ne(-100).sum().item())
            if n_tok == 0:
                continue
            with torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else torch.no_grad():
                out = model(**batch)
                micro_loss = out['loss_sum'] / float(n_tok) / float(grad_accum)
            micro_loss.backward()
            step_loss_sum += float(out['loss_sum'].detach().item())
            step_tokens += n_tok

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
        lr_used = float(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
        step += 1

        step_loss = step_loss_sum / max(1, step_tokens)
        window_loss += step_loss
        window_steps += 1

        if step % args.log_every == 0 or step == 1 or step == args.max_steps:
            dt = max(1e-6, time.time() - t_window)
            rec = dict(
                step=step,
                epoch_equiv=round(step / steps_per_epoch, 4),
                lr=lr_used,
                train_loss=round(window_loss / max(1, window_steps), 5),
                last_step_loss=round(step_loss, 5),
                grad_norm=round(grad_norm, 4),
                steps_per_sec=round(window_steps / dt, 3),
                elapsed_seconds=round(time.time() - t_start, 1),
            )
            train_log.write(json.dumps(rec) + '\n')
            train_log.flush()
            print('TRAIN ' + json.dumps(rec), flush=True)
            window_loss = 0.0
            window_steps = 0
            t_window = time.time()

        if step % args.eval_every == 0 or step == args.max_steps:
            run_val(step, time.time() - t_start)
            save_ckpt(step, epoch)
            model.train()

    train_log.close()
    val_log.close()

    downstream_eval = None
    if args.final_repr_eval:
        from scripts.research.v13_zeroshot_eval import representation_probe_validation, zeroshot_validation
        model.save_pretrained(args.output / 'final_checkpoint')
        zs = zeroshot_validation(model, device, rank=0, world=1, batch_size=64)
        rp = representation_probe_validation(model, index, device, batch_size=32)
        downstream_eval = dict(zeroshot=zs, representation=rp, combined_flat={**zs['flat'], **rp['flat']})
        write_json(args.output / 'final_downstream_eval.json', downstream_eval)
        print('FINAL_DOWNSTREAM ' + json.dumps(downstream_eval['combined_flat']), flush=True)

    summary = dict(
        **config_dump,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        total_seconds=round(time.time() - t_start, 1),
        best_val_loss=best_val_loss,
        best_val_step=best_val_step,
        final_val_loss=val_history[-1]['val_loss'] if val_history else None,
        final_downstream=downstream_eval['combined_flat'] if downstream_eval else None,
        val_curve=[dict(step=r['step'], lr=r['lr'], val_loss=r['val_loss'],
                        receptor_aa_acc=r['receptor_aa_acc'], cdr_span_acc=r['cdr_span_acc'])
                   for r in val_history],
    )
    write_json(args.output / 'summary.json', summary)
    print('DONE ' + json.dumps(dict(name=args.name, best_val_loss=best_val_loss,
                                    best_val_step=best_val_step,
                                    final_val_loss=summary['final_val_loss'],
                                    total_seconds=summary['total_seconds'])), flush=True)


if __name__ == '__main__':
    main()
