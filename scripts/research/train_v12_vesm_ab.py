"""Prepare, verify, export sharded LLR cache, smoke-qualify, and train V12-Expert-Ab.

Activate pllm, then use the shell entrypoint:
  bash /project_c20250601/251105016/project/dllm_test/scripts/research/run_v12_vesm_ab.sh prepare --ensemble /abs/ensemble_spec.json
  bash /project_c20250601/251105016/project/dllm_test/scripts/research/run_v12_vesm_ab.sh verify
  bash /project_c20250601/251105016/project/dllm_test/scripts/research/run_v12_vesm_ab.sh train

Initializes strictly from V12 BERT checkpoint-82688, exports sharded fp16 Jagged
Memmap multi-teacher LLR cache across all allocated GPUs (resumable per shard),
qualifies max-length (2048) two-branch memory and exact save/resume replay, and
runs two-stage VESM co-distillation + native region_mlm training.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.region_mlm import AMINO_ACIDS
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import SCHEMA as V12_SCHEMA, V12Collator
from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import (
    V12VESMModel,
    VESMRecipe,
    prepare_vesm_batch,
)
from dllm.pipelines.immune_llada.release_versions import DATA_INDEX, DATA_INDEX_SHA256, verify_local_data
from dllm.pipelines.llada.models.configuration_llada import ActivationCheckpointingStrategy
from scripts.research.ab_vesm_teachers import (
    AB_SOURCES,
    ESMC_600M_DIR,
    ESM2_650M_DIR,
    AntibodyVESMCollator,
    AntibodyVESMDataset,
    TEACHER_WEIGHTS_ROOT,
    TeacherEnsembleSpec,
    export_shard_llr_cache,
    load_teacher_by_name,
    materialize_training_batch,
    shard_cache_name,
)
from scripts.research.bert_mlm_data import CompleteEpochBatchSampler, sha, step_budget, write_json
from scripts.research.immune_v10_data import verify_release
from scripts.research.run_bert_mlm import (
    capture_rng,
    load_checkpoint,
    rank_zero,
    restore_rng,
    save_checkpoint,
)
from scripts.research.v12_distributed import shared_storage_gate

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
PARENT = ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'
DEFAULT_RUN = ROOT / 'output/v12_vesm_ab_from82688_8gpu_20261124'
NCCL_TEMPLATE_RUN = ROOT / 'output/v12_diffusion_cadd_from82688_hwguard_20261116'


def verify_parent(parent: Path) -> dict:
    parent = Path(parent)
    receipt = json.loads((parent / 'checkpoint_receipt.json').read_text())
    if receipt.get('status') != 'complete' or receipt.get('step') != 82688:
        raise ValueError('This stage must initialize from complete V12 BERT step 82688')
    files = ('model.safetensors', 'immune_config.json', 'research_config.json', 'vocabulary.json', 'state.json')
    for name in files:
        if sha(parent / name) != receipt['files'][name]:
            raise ValueError('Changed parent file: ' + name)
    settings = json.loads((parent / 'research_config.json').read_text())
    if settings.get('schema') != V12_SCHEMA or json.loads((parent / 'state.json').read_text())['step'] != 82688:
        raise ValueError('Parent is not the requested V12 BERT checkpoint-82688')
    return dict(
        path=str(parent.resolve()),
        step=82688,
        receipt_sha256=sha(parent / 'checkpoint_receipt.json'),
        files={name: receipt['files'][name] for name in files},
    )


def teacher_weight_files(ensemble: TeacherEnsembleSpec) -> dict[str, str]:
    used = sorted(set(list(ensemble.ab_teachers) + [ensemble.general_teacher]))
    mapping = {
        'ours_v12_82688': [PARENT / 'model.safetensors', PARENT / 'research_config.json'],
        'currab': [TEACHER_WEIGHTS_ROOT / 'CurrAb/model.safetensors', TEACHER_WEIGHTS_ROOT / 'CurrAb/config.json'],
        'balm_paired': [
            TEACHER_WEIGHTS_ROOT / 'BALM-paired/model.safetensors',
            TEACHER_WEIGHTS_ROOT / 'BALM-paired/config.json',
        ],
        'igbert': [
            TEACHER_WEIGHTS_ROOT / 'IgBert/model.safetensors'
            if (TEACHER_WEIGHTS_ROOT / 'IgBert/model.safetensors').exists()
            else TEACHER_WEIGHTS_ROOT / 'IgBert/pytorch_model.bin',
            TEACHER_WEIGHTS_ROOT / 'IgBert/config.json',
        ],
        'antiberta2': [
            TEACHER_WEIGHTS_ROOT / 'antiberta2/model.safetensors',
            TEACHER_WEIGHTS_ROOT / 'antiberta2/config.json',
            TEACHER_WEIGHTS_ROOT / 'antiberta2/vocab.txt',
        ],
        'ablang2': [
            TEACHER_WEIGHTS_ROOT / 'ablang2_pkg/ablang2/model-weights-ablang2-paired/model.pt',
            TEACHER_WEIGHTS_ROOT / 'ablang2_pkg/ablang2/model-weights-ablang2-paired/hparams.json',
        ],
        'esmc_600m': [ESMC_600M_DIR / 'model.safetensors', ESMC_600M_DIR / 'config.json'],
        'esm2_650m': [ESM2_650M_DIR / 'model.safetensors', ESM2_650M_DIR / 'config.json'],
    }
    hashes = {}
    for t_name in used:
        if t_name not in mapping:
            raise ValueError('Unknown teacher in ensemble: ' + t_name)
        for p in mapping[t_name]:
            if not p.is_file():
                raise FileNotFoundError(f'Missing required weight file for teacher {t_name}: {p}')
            hashes[str(p.resolve())] = sha(p)
    return hashes


def _write_pilot_shard(shards: list[dict], out_dir: Path, split: str, target_records: int) -> dict:
    """Deterministic stratified sub-shard across antibody sources for local 1-GPU pilot."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f'{split}_ab_pilot.jsonl'
    idx_path = out_dir / f'{split}_ab_pilot.npy'
    rng = np.random.default_rng(20261124 + (0 if split == 'train' else 1))
    total_avail = sum(s['records'] for s in shards)
    offsets = []
    pos = 0
    written = 0
    with jsonl_path.open('wb') as out_f:
        for s_i, s in enumerate(shards):
            quota = max(1, int(round(target_records * (s['records'] / max(1, total_avail)))))
            if s_i == len(shards) - 1:
                quota = max(1, target_records - written)
            quota = min(quota, s['records'])
            s_off = np.load(s['index'], mmap_mode='r')
            chosen = np.sort(rng.choice(len(s_off), size=quota, replace=False))
            with Path(s['path']).open('rb') as in_f:
                for c_idx in chosen:
                    in_f.seek(int(s_off[c_idx]))
                    line = in_f.readline()
                    offsets.append(pos)
                    out_f.write(line)
                    pos += len(line)
                    written += 1
                    if written >= target_records:
                        break
            if written >= target_records:
                break
    np.save(idx_path, np.asarray(offsets, dtype=np.uint64))
    return dict(
        path=str(jsonl_path),
        resolved_path=str(jsonl_path.resolve()),
        source='oas',
        split=split,
        sha256=sha(jsonl_path),
        index=str(idx_path),
        index_sha256=sha(idx_path),
        records=len(offsets),
    )


def build_antibody_subindex(
    v10_index_path: Path,
    out_dir: Path,
    *,
    pilot_train_records: int | None = None,
    pilot_valid_records: int | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    v10 = json.loads(v10_index_path.read_text())
    ab_shards = [s for s in v10['shards'] if s['source'] in AB_SOURCES]
    train_shards = [s for s in ab_shards if s['split'] == 'train']
    valid_shards = [s for s in ab_shards if s['split'] == 'valid']
    if len(train_shards) != 36 or len(valid_shards) != 4:
        raise ValueError(f'Expected 36 train + 4 valid V10 antibody shards, got {len(train_shards)} + {len(valid_shards)}')

    if pilot_train_records is not None:
        p_shards_dir = out_dir / 'pilot_shards'
        final_shards = [
            _write_pilot_shard(valid_shards, p_shards_dir, 'valid', pilot_valid_records or 256),
            _write_pilot_shard(train_shards, p_shards_dir, 'train', pilot_train_records),
        ]
    else:
        final_shards = sorted(ab_shards, key=lambda x: (x['split'], x['path']))

    files = {}
    for key in ('token_valid',):
        src_file = Path(v10['files'][key]['path'])
        kept_lines = []
        for line in src_file.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get('source_group') in AB_SOURCES:
                kept_lines.append(line)
        dst_file = out_dir / f'{key}_ab.jsonl'
        dst_file.write_text('\n'.join(kept_lines) + ('\n' if kept_lines else ''))
        files[key] = dict(path=str(dst_file), sha256=sha(dst_file), records=len(kept_lines))

    # Build a balanced antibody relation probe directly from V10 valid/asd_antibody (binding vs nonbinding)
    rng_probe = np.random.default_rng(20261124)
    bind_rows, nonbind_rows = [], []
    for s in valid_shards:
        if s['source'] != 'asd_antibody':
            continue
        s_off = np.load(s['index'], mmap_mode='r')
        with Path(s['path']).open('rb') as in_f:
            for off in s_off:
                in_f.seek(int(off))
                rec = json.loads(in_f.readline())
                rel = (rec.get('labels') or {}).get('relation')
                if rel == 'binding':
                    bind_rows.append(rec)
                elif rel == 'nonbinding':
                    nonbind_rows.append(rec)
    n_each = min(256, len(bind_rows), len(nonbind_rows))
    probe_lines = []
    if n_each > 0:
        b_idx = np.sort(rng_probe.choice(len(bind_rows), size=n_each, replace=False))
        nb_idx = np.sort(rng_probe.choice(len(nonbind_rows), size=n_each, replace=False))
        for idx in b_idx:
            probe_lines.append(json.dumps({'source_group': 'asd_antibody', 'record': bind_rows[int(idx)]}))
        for idx in nb_idx:
            probe_lines.append(json.dumps({'source_group': 'asd_antibody', 'record': nonbind_rows[int(idx)]}))
    probe_dst = out_dir / 'probe_valid_ab.jsonl'
    probe_dst.write_text('\n'.join(probe_lines) + ('\n' if probe_lines else ''))
    files['probe_valid'] = dict(path=str(probe_dst), sha256=sha(probe_dst), records=len(probe_lines))

    sub_index = dict(
        schema='immune.v12_vesm.antibody_index.v1',
        parent_v10_index=str(v10_index_path),
        parent_v10_index_sha256=sha(v10_index_path),
        pilot_mode=bool(pilot_train_records is not None),
        data_dir=v10['data_dir'],
        shards=final_shards,
        files=files,
        records={
            sp: sum(s['records'] for s in final_shards if s['split'] == sp)
            for sp in ('train', 'valid')
        },
    )
    index_out = out_dir / 'index.json'
    write_json(index_out, sub_index)
    return dict(path=str(index_out), sha256=sha(index_out), records=sub_index['records'], shards=len(final_shards))


def prepare(args):
    if not args.run.is_absolute() or not args.parent.is_absolute() or not args.ensemble.is_absolute():
        raise ValueError('Use absolute run, parent, and ensemble paths')
    if args.run.exists():
        raise FileExistsError('Run already exists; use verify/train/resume: ' + str(args.run))
    if (min(args.gpus, args.micro_batch, args.global_batch, args.max_steps, args.eval_every) < 1
            or args.global_batch % args.gpus
            or (args.global_batch // args.gpus) % args.micro_batch
            or not 0 <= args.warmup_steps < args.max_steps):
        raise ValueError('Invalid batch/step divisibility settings')

    parent = verify_parent(args.parent)
    verify_local_data()
    v10_gate = verify_release(DATA_INDEX, full_hash=not args.pilot)
    ensemble = TeacherEnsembleSpec.from_dict(json.loads(args.ensemble.read_text()))
    teacher_hashes = teacher_weight_files(ensemble)
    config = json.loads((args.parent / 'immune_config.json').read_text())
    recipe_kwargs = dict(
        mu_base=ensemble.target_mu,
        mu_target=ensemble.target_mu,
        sig=ensemble.target_sigma,
        llr_clip_min=ensemble.clip_min,
        llr_clip_max=ensemble.clip_max,
    )
    if args.recipe:
        recipe_kwargs.update(json.loads(args.recipe.read_text()))
    recipe = VESMRecipe(**recipe_kwargs)

    ab_index_info = build_antibody_subindex(
        Path(DATA_INDEX),
        args.run / 'ab_data',
        pilot_train_records=args.pilot_train_records if args.pilot else None,
        pilot_valid_records=args.pilot_valid_records if args.pilot else None,
    )

    # Copy self-contained source snapshot
    source = args.run / 'source'
    for directory in ('dllm', 'scripts', 'downstream'):
        for path in (ROOT / directory).rglob('*.py'):
            dest = source / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    launcher = Path('scripts/research/run_v12_vesm_ab.sh')
    shutil.copyfile(ROOT / launcher, source / launcher)

    # Copy verified NCCL 2.31.2 runtime & preflight for 8-GPU single-node execution
    nccl_spec = None
    if (NCCL_TEMPLATE_RUN / 'runtime/libnccl.so.2').is_file():
        rt_dir = args.run / 'runtime'
        rt_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(NCCL_TEMPLATE_RUN / 'runtime/libnccl.so.2', rt_dir / 'libnccl.so.2')
        shutil.copyfile(NCCL_TEMPLATE_RUN / 'verify_nccl_runtime.py', args.run / 'verify_nccl_runtime.py')
        nccl_spec = dict(
            library=str((rt_dir / 'libnccl.so.2').resolve()),
            sha256=sha(rt_dir / 'libnccl.so.2'),
            version=23102,
            environment=dict(
                NCCL_SHM_DISABLE='0',
                NCCL_P2P_DISABLE='1',
                NCCL_IB_DISABLE='1',
                NCCL_NET='Socket',
                NCCL_CUMEM_HOST_ENABLE='0',
                NCCL_VERSION='2.31.2',
            ),
        )

    budget = step_budget(ab_index_info['records']['train'], args.global_batch, args.max_steps)
    plan = dict(
        schema='immune.v12_vesm_ab_training.v1',
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        pilot=bool(args.pilot),
        parent=parent,
        model=config,
        recipe=recipe.to_dict(),
        ensemble_spec=ensemble.to_dict(),
        teacher_files_sha256=teacher_hashes,
        v10_data_index=str(DATA_INDEX),
        v10_data_index_sha256=DATA_INDEX_SHA256,
        v10_gate=v10_gate,
        ab_data_index=ab_index_info['path'],
        ab_data_index_sha256=ab_index_info['sha256'],
        ab_records=ab_index_info['records'],
        step_budget=budget,
        llr_cache_dir=str(args.run / 'llr_cache'),
        source_root=str(source),
        sources={str(p): sha(p) for p in sorted(source.rglob('*')) if p.is_file()},
        nccl_runtime=nccl_spec,
        run=str(args.run),
        training=dict(
            world_size=args.gpus,
            global_batch=args.global_batch,
            micro_batch=args.micro_batch,
            max_steps=args.max_steps,
            warmup_steps=args.warmup_steps,
            weight_decay=0.01,
            gradient_clip=1.0,
            seed=42,
            eval_every=args.eval_every,
            validation_records=args.validation_records,
            loader_workers=2,
            activation_checkpointing=(args.trainable_scope == 'full'),
            bf16=True,
            teacher_export_batch_size=args.teacher_batch_size,
            trainable_scope=args.trainable_scope,
        ),
        initialization='V12_BERT82688_weights; fresh_optimizer_scheduler_step_rng',
        normalization='global_token_mean_v12_anchor_plus_global_non_wt_entry_mean_vesm_llr_huber',
    )
    write_json(args.run / 'plan.json', plan)
    plan_sha = sha(args.run / 'plan.json')
    write_json(args.run / 'plan_receipt.json', dict(sha256=plan_sha))
    if args.reuse_llr_cache is not None:
        src_cache = args.reuse_llr_cache.resolve()
        src_complete = json.loads((src_cache / 'COMPLETE.json').read_text())
        if src_complete.get('status') != 'passed':
            raise ValueError(f'Source LLR cache is not passed: {src_cache}')
        dst_cache = args.run / 'llr_cache'
        dst_cache.mkdir(parents=True, exist_ok=True)
        for item in sorted(src_cache.iterdir()):
            if item.name == 'COMPLETE.json':
                continue
            target = dst_cache / item.name
            if not target.exists():
                target.symlink_to(item.resolve())
        reused = dict(src_complete)
        reused['plan_sha256'] = plan_sha
        reused['reused_from'] = str(src_cache)
        reused['reused_at_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(dst_cache / 'COMPLETE.json', reused)
    print(json.dumps({
        'status': 'prepared',
        'run': str(args.run),
        'pilot': bool(args.pilot),
        'trainable_scope': args.trainable_scope,
        'reused_llr_cache': str(args.reuse_llr_cache.resolve()) if args.reuse_llr_cache else None,
        'ab_records': ab_index_info['records'],
        'steps_per_epoch': budget['steps_per_epoch'],
        'equivalent_epochs': round(budget['equivalent_epochs'], 3),
        'teachers': list(ensemble.ab_teachers) + [ensemble.general_teacher],
    }, indent=2), flush=True)


def read_plan(run: Path, *, full_data: bool = False) -> dict:
    path = run / 'plan.json'
    if sha(path) != json.loads((run / 'plan_receipt.json').read_text())['sha256']:
        raise ValueError('Frozen plan changed')
    plan = json.loads(path.read_text())
    if plan['schema'] != 'immune.v12_vesm_ab_training.v1' or Path(plan['run']) != run:
        raise ValueError('Run identity differs')
    for name, expected in plan['sources'].items():
        if sha(name) != expected:
            raise ValueError('Frozen source changed: ' + name)
    if verify_parent(Path(plan['parent']['path'])) != plan['parent']:
        raise ValueError('Parent checkpoint-82688 identity differs')
    if sha(plan['v10_data_index']) != plan['v10_data_index_sha256']:
        raise ValueError('V10 data index differs')
    if sha(plan['ab_data_index']) != plan['ab_data_index_sha256']:
        raise ValueError('Antibody sub-index differs')
    ab_idx = json.loads(Path(plan['ab_data_index']).read_text())
    for name, expected in plan['teacher_files_sha256'].items():
        if sha(name) != expected:
            raise ValueError('Teacher weight file changed: ' + name)
    if full_data:
        for shard in ab_idx['shards']:
            if sha(shard['path']) != shard['sha256'] or sha(shard['index']) != shard['index_sha256']:
                raise ValueError('Antibody shard or offset changed: ' + shard['path'])
        for fspec in ab_idx['files'].values():
            if sha(fspec['path']) != fspec['sha256']:
                raise ValueError('Antibody eval file changed: ' + fspec['path'])
    VESMRecipe(**plan['recipe'])
    TeacherEnsembleSpec.from_dict(plan['ensemble_spec'])
    return plan


def scheduler_for(optimizer, settings: dict, recipe: VESMRecipe):
    warmup = settings['warmup_steps']
    max_steps = settings['max_steps']
    phase1_steps = int(round(recipe.phase1_fraction * max_steps))
    ratio_p2 = recipe.lr_phase2 / recipe.lr_phase1
    min_ratio = 0.2 * ratio_p2

    def multiplier(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        if step < phase1_steps:
            prog = (step - warmup) / max(1, phase1_steps - warmup)
            return ratio_p2 + (1.0 - ratio_p2) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        prog2 = (step - phase1_steps) / max(1, max_steps - phase1_steps)
        return min_ratio + (ratio_p2 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog2)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def run_export_llr(plan: dict, device: torch.device, rank: int, world: int):
    cache_dir = Path(plan['llr_cache_dir'])
    complete_file = cache_dir / 'COMPLETE.json'
    plan_sha = sha(Path(plan['run']) / 'plan.json')
    if complete_file.is_file():
        done = json.loads(complete_file.read_text())
        if done.get('status') == 'passed' and done.get('plan_sha256') == plan_sha:
            if rank == 0:
                print('LLR cache COMPLETE.json already verified; skipping export.', flush=True)
            dist.barrier()
            return

    rank_zero(lambda: cache_dir.mkdir(parents=True, exist_ok=True), rank)
    shared_storage_gate(cache_dir, rank, world, plan_sha)

    ab_idx = json.loads(Path(plan['ab_data_index']).read_text())
    # Sort shards by descending size so round-robin balances work evenly across ranks
    ordered_shards = sorted(ab_idx['shards'], key=lambda s: (-s['records'], s['split'], s['path']))
    my_shards = ordered_shards[rank::world]

    ensemble = TeacherEnsembleSpec.from_dict(plan['ensemble_spec'])
    needed = sorted(set(list(ensemble.ab_teachers) + [ensemble.general_teacher]))
    config = FixedChainConfig(**plan['model'])
    t_bs = int(plan['training']['teacher_export_batch_size'])

    loaded_teachers = {}
    try:
        for t_name in needed:
            loaded_teachers[t_name] = load_teacher_by_name(
                t_name,
                device=device,
                bf16=bool(plan['training']['bf16']),
                v12_parent_dir=Path(plan['parent']['path']),
            )
        local_receipts = []
        for idx_s, shard in enumerate(my_shards, 1):
            sname = shard_cache_name(shard)
            t0 = datetime.now(timezone.utc)
            rec = export_shard_llr_cache(
                shard,
                cache_dir / sname,
                config,
                ensemble,
                loaded_teachers,
                chunk_records=2048,
                teacher_batch_size=t_bs,
            )
            dt = (datetime.now(timezone.utc) - t0).total_seconds()
            print(json.dumps({
                'phase': 'export_llr',
                'rank': rank,
                'shard': sname,
                'progress': f'{idx_s}/{len(my_shards)}',
                'records': rec['records'],
                'supervised_residues': rec['supervised_residues'],
                'seconds': round(dt, 2),
            }), flush=True)
            local_receipts.append(rec)
    finally:
        loaded_teachers.clear()
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    dist.barrier()

    def finalize_cache():
        verified = {}
        total_records = 0
        total_residues = 0
        for shard in ab_idx['shards']:
            sname = shard_cache_name(shard)
            rpath = cache_dir / sname / 'shard_receipt.json'
            if not rpath.is_file():
                raise RuntimeError('Missing exported shard receipt: ' + str(rpath))
            rec = json.loads(rpath.read_text())
            if rec.get('status') != 'complete' or rec.get('records') != shard['records']:
                raise RuntimeError('Invalid shard receipt: ' + str(rpath))
            verified[sname] = rec
            total_records += rec['records']
            total_residues += rec['supervised_residues']
        summary = dict(
            status='passed',
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
            plan_sha256=plan_sha,
            world_size=world,
            shards=len(verified),
            total_records=total_records,
            total_supervised_residues=total_residues,
            shard_receipts=verified,
        )
        write_json(complete_file, summary)
        print(json.dumps({
            'llr_cache_complete': True,
            'shards': len(verified),
            'total_records': total_records,
            'total_supervised_residues': total_residues,
        }), flush=True)

    rank_zero(finalize_cache, rank)
    dist.barrier()


def update(
    ddp: DDP,
    batch: dict,
    optimizer: torch.optim.Optimizer,
    scheduler,
    micro: int,
    step_idx: int,
    max_steps: int,
    recipe: VESMRecipe,
    *,
    bf16: bool = True,
    gradient_clip: float = 1.0,
    iso_weight: float = 0.0,
    iso_tau: float = 0.82,
) -> dict:
    """Global-token / global-entry normalized two-branch DDP step."""
    device = next(ddp.parameters()).device
    world = dist.get_world_size()
    lam_v12, lam_llr = recipe.phase_weights(step_idx, max_steps)

    counts = torch.tensor(
        [
            int(batch['labels'].ne(-100).sum()),
            int(19 * batch['llr_valid_mask'].sum()),
            int(len(batch['input_ids'])),
        ],
        device=device,
        dtype=torch.long,
    )
    dist.all_reduce(counts)
    global_v12_tok = counts[0].clamp_min(1)
    global_llr_ent = counts[1].clamp_min(1)
    global_rows = int(counts[2])

    totals = torch.zeros(6, device=device, dtype=torch.float64)
    iso_accum = 0.0
    optimizer.zero_grad(set_to_none=True)
    n_local = len(batch['input_ids'])
    for start in range(0, n_local, micro):
        last = start + micro >= n_local
        with nullcontext() if last else ddp.no_sync():
            part = {k: v[start:start + micro].to(device, non_blocking=True) for k, v in batch.items()}
            captured_h: list[torch.Tensor] = []
            hook_handle = None
            if iso_weight > 0.0:
                hook_handle = ddp.module.backbone.transformer.ln_f.register_forward_hook(
                    lambda _m, _inp, out: captured_h.append(out)
                )
            try:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    res = ddp(**part)
                    loss_v12 = res['v12_loss_sum'] * world / global_v12_tok
                    loss_llr = res['llr_loss_sum'] * world / global_llr_ent
                    loss = lam_v12 * loss_v12 + lam_llr * loss_llr
                if iso_weight > 0.0 and len(captured_h) >= 2:
                    h_clean = captured_h[-1].float()
                    rmask = (part['residue_mask'] & part['attention_mask']).bool()
                    denom = rmask.sum(dim=1, keepdim=True).clamp_min(1).float()
                    pooled = (h_clean * rmask.unsqueeze(-1).float()).sum(dim=1) / denom
                    if pooled.shape[0] > 1:
                        pn = torch.nn.functional.normalize(pooled, dim=-1)
                        cos_m = pn @ pn.T
                        off = ~torch.eye(pn.shape[0], dtype=torch.bool, device=device)
                        l_iso = torch.nn.functional.relu(cos_m[off] - float(iso_tau)).pow(2).mean()
                        w_frac = float(pooled.shape[0]) / float(max(1, n_local))
                        loss = loss + float(iso_weight) * w_frac * l_iso
                        iso_accum += float(l_iso.detach().item()) * w_frac
                loss.backward()
            finally:
                if hook_handle is not None:
                    hook_handle.remove()
                captured_h.clear()
            totals += torch.stack([
                res['v12_loss_sum'].detach().double(),
                res['v12_tokens'].detach().double(),
                res['v12_correct'].detach().double(),
                res['llr_loss_sum'].detach().double(),
                res['llr_mse_sum'].detach().double(),
                res['llr_entries'].detach().double(),
            ])
            del res, loss, part

    trainable_params = [p for p in ddp.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable_params, gradient_clip, error_if_nonfinite=True)
    lr = optimizer.param_groups[0]['lr']
    optimizer.step()
    scheduler.step()
    dist.all_reduce(totals)

    v12_ce = float(totals[0] / totals[1].clamp_min(1.0))
    v12_acc = float(totals[2] / totals[1].clamp_min(1.0))
    llr_huber = float(totals[3] / totals[5].clamp_min(1.0))
    llr_rmse = math.sqrt(float(totals[4] / totals[5].clamp_min(1.0)))
    total_loss = lam_v12 * v12_ce + lam_llr * llr_huber + float(iso_weight) * iso_accum
    return dict(
        loss=total_loss,
        v12_ce=v12_ce,
        v12_acc=v12_acc,
        llr_huber=llr_huber,
        llr_rmse=llr_rmse,
        iso_loss=iso_accum,
        v12_tokens=int(totals[1]),
        llr_entries=int(totals[5]),
        records=global_rows,
        lambda_v12=lam_v12,
        lambda_llr=lam_llr,
        learning_rate=lr,
        grad_norm=float(norm),
    )


def maximum_length_batch(config: FixedChainConfig, count: int) -> dict:
    collator = V12Collator(config)
    residues = AMINO_ACIDS * 20
    h_seq = residues[:config.first_chain_capacity - 1]
    l_seq = residues[:config.second_chain_capacity - 1]
    record = BioSeqRecord(
        [
            BioSeqChain(AMINO_ACIDS, 'antigen'),
            BioSeqChain(h_seq, 'antibody_heavy'),
            BioSeqChain(l_seq, 'antibody_light'),
        ],
        'antibody_antigen',
        'v12_vesm_profile',
        labels={'relation': 'binding'},
    )
    extra = config.max_length - collator([record])['input_ids'].shape[1]
    if extra < 0:
        raise ValueError('Invalid profile length')
    record = replace(record, chains=[replace(record.chains[0], sequence='A' * (20 + extra)), *record.chains[1:]])
    raw = collator([record] * count)
    assert raw['input_ids'].shape[1] == config.max_length
    g_t = torch.Generator().manual_seed(2026)
    fake_t = torch.randn((*raw['input_ids'].shape, 20), generator=g_t, dtype=torch.float32).to(torch.float16)
    raw['cached_teacher_llr'] = fake_t
    raw['cached_teacher_mask'] = raw['residue_mask'] & raw['attention_mask']
    return raw


def _binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


@torch.no_grad()
def evaluate(model: V12VESMModel, plan: dict, device: torch.device, rank: int, world: int) -> dict:
    valid_ds = AntibodyVESMDataset(plan['ab_data_index'], plan['llr_cache_dir'], split='valid')
    n_eval = min(len(valid_ds), int(plan['training']['validation_records']))
    order = torch.randperm(len(valid_ds), generator=torch.Generator().manual_seed(1701))[:n_eval]
    collator = AntibodyVESMCollator(model.config)
    bf16 = bool(plan['training']['bf16']) and device.type == 'cuda'

    totals = torch.zeros(8, device=device, dtype=torch.float64)
    was_training = model.training
    model.eval()
    try:
        my_indices = order[rank::world].tolist()
        eval_bs = min(16, max(1, int(plan['training']['micro_batch'])))
        for start in range(0, len(my_indices), eval_bs):
            sub_idx = my_indices[start:start + eval_bs]
            items = [valid_ds[i] for i in sub_idx]
            raw = collator(items)
            batch = materialize_training_batch(
                raw, model.tokenizer, torch.Generator().manual_seed(7000 + sub_idx[0])
            )
            dev_b = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                res = model(**dev_b)

            # Per-row Spearman between student unmasked LLR and cached teacher LLR
            stu_np = res['student_llr'].float().cpu().numpy()
            tea_np = batch['teacher_llr'].float().numpy()
            wt_np = batch['clean_wt_aa20'].numpy()
            vmask_np = batch['llr_valid_mask'].numpy()
            rho_sum, rho_cnt = 0.0, 0
            for r in range(len(sub_idx)):
                vpos = np.flatnonzero(vmask_np[r])
                if len(vpos) >= 8:
                    s_sub = stu_np[r, vpos]
                    t_sub = tea_np[r, vpos]
                    nwt = np.ones_like(s_sub, dtype=bool)
                    nwt[np.arange(len(vpos)), wt_np[r, vpos]] = False
                    rv = float(spearmanr(s_sub[nwt], t_sub[nwt]).statistic)
                    if np.isfinite(rv):
                        rho_sum += rv
                        rho_cnt += 1

            totals += torch.tensor([
                float(res['v12_loss_sum'].detach().double()),
                float(res['v12_tokens'].detach().double()),
                float(res['v12_correct'].detach().double()),
                float(res['llr_loss_sum'].detach().double()),
                float(res['llr_mse_sum'].detach().double()),
                float(res['llr_entries'].detach().double()),
                rho_sum,
                float(rho_cnt),
            ], device=device, dtype=torch.float64)

        dist.all_reduce(totals)

        # Explicit relation probe AUROC on probe_valid_ab
        ab_idx = json.loads(Path(plan['ab_data_index']).read_text())
        probe_lines = Path(ab_idx['files']['probe_valid']['path']).read_text().splitlines()
        probe_rows = [json.loads(line)['record'] for line in probe_lines if line.strip()]
        v12_col = V12Collator(model.config)
        bind_id = model.tokenizer.special_id('<binding>')
        nonbind_id = model.tokenizer.special_id('<nonbinding>')
        mask_id = model.tokenizer.mask_token_id
        local_pairs = []
        my_probes = probe_rows[rank::world]
        for ps in range(0, len(my_probes), 16):
            chunk_p = my_probes[ps:ps + 16]
            raw_p = v12_col(chunk_p)
            rel_m = raw_p['explicit_relation_mask'].bool()
            true_ids = raw_p['input_ids'].clone()
            raw_p['input_ids'] = raw_p['input_ids'].masked_fill(rel_m, mask_id)
            dev_p = {k: v.to(device) for k, v in raw_p.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                logits_p, _ = model.denoise(**model.feature_args(dev_p))
            logits_p = logits_p.float().cpu()
            for r in range(len(chunk_p)):
                pos_r = rel_m[r].nonzero(as_tuple=False).flatten()
                if len(pos_r) == 1:
                    p_i = int(pos_r[0])
                    tid = int(true_ids[r, p_i])
                    if tid in (bind_id, nonbind_id):
                        y = 1 if tid == bind_id else 0
                        score = float(logits_p[r, p_i, bind_id] - logits_p[r, p_i, nonbind_id])
                        local_pairs.append((y, score))

        gathered_probes = [None] * world
        dist.all_gather_object(gathered_probes, local_pairs)
        flat_probes = [item for sub in gathered_probes for item in sub]
        rel_auroc, rel_acc = 0.5, 0.0
        if flat_probes:
            ys = np.array([x[0] for x in flat_probes], dtype=np.int64)
            scs = np.array([x[1] for x in flat_probes], dtype=np.float64)
            rel_auroc = _binary_auroc(ys, scs)
            rel_acc = float(np.mean((scs > 0.0).astype(np.int64) == ys))

        v12_ce = float(totals[0] / totals[1].clamp_min(1.0))
        v12_acc = float(totals[2] / totals[1].clamp_min(1.0))
        llr_huber = float(totals[3] / totals[5].clamp_min(1.0))
        llr_rmse = math.sqrt(float(totals[4] / totals[5].clamp_min(1.0)))
        llr_spearman = float(totals[6] / totals[7].clamp_min(1.0))
        wte_rms = float(model.backbone.transformer.wte.weight.detach().float().pow(2).mean().sqrt().cpu())
        # Stage-invariant validation objective so Phase A -> B transition stays comparable
        fixed_val_loss = 0.5 * v12_ce + 1.0 * llr_huber
        return dict(
            loss=fixed_val_loss,
            v12_ce=v12_ce,
            v12_acc=v12_acc,
            llr_huber=llr_huber,
            llr_rmse=llr_rmse,
            llr_spearman=llr_spearman,
            relation_auroc=rel_auroc,
            relation_acc=rel_acc,
            wte_rms=wte_rms,
            v12_tokens=int(totals[1]),
            llr_entries=int(totals[5]),
        )
    finally:
        model.train(was_training)


def run(plan: dict, phase: str, device: torch.device, rank: int, world: int, resume: str | None = None):
    settings = plan['training']
    if world != settings['world_size']:
        raise ValueError(f"Runtime world_size {world} != frozen plan {settings['world_size']}")

    if phase == 'export-llr':
        run_export_llr(plan, device, rank, world)
        return

    out = Path(plan['run']) / phase
    plan_sha = sha(Path(plan['run']) / 'plan.json')
    if phase == 'train':
        cache_ok = json.loads((Path(plan['llr_cache_dir']) / 'COMPLETE.json').read_text())
        if cache_ok.get('status') != 'passed' or cache_ok.get('plan_sha256') != plan_sha:
            raise ValueError('Missing verified llr_cache/COMPLETE.json')
        qual = json.loads((Path(plan['run']) / 'smoke/COMPLETE.json').read_text())
        if (qual.get('status') != 'passed'
                or qual.get('device_type') != device.type
                or qual.get('plan_sha256') != plan_sha
                or qual.get('world_size') != world):
            raise ValueError('Missing matching maximum-length / resume qualification')

    rank_zero(lambda: out.mkdir(parents=True, exist_ok=bool(resume)), rank)
    shared_storage_gate(out, rank, world, plan_sha)

    random.seed(settings['seed'] + rank)
    np.random.seed(settings['seed'] + rank)
    torch.manual_seed(settings['seed'])

    recipe = VESMRecipe(**plan['recipe'])
    model = V12VESMModel.from_parent(plan['parent']['path'], vesm_recipe=recipe).to(device)
    trainable_scope = str(settings.get('trainable_scope', 'full'))
    if trainable_scope == 'last_layer':
        last_idx = len(model.backbone.transformer.blocks) - 1
        allowed_prefixes = (
            f'backbone.transformer.blocks.{last_idx}.',
            'backbone.transformer.ln_f.',
            'backbone.lm_dense.',
            'backbone.lm_norm.',
        )
        for name, param in model.named_parameters():
            param.requires_grad = (
                name == 'backbone.lm_bias' or any(name.startswith(pref) for pref in allowed_prefixes)
            )
    elif trainable_scope != 'full':
        raise ValueError(f'Unsupported trainable_scope: {trainable_scope}')
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if rank == 0:
        n_tr_t = len(trainable_params)
        n_all_t = sum(1 for _ in model.parameters())
        n_tr_p = sum(p.numel() for p in trainable_params)
        n_all_p = sum(p.numel() for p in model.parameters())
        print(
            f'[trainable_scope={trainable_scope}] trainable_tensors={n_tr_t}/{n_all_t} '
            f'trainable_params={n_tr_p:,}/{n_all_p:,} ({100.0 * n_tr_p / max(1, n_all_p):.2f}%)',
            flush=True,
        )
    if settings['activation_checkpointing']:
        model.backbone.set_activation_checkpointing(ActivationCheckpointingStrategy.whole_layer)
    ddp = DDP(
        model,
        device_ids=[device.index] if device.type == 'cuda' else None,
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )
    bottom_lr_mult = float(settings.get('bottom_lr_mult', 1.0))
    if trainable_scope == 'full' and bottom_lr_mult < 1.0:
        last_idx = len(model.backbone.transformer.blocks) - 1
        top_prefixes = (
            f'backbone.transformer.blocks.{last_idx}.',
            'backbone.transformer.ln_f.',
            'backbone.lm_dense.',
            'backbone.lm_norm.',
        )
        top_params, bottom_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name == 'backbone.lm_bias' or any(name.startswith(pref) for pref in top_prefixes):
                top_params.append(param)
            else:
                bottom_params.append(param)
        if rank == 0:
            print(
                f'[layerwise_lr] top_lr={recipe.lr_phase1:.2e} ({len(top_params)} tensors) '
                f'bottom_lr={recipe.lr_phase1 * bottom_lr_mult:.2e} ({len(bottom_params)} tensors, mult={bottom_lr_mult})',
                flush=True,
            )
        optimizer = torch.optim.AdamW(
            [
                {'params': top_params, 'lr': recipe.lr_phase1},
                {'params': bottom_params, 'lr': recipe.lr_phase1 * bottom_lr_mult},
            ],
            weight_decay=settings['weight_decay'],
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params, lr=recipe.lr_phase1, weight_decay=settings['weight_decay']
        )
    scheduler = scheduler_for(optimizer, settings, recipe)
    noise = torch.Generator().manual_seed(settings['seed'] + 10000 + rank)
    provenance = dict(
        plan,
        phase=phase,
        world_size=world,
        device_type=device.type,
        normalization=plan['normalization'],
    )
    state = dict(step=0, epoch=0, next_batch=0, seen_records=0, best_step=0, best_loss=None)
    if resume:
        latest = Path(json.loads((out / 'latest.json').read_text())['checkpoint'])
        checkpoint = latest if resume == 'latest' else Path(resume)
        if checkpoint != latest or checkpoint.parent != out:
            raise ValueError('Resume must use this run latest checkpoint')
        state = load_checkpoint(checkpoint, model, optimizer, scheduler, noise, provenance, rank)

    bf16 = bool(settings['bf16']) and device.type == 'cuda'
    micro = int(settings['micro_batch'])

    iso_weight = float(settings.get('iso_weight', 0.0))
    iso_tau = float(settings.get('iso_tau', 0.82))

    def take_step(batch: dict, step_idx: int) -> dict:
        return update(
            ddp, batch, optimizer, scheduler, micro,
            step_idx, settings['max_steps'], recipe,
            bf16=bf16, gradient_clip=settings['gradient_clip'],
            iso_weight=iso_weight, iso_tau=iso_tau,
        )

    if phase == 'smoke':
        raw = maximum_length_batch(model.config, micro)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        first = take_step(materialize_training_batch(raw, model.tokenizer, noise, mode='mlm'), 0)
        state.update(step=1, best_step=1)
        save_checkpoint(out, model, optimizer, scheduler, noise, state, provenance, rank, world)
        checkpoint = out / 'checkpoint-1'
        second_batch = materialize_training_batch(raw, model.tokenizer, noise, mode='mlm')
        second = take_step(second_batch, 1)
        expected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        state = load_checkpoint(checkpoint, model, optimizer, scheduler, noise, provenance, rank)
        replay_batch = materialize_training_batch(raw, model.tokenizer, noise, mode='mlm')
        if any(not torch.equal(v, replay_batch[k]) for k, v in second_batch.items()):
            raise RuntimeError('Corruption RNG replay differs')
        replay = take_step(replay_batch, 1)
        error = max(float((v.detach().cpu() - expected[k]).abs().max()) for k, v in model.state_dict().items())
        # CUDA efficient-attention backward uses atomic adds; a tiny ~1e-8 grad jitter near zero
        # can flip Adam's sign step by up to ~2*lr on an individual coordinate while loss_diff == 0.
        param_tol = max(2e-6, 2.5 * float(second['learning_rate']))
        if (error > param_tol
                or abs(second['loss'] - replay['loss']) > 2e-5
                or abs(second['v12_ce'] - replay['v12_ce']) > 2e-5
                or abs(second['llr_huber'] - replay['llr_huber']) > 2e-5):
            raise RuntimeError(
                f'Next optimizer update does not replay: param_err={error} (tol={param_tol}), '
                f'loss_diff={abs(second["loss"] - replay["loss"])}'
            )
        memory = dict(peak_allocated=0, peak_reserved=0)
        if device.type == 'cuda':
            memory = dict(
                peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device),
            )
            if memory['peak_reserved'] > 0.92 * torch.cuda.get_device_properties(device).total_memory:
                raise RuntimeError('Maximum-length two-branch batch lacks memory headroom')
        reports = [None] * world
        dist.all_gather_object(
            reports,
            dict(rank=rank, first=first, second=second, replay=replay, max_parameter_error=error, **memory),
        )
        rank_zero(
            lambda: write_json(
                out / 'COMPLETE.json',
                dict(
                    status='passed',
                    world_size=world,
                    device_type=device.type,
                    plan_sha256=plan_sha,
                    reports=reports,
                ),
            ),
            rank,
        )
        return

    dataset = AntibodyVESMDataset(plan['ab_data_index'], plan['llr_cache_dir'], split='train')
    collator = AntibodyVESMCollator(model.config)

    def log(value: dict):
        if rank == 0:
            with (out / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(value, allow_nan=False) + '\n')
            print(json.dumps(value), flush=True)

    rank_zero(lambda: write_json(out / 'run_provenance.json', provenance), rank)

    # Log initial step-0 baseline validation before any gradient step on fresh start
    if state['step'] == 0:
        rng0 = capture_rng(noise)
        try:
            val0 = evaluate(model, plan, device, rank, world)
        finally:
            restore_rng(rng0, noise)
        log(dict(step=0, **{'valid/' + k: v for k, v in val0.items()}))

    while state['step'] < settings['max_steps']:
        sampler = CompleteEpochBatchSampler(
            len(dataset),
            settings['global_batch'],
            rank,
            world,
            settings['seed'],
            state['epoch'],
            state['next_batch'],
            settings['max_steps'] - state['step'],
        )
        epoch_batches = math.ceil(len(dataset) / settings['global_batch'])
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=collator,
            num_workers=settings['loader_workers'],
            generator=torch.Generator().manual_seed(4000 + state['epoch']),
        )
        for raw in loader:
            metrics = take_step(materialize_training_batch(raw, model.tokenizer, noise), state['step'])
            state['step'] += 1
            state['next_batch'] += 1
            state['seen_records'] += metrics['records']
            if state['next_batch'] == epoch_batches:
                state['epoch'] += 1
                state['next_batch'] = 0
            log(dict(step=state['step'], epoch=state['epoch'], **metrics))
            stopping = rank_zero(lambda: (Path(plan['run']) / 'STOP').exists(), rank)
            if state['step'] % settings['eval_every'] == 0 or state['step'] == settings['max_steps'] or stopping:
                rng = capture_rng(noise)
                try:
                    validation = evaluate(model, plan, device, rank, world)
                finally:
                    restore_rng(rng, noise)
                log(dict(step=state['step'], **{'valid/' + k: v for k, v in validation.items()}))
                if state['best_loss'] is None or validation['loss'] < state['best_loss']:
                    state.update(best_loss=validation['loss'], best_step=state['step'])
                save_checkpoint(out, model, optimizer, scheduler, noise, state, provenance, rank, world)
            if stopping or state['step'] >= settings['max_steps']:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='phase', required=True)
    prep = commands.add_parser('prepare', help='Freeze source, antibody sub-index, and teacher ensemble')
    prep.add_argument('--run', type=Path, default=DEFAULT_RUN)
    prep.add_argument('--parent', type=Path, default=PARENT)
    prep.add_argument('--ensemble', type=Path, required=True)
    prep.add_argument('--recipe', type=Path, help='Optional JSON overrides for VESMRecipe')
    prep.add_argument('--gpus', type=int, default=8)
    prep.add_argument('--global-batch', type=int, default=512)
    prep.add_argument('--micro-batch', type=int, default=16)
    prep.add_argument('--max-steps', type=int, default=24000)
    prep.add_argument('--warmup-steps', type=int, default=1000)
    prep.add_argument('--eval-every', type=int, default=1000)
    prep.add_argument('--validation-records', type=int, default=512)
    prep.add_argument('--teacher-batch-size', type=int, default=64)
    prep.add_argument('--pilot', action='store_true', help='Enable small stratified subset for local 1-GPU pilot')
    prep.add_argument('--pilot-train-records', type=int, default=4096)
    prep.add_argument('--pilot-valid-records', type=int, default=256)
    prep.add_argument('--trainable-scope', choices=('full', 'last_layer'), default='full',
                      help='Which V12 parameters to update (full or last_layer + ln_f + LM head)')
    prep.add_argument('--reuse-llr-cache', type=Path, default=None,
                      help='Optional verified llr_cache directory to symlink and reuse')

    for phase in ('verify', 'export-llr', 'smoke', 'train'):
        cmd = commands.add_parser(phase)
        cmd.add_argument('--run', type=Path, default=DEFAULT_RUN)
        if phase != 'verify':
            cmd.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    cmd.add_argument('--resume', help='latest, or the absolute latest checkpoint of this run')

    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare(args)
        return
    if args.phase == 'verify':
        read_plan(args.run, full_data=True)
        print('Frozen source, BERT82688 parent, teacher SHA256s, and V10 antibody shards verified.')
        return

    rank, world, local = (
        int(os.environ.get(k, d))
        for k, d in (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0'))
    )
    device = torch.device(args.device, local) if args.device == 'cuda' else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend='nccl' if device.type == 'cuda' else 'gloo',
        timeout=timedelta(minutes=45),
    )
    try:
        plan = rank_zero(lambda: read_plan(args.run, full_data=True), rank)
        if Path(__file__).resolve() != Path(plan['source_root']) / 'scripts/research/train_v12_vesm_ab.py':
            raise ValueError('Execute the frozen trainer inside run/source, not mutable live source')
        run(plan, args.phase, device, rank, world, getattr(args, 'resume', None))
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
