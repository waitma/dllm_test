"""Stage-1 VESM Co-Distillation Trainer for Nanobody (V12-Expert-Nb) and TCR (V12-Expert-TCR).

Directly reuses the verified training, smoke, checkpoint, and evaluation engine from
train_v12_vesm_ab.py while plugging in domain-specific sub-indexing and teacher adapters.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch
import torch.distributed as dist

from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_vesm import VESMRecipe
from scripts.research.ab_vesm_teachers import AB_SOURCES, TeacherEnsembleSpec, shard_cache_name
from scripts.research.bert_mlm_data import write_json
from scripts.research.immune_v10_data import verify_release
from scripts.research.immune_vesm_domain_teachers import (
    NB_SOURCES,
    TCR_SOURCES,
    domain_teacher_weight_files,
    export_domain_shard_llr_cache,
    load_domain_teacher,
)
from scripts.research import train_v12_vesm_ab as ab_trainer
from scripts.research.train_v12_vesm_ab import (
    DATA_INDEX,
    DATA_INDEX_SHA256,
    NCCL_TEMPLATE_RUN,
    PARENT,
    ROOT,
    rank_zero,
    sha,
    shared_storage_gate,
    step_budget,
    verify_local_data,
    verify_parent,
)


def build_domain_subindex(domain: str, v10_index_path: Path, out_dir: Path) -> dict:
    sources = AB_SOURCES if domain == 'ab' else (NB_SOURCES if domain == 'nb' else TCR_SOURCES)
    out_dir.mkdir(parents=True, exist_ok=True)
    v10 = json.loads(v10_index_path.read_text())
    dom_shards = [s for s in v10['shards'] if s['source'] in sources]
    train_shards = [s for s in dom_shards if s['split'] == 'train']
    valid_shards = [s for s in dom_shards if s['split'] == 'valid']
    if not train_shards or not valid_shards:
        raise ValueError(f'Missing train/valid shards for domain={domain}: {len(train_shards)}/{len(valid_shards)}')
    final_shards = sorted(dom_shards, key=lambda x: (x['split'], x['path']))

    files = {}
    for key in ('token_valid',):
        src_file = Path(v10['files'][key]['path'])
        kept_lines = []
        for line in src_file.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get('source_group') in sources:
                kept_lines.append(line)
        dst_file = out_dir / f'{key}_{domain}.jsonl'
        dst_file.write_text('\n'.join(kept_lines) + ('\n' if kept_lines else ''))
        files[key] = dict(path=str(dst_file), sha256=sha(dst_file), records=len(kept_lines))

    # Build balanced binding/nonbinding probe from valid shards if available
    rng_probe = np.random.default_rng(20261125)
    bind_rows, nonbind_rows = [], []
    for s in valid_shards:
        s_off = np.load(s['index'], mmap_mode='r')
        with Path(s['path']).open('rb') as in_f:
            for off in s_off:
                in_f.seek(int(off))
                rec = json.loads(in_f.readline())
                rel = (rec.get('labels') or {}).get('relation')
                if rel == 'binding':
                    bind_rows.append((s['source'], rec))
                elif rel == 'nonbinding':
                    nonbind_rows.append((s['source'], rec))
    n_each = min(256, len(bind_rows), len(nonbind_rows))
    probe_lines = []
    if n_each > 0:
        b_idx = np.sort(rng_probe.choice(len(bind_rows), size=n_each, replace=False))
        nb_idx = np.sort(rng_probe.choice(len(nonbind_rows), size=n_each, replace=False))
        for idx in b_idx:
            src_g, rec = bind_rows[int(idx)]
            probe_lines.append(json.dumps({'source_group': src_g, 'record': rec}))
        for idx in nb_idx:
            src_g, rec = nonbind_rows[int(idx)]
            probe_lines.append(json.dumps({'source_group': src_g, 'record': rec}))
    probe_dst = out_dir / f'probe_valid_{domain}.jsonl'
    probe_dst.write_text('\n'.join(probe_lines) + ('\n' if probe_lines else ''))
    files['probe_valid'] = dict(path=str(probe_dst), sha256=sha(probe_dst), records=len(probe_lines))

    sub_index = dict(
        schema=f'immune.v12_vesm.{domain}_index.v1',
        domain=domain,
        parent_v10_index=str(v10_index_path),
        parent_v10_index_sha256=sha(v10_index_path),
        pilot_mode=False,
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


def prepare_domain(args):
    domain = args.domain
    if not args.run.is_absolute() or not args.parent.is_absolute() or not args.ensemble.is_absolute():
        raise ValueError('Use absolute run, parent, and ensemble paths')
    if args.run.exists():
        raise FileExistsError('Run already exists: ' + str(args.run))
    if (min(args.gpus, args.micro_batch, args.global_batch, args.max_steps, args.eval_every) < 1
            or args.global_batch % args.gpus
            or (args.global_batch // args.gpus) % args.micro_batch
            or not 0 <= args.warmup_steps < args.max_steps):
        raise ValueError('Invalid batch/step divisibility settings')

    parent = verify_parent(args.parent)
    verify_local_data()
    v10_gate = verify_release(DATA_INDEX, full_hash=False)
    ensemble = TeacherEnsembleSpec.from_dict(json.loads(args.ensemble.read_text()))
    teacher_hashes = domain_teacher_weight_files(ensemble)
    config = json.loads((args.parent / 'immune_config.json').read_text())
    mu_base = float(args.mu_base) if args.mu_base is not None else float(ensemble.target_mu)
    recipe = VESMRecipe(
        mu_base=mu_base,
        mu_target=ensemble.target_mu,
        sig=ensemble.target_sigma,
        llr_clip_min=ensemble.clip_min,
        llr_clip_max=ensemble.clip_max,
        lambda_v12_phase2=float(args.lambda_v12_phase2),
        lambda_llr_phase2=float(args.lambda_llr_phase2),
    )

    dom_index_info = build_domain_subindex(domain, Path(DATA_INDEX), args.run / f'{domain}_data')

    source = args.run / 'source'
    for directory in ('dllm', 'scripts', 'downstream'):
        for path in (ROOT / directory).rglob('*.py'):
            dest = source / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    for sh_rel in ('scripts/research/run_v12_vesm_domain.sh', 'scripts/research/run_v12_vesm_ab.sh'):
        p_sh = ROOT / sh_rel
        if p_sh.is_file():
            shutil.copyfile(p_sh, source / sh_rel)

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

    budget = step_budget(dom_index_info['records']['train'], args.global_batch, args.max_steps)
    plan = dict(
        schema=f'immune.v12_vesm_{domain}_training.v1',
        domain=domain,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        pilot=False,
        parent=parent,
        model=config,
        recipe=recipe.to_dict(),
        ensemble_spec=ensemble.to_dict(),
        teacher_files_sha256=teacher_hashes,
        v10_data_index=str(DATA_INDEX),
        v10_data_index_sha256=DATA_INDEX_SHA256,
        v10_gate=v10_gate,
        ab_data_index=dom_index_info['path'],
        ab_data_index_sha256=dom_index_info['sha256'],
        ab_records=dom_index_info['records'],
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
            activation_checkpointing=True,
            bf16=True,
            checkpoint_keep_last=2,
            teacher_export_batch_size=64,
            bottom_lr_mult=float(args.bottom_lr_mult),
            iso_weight=float(args.iso_weight),
            iso_tau=float(args.iso_tau),
        ),
        initialization='V12_BERT82688_weights; fresh_optimizer_scheduler_step_rng',
        normalization='global_token_mean_v12_anchor_plus_global_non_wt_entry_mean_vesm_llr_huber',
    )
    write_json(args.run / 'plan.json', plan)
    write_json(args.run / 'plan_receipt.json', dict(sha256=sha(args.run / 'plan.json')))
    print(json.dumps({
        'status': 'prepared',
        'domain': domain,
        'run': str(args.run),
        'records': dom_index_info['records'],
        'shards': dom_index_info['shards'],
        'steps_per_epoch': budget['steps_per_epoch'],
        'equivalent_epochs': budget['equivalent_epochs'],
        'teachers': sorted(set(list(ensemble.ab_teachers) + [ensemble.general_teacher])),
    }, indent=2), flush=True)


def run_export_llr_domain(plan: dict, device: torch.device, rank: int, world: int):
    domain = plan['domain']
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

    dom_idx = json.loads(Path(plan['ab_data_index']).read_text())
    ordered_shards = sorted(
        dom_idx['shards'],
        key=lambda s: (-(sum((s.get('observed_residues') or {}).values()) or s['records']), -s['records'], s['split'], s['path']),
    )
    my_shards = ordered_shards[rank::world]

    ensemble = TeacherEnsembleSpec.from_dict(plan['ensemble_spec'])
    needed = sorted(set(list(ensemble.ab_teachers) + [ensemble.general_teacher]))
    config = FixedChainConfig(**plan['model'])
    t_bs = int(plan['training']['teacher_export_batch_size'])

    loaded_teachers = {}
    try:
        for t_name in needed:
            loaded_teachers[t_name] = load_domain_teacher(
                t_name,
                device=device,
                bf16=bool(plan['training']['bf16']),
                v12_parent_dir=Path(plan['parent']['path']),
                override_path=ensemble.teacher_overrides.get(t_name),
            )
        local_receipts = []
        for idx_s, shard in enumerate(my_shards, 1):
            sname = shard_cache_name(shard)
            t0 = datetime.now(timezone.utc)
            rec = export_domain_shard_llr_cache(
                domain,
                shard,
                cache_dir / sname,
                config,
                ensemble,
                loaded_teachers,
                chunk_records=2048,
                teacher_batch_size=t_bs,
            )
            dt = (datetime.now(timezone.utc) - t0).total_seconds()
            local_receipts.append((sname, rec))
            print(
                f'[rank {rank}] ({idx_s}/{len(my_shards)}) {domain} exported {sname}: '
                f"{rec['records']} recs, {rec.get('total_supervised_residues', rec.get('supervised_residues', 0))} residues in {dt:.1f}s",
                flush=True,
            )
    finally:
        for t in loaded_teachers.values():
            del t
        loaded_teachers.clear()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    dist.barrier()
    if rank == 0:
        all_receipts = {}
        total_res = 0
        total_recs = 0
        for shard in ordered_shards:
            sname = shard_cache_name(shard)
            rpath = cache_dir / sname / 'shard_receipt.json'
            if not rpath.is_file():
                raise FileNotFoundError('Missing exported shard receipt: ' + str(rpath))
            rec = json.loads(rpath.read_text())
            all_receipts[sname] = rec
            total_res += int(rec.get('total_supervised_residues', rec.get('supervised_residues', 0)))
            total_recs += int(rec['records'])
        write_json(complete_file, dict(
            status='passed',
            domain=domain,
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
            plan_sha256=plan_sha,
            world_size=world,
            total_shards=len(all_receipts),
            total_records=total_recs,
            total_supervised_residues=total_res,
            shards=all_receipts,
        ))
        print(
            f'{domain} LLR cache export COMPLETE: {len(all_receipts)} shards, '
            f'{total_recs} records, {total_res} supervised residues.',
            flush=True,
        )
    dist.barrier()


def read_domain_plan(run: Path, *, full_data: bool = False) -> dict:
    path = run / 'plan.json'
    if sha(path) != json.loads((run / 'plan_receipt.json').read_text())['sha256']:
        raise ValueError('Frozen domain plan changed')
    plan = json.loads(path.read_text())
    domain = plan.get('domain')
    if plan.get('schema') != f'immune.v12_vesm_{domain}_training.v1' or Path(plan['run']) != run:
        raise ValueError('Domain run identity differs')
    for name, expected in plan['sources'].items():
        if sha(name) != expected:
            raise ValueError('Frozen source changed: ' + name)
    if verify_parent(Path(plan['parent']['path'])) != plan['parent']:
        raise ValueError('Parent checkpoint-82688 identity differs')
    if sha(plan['v10_data_index']) != plan['v10_data_index_sha256']:
        raise ValueError('V10 data index differs')
    if sha(plan['ab_data_index']) != plan['ab_data_index_sha256']:
        raise ValueError('Domain sub-index differs')
    for name, expected in plan['teacher_files_sha256'].items():
        if sha(name) != expected:
            raise ValueError('Teacher weight file changed: ' + name)
    VESMRecipe(**plan['recipe'])
    TeacherEnsembleSpec.from_dict(plan['ensemble_spec'])
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    sp = sub.add_parser('prepare')
    sp.add_argument('--domain', choices=['ab', 'nb', 'tcr'], required=True)
    sp.add_argument('--run', type=Path, required=True)
    sp.add_argument('--ensemble', type=Path, required=True)
    sp.add_argument('--parent', type=Path, default=PARENT)
    sp.add_argument('--gpus', type=int, default=8)
    sp.add_argument('--global-batch', type=int, default=512)
    sp.add_argument('--micro-batch', type=int, default=16)
    sp.add_argument('--max-steps', type=int, default=24000)
    sp.add_argument('--warmup-steps', type=int, default=400)
    sp.add_argument('--eval-every', type=int, default=1000)
    sp.add_argument('--validation-records', type=int, default=512)
    sp.add_argument('--bottom-lr-mult', type=float, default=1.0)
    sp.add_argument('--mu-base', type=float, default=None,
                    help='Optional student native mu_base override (defaults to ensemble.target_mu)')
    sp.add_argument('--iso-weight', type=float, default=0.0,
                    help='Optional anti-anisotropy penalty weight on clean final hidden (e.g. 0.1 for Nb)')
    sp.add_argument('--iso-tau', type=float, default=0.82,
                    help='Cosine threshold for anti-anisotropy penalty')
    sp.add_argument('--lambda-v12-phase2', type=float, default=0.25)
    sp.add_argument('--lambda-llr-phase2', type=float, default=1.0)

    for cname in ('verify', 'export-llr', 'smoke', 'train'):
        sc = sub.add_parser(cname)
        sc.add_argument('--run', type=Path, required=True)
        if cname != 'verify':
            sc.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
        if cname == 'train':
            sc.add_argument('--resume', default=None)

    args = p.parse_args()
    if args.cmd == 'prepare':
        prepare_domain(args)
        return
    if args.cmd == 'verify':
        read_domain_plan(args.run, full_data=False)
        print('Frozen domain source, BERT82688 parent, teacher SHA256s, and V10 sub-index verified.', flush=True)
        return

    # Patch export_llr into ab_trainer so train() reuses our domain exporter seamlessly
    ab_trainer.run_export_llr = run_export_llr_domain
    rank, world, local = (
        int(os.environ.get(k, d))
        for k, d in (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0'))
    )
    device = torch.device(args.device, local) if args.device == 'cuda' else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend='nccl' if device.type == 'cuda' else 'gloo',
        timeout=timedelta(minutes=360),
    )
    try:
        plan = rank_zero(lambda: read_domain_plan(args.run, full_data=False), rank)
        if Path(__file__).resolve() != Path(plan['source_root']) / 'scripts/research/train_v12_vesm_domain.py':
            raise ValueError('Execute the frozen domain trainer inside run/source, not mutable live source')
        ab_trainer.run(plan, args.cmd, device, rank, world, getattr(args, 'resume', None))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
