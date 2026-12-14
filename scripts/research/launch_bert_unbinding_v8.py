"""Run frozen V8 profile, DDP replay checks, then scratch or continued BERT.

Run with eight torchrun ranks: THIS_FILE --bundle ABS --phase all
Separate phases profile/smoke/train are available; train requires matching
eight-rank profile and smoke receipts produced by this exact frozen bundle.
"""
import argparse
from copy import deepcopy
from datetime import timedelta
import gc
import hashlib
import json
import os
from pathlib import Path
import sys


def checked_plan(bundle):
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    launch = json.loads((bundle / 'direct_launch.json').read_text())
    if digest(bundle / 'plan.json') != launch['plan_sha256']:
        raise ValueError('V8 frozen plan changed')
    plan = json.loads((bundle / 'plan.json').read_text())
    if Path(__file__).resolve() != Path(plan['source_root']) / 'scripts/research/launch_bert_unbinding_v8.py':
        raise ValueError('Execute the frozen V8 launcher')
    for path, expected in {**plan['sources'], **plan['vendor_files']}.items():
        if digest(path) != expected:
            raise ValueError('Frozen V8 dependency changed: ' + path)
    return plan, launch['plan_sha256']


def verify_initialization(plan):
    """Require an explicit scratch contract or the original parent contract."""
    from scripts.research.run_bert_mlm import verify_initial_checkpoint
    if plan.get('initialization') == 'random_weights; fresh_optimizer_scheduler_sampler_rng':
        if (any(k.startswith('parent_') for k in plan) or plan.get('resume_checkpoint')
                or plan.get('target_pretraining_step') != plan['training']['max_steps']
                or plan.get('objective') not in ('binding_mlm_nonbinding_relation_only_vhh',
                                               'binding_mlm_nonbinding_relation_only_vhh_v_family',
                                               'binding_mlm_nonbinding_relation_only_vhh_v_family_label_independent',
                                               'binding_mlm_nonbinding_relation_only_vhh_label_independent')):
            raise ValueError('Scratch plan contains parent/resume state or an incompatible target')
        if '_v_family' in plan['objective']:
            from dllm.pipelines.immune_llada.fixed_chain.v_family import validate_spec
            validate_spec(plan.get('family_prediction'))
        if plan.get('architecture'):
            from scripts.research.run_bert_mlm import data_model_for_plan
            data_model_for_plan(plan)
        return dict(status='passed', initialization='random_weights', step=0)
    return verify_initial_checkpoint(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--phase', choices=('profile', 'smoke', 'train', 'all'), default='all')
    parser.add_argument('--verify-only', action='store_true', help='Verify frozen inputs on CPU; no training')
    parser.add_argument('--resume', help='Resume this run latest complete snapshot: latest or absolute path; --phase train only')
    args = parser.parse_args()
    plan, plan_sha = checked_plan(args.bundle.resolve())
    if args.resume and args.phase != 'train':
        raise ValueError('--resume requires --phase train; do not rerun profile/smoke into existing directories')
    sys.path.insert(0, plan['source_root'])
    sys.path.insert(0, plan['wandb_vendor'])
    os.environ.update(USE_TF='0', IMMUNE_SDPA_BACKEND='efficient', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    wandb_runtime = None
    if plan.get('wandb_runtime_preflight'):
        from scripts.research.diffusion_wandb_preflight import verify_wandb_runtime
        wandb_runtime = verify_wandb_runtime(plan)
    validation_runtime = None
    if plan.get('validation_runtime_preflight'):
        from scripts.research.bert_validation_preflight import verify_validation_runtime
        validation_runtime = verify_validation_runtime(plan)
    import torch
    from scripts.research.bert_mlm_data import write_json, sha
    from scripts.research.run_bert_mlm import main as train, rank_zero, data_gate, verify_initial_checkpoint
    from scripts.research.profile_bert_mlm import main as profile
    from scripts.research.v12_distributed import validate_runtime, shared_storage_gate, resolve_resume, profile_candidates
    if args.verify_only:
        print(json.dumps(dict(status='passed', initialization=verify_initialization(plan),
                              data_gate=data_gate(plan), plan_sha256=plan_sha,
                              wandb_runtime_preflight=wandb_runtime,
                              validation_runtime_preflight=validation_runtime)), flush=True)
        return
    rank, world, local = validate_runtime(plan, os.environ, torch.cuda.device_count())
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    torch.distributed.init_process_group('nccl', timeout=timedelta(minutes=30))
    root = Path(plan['run_root'])
    try:
        shared_storage_gate(root, rank, world, plan_sha)
        rank_zero(lambda: verify_initialization(plan), rank)
        rank_zero(lambda: data_gate(plan), rank)
        if args.phase in ('all', 'profile'):
            phase_plan = dict(plan, phase='profile', output_dir=str(root / 'profile'))
            profile(phase_plan, device, rank, world)
            rank_zero(lambda: write_json(root / 'profile/qualification.json', dict(
                plan_sha256=plan_sha, profile_sha256=sha(root / 'profile/profile.json'))), rank)
        if args.phase == 'profile':
            return
        def profile_gate():
            receipt = json.loads((root / 'profile/qualification.json').read_text())
            profiled = json.loads((root / 'profile/profile.json').read_text())
            if (receipt['plan_sha256'] != plan_sha or receipt['profile_sha256'] != sha(root / 'profile/profile.json')
                    or profiled['status'] != 'passed' or profiled['world_size'] != world
                    or profiled['sequence_length'] != plan['model']['max_length']
                    or profiled['global_batch'] != plan['training']['global_batch']):
                raise ValueError('Missing/stale eight-rank V8 profile')
            if (profiled['micro_batch'] not in profile_candidates(plan['training'], world)
                    or profiled['micro_batch']*profiled['grad_accum']*world != profiled['global_batch']):
                raise ValueError('Profile batch/accumulation differs from the frozen contract')
            return profiled
        profiled = rank_zero(profile_gate, rank)
        plan['training'].update(micro_batch=profiled['micro_batch'], grad_accum=profiled['grad_accum'])
        gc.collect()
        torch.cuda.empty_cache()
        if args.phase in ('all', 'smoke'):
            smoke = deepcopy(plan)
            smoke.update(phase='smoke', output_dir=str(root / 'smoke'))
            smoke['wandb']['run_id'] += 'smoke'
            smoke['wandb']['name'] += '-smoke'
            train(smoke, device, rank, world)
            def smoke_receipt():
                complete = json.loads((root / 'smoke/COMPLETE.json').read_text())
                if complete != dict(status='passed', world_size=world):
                    raise ValueError('Eight-rank V8 smoke incomplete')
                files = [root / 'smoke' / f'smoke_rank{r}.json' for r in range(world)]
                files += [root / 'smoke/run_provenance.json', root / 'smoke/COMPLETE.json']
                write_json(root / 'smoke/qualification.json', dict(plan_sha256=plan_sha,
                    profile_sha256=sha(root / 'profile/profile.json'), files={str(p): sha(p) for p in files}))
            rank_zero(smoke_receipt, rank)
        if args.phase == 'smoke':
            return
        def smoke_gate():
            receipt = json.loads((root / 'smoke/qualification.json').read_text())
            if (receipt['plan_sha256'] != plan_sha or receipt['profile_sha256'] != sha(root / 'profile/profile.json')
                    or any(sha(p) != h for p, h in receipt['files'].items())):
                raise ValueError('Eight-rank V8 smoke evidence changed')
            for r in range(world):
                evidence = json.loads((root / 'smoke' / f'smoke_rank{r}.json').read_text())
                if not (evidence['status'] == 'passed' and evidence['restored_state_exact']
                        and evidence['corruption_exact'] and evidence['math_oracle']['status'] == 'passed'):
                    raise ValueError('Eight-rank V8 replay checks failed')
            return True
        rank_zero(smoke_gate, rank)
        gc.collect()
        torch.cuda.empty_cache()
        if args.resume:
            plan['resume_checkpoint'] = rank_zero(lambda: resolve_resume(root, args.resume), rank)
        train(dict(plan, phase='train', output_dir=str(root / 'train')), device, rank, world)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
