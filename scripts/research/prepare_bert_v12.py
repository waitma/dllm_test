"""Prepare model V12 + immutable data V10 for user-launched fixed-topology DDP.

Activate pllm; from the project root run:
USE_TF=0 python -B -m scripts.research.prepare_bert_v12
Creates a new frozen bundle and launch.sh; never submits or starts training.
"""
import argparse
from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import (
    ARCHITECTURE, OPTIONS, RECIPE, V12Collator, swiglu_hidden_size, model_dimensions, parameter_count)
from dllm.pipelines.immune_llada.release_versions import (
    ROOT, MODEL_VERSION, DATA_VERSION, DATA_REVISION, DATA_INDEX, DATA_INDEX_SHA256, TRAINING_RUN_ROOT,
    verify_local_data)
from scripts.research.bert_mlm_data import IndexedPreparedDataset, sha, step_budget, write_json
from scripts.research.immune_v10_data import verify_release
from scripts.research.launch_bert_unbinding_v8 import verify_initialization
from scripts.research.prepare_bert_v10_qk_swiglu_bias import (
    REFERENCE, build_plan as historical_plan)
from scripts.research.run_bert_mlm import data_model_for_plan
from scripts.research.verify_v12_vnar_reader import verify_vnar_reader
from scripts.research.bert_checkpoint_selection import LOSS_TOP3
from scripts.research.bert_representation_monitor import make_policy, monitor_policy
from scripts.research.v12_distributed import topology, profile_candidates, write_entrypoint as distributed_entrypoint

DEFAULT_RUN = TRAINING_RUN_ROOT
WANDB_VENDOR = ROOT/'output/v12_runtime_py310_20261115/vendor'


def bind_wandb_vendor(plan, vendor):
    """Bind exact SDK bytes and check them under the actual launch interpreter."""
    if not vendor.is_absolute() or not vendor.is_dir():
        raise ValueError('Use an existing absolute W&B vendor directory')
    plan.update(wandb_vendor=str(vendor),
        vendor_files={str(p): sha(p) for p in vendor.rglob('*')
                      if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'},
        wandb_runtime_preflight=True, validation_runtime_preflight=True)
    code = '''import json, sys
sys.path.insert(0, sys.argv[1])
from scripts.research.diffusion_wandb_preflight import verify_wandb_runtime
from scripts.research.bert_validation_preflight import verify_validation_runtime
plan = json.load(sys.stdin)
sys.path.insert(0, plan['wandb_vendor'])
receipt = verify_wandb_runtime(plan)
receipt['validation_runtime_preflight'] = verify_validation_runtime(plan)
print(json.dumps(receipt))
'''
    result = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT)],
        input=json.dumps(plan), text=True, capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError('W&B runtime preflight failed before preparation:\n'+result.stderr)
    receipt = json.loads(result.stdout)
    plan['validation_runtime_versions'] = receipt['validation_runtime_preflight']['versions']
    return receipt


def select_smoke(index, count):
    """Deterministic source round robin for diagnostics only; training uses full shuffle."""
    sources = defaultdict(deque)
    start = 0
    for shard in index['shards']:
        if shard['split'] == 'train':
            if shard['records']:
                sources[shard['source']].append([start, start + shard['records']])
            start += shard['records']
    selected = []
    while len(selected) < count:
        before = len(selected)
        for name in sorted(sources):
            intervals = sources[name]
            if not intervals:
                continue
            selected.append(intervals[0][0])
            intervals[0][0] += 1
            if intervals[0][0] == intervals[0][1]:
                intervals.popleft()
            if len(selected) == count:
                break
        if len(selected) == before:
            raise ValueError('Not enough distinct training rows for smoke qualification')
    return selected


def include_vnar_edge_cases(indices, required):
    """Exercise every bound nonempty-CDR2 VNAR in smoke, keeping its total size."""
    selected = list(dict.fromkeys([*required, *indices]))
    if len(required) > len(indices) or len(set(required)) != len(required):
        raise ValueError('VNAR edge cases cannot fit the fixed smoke budget')
    return selected[:len(indices)]


def build_plan(reference, run, source, index, data_model, reference_path=REFERENCE,
               *, model_size='77m', nodes=1, gpus_per_node=8, micro_batch=None, global_batch=None):
    """Reuse schedule/launcher policy while rebinding all data-dependent metadata."""
    plan = historical_plan(reference, run, source, reference_path)
    plan.update(schema='immune.bert_v12.data_v10.scratch.v1', architecture=ARCHITECTURE,
        checkpoint_selection=deepcopy(LOSS_TOP3),
        model_version=MODEL_VERSION, model_size=model_size,
        distributed=topology(nodes, gpus_per_node), data_version=DATA_VERSION, data_revision=DATA_REVISION,
        recipe=deepcopy(RECIPE), data_model=deepcopy(data_model),
        model=asdict(FixedChainConfig(**dict(data_model, **model_dimensions(model_size)))),
        data_dir=index['data_dir'], data_index=str(DATA_INDEX), data_index_sha256=DATA_INDEX_SHA256,
        data_reader='dllm.pipelines.immune_llada.fixed_chain.v12_airgen.V12Collator',
        smoke_indices=select_smoke(index, reference['training']['global_batch']*3),
        smoke_selection='train_only; deterministic_source_round_robin; qualification_only; no_training_quotas')
    count = parameter_count(FixedChainConfig(**plan['model']))
    plan['parameter_budget'].update(parameters=count,
        relative_difference=count/plan['parameter_budget']['reference_parameters']-1,
        selection=f'V12 {model_size}; explicit dimensions in model; unchanged V12 computation and objective')
    if global_batch is not None:
        plan['training']['global_batch'] = global_batch
    if micro_batch is not None:
        plan['training']['requested_micro_batch'] = micro_batch
    candidates = profile_candidates(plan['training'], plan['distributed']['world_size'])
    # This is a proposed batch, not a GPU qualification. The launcher still
    # requires a matching full-length profile before either smoke or training.
    proposed_micro = micro_batch if micro_batch is not None else candidates[0]
    plan['training'].update(micro_batch=proposed_micro,
        grad_accum=plan['training']['global_batch']//plan['distributed']['world_size']//proposed_micro)
    plan['smoke_indices'] = select_smoke(index, plan['training']['global_batch']*3)
    plan['qualification_policy'] = 'Fresh profile and checkpoint replay on every frozen DDP rank; shared output required'
    plan['budget'] = step_budget(index['records']['train'], plan['training']['global_batch'],
                               plan['training']['max_steps'])
    plan['training']['epochs'] = plan['budget']['epochs_started']
    if plan['budget']['completed_epochs'] < plan['training'].get('minimum_epochs', 10):
        raise ValueError('Batch/step budget must cover the configured minimum complete epochs')
    identity = hashlib.sha256(str(run).encode()).hexdigest()[:16]
    plan['wandb'].update(run_id='v12'+identity, name=run.name)
    plan.pop('template_plan_sha256', None)
    data_model_for_plan(plan)
    verify_initialization(plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--model-size', choices=('77m', '300m'), default='77m')
    parser.add_argument('--nodes', type=int, default=1)
    parser.add_argument('--gpus-per-node', type=int, default=8)
    parser.add_argument('--micro-batch', type=int, help='Exact per-GPU batch to qualify; OOM fails, no silent fallback')
    parser.add_argument('--global-batch', type=int, help='Effective batch across all nodes and accumulation; default 512')
    parser.add_argument('--wandb-vendor', type=Path, default=WANDB_VENDOR,
                        help='Isolated SDK compatible with the actual Python; checked before freezing')
    parser.add_argument('--representation-monitor', action='store_true',
                        help='Queue full eleven-task benchmark-development selection')
    parser.add_argument('--representation-every', type=int, default=20000)
    parser.add_argument('--representation-template', type=Path,
                        default=ROOT/'output/v12_representation_best_20261111')
    args = parser.parse_args()
    run, reference_path = args.output, args.reference
    if not run.is_absolute() or not reference_path.is_absolute():
        raise ValueError('Use absolute paths')
    if run.exists():
        raise FileExistsError(run)
    verify_local_data()
    release = verify_release(DATA_INDEX, full_hash=False)
    reference = json.loads(reference_path.read_text())
    if sha(reference_path) != json.loads((reference_path.parent/'direct_launch.json').read_text())['plan_sha256']:
        raise ValueError('Reference schedule plan changed')
    index = json.loads(DATA_INDEX.read_text())
    data_model = json.loads((Path(index['data_dir'])/'immune_config.json').read_text())
    source = run/'bundle/source'
    plan = build_plan(reference, run, source, index, data_model, reference_path,
                      model_size=args.model_size, nodes=args.nodes, gpus_per_node=args.gpus_per_node,
                      micro_batch=args.micro_batch, global_batch=args.global_batch)
    wandb_runtime = bind_wandb_vendor(plan, args.wandb_vendor)
    if args.representation_monitor:
        if not args.representation_template.is_absolute():
            raise ValueError('Use an absolute representation template path')
        plan['representation_monitor'] = make_policy(args.representation_template, args.representation_every)
        monitor_policy(plan)
    for path, digest in plan['vendor_files'].items():
        if sha(path) != digest:
            raise ValueError('Frozen vendor changed: '+path)
    dataset = IndexedPreparedDataset(DATA_INDEX)
    collator = V12Collator(FixedChainConfig(**plan['model']))
    vnar_audit = verify_vnar_reader(DATA_INDEX, collator.config)
    plan['smoke_indices'] = include_vnar_edge_cases(plan['smoke_indices'],
                                                  vnar_audit['nonempty_CDR2_indices']['train'])
    plan['smoke_selection'] += '; include_all_nonempty_CDR2_native_VNAR_training_cases'
    plan['vnar_reader_qualification'] = vnar_audit
    coverage, native_vnar, vnar_spans = Counter(), 0, 0
    for i in plan['smoke_indices']:
        record = dataset[i]
        row = collator.row(record)
        coverage[record.source] += 1
        if 'nanobody_vnar' in record.chain_roles:
            native_vnar += 1
            vnar_spans += bool(set(row['cdr_region_ids']) == {0, 1, 3})
    if not native_vnar or vnar_spans != native_vnar:
        raise ValueError('Smoke must exercise native VNAR with complete CDR1/3 and no CDR2')
    # Freeze only after all preparation checks pass. Historical bundles stay immutable.
    for directory in ('dllm', 'scripts', 'downstream'):
        for path in (ROOT/directory).rglob('*.py'):
            target = source/path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    plan['sources'] = {str(path): sha(path) for path in source.rglob('*.py')}
    write_json(run/'bundle/plan.json', plan)
    write_json(run/'bundle/direct_launch.json', dict(plan_sha256=sha(run/'bundle/plan.json')))
    entrypoint = distributed_entrypoint(run, source, plan['distributed'])
    if args.representation_monitor:
        monitor = run/'representation_monitor.sh'
        monitor.write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
            'source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh\n'
            'conda activate /project_c20250601/251105016/conda/envs/pllm\n'
            'export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\n'
            'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 IMMUNE_SDPA_BACKEND=efficient\n'
            ': "${CUDA_VISIBLE_DEVICES:?Set one separately allocated evaluation GPU}"\n'
            f'cd {ROOT}\nexec /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B -u '
            f'{ROOT}/scripts/downstream/run_v12_representation_monitor.py '
            f'--training-output {run}/train --watch "$@"\n')
        monitor.chmod(0o755)
    write_json(run/'preparation.json', dict(status='prepared', model_version=MODEL_VERSION,
        data_version=DATA_VERSION, data_revision=DATA_REVISION, architecture=ARCHITECTURE,
        architecture_options=OPTIONS, parameter_budget=plan['parameter_budget'], budget=plan['budget'],
        checkpoint_selection=plan['checkpoint_selection'],
        wandb_runtime_preflight=wandb_runtime,
        representation_monitor=plan.get('representation_monitor'),
        plan_sha256=sha(run/'bundle/plan.json'), launch=str(entrypoint), launch_sha256=sha(entrypoint),
        release_metadata_check=release, full_shard_rehash_required_at_launch=True,
        vnar_reader_qualification=vnar_audit,
        smoke_sources=dict(coverage), native_vnar_smoke_records=native_vnar,
        vnar_CDR1_3_eligible_records=vnar_spans, submitted=False, formal_training_started=False,
        distributed=plan['distributed'], model_size=plan['model_size'],
        fresh_all_rank_profile_and_replay_required=True, initialization=verify_initialization(plan)))
    print(json.dumps(dict(status='prepared', launch=str(entrypoint), model=MODEL_VERSION,
        data=DATA_VERSION, parameters=plan['parameter_budget']['parameters'],
        native_vnar_smoke_records=native_vnar, formal_training_started=False)), flush=True)


if __name__ == '__main__':
    main()
