"""Prepare an isolated V8 R2 BERT scratch job; never submit or start training.

Activate pllm, then run with the training Python:
  USE_TF=0 python -B THIS_FILE --steps 300000
Reuse tested R2 data/source, with explicit launcher and optional family overlays.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / 'output/bert_unbinding_v8_four_relations_from287000_20261026_r2'
RUN = ROOT / 'output/bert_unbinding_v8_scratch_300k_20261027'
PYTHON = '/project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def prepare(run, steps, family_spec_path=None):
    if steps < 1:
        raise ValueError('Steps must be positive')
    old = TEMPLATE / 'bundle/plan.json'
    receipt = json.loads((TEMPLATE / 'bundle/direct_launch.json').read_text())
    if digest(old) != receipt['plan_sha256']:
        raise ValueError('Template plan changed')
    plan = deepcopy(json.loads(old.read_text()))
    for path, expected in {**plan['sources'], **plan['vendor_files']}.items():
        if digest(path) != expected:
            raise ValueError('Template dependency changed: ' + path)
    if plan['objective'] != 'binding_mlm_nonbinding_relation_only_vhh':
        raise ValueError('Expected the V8 R2 VHH objective')
    run.mkdir(parents=True, exist_ok=False)
    bundle = run / 'bundle'
    source = bundle / 'source'
    shutil.copytree(plan['source_root'], source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    launcher = Path('scripts/research/launch_bert_unbinding_v8.py')
    shutil.copyfile(ROOT / launcher, source / launcher)
    for relative in ('scripts/data/dedup/build_downstream_banks.py',
                     'scripts/data/tcr_native/decontam.py', 'scripts/data/prepare_immune_v7.py'):
        shutil.copyfile(ROOT / relative, source / relative)
    if family_spec_path:
        overlays = ['dllm/pipelines/immune_llada/fixed_chain/v_family.py',
                    'scripts/research/bert_mlm_objectives.py', 'scripts/research/run_bert_mlm.py',
                    'scripts/research/profile_bert_mlm.py', 'scripts/research/bert_mlm_eval.py',
                    'scripts/data/build_v_family_labels.py', 'scripts/tests/immune_llada/test_v_family.py',
                    'scripts/research/prepare_bert_unbinding_v8_scratch.py']
        for relative in overlays:
            shutil.copyfile(ROOT / relative, source / relative)
    for key in list(plan):
        if key.startswith('parent_') or key in ('resume_checkpoint', 'qualification'):
            del plan[key]
    plan.update(schema='immune.bert_unbinding_v8.scratch.v1', run_root=str(run),
                source_root=str(source), target_pretraining_step=steps,
                initialization='random_weights; fresh_optimizer_scheduler_sampler_rng',
                sources={str(p): digest(p) for p in source.rglob('*.py')},
                template_plan_sha256=digest(old),
                qualification_policy='fresh eight-rank profile and replay before formal training')
    # These modules come from the frozen R2 snapshot, not mutable working files.
    sys.path.insert(0, str(source))
    from scripts.research.bert_mlm_data import step_budget
    from scripts.research.run_bert_mlm import data_gate
    from scripts.research.launch_bert_unbinding_v8 import verify_initialization
    index = json.loads(Path(plan['data_index']).read_text())
    if family_spec_path:
        from dllm.pipelines.immune_llada.fixed_chain.v_family import OBJECTIVE, RECIPE, validate_spec, family_targets
        spec = json.loads(family_spec_path.read_text())
        validate_spec(spec)
        if spec.get('fit_split') != 'train' or spec.get('fit_manifest_sha256') != index['manifest_sha256']:
            raise ValueError('Family vocabulary is not fitted on the bound training release')
        plan.update(objective=OBJECTIVE, recipe=RECIPE, family_prediction=spec)
        offset, family_indices = 0, []
        for shard in index['shards']:
            if shard['split'] != 'train':
                continue
            if shard['source'] in ('oas', 'ots') and len(family_indices) < 32:
                selected = []
                with open(shard['path']) as stream:
                    for i, line in enumerate(stream):
                        if any(c in spec['classes'] for c in family_targets(json.loads(line))[0]):
                            selected.append(offset+i)
                        if len(selected) == 16:
                            break
                # Use one OAS shard and one OTS shard, rather than adjacent OAS shards.
                if not family_indices or shard['source'] == 'ots':
                    family_indices.extend(selected)
            offset += shard['records']
        if len(family_indices) != 32:
            raise ValueError('Missing mixed OAS/OTS family smoke records')
        plan['smoke_indices'][-32:] = family_indices
        plan['smoke_family_records'] = 32
    rows = sum(s['records'] for s in index['shards'] if s['split'] == 'train')
    budget = step_budget(rows, 512, steps)
    plan['budget'] = budget
    plan['training'].update(max_steps=steps, epochs=budget['epochs_started'], minimum_epochs=0,
                            learning_rate=1e-4, warmup_steps=math.ceil(.05 * steps),
                            micro_batch=32, grad_accum=2)
    plan['wandb'].update(run_id=run.name.replace('_', ''), name=run.name.replace('_', '-'))
    initialization = verify_initialization(plan)
    gate = data_gate(plan)
    write(bundle / 'plan.json', plan)
    write(bundle / 'direct_launch.json', dict(plan_sha256=digest(bundle / 'plan.json')))
    write(run / 'preparation.json', dict(status='passed', initialization=initialization,
          data_gate=gate, steps=steps, budget=budget, submitted=False,
          gpu_qualification='pending; mandatory within the job'))
    launch = run / 'launch.sh'
    launch.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 IMMUNE_SDPA_BACKEND=efficient
export NCCL_CUMEM_HOST_ENABLE=0 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ "${{1:-}}" == "--verify-only" ]]; then
  exec {PYTHON} -I -B -u {source / launcher} --bundle {bundle} --verify-only
fi
{PYTHON} -I -B -u {source / launcher} --bundle {bundle} --verify-only
exec {PYTHON} -I -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 --max_restarts=0 --no_python {PYTHON} -I -B -u {source / launcher} --bundle {bundle} "$@"
''')
    launch.chmod(0o755)
    job = run / 'train.yml'
    text = (ROOT / 'train_jobs/bert_unbinding_v8_from287000_8gpu_20261026_four_relations_r2.yml').read_text()
    start = text.index('Storages:')
    text = (f'TaskName: {run.name.replace("_", "-")}\nDescription: >-\n'
            f'  Random initialization; V8 R2 relation-only negatives; {steps} total steps.\n'
            '  Global batch512; initial micro32 x GA2 x 8; max2048; fresh profile pending.\n'
            '  Eight-rank profile selects the largest safe microbatch, then mandatory replay.\n'
            + text[start:])
    text = text.replace(str(TEMPLATE / 'launch.sh'), str(launch))
    if family_spec_path:
        text = text.replace('V8 R2 relation-only negatives', 'V8 R2 negatives: relation tokens plus family, no sequence MLM')
        text = text.replace('  Global batch512;', f'  V-family auxiliary head: {len(spec["classes"])} classes; loss weight {spec["loss_weight"]}.\n  Global batch512;')
    job.write_text(text)
    print(json.dumps(dict(status='prepared', run=str(run), job=str(job), submitted=False)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=300000)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--family-spec', type=Path)
    args = parser.parse_args()
    prepare(args.run_dir.resolve(), args.steps, args.family_spec.resolve() if args.family_spec else None)
