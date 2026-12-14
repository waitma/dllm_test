"""Freeze a 75M BERT scratch job on the latest accepted V9 dataset.

Activate pllm; run USE_TF=0 python -m scripts.research.prepare_bert_v9.
Requires a train-fitted family_labels/family_spec.json in the run directory.
Does not submit; launch.sh performs fresh eight-rank profile/replay gates.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil

from scripts.research.bert_mlm_data import sha, write_json, step_budget
from scripts.research.bert_mlm_v8_data import release_binding
from scripts.research.launch_bert_unbinding_v8 import verify_initialization
from scripts.research.run_bert_mlm import data_gate
from dllm.pipelines.immune_llada.fixed_chain.v9_bert import OBJECTIVE, RECIPE
from dllm.pipelines.immune_llada.fixed_chain.v_family import family_targets, validate_spec

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'output/bert_v9_75m_scratch_300k_20261029'
PYTHON = '/project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python'


def write_web_entrypoint(run=RUN):
    """Match the user's existing web/container entrypoint and log convention."""
    launch = run / 'launch.sh'
    directory = run / 'web_submission'
    directory.mkdir(exist_ok=True)
    template = ROOT / 'output/bert_unbinding_v8_vfamily_scratch_300k_20261027/web_submission/entrypoint.sh'
    text = template.read_text().replace('bert_v8_vfamily_all_relations_scratch_300k_20261027', run.name)
    text = text.replace('bundle_pathfix/plan.json','bundle/plan.json').replace('launch_pathfix.sh','launch.sh')
    text = text.replace('4daab5f8aad728c7db8314b26155df541e40f7d4bddc3342ead78a40a3f5a060',sha(launch))
    path = directory / 'entrypoint.sh'
    path.write_text(text)
    path.chmod(0o755)
    write_json(directory / 'entrypoint_receipt.json', dict(status='prepared',
        entrypoint=str(path), entrypoint_sha256=sha(path), launch=str(launch),launch_sha256=sha(launch),
        mode='user web/container launch; no CLI submission',
        command='bash '+str(path),log=str(run / 'entrypoint.log')))
    return path


def select_smoke(index, spec):
    selected, groups, family, offset = [], set(), [], 0
    for shard in index['shards']:
        if shard['split'] != 'train':
            continue
        if shard['source'] not in groups:
            with open(shard['path']) as f:
                for n,line in enumerate(f):
                    if n >= min(shard['records'], 32):
                        break
                    selected.append(offset+n)
            groups.add(shard['source'])
        if shard['source'] in ('oas','ots') and len(family) < 32:
            wanted = 16 if shard['source'] == 'oas' else 32
            if len(family) < wanted:
                with open(shard['path']) as f:
                    for n,line in enumerate(f):
                        labels,_ = family_targets(json.loads(line))
                        if any(x in spec['classes'] and x != 'unknown' for x in labels):
                            family.append(offset+n)
                        if len(family) == wanted:
                            break
        offset += shard['records']
    assert len(family) == 32
    selected = list(dict.fromkeys(family + selected))
    seen = set(selected)
    for n in range(1536):
        if len(selected) == 1536:
            break
        if n not in seen:
            selected.append(n)
            seen.add(n)
    assert len(selected) == len(set(selected)) == 1536
    return selected


def main():
    latest = json.loads((ROOT / 'data/prepared/LATEST_V9.json').read_text())
    assert sha(latest['index']) == latest['index_sha256']
    assert latest['records'] == {'train':9198999,'valid':77702}
    spec = json.loads((RUN / 'family_labels/family_spec.json').read_text())
    validate_spec(spec)
    assert spec['fit_split'] == 'train' and spec['fit_manifest_sha256'] == latest['manifest_sha256']
    template = ROOT / 'output/bert_v8_vfamily_all_relations_scratch_300k_20261027/bundle_pathfix/plan.json'
    plan = deepcopy(json.loads(template.read_text()))
    assert not (RUN / 'bundle').exists(), 'Never overwrite a frozen bundle'
    source = RUN / 'bundle/source'
    for directory in ('dllm','scripts','downstream'):
        for src in (ROOT / directory).rglob('*.py'):
            dest = source / src.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    for key in list(plan):
        if key.startswith('parent_') or key in ('resume_checkpoint','qualification'):
            del plan[key]
    index = json.loads(Path(latest['index']).read_text())
    bound = release_binding(Path(latest['dataset']))
    budget = step_budget(index['records']['train'],512,300000)
    plan.update(schema='immune.bert_v9.scratch.v1', run_root=str(RUN), source_root=str(source),
        objective=OBJECTIVE, recipe=RECIPE, family_prediction=spec,
        model=bound['model'], data_dir=latest['dataset'], data_index=latest['index'],
        data_index_sha256=latest['index_sha256'], target_pretraining_step=300000,
        initialization='random_weights; fresh_optimizer_scheduler_sampler_rng',
        budget=budget, smoke_indices=select_smoke(index,spec), smoke_family_records=32,
        wandb_startup='bounded_retry_v1', template_plan_sha256=sha(template),
        qualification_policy='V9 single-A100 profile before submission; fresh eight-rank profile and exact replay before formal training',
        family_spec_path=str(RUN / 'family_labels/family_spec.json'),
        family_spec_sha256=sha(RUN / 'family_labels/family_spec.json'))
    plan['training'].update(max_steps=300000,epochs=budget['epochs_started'],minimum_epochs=0,
        budget_mode='steps',learning_rate=1e-4,warmup_steps=15000,micro_batch=32,grad_accum=2)
    plan['wandb'].update(run_id='bertv975mscratch300k20261029', name='bert-v9-75m-scratch-300k-20261029')
    plan['sources'] = {str(p):sha(p) for p in source.rglob('*.py')}
    for path,digest in plan['vendor_files'].items():
        assert sha(path) == digest
    write_json(RUN / 'bundle/plan.json', plan)
    write_json(RUN / 'bundle/direct_launch.json', dict(plan_sha256=sha(RUN / 'bundle/plan.json')))
    gate = data_gate(plan)
    write_json(RUN / 'preparation.json', dict(status='passed', initialization=verify_initialization(plan),
        data_gate=gate, budget=budget, objective=OBJECTIVE, submitted=False))
    launch = RUN / 'launch.sh'
    launch.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 IMMUNE_SDPA_BACKEND=efficient
export NCCL_CUMEM_HOST_ENABLE=0 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ "${{1:-}}" == "--verify-only" ]]; then
  exec {PYTHON} -I -B -u {source / 'scripts/research/launch_bert_unbinding_v8.py'} --bundle {RUN / 'bundle'} --verify-only
fi
{PYTHON} -I -B -u {source / 'scripts/research/launch_bert_unbinding_v8.py'} --bundle {RUN / 'bundle'} --verify-only
exec {PYTHON} -I -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 --max_restarts=0 --no_python {PYTHON} -I -B -u {source / 'scripts/research/launch_bert_unbinding_v8.py'} --bundle {RUN / 'bundle'} "$@"
''')
    launch.chmod(0o755)
    write_web_entrypoint()
    text = (ROOT / 'train_jobs/bert_unbinding_v8_vfamily_scratch_300k_8gpu_20261027.yml').read_text()
    text = text[text.index('Storages:'):]
    text = text.replace('bash /project_c20250601/251105016/project/dllm_test/output/bert_v8_vfamily_all_relations_scratch_300k_20261027/launch_pathfix.sh --phase all',f'bash {launch} --phase all')
    job = ROOT / 'train_jobs/bert_v9_75m_scratch_300k_8gpu_20261029.yml'
    job.write_text('TaskName: bert-v9-75m-scratch-300k-20261029\nDescription: >-\n'
        '  Clean V9; fresh random 75.7M BERT; 300000 steps; label-independent input noise.\n'
        '  Global batch512 = micro32 x GA2 x 8; max2048; local A100-80G profile pending.\n'
        '  New eight-rank profile and save/resume replay required before formal training.\n'+text)
    print(json.dumps(dict(status='prepared',run=str(RUN),job=str(job),budget=budget)),flush=True)


if __name__ == '__main__':
    main()
