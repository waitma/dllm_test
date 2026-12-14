"""Freeze the user-selected diffusion/CDR59500 full downstream evaluation.

Activate pllm; python -B /absolute/path/to/this/file. Preserves the existing
snapshot, creates a four-GPU shell entrypoint/YAML and an explicit task registry.
No cloud submission, GPU execution, training or result publication is performed.
"""
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
RUN = ROOT / 'output/downstream_generation/diffusion_cdr59500_all_4gpu_20261029'
REFERENCE = ROOT / 'output/downstream_generation/diffusion_cdr_v7_75m_best32500_20261028'
PAPER = ROOT / 'output/downstream_generation/tcr_paper_protocols_20261029'
PAIRING = ROOT / 'output/downstream_generation/diffusion_cdr_step57500_pairing_free_eos_20261029'
sys.path.insert(0, str(ROOT))
from downstream.bert_full_token_eval import sha
from downstream.benchmark.ab_antigen.abbibench_scope import ASSAYS


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def pairing_selection():
    candidates = []
    for cell in read(PAIRING / 'plan.json')['matrix']:
        folder = PAIRING / cell['name']
        if not (folder / 'verification.json').exists():
            continue
        if read(folder / 'verification.json')['status'] != 'passed':
            continue
        metrics = read(folder / 'metrics.json')
        candidates.append({**cell, 'immunomatch': metrics['gen_immunomatch_mean'],
            'metrics': str(folder / 'metrics.json'), 'metrics_sha256': sha(folder / 'metrics.json'),
            'verification': str(folder / 'verification.json')})
    selected = {}
    for prefix in (0, 3):
        eligible = [item for item in candidates if item['prefix'] == prefix]
        if not eligible:
            raise ValueError('No fully scored current-model pairing setting')
        selected[str(prefix)] = max(eligible, key=lambda row: (row['immunomatch'], -row['steps']))
    return dict(selection='Best fully scored NEW57500 setting per prefix at preparation; frozen before59500 scores',
                limitation='Prior test-set exploration; not an independently selected generalization estimate',
                compared=candidates, selected=selected)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'plan.json').exists():
        raise FileExistsError('This run is already frozen; use its entrypoint.sh')
    snap_path = REFERENCE / 'checkpoint_snapshot.py'
    spec = importlib.util.spec_from_file_location('frozen_step59500_snapshot', snap_path)
    snapshot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snapshot)
    receipt = snapshot.snapshot(ROOT / 'output/diffusion_bert287000_cdr_4gpu_wandbfix_20261026/train/checkpoint-59500', RUN)
    if receipt['step'] != 59500:
        raise ValueError('Only the explicitly requested59500 checkpoint is accepted')
    for source, name in [(snap_path, 'checkpoint_snapshot.py'),
                         (REFERENCE / 'bound_diffusion_eval.py', 'bound_diffusion_eval.py'),
                         (REFERENCE / 'airgen_evaluate.py', 'airgen_evaluate.py'),
                         (REFERENCE / 'driver.py', 'legacy_driver.py'),
                         (ROOT / 'scripts/downstream/run_diffusion_edit_suite.py', 'run_suite.py'),
                         (ROOT / 'scripts/downstream/run_diffusion_all_4gpu.py', 'driver.py')]:
        shutil.copy2(source, RUN / name)
    paper = RUN / 'paper'
    paper.mkdir(exist_ok=True)
    if not (paper / 'data').exists():
        shutil.copytree(PAPER / 'data', paper / 'data')
    protocols = read(RUN / 'protocol_selection.json') if (RUN / 'protocol_selection.json').exists() else pairing_selection()
    write(RUN / 'protocol_selection.json', protocols)
    tasks = {}
    # Prioritize the ordinary tasks so even a long AbBiBench campaign yields
    # all shorter AB/TCR outcomes early. Shards subsequently share all four cards.
    for name in ('gdp_a1', 'specificity', 'm396', 't1-cdr3b', 't1-others_cdr3b',
                 't1-cdr3ab', 't1-others_longab', 'uptcr'):
        tasks[name] = dict(kind='representation', protocol='current frozen final-layer task runner',
                           source=str(ROOT / 'scripts/downstream/run_v5_suite_task.py'))
    for name, dataset, steps in [('cdr-kong', 'kong', 1), ('cdr-sab23', 'sab23', 2),
                                  ('cdr-sab23-cold1', 'sab23', 1)]:
        tasks[name] = dict(kind='cdr', dataset=dataset, steps=steps,
            precision='bf16' if dataset == 'kong' else 'fp32', sampling='AirGen argmax, temperature1 CFG0',
            selection='Existing official task default; cold1 is the independently tested low-cost H3 control',
            edit_exploration='No extra edit sampler passed independent confirmation; no silent default change')
    for prefix in (0, 3):
        selected = protocols['selected'][str(prefix)]
        tasks[f'pairing-free-p{prefix}'] = dict(kind='pairing', prefix=prefix,
            steps=selected['steps'], cfg=0., length_condition='none', candidates=4000,
            selection_evidence=selected)
    tasks['pairing-reference'] = dict(kind='pairing', prefix=0, steps=16, cfg=0.,
        length_condition='reference', candidates=4000, role='Existing comparable known-length control')
    for category in ('benchmark14', 'held20'):
        tasks['tcr-' + category] = dict(kind='tcr', category=category, steps=32,
            stochastic_candidates=100, independent_greedy=1, cfg=0., temperature=1.,
            primary='generated_scaffold_cdr3', control='corrected_full_beta_missing_alpha',
            length='Independent greedy beta generated by the same59500 checkpoint; no reference length',
            conditions='Provided peptide/MHC; alpha is an explicit entirely MASK context',
            limitation='Generated-framework infilling and full-beta generation remain separate protocols; V7 pretraining overlap uncleared')
    tasks['sceptr-paper'] = dict(kind='paper', paper_task='sceptr', episodes=6950,
        protocol='Original SCEPTR paired six-CDR raw final embedding Euclidean few-shot; shared episodes all shots')
    tasks['tcrvalid-paper'] = dict(kind='paper', paper_task='tcrvalid', splits=102,
        protocol='Original TCR-VALID CDR2beta/CDR3beta, precision-CSI curves and unrelated-TCR spike-in; raw Euclidean')
    tasks['abag-ridge'] = dict(kind='abag', tasks=['binding', 'spr'], rows=[632, 839],
        primary='Per-lineage five-fold Ridge', supplement='Pooled global-antibody five-fold Ridge',
        alpha=1., seed=42, scaling='training fold only', readout='Ag/H/L final observed means concatenated',
        limitation='Local fold IDs, not exact author splits; V7 pretraining overlap uncleared')
    tasks['ag-chimera'] = dict(kind='chimera', scheme='imgt', candidates=1, steps=32,
        protocol='Official epitope_group full test, known-span H3, fixed Fv, antigen sequence, official sequence scorer')
    raw = ROOT / 'data/downstream/ab_antigen_sequence_v2_raw_rows/abbibench.jsonl'
    counts = Counter(json.loads(line)['assay'] for line in raw.open())
    for assay in ASSAYS:
        for start in range(0, counts[assay], 2048):
            tasks[f'abbibench-{assay}-{start:06d}'] = dict(kind='abbibench', assay=assay,
                start=start, end=min(start + 2048, counts[assay]), pll_batch_size=32,
                protocol='Existing antigen-conditioned H/L masked PLL minus WT; aggregate full-assay Spearman')
    old = read(REFERENCE / 'plan.json')
    data = {}
    for path, digest in old['data_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Previously frozen evaluation data changed: ' + path)
        data[path] = digest
    for path in (RUN / 'paper/data').rglob('*'):
        if path.is_file():
            data[str(path)] = sha(path)
    for path in (raw, ROOT / 'data/downstream/ab_antigen_sequence_v2_raw_rows/binding.jsonl',
                 ROOT / 'data/downstream/ab_antigen_sequence_v2_raw_rows/spr.jsonl',
                 ROOT / 'data/downstream/chimera_h3_epitope_group_v1/imgt.jsonl',
                 ROOT / 'data/downstream/chimera_h3_epitope_group_v1/imgt.manifest.json'):
        data[str(path)] = sha(path)
    for model_path in old['scoring_models'].values():
        for path in Path(model_path).rglob('*'):
            if path.is_file():
                data[str(path)] = sha(path)
    code = {}
    # Bind this evaluation's libraries and entrypoints. Unrelated active V8/V9
    # exploration scripts are not dependencies of this fixed59500 evaluation.
    source_files = [Path(path) for path in old['code_sha256'] if Path(path).exists()
                    and not Path(path).is_relative_to(ROOT / 'output')
                    and not Path(path).is_relative_to(ROOT / 'scripts/downstream')]
    source_files.extend(ROOT / 'scripts/downstream' / name for name in (
        'run_bert_representation_suite.py', 'run_v5_suite_task.py', 'report_v5_suite.py',
        'run_tcr_native_repr.py', 'tcr_eval_pin.py', 'run_fixed_chain_pairing_reference.py',
        'debug_pairing_sampler.py', 'summarize_pairing_sampler_debug.py',
        'explore_diffusion_pairing.py', 'explore_diffusion_pairing_eos.py',
        'extract_tcr_paper_features.py', 'run_tcr_paper_scores.py',
        'prepare_diffusion_all_4gpu.py', 'run_diffusion_all_4gpu.py'))
    source_files.extend(ROOT / name for name in (
        'scripts/__init__.py', 'downstream/tcr_beta_context.py', 'downstream/tcr_cdr3_only.py',
        'downstream/benchmark/tcr_paper/protocols.py',
        'downstream/benchmark/ab_antigen/pooled_ridge_cv.py',
        'downstream/benchmark/ab_antigen/ridge_cv.py',
        'downstream/benchmark/common/tcr_representation_scope.py'))
    source_files.extend(RUN / name for name in ('driver.py', 'run_suite.py', 'checkpoint_snapshot.py',
                                              'bound_diffusion_eval.py', 'airgen_evaluate.py', 'legacy_driver.py'))
    source_files.append(Path(__file__).resolve())
    for path in set(source_files):
        code[str(path)] = sha(path)
        archive_name = path.relative_to(ROOT) if path.is_relative_to(ROOT) else Path('external') / path.relative_to('/')
        target = RUN / 'source_archive' / archive_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    plan = dict(schema='immune.diffusion.all_tasks.four_gpu.v1', created_utc=datetime.now(timezone.utc).isoformat(),
        step=59500, model='Diffusion/CDR V7 BERT287000-init step59500',
        model_sha256=receipt['files']['model.safetensors'], checkpoint=str(RUN / 'checkpoint'),
        inference_files=list(snapshot.INFERENCE_FILES), tasks=list(tasks), task_specs=tasks,
        code_sha256=code, source_sha256=code, data_sha256=data,
        selection='Explicit user request59500; fixed before new downstream results',
        execution='One node, four independent single-GPU queue consumers; no submission or training',
        benchmark=old['benchmark'], tcr=old['tcr'], scoring_models=old['scoring_models'],
        protocol_selection_sha256=sha(RUN / 'protocol_selection.json'),
        abbibench_counts={assay: counts[assay] for assay in ASSAYS},
        endpoints='Current AB/TCR, including AB–Ag and all16 AbBiBench assays; retired T2/T3 excluded',
        excluded={'retired': ['t2a', 't2b', 't3broad', 't3deep'],
                  'frozen': ['FLAb', 'FLAb2', 'NbBench', 'MINT', 'humanization', 'VHH'],
                  'author_baselines': 'Reuse existing references; no baseline retraining or reruns',
                  'stage1_only': 'Partner/structure retrieval diagnostics belong to separate Stage1 comparison',
                  'baseline_only_assets': 'MAGE and BioMap official baseline execution are not59500 model endpoints'})
    write(RUN / 'plan.json', plan)
    entry = f'''#!/usr/bin/env bash
# One allocated node with 4 A100 80GB; append --verify-only for CPU integrity only.
set -euo pipefail
diff_eval_root={ROOT}
diff_eval_run={RUN}
diff_eval_env=/project_c20250601/251105016/conda/envs/protenix_abtcr
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
conda activate "$diff_eval_env"
export PYTHONPATH="$diff_eval_root"
export LD_LIBRARY_PATH="$diff_eval_env/lib:${{LD_LIBRARY_PATH:-}}"
export PATH="$diff_eval_env/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 USE_TF=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=/project_c20250601/251105016/conda/cache/huggingface
export IMMUNOMATCH_KAPPA_PATH="$diff_eval_root/data/downstream/immunomatch/immunomatch-kappa"
export IMMUNOMATCH_LAMBDA_PATH="$diff_eval_root/data/downstream/immunomatch/immunomatch-lambda"
# Keep the platform's device mask, including UUIDs. The driver assigns one token per child.
cd "$diff_eval_root"
exec > >(tee -a "$diff_eval_run/entrypoint.log") 2>&1
exec "$diff_eval_env/bin/python" -u -B "$diff_eval_run/driver.py" --run "$diff_eval_run" "$@"
'''
    (RUN / 'entrypoint.sh').write_text(entry)
    (RUN / 'entrypoint.sh').chmod(0o755)
    plan['code_sha256'][str(RUN / 'entrypoint.sh')] = sha(RUN / 'entrypoint.sh')
    plan['code_sha256'][str(RUN / 'protocol_selection.json')] = sha(RUN / 'protocol_selection.json')
    write(RUN / 'plan.json', plan)
    import yaml
    config = yaml.safe_load((ROOT / 'eval_jobs/diffusion_cdr_best32500_single_gpu_20261028.yml').read_text())
    config.update(TaskName='diffcdr59500-all-best-protocols-4gpu-20261029',
                  Description=f'User-fixed59500 all current AB/TCR protocols; {len(tasks)} queued work items; four GPUs on one node.',
                  Entrypoint=f'bash {RUN}/entrypoint.sh', Tags=['immune', 'downstream', 'step59500', '4gpu'])
    config['TaskRoleSpecs'][0]['Flavor'] = 'ml.pni2.14xlarge'
    config_path = ROOT / 'eval_jobs/diffusion_cdr59500_all_4gpu_20261029.yml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    write(RUN / 'preparation_inventory.json', dict(status='frozen_needs_cpu_qualification',
          queued_work_items=len(tasks), task_kinds=dict(Counter(spec['kind'] for spec in tasks.values())),
          abbibench_assays=16, abbibench_rows=sum(counts[a] for a in ASSAYS),
          entrypoint=str(RUN / 'entrypoint.sh'), yaml=str(config_path), model_sha256=plan['model_sha256']))
    print(json.dumps(read(RUN / 'preparation_inventory.json'), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
