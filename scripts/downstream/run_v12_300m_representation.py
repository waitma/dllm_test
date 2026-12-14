"""Evaluate a fixed 300M V12 checkpoint on the established eleven tasks.

Activate pllm; use protenix_abtcr/bin/python -B THIS_FILE --prepare --run ABS
--checkpoint ABS, then bash ABS/entrypoint.sh. Existing task protocols, heads,
and independent prediction verification are reused without changing 77M runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v12_representation_suite as shared
from downstream import v12_300m_eval as adapter

DRIVER = Path(__file__).resolve()
TEMPLATE = ROOT / 'output/v12_representation_best_20261111'
MARKER = 'v12-300m-representation-20261116'
# Execute shorter tasks first; every original task and scoring setting remains.
TASKS = ('gdp_a1', 'abag-ridge', 'sceptr-paper', 't1-cdr3b',
         't1-others_cdr3b', 't1-cdr3ab', 't1-others_longab',
         'specificity', 'm396', 'uptcr', 'tcrvalid-paper')
read, write, sha, now = shared.read, shared.write, shared.sha, shared.now


def prepare(run, checkpoint):
    if run.exists():
        raise FileExistsError('Use a fresh evaluation directory')
    original = read(TEMPLATE / 'plan.json')
    final = read(TEMPLATE / 'FINAL_VERIFIED.json')
    if (final['status'] != 'success'
            or final['verification_sha256'] != sha(TEMPLATE / 'verification.json')):
        raise ValueError('Reference suite is not independently verified')
    receipt, state = read(checkpoint / 'checkpoint_receipt.json'), read(checkpoint / 'state.json')
    if (receipt['status'] != 'complete' or receipt['world_size'] != 16
            or receipt['step'] != state['step']
            or len(receipt['rank_parameter_sha256']) != 16
            or len(set(receipt['rank_parameter_sha256'])) != 1):
        raise ValueError('Incomplete 16-rank checkpoint')
    for name in adapter.INFERENCE_FILES:
        if sha(checkpoint / name) != receipt['files'][name]:
            raise ValueError('Changed checkpoint file: ' + name)
    audit = adapter.audit_training_source(checkpoint)
    inference = {name: item['sha256'] for name, item in audit['files'].items()}
    code = dict(original['code_sha256'])
    changed = []
    for section in ('code_sha256', 'data_sha256'):
        for name, expected in original[section].items():
            actual = sha(name)
            if actual != expected:
                if section != 'code_sha256' or inference.get(name) != actual:
                    raise ValueError('Historical evaluation asset changed: ' + name)
                changed.append(dict(path=name, reference_sha256=expected, training_sha256=actual))
    code.update(inference)
    for path in (DRIVER, Path(adapter.__file__)):
        code[str(path)] = sha(path)
    run.mkdir(parents=True)
    (run / 'checkpoint').mkdir()
    for name in (*adapter.INFERENCE_FILES, 'checkpoint_receipt.json'):
        shutil.copy2(checkpoint / name, run / 'checkpoint' / name)
        if sha(checkpoint / name) != sha(run / 'checkpoint' / name):
            raise ValueError('Snapshot copy differs: ' + name)
    (run / 'paper').mkdir()
    (run / 'paper/data').symlink_to(TEMPLATE / 'paper/data', target_is_directory=True)
    write(run / 'training_source_audit.json', audit)
    write(run / 'snapshot.json', dict(source=str(checkpoint), step=state['step'],
        files={name: sha(run / 'checkpoint' / name) for name in adapter.INFERENCE_FILES},
        checkpoint_receipt_sha256=sha(run / 'checkpoint/checkpoint_receipt.json'),
        inference_only=True, optimizer_not_copied=True))
    plan = dict(original, frozen_utc=now(), model=f'bert_v12_300m_step{state["step"]}',
        step=state['step'], model_sha256=receipt['files']['model.safetensors'],
        parameter_count=304731662, layers=12, training_world_size=16,
        checkpoint=str(run / 'checkpoint'), checkpoint_source=str(checkpoint),
        tasks=list(TASKS), paper_method=f'bert_v12_300m_step{state["step"]}',
        selection='Lowest available pretraining validation loss; fixed before this downstream evaluation',
        selection_used_final_test=False, execution='one idle local A100; serial isolated task workers',
        code_sha256=code, source_script=str(DRIVER), source_script_sha256=sha(DRIVER),
        training_source_audit_sha256=sha(run / 'training_source_audit.json'),
        template_plan_sha256=sha(TEMPLATE / 'plan.json'), inference_changes_from_reference=changed,
        reference_checkpoint=str(TEMPLATE / 'checkpoint'), reference_step=82688,
        comparison_limit='300M at 2 epochs versus 77M at 8 epochs; not a size-only controlled comparison')
    plan.pop('original_plan_sha256', None)
    entry = ('#!/usr/bin/env bash\nset -euo pipefail\n'
        'source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh\n'
        'conda activate /project_c20250601/251105016/conda/envs/pllm\n'
        'export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\n'
        'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 IMMUNE_SDPA_BACKEND=efficient\n'
        'export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}\n'
        f'cd {ROOT}\nexec /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -B -u '
        f'{DRIVER} --run {run} "$@"\n')
    (run / 'entrypoint.sh').write_text(entry)
    (run / 'entrypoint.sh').chmod(0o755)
    plan['code_sha256'][str(run / 'entrypoint.sh')] = sha(run / 'entrypoint.sh')
    write(run / 'plan.json', plan)
    summarize(run)
    sync_documents(run, '固定step10336完整权重，原11项数据/协议已绑定，CPU/CUDA实际模型检查待执行。')


def qualification(run, device):
    shared.verify(run)
    result = adapter.check(run / 'checkpoint', device)
    model, identity = adapter.load(run / 'checkpoint', device)
    import pandas as pd
    from scripts.downstream import extract_tcr_paper_features as extractor
    from downstream.grammar.tcr_features import TCRRepresentationProtocol
    backbone = adapter.V12Backbone(model, identity, batch_size=4)
    protocols = {name: TCRRepresentationProtocol(input_mode=name) for name in ('cdr3b', 'cdr3ab')}
    result['paper_checks'] = {name: extractor.check_ours(backbone, protocols,
        pd.read_csv(run / 'paper/data' / name / 'inputs.csv').fillna(''))
        for name in ('sceptr', 'tcrvalid')}
    result.update(checked_utc=now(), plan_sha256=sha(run / 'plan.json'),
                  feature_policy='fresh 300M features; no 77M feature reuse')
    write(run / f'{device}_adapter_checks.json', result)


def summarize(run):
    import pandas as pd
    from scripts.downstream.report_v10_representation_local import metric_entries
    summary, plan = shared.report(run), read(run / 'plan.json')
    done = [task for task in TASKS if summary['tasks'][task]['status'] == 'success']
    write(run / 'verification.json', dict(status='passed', updated_utc=now(),
        completed_tasks=done, checks={task: read(run / task / 'verification.json') for task in done},
        all_tasks_complete=len(done) == len(TASKS), model_sha256=plan['model_sha256']))
    entries = metric_entries(run, done)
    table = ''
    if entries:
        frame = pd.DataFrame(entries).rename(columns={'v10_25000': 'v12_300m_10336'})
        reference = pd.read_csv(TEMPLATE / 'comparison.csv')
        frame = frame.merge(reference[['task', 'setting', 'metric', 'v12_best82688']],
                            on=['task', 'setting', 'metric'], how='left', validate='one_to_one')
        if frame.v12_best82688.isna().any():
            raise ValueError('Missing corresponding 77M reference')
        frame['delta_300m_minus_77m'] = frame.v12_300m_10336 - frame.v12_best82688
        frame.to_csv(run / 'comparison.csv', index=False)
        table = '\n| Task | Setting | Metric | 300M / 10336 | 77M / 82688 | Difference |\n|---|---|---|---:|---:|---:|\n'
        for row in frame.to_dict('records'):
            table += '| ' + ' | '.join([row['task'], row['setting'], row['metric'],
                *[f'{row[key]:.6f}' for key in ('v12_300m_10336', 'v12_best82688', 'delta_300m_minus_77m')]]) + ' |\n'
    (run / 'README.md').write_text(f'# V12 300M step{plan["step"]} representation evaluation\n\n'
        f'Updated: {now()}. Verified {len(done)}/11 tasks.\n\n'
        '304,731,662 parameters, 12 layers, frozen final observed-residue features. '
        'Original splits, labels, seeds and task-head budgets retained. '
        '300M has completed 2 pretraining epochs; the 77M reference completed 8. '
        'This comparison does not isolate the effect of model size. '
        'GDP reference CV, m396 local Fv and AB–Ag local five-fold limitations remain.\n\n'
        '| Task | Status |\n|---|---|\n' + ''.join(
            f'| {task} | {summary["tasks"][task]["status"]} |\n' for task in TASKS) + table)


def sync_documents(run, message):
    stamp = now()
    owner = ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md'
    pattern = r'<!-- ' + MARKER + r' -->[\s\S]*?<!-- /' + MARKER + r' -->'
    brief = (f'<!-- {MARKER} -->\n{stamp} 300M表征评测：{message} '
             f'[执行记录]({owner}#{MARKER})。\n<!-- /{MARKER} -->')
    for path in (ROOT / 'PROJECT_PROCESS.md', ROOT / 'downstream/benchmark/PROGRESS.md',
                 ROOT / 'docs/EXPERIMENT_LOG.md'):
        text = path.read_text()
        text = re.sub(pattern, lambda _: brief, text, count=1) if re.search(pattern, text) else brief + '\n\n' + text
        if path.name == 'PROJECT_PROCESS.md':
            text = re.sub(r'Last updated \(UTC\): [^\n]+', 'Last updated (UTC): ' + stamp, text, count=1)
        path.write_text(text)
    detail = (f'<!-- {MARKER} -->\n<a id="{MARKER}"></a>\n'
        '## 2026-11-16 V12 300M：固定10336权重的十一项表征评测\n\n'
        f'{stamp} {message}\n\n'
        '按用户要求评测当前300M BERT。固定最低预训练验证loss的完整checkpoint10336（2 epochs）；'
        '独立复制六份推理文件与16-rank回执，验证304,731,662参数/12×1280/20头、全部12层真实执行、'
        '关系标签隐藏、无腐蚀、末层观测残基池化、原生VNAR及paper输入。215份推理源码与其训练来源逐字节一致；'
        '旧77M入口和结果保持，各任务生成独立300M特征。\n\n'
        '沿用原11项/242份数据、划分、种子与任务头预算，TCR-VALID全部102 splits、SCEPTR全部6950 episodes。'
        '本机空闲A100单任务串行，短任务优先，每项完成后独立重评分；失败停止。'
        '对照77M/82688（8 epochs），训练量不同，不能解释成纯规模对照；GDP参考CV、m396本地Fv、'
        'AB–Ag本地五折及既有预训练曝光限制保留。NbBench与生成不在本轮11项范围。\n\n'
        f'[入口]({run}/entrypoint.sh) · [计划]({run}/plan.json) · [状态]({run}/summary.json) · '
        f'[逐项报告]({run}/README.md) · [对照CSV]({run}/comparison.csv) · [验收]({run}/verification.json)\n'
        f'<!-- /{MARKER} -->')
    text = owner.read_text()
    owner.write_text(re.sub(pattern, lambda _: detail, text, count=1) if re.search(pattern, text) else detail + '\n\n' + text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if not args.run.is_absolute() or (args.checkpoint and not args.checkpoint.is_absolute()):
        raise ValueError('Use absolute paths')
    shared.__file__ = str(DRIVER)
    shared.TASKS = TASKS
    shared.load, shared.check, shared.V12Backbone = adapter.load, adapter.check, adapter.V12Backbone
    shared.summarize, shared.sync_documents, shared.qualification = summarize, sync_documents, qualification
    if args.prepare:
        if args.checkpoint is None:
            parser.error('--prepare requires --checkpoint')
        prepare(args.run, args.checkpoint)
    elif args.check:
        qualification(args.run, args.device)
    elif args.task:
        shared.worker(args.run, args.task)
    elif args.report:
        summarize(args.run)
    else:
        shared.sequential(args.run)


if __name__ == '__main__':
    main()
