"""Evaluate one queued V12 checkpoint with the existing eleven-task serial suite.

Activate pllm; use protenix_abtcr/bin/python -B THIS_FILE --run ABS --prepare
--checkpoint ABS --template ABS, then repeat with --run ABS. No training starts.
All candidates have independent features, predictions and architecture gates.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v12_representation_suite as shared
from scripts.downstream.representation_selection import TASKS, PROTOCOL, PROTOCOL_SHA256

DRIVER = Path(__file__).resolve()
read, write, sha, now = shared.read, shared.write, shared.sha, shared.now


def prepare(run, checkpoint, template):
    if run.exists():
        raise FileExistsError('Use a new evaluation directory for each candidate')
    original = shared.verify(template)
    final = read(template / 'FINAL_VERIFIED.json')
    if (final['status'] != 'success'
            or final['verification_sha256'] != sha(template / 'verification.json')):
        raise ValueError('Template suite is not independently verified')
    receipt, state = read(checkpoint / 'checkpoint_receipt.json'), read(checkpoint / 'state.json')
    if (receipt['status'] != 'complete' or receipt['step'] != state['step']
            or len(receipt['rank_parameter_sha256']) != receipt['world_size']
            or len(set(receipt['rank_parameter_sha256'])) != 1):
        raise ValueError('Candidate is not a complete synchronized checkpoint')
    for name in ('model.safetensors', 'immune_config.json', 'research_config.json',
                 'vocabulary.json', 'state.json', 'run_provenance.json'):
        if sha(checkpoint / name) != receipt['files'][name]:
            raise ValueError('Candidate inference asset changed: ' + name)
    audit = shared.audit_training_source(checkpoint)
    run.mkdir(parents=True)
    (run / 'checkpoint').symlink_to(checkpoint, target_is_directory=True)
    (run / 'paper').mkdir()
    (run / 'paper/data').symlink_to(template / 'paper/data', target_is_directory=True)
    write(run / 'training_source_audit.json', audit)
    code = dict(original['code_sha256'])
    for path in (DRIVER, ROOT / 'scripts/downstream/representation_selection.py'):
        code[str(path)] = sha(path)
    plan = dict(original, frozen_utc=now(), model=f'bert_v12_airgen_step{state["step"]}',
        step=state['step'], model_sha256=receipt['files']['model.safetensors'],
        checkpoint=str(run / 'checkpoint'), checkpoint_source=str(checkpoint),
        paper_method=f'bert_v12_airgen_step{state["step"]}',
        selection='Whole-suite benchmark-development checkpoint selection; frozen protocol',
        selection_scope='benchmark_development', selection_used_final_test=True,
        selection_protocol=PROTOCOL, selection_protocol_sha256=PROTOCOL_SHA256,
        code_sha256=code, source_script=str(DRIVER), source_script_sha256=sha(DRIVER),
        training_source_audit_sha256=sha(run / 'training_source_audit.json'))
    plan.pop('original_plan_sha256', None)
    write(run / 'plan.json', plan)
    summarize(run)


def summarize(run):
    summary, plan = shared.report(run), read(run / 'plan.json')
    done = [task for task in TASKS if summary['tasks'][task]['status'] == 'success']
    write(run / 'verification.json', dict(status='passed', updated_utc=now(),
        completed_tasks=done, checks={task: read(run / task / 'verification.json') for task in done},
        all_tasks_complete=len(done) == len(TASKS), model_sha256=plan['model_sha256']))
    (run / 'README.md').write_text(f'# V12 step{plan["step"]} 表征选点候选\n\n'
        f'独立验收 {len(done)}/11。使用现有 benchmark 开发选点，不能作独立盲测。\n\n'
        '| 任务 | 状态 |\n|---|---|\n' + ''.join(
            f'| {task} | {summary["tasks"][task]["status"]} |\n' for task in TASKS))


def event(run, message):
    with (run / 'events.jsonl').open('a') as stream:
        import json
        stream.write(json.dumps(dict(utc=now(), message=message), ensure_ascii=False) + '\n')


def qualification(run, device):
    """Fresh actual-model checks; completed tasks never reuse extracted features."""
    shared.verify(run)
    result = shared.check(run / 'checkpoint', device)
    model, identity = shared.load(run / 'checkpoint', device)
    import pandas as pd
    from scripts.downstream import extract_tcr_paper_features as extractor
    from downstream.grammar.tcr_features import TCRRepresentationProtocol
    backbone = shared.V12Backbone(model, identity, batch_size=4)
    protocols = {name: TCRRepresentationProtocol(input_mode=name) for name in ('cdr3b', 'cdr3ab')}
    result['paper_checks'] = {name: extractor.check_ours(backbone, protocols,
        pd.read_csv(run / 'paper/data' / name / 'inputs.csv').fillna(''))
        for name in ('sceptr', 'tcrvalid')}
    result.update(checked_utc=now(), plan_sha256=sha(run / 'plan.json'),
                  feature_policy='isolated candidate; no reuse of another checkpoint features')
    write(run / f'{device}_adapter_checks.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--template', type=Path)
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if any(path is not None and not path.is_absolute() for path in
           (args.run, args.checkpoint, args.template)):
        raise ValueError('Use absolute paths')
    shared.__file__ = str(DRIVER)
    shared.summarize, shared.sync_documents = summarize, event
    shared.qualification = qualification
    if args.prepare:
        if args.checkpoint is None or args.template is None:
            parser.error('--prepare requires --checkpoint and --template')
        prepare(args.run, args.checkpoint, args.template)
    elif args.check:
        qualification(args.run, args.device)
    elif args.task:
        shared.worker(args.run, args.task)
    else:
        shared.sequential(args.run)


if __name__ == '__main__':
    main()
