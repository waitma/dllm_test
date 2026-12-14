"""Consume V12 whole-suite requests, or observe already running evaluations.

Activate pllm; run with protenix_abtcr/bin/python -B THIS_FILE --help.
--training-output ABS needs one separately allocated GPU and never starts training.
--selection-dir ABS --observe-run ABS [--observe-run ABS] uses only CPU and
ingests full verified runs. --watch polls every 30 seconds; STOP ends the loop.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream.representation_selection import (
    PROTOCOL, PROTOCOL_SHA256, read, write, sha, digest, score_run, ranked)
from scripts.research.bert_representation_monitor import (
    EVALUATOR_FILES, monitor_policy, registry_lock, check_job, check_snapshot, publish_result, stamp)

DRIVER = ROOT / 'scripts/downstream/run_v12_representation_candidate.py'


def observe(directory, runs):
    """Never launch evaluations or mutate their original plans/receipts."""
    results, states = [], {}
    for run in runs:
        cache = directory / 'scores' / (digest(str(run))[:16] + '.json')
        if not (run / 'FINAL_VERIFIED.json').exists():
            summary = read(run / 'summary.json') if (run / 'summary.json').exists() else {}
            states[str(run)] = dict(status='waiting', counts=summary.get('counts', {}))
            continue
        if cache.exists():
            result = read(cache)
            if (result['evidence_sha256']['FINAL_VERIFIED.json'] != sha(run / 'FINAL_VERIFIED.json')
                    or result['evidence_sha256']['plan.json'] != sha(run / 'plan.json')
                    or result['protocol_sha256'] != PROTOCOL_SHA256):
                raise ValueError('Observed run or selection protocol changed')
        else:
            result = score_run(run)
            write(cache, result)
        results.append(result)
        states[str(run)] = dict(status='complete', step=result['step'], overall_score=result['overall_score'])
    winners = ranked(results)
    metadata = dict(status='complete' if len(results) == len(runs) else 'waiting', updated_utc=stamp(),
        metric='representation/overall', mode='max', protocol_sha256=PROTOCOL_SHA256,
        selection_scope='benchmark_development', selection_used_final_test=True)
    rows = [dict(rank=index, **{key: result[key] for key in
        ('step', 'checkpoint', 'model_sha256', 'overall_score', 'task_scores', 'evaluation_run')})
        for index, result in enumerate(winners, 1)]
    write(directory / 'best_representation_checkpoints.json', dict(**metadata, checkpoints=rows))
    if rows:
        write(directory / 'best_representation.json', dict(**metadata, **rows[0]))
    write(directory / 'status.json', dict(**metadata, runs=states))
    (directory / 'README.md').write_text('# V12 全任务表征选点（探索）\n\n'
        '现有 benchmark 已参与选点，结果不能作为独立盲测。只有 11/11 全部验收后进入排名。\n\n'
        '| step | 综合分 |\n|---:|---:|\n' + ''.join(
        f'| {row["step"]} | {row["overall_score"]:.6f} |\n' for row in rows))
    return len(results) == len(runs)


def retry(output, policy, step):
    with registry_lock(output) as directory:
        request = directory / f'requests/step{step}.json'
        job = read(request)
        if job['status'] not in ('failed', 'running'):
            raise ValueError('Retry requires a failed/interrupted request')
        checkpoint = check_job(output, job, policy)
        check_snapshot(checkpoint, job)
        run = Path(job['evaluation_run'])
        if run.exists():
            # A surviving child still owns this lock after its parent dies.
            with (run / 'driver.lock').open('a') as stream:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not (run / 'FINAL_VERIFIED.json').exists():
                    suffix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                    run.rename(run.with_name(run.name + '.failed.' + suffix))
        write(request, dict(job, status='pending', retry_utc=stamp()))


def consume_one(output):
    provenance = read(output / 'run_provenance.json')
    policy = monitor_policy(provenance)
    if policy is None:
        raise ValueError('Training run has no representation monitor policy')
    for path, expected in policy['evaluator_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Frozen representation evaluator changed: ' + path)
    template = Path(policy['template_run'])
    if (sha(template / 'plan.json') != policy['template_plan_sha256']
            or sha(template / 'FINAL_VERIFIED.json') != policy['template_verification_sha256']):
        raise ValueError('Frozen evaluation template changed')
    with registry_lock(output) as directory:
        jobs = [(path, read(path)) for path in (directory / 'requests').glob('*.json')]
        interrupted = [job for _, job in jobs if job['status'] in ('failed', 'running')]
        if interrupted:
            raise RuntimeError('Failed/interrupted evaluation remains pinned; inspect then use --retry-step')
        pending = sorted(((path, job) for path, job in jobs if job['status'] == 'pending'),
                         key=lambda pair: pair[1]['step'])
        if not pending:
            return False
        request, job = pending[0]
        checkpoint = check_job(output, job, policy)
        check_snapshot(checkpoint, job)
        if job['provenance_sha256'] != digest(provenance):
            raise ValueError('Request does not belong to the training run')
        job = dict(job, status='running', started_utc=stamp(), monitor_pid=os.getpid())
        write(request, job)
    run = Path(job['evaluation_run'])
    try:
        if not run.exists():
            subprocess.run([sys.executable, '-B', '-u', str(DRIVER), '--run', str(run),
                '--prepare', '--checkpoint', str(checkpoint), '--template', str(template)], check=True)
        plan = read(run / 'plan.json')
        if (plan['step'] != job['step'] or plan['model_sha256'] != job['model_sha256']
                or plan['selection_protocol_sha256'] != PROTOCOL_SHA256):
            raise ValueError('Candidate evaluation plan differs from its request')
        if not (run / 'FINAL_VERIFIED.json').exists():
            with (run / 'entrypoint.log').open('a') as stream:
                subprocess.run([sys.executable, '-B', '-u', str(DRIVER), '--run', str(run)],
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
        result = score_run(run)
        publish_result(output, job, result)
    except BaseException:
        with registry_lock(output):
            write(request, dict(job, status='failed', failed_utc=stamp(), traceback=traceback.format_exc()))
        raise
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-output', type=Path)
    parser.add_argument('--selection-dir', type=Path)
    parser.add_argument('--observe-run', type=Path, action='append', default=[])
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--retry-step', type=int)
    args = parser.parse_args()
    if bool(args.training_output) == bool(args.selection_dir) or bool(args.observe_run) != bool(args.selection_dir):
        parser.error('Choose --training-output, or --selection-dir with --observe-run')
    paths = [path for path in (args.training_output, args.selection_dir, *args.observe_run) if path]
    if any(not path.is_absolute() for path in paths):
        parser.error('Use absolute paths')
    if args.training_output and not (args.training_output / 'run_provenance.json').exists():
        if not args.watch:
            raise FileNotFoundError('Training provenance has not been created yet')
        print('Waiting for training provenance; training output remains uncreated by this monitor.', flush=True)
        while not (args.training_output / 'run_provenance.json').exists():
            time.sleep(30)
    directory = args.selection_dir or args.training_output / 'representation_monitor'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'worker.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = dict(protocol_sha256=PROTOCOL_SHA256,
            evaluator_sha256={str(ROOT / name): sha(ROOT / name) for name in EVALUATOR_FILES},
            observe_runs=list(map(str, args.observe_run)), training_output=str(args.training_output))
        manifest = directory / 'monitor_binding.json'
        if manifest.exists() and read(manifest) != binding:
            raise ValueError('Monitor inputs/code changed; use a new selection directory')
        write(manifest, binding)
        write(directory / 'scoring_protocol.json', dict(protocol=PROTOCOL, protocol_sha256=PROTOCOL_SHA256))
        if args.retry_step is not None:
            if not args.training_output:
                parser.error('--retry-step requires --training-output')
            retry(args.training_output, monitor_policy(read(args.training_output / 'run_provenance.json')),
                  args.retry_step)
        while not (directory / 'STOP').exists():
            if args.selection_dir:
                if observe(directory, args.observe_run):
                    break
            elif (args.training_output / 'run_provenance.json').exists():
                did_work = consume_one(args.training_output)
                write(directory / 'heartbeat.json', dict(updated_utc=stamp(), status='waiting',
                                                         last_iteration_completed_candidate=did_work))
                if did_work:
                    continue
                if (args.training_output / 'COMPLETE.json').exists():
                    break
            if not args.watch:
                break
            time.sleep(30)


if __name__ == '__main__':
    main()
