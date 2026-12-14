"""Queue complete training checkpoints and protect whole-suite representation winners.

Activate pllm; run scripts/downstream/run_v12_representation_monitor.py --help.
The trainer enqueues snapshots; one separately allocated evaluation GPU consumes
them. Publication precedes release of a pending checkpoint's retention pin.
"""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
from pathlib import Path

from scripts.downstream.representation_selection import (
    TASKS, PROTOCOL_SHA256, digest, read, write, sha, ranked)

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
EVALUATOR_FILES = ('scripts/downstream/representation_selection.py',
    'scripts/downstream/run_v12_representation_candidate.py',
    'scripts/downstream/run_v12_representation_monitor.py',
    'scripts/research/bert_representation_monitor.py')


def make_policy(template, every_steps=20000):
    template = Path(template)
    return dict(schema='bert.representation.monitor.v1', every_steps=every_steps,
        include_final=True, save_top_k=3, tasks=list(TASKS),
        selection_scope='benchmark_development', selection_used_final_test=True,
        protocol_sha256=PROTOCOL_SHA256, template_run=str(template),
        evaluator_sha256={str(ROOT / name): sha(ROOT / name) for name in EVALUATOR_FILES},
        template_plan_sha256=sha(template / 'plan.json'),
        template_verification_sha256=sha(template / 'FINAL_VERIFIED.json'))


def monitor_policy(provenance):
    value = provenance.get('representation_monitor')
    if value is None:
        return None
    keys = {'schema', 'every_steps', 'include_final', 'save_top_k', 'tasks',
            'selection_scope', 'selection_used_final_test', 'protocol_sha256',
            'template_run', 'template_plan_sha256', 'template_verification_sha256', 'evaluator_sha256'}
    if (not isinstance(value, dict) or set(value) != keys
            or value['schema'] != 'bert.representation.monitor.v1'
            or type(value['every_steps']) is not int or value['every_steps'] < 1
            or value['include_final'] is not True or type(value['save_top_k']) is not int
            or value['save_top_k'] != 3 or value['tasks'] != list(TASKS)
            or value['selection_scope'] != 'benchmark_development'
            or value['selection_used_final_test'] is not True
            or value['protocol_sha256'] != PROTOCOL_SHA256
            or not Path(value['template_run']).is_absolute()
            or set(value['evaluator_sha256']) != {str(ROOT / name) for name in EVALUATOR_FILES}
            or not provenance.get('checkpoint_selection')):
        raise ValueError('Invalid whole-suite representation monitor policy')
    settings = provenance['training']
    if value['every_steps'] % settings['eval_every']:
        raise ValueError('Representation interval must align with validation/checkpoint saves')
    return deepcopy(value)


def stamp():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def registry_lock(output):
    directory = Path(output) / 'representation_monitor'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'selection.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield directory


def check_job(output, job, policy):
    checkpoint = Path(output) / f'checkpoint-{job["step"]}'
    if (job['policy_sha256'] != digest(policy) or job['checkpoint'] != str(checkpoint)
            or job['status'] not in ('pending', 'running', 'failed', 'complete')
            or type(job['step']) is not int or job['step'] < 1):
        raise ValueError('Foreign or malformed representation request')
    return checkpoint


def check_snapshot(checkpoint, job):
    receipt = read(checkpoint / 'checkpoint_receipt.json')
    if (receipt['status'] != 'complete' or receipt['step'] != job['step']
            or receipt['files']['model.safetensors'] != job['model_sha256']
            or sha(checkpoint / 'checkpoint_receipt.json') != job['checkpoint_receipt_sha256']):
        raise ValueError('Pinned representation checkpoint identity changed')


def enqueue_checkpoint(output, state, provenance):
    """Only called by rank zero after the full distributed snapshot has committed."""
    policy = monitor_policy(provenance)
    if policy is None:
        return
    step = state['step']
    if step == 0 or (step % policy['every_steps'] and step != provenance['training']['max_steps']):
        return
    if state.get('validation_step') != step:
        raise ValueError('Representation candidate must have fresh validation')
    output = Path(output)
    checkpoint = output / f'checkpoint-{step}'
    receipt = read(checkpoint / 'checkpoint_receipt.json')
    if read(checkpoint / 'run_provenance.json') != provenance:
        raise ValueError('Representation snapshot belongs to another training run')
    job = dict(step=step, checkpoint=str(checkpoint), status='pending', requested_utc=stamp(),
        model_sha256=receipt['files']['model.safetensors'], policy_sha256=digest(policy),
        provenance_sha256=digest(provenance),
        checkpoint_receipt_sha256=sha(checkpoint / 'checkpoint_receipt.json'),
        evaluation_run=str(output / f'representation_monitor/evaluations/step{step}'))
    check_snapshot(checkpoint, job)
    with registry_lock(output) as directory:
        path = directory / 'policy.json'
        if path.exists() and read(path) != policy:
            raise ValueError('Representation queue policy changed')
        write(path, policy)
        request = directory / f'requests/step{step}.json'
        if request.exists():
            raise FileExistsError('Representation request already exists: ' + str(request))
        write(request, job)


def pinned_steps(output, provenance):
    """Read authoritative queue pins at pruning time, never stale checkpoint state.

    Workers can only promote an already pinned request. Reading just before a
    worker finishes can retain extra snapshots for one save, but cannot delete
    a new winner. Failed requests remain pinned for explicit diagnosis/retry.
    """
    policy = monitor_policy(provenance)
    if policy is None:
        return set()
    with registry_lock(output) as directory:
        if (directory / 'policy.json').exists() and read(directory / 'policy.json') != policy:
            raise ValueError('Representation queue policy differs from training')
        pins = set()
        for path in (directory / 'requests').glob('*.json'):
            job = read(path)
            checkpoint = check_job(output, job, policy)
            if job['provenance_sha256'] != digest(provenance):
                raise ValueError('Representation request provenance changed')
            if job['status'] != 'complete':
                check_snapshot(checkpoint, job)
                pins.add(job['step'])
        index = Path(output) / 'best_representation_checkpoints.json'
        if index.exists():
            data = read(index)
            if data['policy_sha256'] != digest(policy):
                raise ValueError('Representation ranking policy differs from training')
            for row in data['checkpoints']:
                job = read(directory / f'requests/step{row["step"]}.json')
                checkpoint = check_job(output, job, policy)
                check_snapshot(checkpoint, job)
                if (row['model_sha256'] != job['model_sha256']
                        or sha(row['score_file']) != row['score_sha256']):
                    raise ValueError('Representation winner evidence changed')
                pins.add(job['step'])
        return pins


def publish_result(output, job, result):
    """Publish the Top 3 before releasing this candidate's queue pin."""
    output = Path(output)
    with registry_lock(output) as directory:
        policy = read(directory / 'policy.json')
        request = directory / f'requests/step{job["step"]}.json'
        current = read(request)
        if current != job or current['status'] not in ('running', 'pending'):
            raise ValueError('Representation request changed during evaluation')
        checkpoint = check_job(output, job, policy)
        check_snapshot(checkpoint, job)
        if any(result[key] != job[key] for key in
               ('step', 'checkpoint', 'model_sha256', 'checkpoint_receipt_sha256', 'evaluation_run')):
            raise ValueError('Representation result belongs to another candidate')
        # Audit the new result, and enforce a common protocol against all history.
        history = []
        for path in (directory / 'scores').glob('step*.json'):
            old_result = read(path)
            old_job = read(directory / f'requests/step{old_result["step"]}.json')
            # A crash after ranking publication can leave the just-finished job
            # running. Its immutable result is accepted again only byte-for-byte.
            if old_result['step'] == job['step'] and old_result == result:
                continue
            if (old_job['status'] != 'complete' or sha(path) != old_job['score_sha256']
                    or old_result['model_sha256'] != old_job['model_sha256']):
                raise ValueError('Representation history evidence changed')
            history.append(old_result)
        winners = ranked([*history, result], policy['save_top_k'])
        score_path = directory / f'scores/step{job["step"]}.json'
        write(score_path, result)
        published = []
        for rank, winner in enumerate(winners, 1):
            path = directory / f'scores/step{winner["step"]}.json'
            check_snapshot(Path(winner['checkpoint']), winner)
            published.append(dict(rank=rank, **{key: winner[key] for key in
                ('step', 'checkpoint', 'model_sha256', 'checkpoint_receipt_sha256',
                 'overall_score', 'task_scores', 'evaluation_run')},
                score_file=str(path), score_sha256=sha(path)))
        metadata = dict(status='complete', updated_utc=stamp(), metric='representation/overall',
            mode='max', policy_sha256=digest(policy), protocol_sha256=PROTOCOL_SHA256,
            selection_scope='benchmark_development', selection_used_final_test=True)
        write(output / 'best_representation_checkpoints.json', dict(**metadata, checkpoints=published))
        write(output / 'best_representation.json', dict(**metadata, **published[0]))
        write(request, dict(job, status='complete', completed_utc=stamp(),
                            overall_score=result['overall_score'], score_sha256=sha(score_path)))
