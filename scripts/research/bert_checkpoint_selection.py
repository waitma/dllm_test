"""Loss-ranked retention for opt-in BERT runs; activate pllm and run its tests.

USE_TF=0 python -B -m pytest /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_bert_checkpoint_selection.py -q
Only rank zero publishes indices after the distributed saver commits a complete
checkpoint. Legacy runs without checkpoint_selection keep their existing policy.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from scripts.research.bert_mlm_data import sha, write_json

LOSS_TOP3 = dict(metric='valid/loss', mode='min', save_top_k=3, keep_latest=2)


def checkpoint_policy(provenance):
    policy = provenance.get('checkpoint_selection')
    if policy is None:
        return None
    if (not isinstance(policy, dict) or set(policy) != set(LOSS_TOP3)
            or policy['metric'] != 'valid/loss' or policy['mode'] != 'min'
            or any(type(policy[key]) is not int or policy[key] < 1
                   for key in ('save_top_k', 'keep_latest'))):
        raise ValueError('Invalid validation-loss checkpoint selection policy')
    return deepcopy(policy)


def initialize_selection(state, policy):
    """Use JSON-safe empty values before the first fixed-noise validation."""
    if policy is not None:
        state.update(checkpoint_selection=deepcopy(policy), best_metric=policy['metric'],
                     best_mode=policy['mode'], best_score=None, best_loss=None,
                     best_step=0, best_checkpoints=[], probe_best_auroc=-1., probe_best_step=0)


def ranked_losses(state, policy):
    if state.get('checkpoint_selection') != policy:
        raise ValueError('Checkpoint state and selection policy differ')
    entries = state.get('best_checkpoints')
    if not isinstance(entries, list) or len(entries) > policy['save_top_k']:
        raise ValueError('Invalid best-checkpoint ranking')
    seen = set()
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != {'step', 'loss'}
                or type(entry['step']) is not int or not 0 <= entry['step'] <= state['step']
                or entry['step'] in seen or type(entry['loss']) not in (int, float)
                or not math.isfinite(entry['loss']) or entry['loss'] < 0):
            raise ValueError('Invalid or duplicate validation-loss checkpoint')
        seen.add(entry['step'])
    if entries != sorted(entries, key=lambda row: (row['loss'], row['step'])):
        raise ValueError('Best checkpoints must be ordered by loss, then step')
    if entries and any(state.get(key) != value for key, value in dict(
            best_step=entries[0]['step'], best_score=entries[0]['loss'],
            best_loss=entries[0]['loss'], best_metric='valid/loss', best_mode='min').items()):
        raise ValueError('Best pointer disagrees with the validation-loss ranking')
    return deepcopy(entries)


def record_validation_loss(state, loss, policy):
    """Record only freshly evaluated steps; equal losses prefer the earlier step."""
    if policy is None:
        return
    if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
        raise ValueError('Validation loss must be finite and nonnegative')
    entries = ranked_losses(state, policy)
    entries = [row for row in entries if row['step'] != state['step']]
    entries.append(dict(step=state['step'], loss=float(loss)))
    entries = sorted(entries, key=lambda row: (row['loss'], row['step']))[:policy['save_top_k']]
    state.update(best_checkpoints=entries, best_step=entries[0]['step'],
                 best_score=entries[0]['loss'], best_loss=entries[0]['loss'],
                 validation_loss=float(loss), validation_step=state['step'])


def publish_loss_ranking(output, state, provenance):
    """Validate all references before publishing indices or authorizing pruning.

    Return deletion paths; the caller updates latest.json before deleting them.
    Complete optimizer/scheduler/rank RNG files stay with every retained model.
    """
    policy = checkpoint_policy(provenance)
    entries = ranked_losses(state, policy)
    output = Path(output)
    complete = []
    for path in output.glob('checkpoint-*'):
        suffix = path.name.removeprefix('checkpoint-')
        receipt = path / 'checkpoint_receipt.json'
        if not suffix.isdecimal() or not receipt.is_file():
            continue
        metadata = json.loads(receipt.read_text())
        if (metadata.get('status') == 'complete' and metadata.get('step') == int(suffix)
                and not path.is_symlink()
                and json.loads((path / 'run_provenance.json').read_text()) == provenance):
            complete.append(path)
    complete.sort(key=lambda path: int(path.name.removeprefix('checkpoint-')))
    keep = set(complete[-policy['keep_latest']:])
    published = []
    for rank, entry in enumerate(entries, 1):
        path = output / f'checkpoint-{entry["step"]}'
        if path not in complete or path.is_symlink():
            raise ValueError('Ranked checkpoint is missing or incomplete: ' + str(path))
        receipt = json.loads((path / 'checkpoint_receipt.json').read_text())
        world = receipt.get('world_size', 0)
        required = {'model.safetensors', 'optimizer.pt', 'scheduler.pt', 'state.json', 'run_provenance.json'}
        required.update(f'rng_rank{r}.pt' for r in range(world))
        if (world < 1 or len(receipt.get('rank_parameter_sha256', [])) != world
                or len(set(receipt['rank_parameter_sha256'])) != 1
                or not required <= set(receipt['files'])
                or not all((path / name).is_file() for name in required)
                or sha(path / 'state.json') != receipt['files']['state.json']
                or sha(path / 'run_provenance.json') != receipt['files']['run_provenance.json']
                or json.loads((path / 'run_provenance.json').read_text()) != provenance):
            raise ValueError('Ranked checkpoint is not a complete same-run training snapshot')
        saved_state = json.loads((path / 'state.json').read_text())
        if (saved_state['step'] != entry['step'] or saved_state.get('validation_step') != entry['step']
                or saved_state.get('validation_loss') != entry['loss']):
            raise ValueError('Ranked loss is not bound to that checkpoint validation')
        keep.add(path)
        published.append(dict(rank=rank, step=entry['step'], loss=entry['loss'], checkpoint=str(path),
            checkpoint_receipt_sha256=sha(path / 'checkpoint_receipt.json'),
            model_sha256=receipt['files']['model.safetensors']))
    pinned = state.get('cdr_checkpoint_steps', [])
    if any(type(step) is not int or not 0 <= step <= state['step'] for step in pinned):
        raise ValueError('Invalid downstream checkpoint retention step')
    keep.update(output / f'checkpoint-{step}' for step in pinned)
    from scripts.research.bert_representation_monitor import pinned_steps
    keep.update(output / f'checkpoint-{step}' for step in pinned_steps(output, provenance))
    deletions = [path for path in complete if path not in keep]
    for path in deletions:
        if path.is_symlink() or json.loads((path / 'run_provenance.json').read_text()) != provenance:
            raise ValueError('Refusing to prune a checkpoint from another run')
    write_json(output / 'best_checkpoints.json', dict(status='complete', **policy,
        updated_step=state['step'], checkpoints=published))
    if published:
        write_json(output / 'best.json', dict(metric=policy['metric'], mode=policy['mode'], **published[0]))
    return deletions
