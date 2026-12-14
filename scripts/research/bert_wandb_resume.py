"""W&B startup adapter for BERT resume; use resume.sh [--verify-only]."""
import json
import os
from pathlib import Path
import time


ATTEMPTS = 3
API_TIMEOUT = 120
INIT_TIMEOUT = 180


def configure(spec, output):
    """Configure logging before importing W&B in a new worker process."""
    key = Path(spec['credential_file']).read_text().strip()
    if not key:
        raise ValueError('Empty W&B credential file')
    os.environ.update(WANDB_API_KEY=key, WANDB_PROJECT=spec['project'],
                      WANDB_ENTITY=spec['entity'], WANDB_MODE='online',
                      WANDB_DIR=str(output), WANDB_BASE_URL='https://api.wandb.ai',
                      WANDB_HTTP_TIMEOUT=str(API_TIMEOUT),
                      WANDB_INIT_TIMEOUT=str(INIT_TIMEOUT))
    # A cloud launcher may carry a service token from a different process.
    os.environ.pop('WANDB_SERVICE', None)
    os.environ.pop('WANDB_RUN_ID', None)
    return key


def settings(wandb):
    return wandb.Settings(init_timeout=INIT_TIMEOUT, login_timeout=API_TIMEOUT,
                          x_service_wait=60, x_graphql_timeout_seconds=60,
                          x_graphql_retry_max=3, save_code=False, disable_git=True)


def retry(wandb, operation, stage):
    """Restart only this process's SDK service after transient startup failures."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return operation()
        except Exception as error:
            detail = str(error).lower()
            transient = isinstance(error, (TimeoutError, ConnectionError)) or any(
                token in detail for token in ('timeout', 'timed out', 'did not respond',
                                             'service process is busy', 'connection reset',
                                             'connection refused', 'temporarily unavailable',
                                             'network error', '502', '503', '504'))
            if not transient or attempt == ATTEMPTS:
                raise
            # Do not print exception text: SDK errors may contain credentials.
            print(json.dumps(dict(wandb_startup='retry', stage=stage,
                                  attempt=attempt, error_type=type(error).__name__)), flush=True)
            wandb.teardown()
            os.environ.pop('WANDB_SERVICE', None)
            time.sleep(2 ** attempt)


def identity(wandb, spec, key):
    wandb.setup(settings=settings(wandb))
    api = wandb.Api(api_key=key, timeout=API_TIMEOUT)
    viewer = api.viewer
    username = viewer.get('username') if isinstance(viewer, dict) else viewer.username
    if username != spec['username']:
        raise ValueError('W&B credential identity differs from the selected account')
    return api, username


def verify(spec, output):
    """Read-only online authentication and existing-run check before torchrun."""
    key = configure(spec, output)
    import wandb
    def check():
        api, username = identity(wandb, spec, key)
        run = api.run('/'.join((spec['entity'], spec['project'], spec['run_id'])))
        if (run.id, run.entity, run.project) != (spec['run_id'], spec['entity'], spec['project']):
            raise ValueError('W&B resume destination differs from the frozen run')
        return dict(status='passed', username=username, run_id=run.id,
                    entity=run.entity, project=run.project, sdk_version=wandb.__version__)
    try:
        return retry(wandb, check, 'online_preflight')
    finally:
        wandb.teardown()


def start(plan, provenance, output, resume):
    """Resume the frozen W&B run with bounded online startup retries."""
    if not resume:
        raise ValueError('This logging adapter requires a resume checkpoint')
    output = Path(output)
    spec = plan['wandb']
    key = configure(spec, output)
    import wandb
    def connect():
        _, username = identity(wandb, spec, key)
        run = wandb.init(entity=spec['entity'], project=spec['project'], id=spec['run_id'],
                         name=spec['name'], resume='must', dir=str(output),
                         config={'model': plan['model'], 'training': plan['training'],
                                 'recipe': provenance['recipe'],
                                 'data_index_sha256': plan['data_index_sha256'],
                                 'evaluation_script': str(Path(plan['source_root']) /
                                                          'scripts/research/bert_mlm_eval.py')},
                         settings=settings(wandb))
        if (run.id, run.entity, run.project) != (spec['run_id'], spec['entity'], spec['project']):
            run.finish(exit_code=1)
            raise ValueError('W&B initialized a different run')
        receipt = dict(url=run.url, id=run.id, entity=run.entity, project=run.project,
                       username=username, sdk_version=wandb.__version__)
        (output / 'wandb_run.json').write_text(json.dumps(receipt, indent=2) + '\n')
        return run
    return retry(wandb, connect, 'resume_init')
