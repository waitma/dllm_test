"""Bounded W&B startup for new BERT training; run test_bert_wandb_resume.py.

Existing frozen runs keep their original adapter. Credentials are never printed.
"""
from pathlib import Path
import json

from scripts.research.bert_wandb_resume import configure, identity, retry, settings


def start_training(plan, provenance, output, resume):
    spec = plan['wandb']
    output = Path(output)
    key = configure(spec, output)
    import wandb
    origin = plan.get('resume_origin')
    # A topology continuation has a separate immutable log identity. Model and
    # optimizer restoration has already succeeded before this adapter is called.
    branch = bool(resume and origin and origin['wandb_run_id'] != spec['run_id'])
    mode = 'allow' if branch else ('must' if resume else 'never')
    def connect():
        _, username = identity(wandb, spec, key)
        run = wandb.init(entity=spec['entity'], project=spec['project'], id=spec['run_id'],
            name=spec['name'], resume=mode, dir=str(output),
            config={'model':plan['model'],'training':plan['training'],'recipe':provenance['recipe'],
                'data_index_sha256':plan['data_index_sha256'],
                'evaluation_script':str(Path(plan['source_root']) / 'scripts/research/bert_mlm_eval.py'),
                **({'resume_origin': origin} if branch else {})},
            settings=settings(wandb))
        if (run.id,run.entity,run.project) != (spec['run_id'],spec['entity'],spec['project']):
            run.finish(exit_code=1)
            raise ValueError('W&B destination differs from frozen plan')
        (output / 'wandb_run.json').write_text(json.dumps(dict(url=run.url,id=run.id,
            entity=run.entity,project=run.project,username=username,sdk_version=wandb.__version__),indent=2)+'\n')
        return run
    return retry(wandb, connect, 'training_init')
