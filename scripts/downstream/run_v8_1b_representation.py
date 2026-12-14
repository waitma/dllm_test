"""Evaluate the imported V8 1B step88000 snapshot on the eleven existing tasks.

Activate pllm. Use protenix_abtcr/bin/python -B THIS_FILE --run ABS --prepare,
then bash ABS/entrypoint.sh --cpu-check. Submit the prepared four-GPU eval YAML.
The inherited task code retains its splits, seeds, head budgets and scorers.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v9_representation_suite as suite
from downstream import v8_1b_eval as adapter

SOURCE = ROOT / 'output/bert_v8_1b_mb16_300k_20261028/train/checkpoint-88000'
TEMPLATE = ROOT / 'output/downstream_generation/bert_v9_step220000_repr_4gpu_20261031'
STEP = 88000
LABEL = 'BERT V8 R2 1B step88000'
suite.load, suite.V9Backbone, suite.check = adapter.load, adapter.BertBackbone, adapter.check
read, write, sha, now = suite.read, suite.write, suite.sha, suite.now


def prepare(run):
    if run.exists():
        raise FileExistsError('Use a new output directory for a new frozen plan')
    template = read(TEMPLATE / 'plan.json')
    for section in ('code_sha256', 'data_sha256'):
        for path, digest in template[section].items():
            if sha(path) != digest:
                raise ValueError('Reference evaluation asset changed: ' + path)
    receipt = read(SOURCE / 'checkpoint_receipt.json')
    if receipt['status'] != 'complete' or receipt['step'] != STEP:
        raise ValueError('Expected the complete imported step88000 checkpoint')
    checkpoint = run / 'checkpoint'
    checkpoint.mkdir(parents=True)
    for name in (*suite.INFERENCE_FILES, 'checkpoint_receipt.json'):
        shutil.copy2(SOURCE / name, checkpoint / name)
        if name in suite.INFERENCE_FILES and sha(checkpoint / name) != receipt['files'][name]:
            raise ValueError('Changed inference file: ' + name)
    (run / 'paper').mkdir()
    (run / 'paper/data').symlink_to(TEMPLATE / 'paper/data', target_is_directory=True)
    shutil.copy2(Path(__file__), run / 'driver.py')
    entrypoint = (TEMPLATE / 'entrypoint.sh').read_text().replace(str(TEMPLATE), str(run))
    entrypoint = entrypoint.replace('v9_eval_', 'v8_1b_eval_')
    (run / 'entrypoint.sh').write_text(entrypoint)
    (run / 'entrypoint.sh').chmod(0o755)
    code = dict(template['code_sha256'])
    for path in (Path(__file__).resolve(), Path(adapter.__file__), run / 'driver.py',
                 run / 'entrypoint.sh',
                 ROOT / 'scripts/downstream/report_v8_1b_representation.py',
                 ROOT / 'scripts/downstream/report_v10_representation_local.py',
                 ROOT / 'scripts/downstream/report_bert_v8_v9_final_local.py',
                 ROOT / 'scripts/downstream/verify_tcr_paper_results.py'):
        code[str(path)] = sha(path)
    plan = dict(frozen_utc=now(), model=LABEL, step=STEP,
        model_sha256=receipt['files']['model.safetensors'], checkpoint=str(checkpoint),
        checkpoint_source=str(SOURCE), tasks=template['tasks'], gpu_workers=4,
        generation_enabled=False, paper_method='bert_v8_1b_step88000',
        execution='one four-GPU eval node; one independent task process per GPU; frozen backbone',
        selection='Imported latest complete snapshot88000 fixed at user request before downstream scores',
        protocol_notes=[
            'Existing task splits, head budgets, seeds and final-layer readouts retained.',
            'VFamilyModel and VFamilyCollator bound to the imported immutable training source.',
            'Relation labels masked; no corruption; synthetic scaffold excluded from pooling.',
            'TCR-VALID all 102 original splits; SCEPTR all 6950 shared episodes.',
            'GDP reference CV, m396 local Fv adaptation, AB-Ag local Ridge retain existing limitations.',
            'V8 historical pretraining data; no V9 cleanup or pretraining isolation claim.',
            '1B step88000 versus 75M step300000 is an unequal training-stage comparison.',
            'Representation tasks only; no CDR, pairing or TCR generation.'],
        code_sha256=code, data_sha256=template['data_sha256'])
    write(run / 'plan.json', plan)
    suite.assets(run)
    suite.report(run)
    print('PREPARED', run, flush=True)


def main():
    if '--prepare' in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--run', type=Path, required=True)
        parser.add_argument('--prepare', action='store_true')
        args = parser.parse_args()
        prepare(args.run.resolve())
        return 0
    code = suite.main()
    # Publish only after every original task and saved-prediction check succeeds.
    if code == 0 and not any(flag in sys.argv for flag in (
            '--verify-only', '--cpu-check', '--dry-run', '--gpu-check', '--task')):
        run = Path(sys.argv[sys.argv.index('--run') + 1]).resolve()
        subprocess.run([sys.executable, '-u', '-B',
            str(ROOT / 'scripts/downstream/report_v8_1b_representation.py'),
            '--run', str(run), '--publish', '--require-all'], check=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
