"""Validate a frozen V12 entrypoint and online W&B access before torchrun.

Activate pllm; use the generated zone-5 proxy shell. --check-network-only
performs SDK/identity/project checks without creating a run or starting GPUs.
Other arguments are forwarded to the unchanged, hash-bound training shell.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def checked_manifest(path):
    manifest = json.loads(path.read_text())
    for name, expected in manifest['files'].items():
        file = Path(name)
        if not file.is_absolute() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError('Online recovery dependency changed: '+name)
    plan = json.loads(Path(manifest['plan']).read_text())
    if plan.get('model_version') != 'V12' or not plan.get('wandb_runtime_preflight'):
        raise ValueError('Expected a V12 plan with compatible SDK runtime preflight')
    return manifest, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--check-network-only', action='store_true')
    args, forwarded = parser.parse_known_args()
    manifest, plan = checked_manifest(args.manifest)
    sys.path.insert(0, plan['source_root'])
    sys.path.insert(0, plan['wandb_vendor'])
    from scripts.research.launch_bert_unbinding_v8 import checked_plan
    from scripts.research.diffusion_wandb_preflight import verify_wandb_runtime
    from scripts.research.recover_bert_v10_wandb import online_preflight
    checked_plan(Path(manifest['plan']).parent)
    verify_wandb_runtime(plan)
    node = os.environ.get('MLP_ROLE_INDEX', 'local')
    if node not in ('local', '0', '1'):
        raise ValueError('Expected two worker ranks')
    output = Path(manifest['network_evidence'])/('node'+node)
    output.mkdir(parents=True, exist_ok=True)
    receipt = online_preflight(plan, output)
    print(json.dumps(dict(wandb_online_preflight=receipt, node=node)), flush=True)
    os.environ.pop('WANDB_API_KEY', None)
    if not args.check_network_only:
        os.execv('/bin/bash', ['bash', manifest['entrypoint'], *forwarded])


if __name__ == '__main__':
    main()
