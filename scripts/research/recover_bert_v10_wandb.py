"""Recover V10's failed online W&B startup without changing its frozen model.

Activate pllm; run the generated V10 web_submission/entrypoint.sh. The wrapper
uses the lab HTTPS proxy, checks W&B online before torchrun, and archives failed
startup artifacts. --verify-only checks CPU inputs plus online identity; it
never starts GPUs. No offline fallback, credential replacement or cloud submit.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def online_preflight(plan, output):
    """Use the exact frozen SDK, credential and official endpoint; no run creation."""
    from scripts.research.bert_wandb_resume import configure, identity, retry
    key=configure(plan['wandb'],output)
    import wandb
    def check():
        api,username=identity(wandb,plan['wandb'],key)
        project=api.project(plan['wandb']['project'],entity=plan['wandb']['entity'])
        if project.name!=plan['wandb']['project']:
            raise ValueError('W&B project identity differs')
        return dict(status='passed',checked_utc=datetime.now(timezone.utc).isoformat(),
            username=username,entity=plan['wandb']['entity'],project=project.name,
            base_url='https://api.wandb.ai',sdk_version=wandb.__version__,
            proxy_configured=bool(os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')),
            mode='online',run_created=False)
    try:
        receipt=retry(wandb,check,'v10_online_preflight')
        write(Path(output)/'online_preflight.json',receipt)
        return receipt
    except Exception as error:
        # SDK exception strings may include sensitive request details.
        write(Path(output)/'online_preflight.json',dict(status='failed',
            error_type=type(error).__name__,mode='online',run_created=False))
        raise RuntimeError('W&B online preflight failed before GPU startup; check the lab HTTPS proxy and existing account access. No training state was reset.') from None
    finally:
        wandb.teardown()


def archive_startup(run, destination):
    """Preserve failed startup files; never reset any existing formal train dir."""
    run=Path(run)
    if (run/'train').exists():
        raise ValueError('Formal train directory exists; refuse a fresh restart. Use an audited checkpoint-resume entrypoint instead.')
    existing=[run/name for name in ('profile','smoke') if (run/name).exists()]
    if not existing:return None
    if any(path.is_symlink() or not path.is_dir() for path in existing):
        raise ValueError('Unexpected startup artifact type')
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    receipts={}
    for path in existing:
        for file in path.rglob('*'):
            if file.is_file():receipts[str(file.relative_to(run))]=sha(file)
        path.rename(destination/path.name)
    if (run/'entrypoint.log').is_file():
        shutil.copyfile(run/'entrypoint.log',destination/'entrypoint.log')
    write(destination/'archive.json',dict(reason='Previous V10 startup failed at W&B authentication, before formal training',
        original_files_sha256=receipts,formal_training_started=False))
    return str(destination)


def prepare(run, failed_task_id=None):
    """Install an audited outer wrapper; leave the original frozen bundle intact."""
    run=Path(run).resolve()
    plan=json.loads((run/'bundle/plan.json').read_text())
    if plan.get('architecture')!='airgen_mint_v10':raise ValueError('Expected a V10 run')
    directory=run/'recover_wandb_20261101'
    directory.mkdir(exist_ok=False)
    web=run/'web_submission/entrypoint.sh'
    shutil.copyfile(web,directory/'original_entrypoint.sh')
    old_receipt=run/'web_submission/entrypoint_receipt.json'
    if old_receipt.is_file():shutil.copyfile(old_receipt,directory/'original_entrypoint_receipt.json')
    code=directory/'recovery.py'
    shutil.copyfile(Path(__file__),code)
    proxy=Path('/project_c20250601/251105016/project/.cursor/skills/https-proxy/scripts/with-proxy.sh')
    python=Path('/project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python')
    manifest=directory/'manifest.json'
    shell=directory/'entrypoint.sh'
    quote=lambda p:shlex.quote(str(p))
    shell.write_text(f'''#!/usr/bin/env bash
# W&B online recovery; model/data/objective and frozen training sources unchanged.
set -euo pipefail
source /project_c20250601/251105016/miniforge3/etc/profile.d/conda.sh
conda activate /project_c20250601/251105016/conda/envs/pllm
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OPENSSL_CONF=/project_c20250601/251105016/miniforge3/ssl/openssl.cnf
export SSL_CERT_FILE=/project_c20250601/251105016/miniforge3/ssl/cert.pem
export SSL_CERT_DIR=/project_c20250601/251105016/miniforge3/ssl/certs
export NO_PROXY="localhost,127.0.0.1,::1,.svc,.cluster.local${{NO_PROXY:+,$NO_PROXY}}"
export no_proxy="$NO_PROXY"
exec > >(tee -a {quote(run/'entrypoint.log')}) 2>&1
cd {quote(Path('/project_c20250601/251105016/project/dllm_test'))}
ulimit -s 8192
exec {quote(proxy)} {quote(python)} -I -B -u {quote(code)} --manifest {quote(manifest)} "$@"
''')
    shell.chmod(0o755)
    files=[code,shell,proxy,run/'launch.sh',run/'bundle/direct_launch.json']
    write(manifest,dict(schema='v10.wandb_online_recovery.v1',run=str(run),
        original_plan_sha256=sha(run/'bundle/plan.json'),
        original_entrypoint_sha256=sha(directory/'original_entrypoint.sh'),
        original_task_id=failed_task_id,
        original_failure=('W&B official endpoint direct HTTPS403 during smoke logging initialization'
                          if failed_task_id else None),
        files={str(p):sha(p) for p in files},mode='online',
        network='existing lab HTTPS proxy from project https-proxy skill',
        architecture_data_objective_training_unchanged=True,submitted=False))
    temporary=web.with_suffix('.sh.tmp')
    temporary.write_text(f'''#!/usr/bin/env bash
# Same user command; frozen V10 training bundle is preserved.
set -euo pipefail
printf '%s  %s\\n' {sha(shell)} {quote(shell)} | sha256sum --check --status
printf '%s  %s\\n' {sha(manifest)} {quote(manifest)} | sha256sum --check --status
exec bash {quote(shell)} "$@"
''')
    temporary.chmod(0o755)
    temporary.replace(web)
    write(old_receipt,dict(status='prepared_wandb_online_recovery',entrypoint=str(web),
        entrypoint_sha256=sha(web),recovery_manifest=str(manifest),recovery_manifest_sha256=sha(manifest),
        original_plan_sha256=sha(run/'bundle/plan.json'),submitted=False))
    return directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--check-network-only',action='store_true')
    parser.add_argument('--phase',choices=('all','profile','smoke','train'),default='all')
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text())
    for path,digest in manifest['files'].items():
        if sha(path)!=digest:raise ValueError('V10 recovery dependency changed: '+path)
    run=Path(manifest['run'])
    plan=json.loads((run/'bundle/plan.json').read_text())
    if sha(run/'bundle/plan.json')!=manifest['original_plan_sha256']:
        raise ValueError('Original V10 plan changed')
    sys.path.insert(0,plan['source_root'])
    sys.path.insert(0,plan['wandb_vendor'])
    from scripts.research.launch_bert_unbinding_v8 import checked_plan, verify_initialization
    checked_plan(run/'bundle')
    verify_initialization(plan)
    if plan.get('architecture')!='airgen_mint_v10':raise ValueError('Not the bound V10 architecture')
    output=args.manifest.parent
    if args.check_network_only:
        print(json.dumps(online_preflight(plan,output)),flush=True)
        return
    # A separate CPU process avoids sharing the W&B service with torchrun.
    subprocess.run(['bash',str(run/'launch.sh'),'--verify-only'],check=True)
    print(json.dumps(online_preflight(plan,output)),flush=True)
    if args.verify_only:return
    lock=open(run/'recovery_launch.lock','a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another V10 recovery launch already holds the run lock') from None
    archive=None
    if args.phase=='all':
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        archive=archive_startup(run,run/'attempt_history'/('wandb403_'+stamp))
    elif (run/'train').exists():
        raise ValueError('Formal train directory already exists; refusing to restart it')
    write(run/'status.json',dict(status='starting_repaired_online',
        updated_utc=datetime.now(timezone.utc).isoformat(),online_preflight=str(output/'online_preflight.json'),
        preserved_attempt=archive,formal_training_started=False,submitted_by_assistant=False))
    code=subprocess.call(['bash',str(run/'launch.sh'),'--phase',args.phase])
    write(output/'last_launch.json',dict(return_code=code,phase=args.phase,
        finished_utc=datetime.now(timezone.utc).isoformat(),preserved_attempt=archive))
    write(run/'status.json',dict(status=('failed_repaired_launch' if code else
        'training_complete' if (run/'train/COMPLETE.json').exists() else 'startup_checks_complete'),
        updated_utc=datetime.now(timezone.utc).isoformat(),return_code=code,
        formal_training_started=(run/'train').exists(),preserved_attempt=archive,
        submitted_by_assistant=False))
    raise SystemExit(code)


if __name__=='__main__':main()
