"""V12 fixed-topology launch helpers; activate pllm and run the V12 scaling tests.

CPU checks: USE_TF=0 python -B -m pytest scripts/tests/immune_llada/test_v12_scaling.py -q
All nodes must see the same absolute bundle, data and shared output paths.
"""
import json
from pathlib import Path
import shlex
import socket
import sys
import uuid


def topology(nodes=1, gpus_per_node=8):
    if any(type(x) is not int or x < 1 for x in (nodes, gpus_per_node)):
        raise ValueError('Nodes and GPUs per node must be positive integers')
    return dict(nodes=nodes, gpus_per_node=gpus_per_node,
                world_size=nodes*gpus_per_node, shared_filesystem=True)


def profile_candidates(settings, world):
    total = settings['global_batch']
    if type(total) is not int or total < world or total % world:
        raise ValueError('Global batch must be a positive multiple of world size')
    requested = settings.get('requested_micro_batch')
    if requested is not None:
        if type(requested) is not int or requested < 1 or total % (world*requested):
            raise ValueError('Global batch must be divisible by micro batch times world size')
        return [requested]  # A requested 32 must never silently become 16.
    return [n for n in (64, 32, 16, 8, 4, 2, 1) if total % (world*n) == 0]


def validate_runtime(plan, env, device_count):
    expected = plan.get('distributed', topology())
    if expected != topology(expected['nodes'], expected['gpus_per_node']):
        raise ValueError('Invalid frozen distributed topology')
    rank, world, local = (int(env[k]) for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    local_world = int(env.get('LOCAL_WORLD_SIZE', expected['gpus_per_node']))
    if (world != expected['world_size'] or local_world != expected['gpus_per_node']
            or device_count < local_world or not 0 <= rank < world or not 0 <= local < local_world):
        raise ValueError('Runtime ranks/devices differ from the frozen topology')
    profile_candidates(plan['training'], world)
    return rank, world, local


def shared_storage_gate(root, rank, world, plan_sha):
    """Verify cross-node visibility and per-rank writes before checkpoint I/O."""
    import torch.distributed as dist
    from scripts.research.run_bert_mlm import rank_zero
    from scripts.research.bert_mlm_data import write_json
    nonce = rank_zero(lambda: uuid.uuid4().hex, rank)
    directory = Path(root)/('.distributed-storage-'+nonce)
    rank_zero(lambda: directory.mkdir(parents=True, exist_ok=False), rank)
    result = dict(rank=rank, hostname=socket.gethostname(), plan_sha256=plan_sha)
    try:
        if not directory.is_dir():
            raise ValueError('Rank-zero output directory is not visible on this node')
        write_json(directory/f'rank{rank}.json', result)
        result['error'] = None
    except Exception as exc:
        result['error'] = str(exc)
    reports = [None]*world
    dist.all_gather_object(reports, result)
    def verify():
        if any(r['error'] or r['plan_sha256'] != plan_sha for r in reports):
            raise ValueError('Shared storage/plan mismatch: '+str(reports))
        for r in reports:
            saved = json.loads((directory/f'rank{r["rank"]}.json').read_text())
            if saved != {k: v for k, v in r.items() if k != 'error'}:
                raise ValueError('Shared output contains inconsistent rank evidence')
        for path in directory.iterdir():
            path.unlink()
        directory.rmdir()
        return reports
    return rank_zero(verify, rank)


def resolve_resume(root, value):
    """Only the latest complete snapshot can resume this run without branching."""
    train = Path(root)/'train'
    latest = json.loads((train/'latest.json').read_text())
    checkpoint = Path(latest['checkpoint']) if value == 'latest' else Path(value)
    if (not checkpoint.is_absolute() or checkpoint.is_symlink()
            or checkpoint.parent != train or checkpoint != Path(latest['checkpoint'])):
        raise ValueError('Resume must reference this run latest checkpoint; use a separate run for branching')
    receipt = json.loads((checkpoint/'checkpoint_receipt.json').read_text())
    if receipt.get('status') != 'complete' or receipt.get('step') != latest['step']:
        raise ValueError('Latest checkpoint is incomplete or inconsistent')
    return str(checkpoint)


def write_entrypoint(run, source, distributed):
    """Freeze topology, leave rendezvous/network settings to the actual cluster."""
    q = shlex.quote
    python = q(sys.executable)
    launcher = q(str(source/'scripts/research/launch_bert_unbinding_v8.py'))
    bundle = q(str(run/'bundle'))
    nodes, gpus = distributed['nodes'], distributed['gpus_per_node']
    path = run/'launch.sh'
    path.write_text(f'''#!/usr/bin/env bash
# Run once on EVERY node. NODE_RANK=0..{nodes-1}; identical MASTER_ADDR/MASTER_PORT.
set -euo pipefail
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 IMMUNE_SDPA_BACKEND=efficient
export PYTORCH_CUDA_ALLOC_CONF="${{PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"
# Deliberately do not force loopback or disable InfiniBand for multi-node runs.
if [[ "${{1:-}}" == "--verify-only" ]]; then
  exec {python} -I -B -u {launcher} --bundle {bundle} "$@"
fi
if [[ {nodes} -eq 1 ]]; then
  rendezvous=(--standalone --nnodes=1)
else
  : "${{NODE_RANK:?Set this node rank}}" "${{MASTER_ADDR:?Set the reachable rank-zero address}}"
  : "${{MASTER_PORT:?Set the same free port on every node}}"
  [[ "$NODE_RANK" =~ ^[0-9]+$ ]] && (( NODE_RANK < {nodes} )) || {{ echo 'Invalid NODE_RANK' >&2; exit 2; }}
  [[ "$MASTER_ADDR" != localhost && "$MASTER_ADDR" != 127.* && "$MASTER_ADDR" != ::1 ]] || {{ echo 'Multi-node rendezvous cannot use loopback' >&2; exit 2; }}
  rendezvous=(--nnodes={nodes} --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT")
fi
exec {python} -I -B -m torch.distributed.run "${{rendezvous[@]}}" --nproc_per_node={gpus} --max_restarts=0 --no_python {python} -I -B -u {launcher} --bundle {bundle} "$@"
''')
    path.chmod(0o755)
    return path
