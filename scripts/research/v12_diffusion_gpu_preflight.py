"""Reject unhealthy allocated GPUs before creating an NCCL process group.

Activate pllm, then run:
python -B ABS_THIS_FILE --expected-gpus 8 --output ABS_HARDWARE_RECEIPT
Queries volatile uncorrectable ECC counters and probes each visible CUDA device
in an isolated, bounded child process. No distributed group or model is created.
"""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
import sys


def check_gpus(expected, timeout=30):
    query = subprocess.run([
        'nvidia-smi', '--query-gpu=index,uuid,name,ecc.errors.uncorrected.volatile.total',
        '--format=csv,noheader,nounits',
    ], capture_output=True, text=True, timeout=timeout, check=True)
    devices = []
    for row in csv.reader(io.StringIO(query.stdout)):
        if not row:
            continue
        index, uuid, name, ecc = [value.strip() for value in row]
        try:
            count = int(ecc)
        except ValueError:
            raise RuntimeError(f'Cannot verify volatile uncorrectable ECC for GPU {uuid}: {ecc}') from None
        devices.append(dict(nvml_index=int(index), uuid=uuid, name=name,
                            volatile_uncorrectable_ecc=count))
    if len(devices) != expected:
        raise RuntimeError(f'Expected {expected} allocated GPUs, observed {len(devices)}')
    unhealthy = [item for item in devices if item['volatile_uncorrectable_ecc']]
    if unhealthy:
        raise RuntimeError('Uncorrectable volatile ECC detected: ' + json.dumps(unhealthy))
    program = '''import json,sys,torch
index=int(sys.argv[1])
torch.cuda.set_device(index)
value=torch.ones(1,device='cuda:'+str(index))
value.add_(1)
torch.cuda.synchronize(index)
assert value.item()==2
properties=torch.cuda.get_device_properties(index)
print(json.dumps({'cuda_index':index,'name':properties.name,'uuid':str(properties.uuid)}))
'''
    probes = []
    for index in range(expected):
        try:
            result = subprocess.run([sys.executable, '-I', '-B', '-c', program, str(index)],
                                    capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f'CUDA health probe timed out on visible GPU {index}') from None
        if result.returncode:
            raise RuntimeError(f'CUDA health probe failed on visible GPU {index}: '
                               + result.stderr[-4000:])
        probes.append(json.loads(result.stdout.strip().splitlines()[-1]))
    return dict(devices=devices, cuda_probes=probes, per_device_timeout_seconds=timeout,
                distributed_process_group_created=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-gpus', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=30)
    args = parser.parse_args()
    if not args.output.is_absolute() or args.expected_gpus < 1 or args.timeout < 1:
        raise ValueError('Use an absolute receipt path and positive device count/timeout')
    receipt = dict(observed_at_utc=datetime.now(timezone.utc).isoformat(),
                   expected_gpus=args.expected_gpus)
    try:
        receipt.update(check_gpus(args.expected_gpus, args.timeout), status='passed')
    except Exception as error:
        receipt.update(status='failed', error_type=type(error).__name__, error=str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(gpu_hardware_preflight=receipt), ensure_ascii=False), flush=True)
    if receipt['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
