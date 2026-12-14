"""Resume unfinished local CADD evaluation without changing its frozen protocol.

Activate pllm, then run protenix_abtcr/bin/python -B THIS_FILE --run ABS.
Completed artifacts are verified and retained; interrupted task directories are
archived before retry. The original evaluator and its frozen hashes stay intact.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import evaluate_v12_diffusion_local as driver

read, write, sha, now = driver.read, driver.write, driver.sha, driver.now


def check_no_worker(run):
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            args = (entry / 'cmdline').read_bytes().decode().split('\0')
        except (OSError, UnicodeError):
            continue
        if str(run) in args and any(Path(arg).name in (
                driver.DRIVER.name, Path(__file__).name) for arg in args):
            raise RuntimeError('Evaluation process still active: ' + entry.name)


def resume(run):
    with (run / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_no_worker(run)
        plan = read(run / 'plan.json')
        for name, digest in plan['code_sha256'].items():
            if sha(name) != digest:
                raise ValueError('Frozen evaluation code changed: ' + name)
        if sha(run / 'checkpoint/model.safetensors') != plan['checkpoint']['model_sha256']:
            raise ValueError('Pinned model changed')
        driver.adapter.audit_source(run / 'checkpoint')
        for device in ('cpu', 'cuda'):
            if read(run / f'{device}_qualification.json')['status'] != 'passed':
                raise ValueError('Missing original execution qualification: ' + device)
        if read(run / 'generation/COMPLETE.json')['status'] != 'success':
            raise ValueError('Generation not complete; this recovery handles representation only')
        if sha(run / 'generation_cases.json') != plan['generation_cases_sha256']:
            raise ValueError('Generation cases changed')
        for mode in driver.GEN_MODES:
            receipt = read(run / 'generation' / f'{mode}_completion.json')
            if receipt['status'] != 'success' or receipt['output_sha256'] != sha(run / 'generation' / f'{mode}.jsonl'):
                raise ValueError('Generation output changed: ' + mode)

        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        recovery = run / 'recovery' / stamp
        recovery.mkdir(parents=True)
        for name in ('status.json', 'heartbeat.json'):
            if (run / name).exists():
                shutil.copy2(run / name, recovery / name)
        receipt = dict(started_utc=now(), pid=os.getpid(), python=sys.executable,
            script=str(Path(__file__).resolve()), script_sha256=sha(__file__),
            plan_sha256=sha(run / 'plan.json'), verified_existing=[], retried=[],
            archived=[], status='running')
        write(recovery / 'receipt.json', receipt)
        write(run / 'resume_latest.json', dict(recovery=str(recovery)))
        process = None
        state = None
        out = None
        try:
            pending = []
            for task in driver.TASKS:
                for mode in driver.adapter.MODES:
                    sub = run / 'representation' / mode
                    driver.configure(sub)
                    driver.shared.verify(sub)
                    task_out = sub / task
                    if (task_out / 'completion.json').exists():
                        driver.shared.verify_task(sub, task)
                        dispatch = task_out / 'dispatch_status.json'
                        previous = read(dispatch) if dispatch.exists() else {}
                        if previous.get('status') != 'success':
                            write(dispatch, dict(previous, status='success',
                                recovered_completion_utc=now(), returncode=0))
                        receipt['verified_existing'].append(dict(task=task, mode=mode))
                    else:
                        if (task_out / 'dispatch_status.json').exists() and read(task_out / 'dispatch_status.json')['status'] == 'success':
                            raise ValueError('Successful dispatch has no completion: ' + str(task_out))
                        pending.append((task, mode))
            write(recovery / 'receipt.json', receipt)
            driver.sync(run, f"中断后续跑：原生成产物及{len(receipt['verified_existing'])}/12组已完成表征重新验收；仅执行其余{len(pending)}组，保留原冻结协议。")
            print('RESUME', len(receipt['verified_existing']), 'verified;', len(pending), 'pending', flush=True)
            for task, mode in pending:
                sub = run / 'representation' / mode
                out = sub / task
                if out.exists():
                    archive = recovery / 'interrupted' / mode / task
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    out.rename(archive)
                    receipt['archived'].append(dict(original=str(out), archive=str(archive)))
                    write(recovery / 'receipt.json', receipt)
                out.mkdir()
                state = dict(status='running', task=task, started_utc=now(), recovery=str(recovery))
                write(out / 'dispatch_status.json', state)
                write(run / 'status.json', dict(status='running', phase='representation',
                    task=task, mode=mode, at_utc=now(), pid=os.getpid(), recovery=str(recovery)))
                arguments = ['--task', task, '--mode', mode]
                print(now(), 'START', mode, task, flush=True)
                with (out / 'run.log').open('x') as stream:
                    process = subprocess.Popen([sys.executable, '-B', '-u', str(driver.DRIVER),
                        '--run', str(run), *arguments], stdout=stream, stderr=subprocess.STDOUT)
                    while process.poll() is None:
                        write(run / 'heartbeat.json', dict(at_utc=now(), driver_pid=os.getpid(),
                            worker_pid=process.pid, arguments=arguments, recovery=str(recovery)))
                        try:
                            process.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            pass
                    if process.returncode:
                        raise RuntimeError(f'Worker exit {process.returncode}: {out / "run.log"}')
                process = None
                driver.configure(sub)
                driver.shared.verify_task(sub, task)
                state.update(status='success', finished_utc=now(), returncode=0)
                write(out / 'dispatch_status.json', state)
                driver.summarize(sub)
                receipt['retried'].append(dict(task=task, mode=mode))
                write(recovery / 'receipt.json', receipt)
                print(now(), 'VERIFIED', mode, task, flush=True)
            for mode in driver.adapter.MODES:
                sub = run / 'representation' / mode
                driver.configure(sub)
                driver.summarize(sub)
                if not read(sub / 'verification.json')['all_tasks_complete']:
                    raise ValueError('Incomplete mode: ' + mode)
            receipt.update(status='success', finished_utc=now())
            write(recovery / 'receipt.json', receipt)
            write(run / 'status.json', dict(status='success', at_utc=now(),
                generation_complete=True, representation_tasks=12, recovery=str(recovery)))
            write(run / 'heartbeat.json', dict(status='complete', at_utc=now()))
            driver.sync(run, '本地生成三路对照及四项表征×三模式全部执行并逐项验收完成，正在整理报告。')
        except BaseException as error:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if state is not None and state['status'] == 'running':
                state.update(status='failed', error=repr(error), finished_utc=now())
                write(out / 'dispatch_status.json', state)
            receipt.update(status='failed', error=repr(error), finished_utc=now())
            write(recovery / 'receipt.json', receipt)
            write(run / 'status.json', dict(status='failed', at_utc=now(), error=repr(error), recovery=str(recovery)))
            driver.sync(run, '本地续跑已停止，原已完成结果和中断归档保留；错误见续跑回执。')
            raise


def stopped(signum, frame):
    raise InterruptedError('Received signal ' + str(signum))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    if not a.run.is_absolute():
        p.error('Use an absolute run path')
    signal.signal(signal.SIGTERM, stopped)
    resume(a.run)
