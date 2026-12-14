"""Activate pllm; run pytest -q /absolute/path/to/this/file.

Exercise real subprocess queue scheduling, GPU-mask mapping and receipt checks
without GPUs or model evaluation. Fake workers only write temporary test files.
"""
import importlib.util
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path('/project_c20250601/251105016/project/dllm_test/scripts/downstream/run_diffusion_all_4gpu.py')
spec = importlib.util.spec_from_file_location('four_gpu_suite_test', SOURCE)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)

FAKE = '''import argparse,hashlib,json,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',type=Path);p.add_argument('--task');a=p.parse_args()
plan=json.loads((a.run/'plan.json').read_text())
if a.task==plan.get('fail') and not (a.run/'did_fail').exists():
 (a.run/'did_fail').touch()
 raise SystemExit(7)
out=a.run/a.task
metric=out/'metrics.json';metric.write_text(json.dumps({'device':os.environ['CUDA_VISIBLE_DEVICES']}))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(out/'completion.json').write_text(json.dumps({'status':'success','model_sha256':plan['model_sha256'],
 'plan_sha256':sha(a.run/'plan.json'),'artifacts_sha256':{str(metric.relative_to(a.run)):sha(metric)}}))
'''


class SchedulingTests(unittest.TestCase):
    def test_scheduler_preserves_platform_device_tokens(self):
        self.assertEqual(suite.assigned_devices('GPU-d,GPU-a,GPU-c,GPU-b', 4),
                         ['GPU-d', 'GPU-a', 'GPU-c', 'GPU-b'])
        self.assertEqual(suite.assigned_devices('', 4), ['0', '1', '2', '3'])
        for mask in ('0,1,2', '0,0,1,2', '0,,2,3'):
            with self.assertRaises(ValueError):
                suite.assigned_devices(mask, 4)

    def exercise(self, fail=None):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            plan = dict(tasks=[f'task{i}' for i in range(9)], model_sha256='fake', fail=fail)
            suite.write(run / 'plan.json', plan)
            (run / 'driver.py').write_text(FAKE)
            signals = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
            try:
                with patch.object(suite, 'aggregate'):
                    success = suite.schedule(run, plan, ['UUID-a', 'UUID-b', 'UUID-c', 'UUID-d'], False)
            finally:
                for sig, handler in signals.items():
                    signal.signal(sig, handler)
            self.assertEqual(success, fail is None)
            for task in plan['tasks']:
                state = suite.read(run / task / 'dispatch_status.json')
                self.assertEqual(state['status'], 'failed' if task == fail else 'success')
                if task != fail:
                    self.assertTrue(suite.completed(run, task))
                    metric = run / task / 'metrics.json'
                    self.assertEqual(suite.read(metric)['device'], state['visible_device'])
            if fail:
                successful_log = (run / 'task0/run.log').stat().st_mtime_ns
                with patch.object(suite, 'aggregate'):
                    self.assertTrue(suite.schedule(run, plan, ['UUID-a', 'UUID-b', 'UUID-c', 'UUID-d'], True))
                self.assertEqual((run / 'task0/run.log').stat().st_mtime_ns, successful_log)
                self.assertEqual(len(list((run / 'attempt_history').iterdir())), 1)
            # A receipt never permits changed saved results to be skipped.
            metric = run / 'task0/metrics.json'
            if fail != 'task0':
                metric.write_text('{}')
                with self.assertRaises(ValueError):
                    suite.completed(run, 'task0')

    def test_four_workers_finish_all_work(self):
        self.exercise()

    def test_task_failure_does_not_skip_other_work(self):
        self.exercise('task4')


if __name__ == '__main__':
    unittest.main()
