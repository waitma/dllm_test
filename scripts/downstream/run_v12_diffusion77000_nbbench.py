"""Activate pllm; run with protenix_abtcr Python and --prepare, then no flags.

Evaluate the pinned diffusion77000 snapshot with the existing NbBench clean
protocol. Workers reuse the original feature, head and independent score code.
"""
import csv
import fcntl
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import run_v12_nbbench as driver
from scripts.downstream import verify_v12_nbbench as verifier
from downstream import v12_airgen_eval as airgen
from downstream import v12_diffusion_eval as diffusion

RUN = ROOT / 'output/downstream_generation/v12_diffusion77000_nbbench_20261123'
OLD = ROOT / 'output/downstream_generation/bert_v12_nbbench_four_checkpoints_20261114'
CHECKPOINT = ROOT / 'output/downstream_generation/v12_diffusion77000_eval_20261122/checkpoint'
WAIT_PROCESS = 'v12_diffusion77000_pairing_free_length_20261123/evaluate.py'
MARKER = 'v12-diffusion77000-nbbench-20261123'
driver.STEPS = (77000,)
driver.DRIVER = Path(__file__).resolve()
driver.checkpoint = lambda step: CHECKPOINT
driver.load = diffusion.load
driver.V12Backbone = diffusion.DiffusionBackbone
airgen.load = diffusion.load
airgen.V12Backbone = diffusion.DiffusionBackbone


def document(message):
    path = ROOT / 'PROJECT_PROCESS.md'
    import re
    block = (f'<!-- {MARKER} -->\n{driver.now()} {message} '
             '固定diffusion77000，NbBench四类六端点×三个seed，clean冻结骨干；'
             '沿用原始split、池化、任务头及验证选模协议，不运行MC。'
             f'[状态]({RUN / "status.json"}) · [结果]({RUN / "comparison.csv"}) · '
             f'[验收]({RUN / "FINAL_VERIFIED.json"})。\n<!-- /{MARKER} -->')
    text = path.read_text()
    pattern = rf'<!-- {MARKER} -->[\s\S]*?<!-- /{MARKER} -->'
    path.write_text(re.sub(pattern, lambda _: block, text, count=1) if re.search(pattern, text) else block + '\n\n' + text)


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'plan.json').exists():
        raise FileExistsError('Plan already prepared')
    original = driver.read(OLD / 'plan.json')
    if original['protocol'] != driver.PROTOCOL:
        raise ValueError('Original NbBench protocol changed')
    for field in ('data_sha256', 'asset_sha256'):
        for name, expected in original[field].items():
            if driver.sha(name) != expected:
                raise ValueError('Original frozen asset changed: ' + name)
    receipt = driver.read(CHECKPOINT / 'checkpoint_receipt.json')
    if receipt['step'] != 77000 or receipt['status'] != 'complete':
        raise ValueError('Wrong checkpoint')
    for name, expected in receipt['files'].items():
        if driver.sha(CHECKPOINT / name) != expected:
            raise ValueError('Checkpoint changed: ' + name)
    gate = airgen.check(CHECKPOINT, 'cpu')
    driver.write(RUN / 'cpu_preflight.json', gate)
    code = {name: expected for name, expected in original['code_sha256'].items()
            if name.startswith(str(driver.OFFICIAL)) or '/scripts/downstream/' in name}
    for name, expected in code.items():
        if driver.sha(name) != expected:
            raise ValueError('NbBench protocol implementation changed: ' + name)
    code[str(Path(airgen.__file__))] = driver.sha(airgen.__file__)
    code.update(diffusion.audit_source(CHECKPOINT))
    for path in (Path(__file__), Path(diffusion.__file__)):
        code[str(path)] = driver.sha(path)
    plan = dict(schema='v12.nbbench.run.v1', frozen_utc=driver.now(), steps=[77000],
        protocol=driver.PROTOCOL, representation_mode='clean',
        checkpoints={'77000': dict(path=str(CHECKPOINT), model_sha256=receipt['files']['model.safetensors'],
            receipt_sha256=driver.sha(CHECKPOINT / 'checkpoint_receipt.json'))},
        code_sha256=code, data_sha256=original['data_sha256'], asset_sha256=original['asset_sha256'],
        reference_plan_sha256=driver.sha(OLD / 'plan.json'),
        execution='local A100 sequential; wait for existing free-length pairing process')
    driver.write(RUN / 'plan.json', plan)
    previous = driver.read(OLD / 'antigens/COMPLETE.json')
    (RUN / 'antigens').mkdir()
    for name, expected in previous['files_sha256'].items():
        if driver.sha(OLD / 'antigens' / name) != expected:
            raise ValueError('Cached antigen features changed')
        shutil.copy2(OLD / 'antigens' / name, RUN / 'antigens' / name)
    previous.update(plan_sha256=driver.sha(RUN / 'plan.json'), reused_from=str(OLD / 'antigens'))
    driver.write(RUN / 'antigens/COMPLETE.json', previous)
    driver.status(RUN, 'prepared')
    document('已核验权重、CPU真实模型门禁及原协议资产；等待当前自由长度配对结束后在本地单GPU顺序执行。')


def final_report():
    checks = {task: verifier.verify_task(RUN, 77000, task) for task in driver.TASKS}
    rows = []
    seeds = []
    report = ['# V12 diffusion77000 NbBench', '',
        'Clean冻结骨干、原split、验证集选头；三个seed总体标准差。BERT82688为diffusion训练起点。', '',
        '| 端点 | 指标 | BERT82688 | Diffusion77000 | 差值 |', '|---|---|---:|---:|---:|']
    for task in driver.TASKS:
        current = driver.read(RUN / 'step77000' / task / 'metrics.json')
        baseline = driver.read(OLD / 'step82688' / task / 'metrics.json')
        for metric, mean in current['mean'].items():
            rows.append([task, metric, baseline['mean'][metric], baseline['std'][metric], mean,
                         current['std'][metric], mean - baseline['mean'][metric]])
        metric = 'spearman' if task.startswith('thermo') else 'auroc'
        report.append(f'| {task} | {metric} | {baseline["mean"][metric]:.6f} ± {baseline["std"][metric]:.6f} | '
                      f'{current["mean"][metric]:.6f} ± {current["std"][metric]:.6f} | '
                      f'{current["mean"][metric] - baseline["mean"][metric]:+.6f} |')
        for seed in driver.SEEDS:
            values = driver.read(RUN / 'step77000' / task / f'seed{seed}/metrics.json')['test']
            seeds.extend([77000, task, seed, metric, value] for metric, value in values.items())
    for name, header, values in (
        ('comparison.csv', ['task', 'metric', 'bert82688_mean', 'bert82688_std', 'diffusion77000_mean', 'diffusion77000_std', 'delta'], rows),
        ('all_seed_metrics.csv', ['step', 'task', 'seed', 'metric', 'value'], seeds)):
        with (RUN / name).open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(values)
    report.extend(['', 'Paratope主指标采用作者sigmoid(logit1)，softmax指标另列CSV；本地适配协议，不称逐字节论文复现。'])
    (RUN / 'README.md').write_text('\n'.join(report) + '\n')
    driver.write(RUN / 'FINAL_VERIFIED.json', dict(status='passed', checked_utc=driver.now(),
        endpoints=6, seed_evaluations=18, checks=checks, plan_sha256=driver.sha(RUN / 'plan.json'),
        outputs_sha256={name: driver.sha(RUN / name) for name in ('comparison.csv', 'all_seed_metrics.csv', 'README.md')}))
    results = ROOT / 'downstream/benchmark/RESULTS.md'
    if f'<!-- {MARKER} -->' not in results.read_text():
        with results.open('a') as stream:
            stream.write(f'\n<!-- {MARKER} -->\n' + '\n'.join(report).replace('# V12', '## V12', 1)
                         + f'\n\n[完整验收]({RUN / "FINAL_VERIFIED.json"})\n<!-- /{MARKER} -->\n')


def waiting_pids():
    found = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if WAIT_PROCESS in path.read_bytes().replace(b'\0', b' ').decode(errors='replace'):
                found.append(int(path.parent.name))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    return found


def run():
    driver.verify_plan(RUN)
    with (RUN / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            while waiting_pids():
                driver.status(RUN, 'waiting_for_gpu', waiting_pids=waiting_pids())
                time.sleep(30)
            document('本地NbBench评测开始；先执行GPU真实模型/纳米抗体坐标门禁，再提取clean表征和拟合任务头。')
            if not (RUN / 'step77000/features.json').exists():
                driver.status(RUN, 'features', active_step=77000)
                driver.child(RUN, '--features', 77000)
            for task in driver.TASKS:
                if not (RUN / 'step77000' / task / 'metrics.json').exists():
                    driver.status(RUN, 'running', active_step=77000, active_task=task)
                    driver.child(RUN, '--task', task, '--step', 77000)
                verifier.verify_task(RUN, 77000, task)
                driver.status(RUN, 'running', last_completed_task=task)
            final_report()
            driver.status(RUN, 'complete')
            document('六端点、18个seed测试全部完成并独立重评分验收；与BERT82688起点对照已发布。')
        except BaseException:
            driver.status(RUN, 'failed', traceback=traceback.format_exc())
            document('评测停止，错误已保存，已完成产物保留。')
            raise


if __name__ == '__main__':
    if '--prepare' in sys.argv:
        prepare()
    elif any(flag in sys.argv for flag in ('--features', '--task', '--antigens')):
        driver.main()
    else:
        run()
