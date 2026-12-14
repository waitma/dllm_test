"""Activate pllm/protenix_abtcr; run --action prepare, check, then driver.

Extend the validated pairing runner to 64/96/128 steps with CFG fixed at zero.
Historical scripts and outputs remain unchanged.
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
SOURCE = ROOT / 'scripts/downstream/explore_diffusion_pairing.py'
spec = importlib.util.spec_from_file_location('pairing_steps_core', SOURCE)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
core.RUN = ROOT / 'output/downstream_generation/diffusion_edit_v7_76500_pairing_steps_cfg0_20261027'
# The shared driver launches this wrapper in fresh child processes.
core.__file__ = str(Path(__file__).resolve())
original_prepare = core.prepare


def prepare():
    original_prepare()
    path = core.RUN / 'plan.json'
    plan = json.loads(path.read_text())
    plan['matrix'] = [dict(name=f's{s}_p{p}_cfg0', steps=s, prefix=p, cfg=0.)
                      for s in (64, 96, 128) for p in (0, 3)]
    for source in (SOURCE, ROOT / 'scripts/downstream/run_diffusion_pairing_steps.sh'):
        plan['sources'][str(source)] = core.sha(source)
    plan['comparison_run'] = str(ROOT / 'output/downstream_generation/diffusion_edit_v7_76500_pairing_explore_20261027')
    plan['comparison_steps'] = [16, 32]
    core.write(path, plan)


core.prepare = prepare

if __name__ == '__main__':
    core.main()
