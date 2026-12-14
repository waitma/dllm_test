"""Re-evaluate user-fixed57500 with training-aligned hidden relation input.

Activate pllm/protenix_abtcr; use --action prepare/check/driver. Keep original
sampling, EOS handling, seeds, all ten step/prefix cells, and scoring unchanged.
The original visible-unknown sweep is retained as a protocol-defect control.
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
SOURCE = ROOT/'scripts/downstream/explore_cdr57500_pairing_eos.py'
BASE = ROOT/'output/downstream_generation/diffusion_cdr_step57500_pairing_free_eos_20261029'
DEBUG = ROOT/'output/downstream_generation/cdr57500_pairing_debug_20261101_v3'
spec = importlib.util.spec_from_file_location('cdr57500_relation_shared', SOURCE)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
core = original.core
core.RUN = ROOT/'output/downstream_generation/cdr57500_pairing_relation_aligned_20261101'
core.BASE = core.RUN
core.__file__ = str(Path(__file__).resolve())
# The training directory may already have been pruned. Reuse its verified,
# immutable57500 snapshot; do not read a changing latest checkpoint pointer.
original.ORIGINAL = BASE/'checkpoint'
unaligned_inputs = original.eos.inputs


def inputs(model, heavy, prefix):
    from downstream.diffusion_generation_inputs import hide_relation
    features, target, positions = unaligned_inputs(model, heavy, prefix)
    return hide_relation(model, features), target, positions


def prepare():
    original.prepare()
    p = json.loads((core.RUN/'plan.json').read_text())
    for path in (SOURCE, ROOT/'downstream/diffusion_generation_inputs.py',
                 ROOT/'scripts/downstream/run_cdr57500_pairing_relation_aligned.sh'):
        p['sources'][str(path)] = core.sha(path)
    p.update(checkpoint_source=json.loads((BASE/'plan.json').read_text())['checkpoint_source'],
        snapshot_parent=str(BASE/'checkpoint'), relation_input='MASK every relation token, exactly as training corruption',
        sole_change_from_original='relation <unknown> replaced with MASK; weights, sampler, geometry, EOS, seeds and scorer unchanged',
        interpretation='Corrected-input test sweep; not evidence that all performance difference was caused by relation mismatch')
    core.write(core.RUN/'plan.json', p)


def check(p, device):
    original.check(p, device)
    result = json.loads((core.RUN/f'{device}_checks.json').read_text())
    debug = json.loads((DEBUG/f'{device}_checks.json').read_text())
    assert debug['status']=='passed' and debug['identity']['model_sha256']==p['checkpoint_sha256']
    result.update(relation_input='MASK exactly as actual training corruption',
        independent_training_feature_check=str(DEBUG/f'{device}_checks.json'),
        independent_training_feature_check_sha256=core.sha(DEBUG/f'{device}_checks.json'))
    core.write(core.RUN/f'{device}_checks.json',result)


original.eos.inputs = inputs
core.prepare, core.check = prepare, check

if __name__=='__main__':
    core.main()
