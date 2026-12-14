"""Activate pllm/protenix_abtcr; use --action prepare/check/driver.

Evaluate the user-fixed NEW Diffusion/CDR checkpoint57500. Reuse the existing
free-EOS sampler/scorer; never select the old76500 or a changing latest pointer.
"""
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import types

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
EOS_SOURCE = ROOT / 'scripts/downstream/explore_diffusion_pairing_eos.py'
spec = importlib.util.spec_from_file_location('cdr57500_eos_shared', EOS_SOURCE)
eos = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eos)
core = eos.core
core.RUN = ROOT / 'output/downstream_generation/diffusion_cdr_step57500_pairing_free_eos_20261029'
core.BASE = core.RUN
core.__file__ = str(Path(__file__).resolve())
ORIGINAL = ROOT / 'output/diffusion_bert287000_cdr_4gpu_wandbfix_20261026/train/checkpoint-57500'
old_driver = core.driver
INFERENCE_FILES = ('model.safetensors', 'research_config.json', 'immune_config.json',
                   'vocabulary.json', 'run_provenance.json', 'state.json')


def snapshot():
    """Keep the existing immutable-snapshot protocol, accepting this four-rank run."""
    core.RUN.mkdir(parents=True, exist_ok=True)
    destination = core.RUN / 'checkpoint'
    if not destination.exists():
        temporary = core.RUN / 'checkpoint.tmp'
        temporary.mkdir(exist_ok=False)
        # Open all FDs before copying so training retention cannot remove a source.
        with ExitStack() as stack:
            streams = {name: stack.enter_context((ORIGINAL / name).open('rb'))
                       for name in (*INFERENCE_FILES, 'checkpoint_receipt.json')}
            for name, stream in streams.items():
                with (temporary / name).open('wb') as target:
                    shutil.copyfileobj(stream, target)
        validate_snapshot(temporary)
        temporary.rename(destination)
    receipt = validate_snapshot(destination)
    core.write(core.RUN / 'snapshot_verification.json', dict(
        status='passed', checkpoint_source=str(ORIGINAL), checkpoint=str(destination),
        step=57500, model_sha256=receipt['files']['model.safetensors'],
        receipt_sha256=core.sha(destination / 'checkpoint_receipt.json'),
        weights_byte_identical_to_training_receipt=True, world_size=4,
        selection='User explicitly selected new Diffusion/CDR step57500; no test selection'))


def validate_snapshot(path):
    receipt = json.loads((path / 'checkpoint_receipt.json').read_text())
    ranks = receipt['rank_parameter_sha256']
    assert receipt['status'] == 'complete' and receipt['step'] == 57500
    assert receipt['world_size'] == len(ranks) == 4 and len(set(ranks)) == 1
    for name in INFERENCE_FILES:
        assert core.sha(path / name) == receipt['files'][name], name
    assert json.loads((path / 'state.json').read_text())['step'] == 57500
    config = json.loads((path / 'research_config.json').read_text())
    assert config['variant'] == 'conditional_diffusion_edit'
    assert config['recipe']['cdr_tasks']['mask_branch_ratios'] == dict(chain=.5, cdr_single=.25, cdr_multi=.25)
    assert config['recipe']['task_ratios']['first_to_second'] == .15
    return receipt


def prepare():
    snapshot()
    eos.prepare()
    path = core.RUN / 'plan.json'
    plan = json.loads(path.read_text())
    for source in (EOS_SOURCE, ROOT / 'scripts/downstream/run_cdr57500_pairing_eos.sh'):
        plan['sources'][str(source)] = core.sha(source)
    plan.update(model='NEW Diffusion/CDR step57500, BERT287000 initialization', step=57500,
                checkpoint_source=str(ORIGINAL), geometry='native167/135',
                selection='User fixed checkpoint57500; no latest-pointer or validation-best substitution',
                old_run_policy='Old diffusion76500 is historical and excluded from current-model conclusions',
                comparison='Same 500 heavy inputs, 8 candidates, seeds and free-EOS sampler/scorer as prior sweep')
    core.write(path, plan)


def load(plan, device):
    import pandas as pd
    from downstream.diffusion_edit_eval import load as load_model
    provenance = json.loads((Path(plan['checkpoint']) / 'run_provenance.json').read_text())
    for name, folder in [('scripts', ROOT / 'scripts'),
                         ('scripts.research', Path(provenance['source_root']) / 'scripts/research')]:
        assert name not in sys.modules, 'Fresh process required for source binding'
        module = types.ModuleType(name)
        module.__path__ = [str(folder)]
        sys.modules[name] = module
    model, identity = load_model(plan['checkpoint'], device)
    assert identity['step'] == 57500 and identity['model_sha256'] == plan['checkpoint_sha256']
    assert model.recipe['cdr_tasks']['mask_branch_ratios'] == dict(chain=.5, cdr_single=.25, cdr_multi=.25)
    assert (model.config.first_chain_capacity, model.config.second_chain_capacity) == (167, 135)
    identity['training_run'] = 'diffusion_bert287000_cdr_4gpu_wandbfix_20261026'
    frame = pd.read_csv(plan['data'], keep_default_na=False)
    assert len(frame) == 500
    return model, identity, frame


def check(plan, device):
    import torch
    from downstream.diffusion_edit_eval import sequence_vocabulary
    model, identity, frame = load(plan, device)
    from downstream.fixed_chain_pairing import decode as reference_decode
    from scripts.downstream.run_fixed_chain_pairing_reference import reference_input
    with sequence_vocabulary(model):
        for row in frame.itertuples():
            h, l = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
            for prefix in (0, 3):
                eos.inputs(model, h, l[:prefix])
        row = frame.iloc[0]
        h, l = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
        features, target, positions = reference_input(model, h, len(l))
        a = eos.decode(model, features, target, positions, seed=42, steps=16)
        b = reference_decode(model, features, target, positions, seed=42, steps=16)
        assert a['raw_light_token_ids'] == b['raw_light_token_ids']
        reports = []
        for cell in plan['matrix']:
            prefix = l[:cell['prefix']]
            features, target, positions = eos.inputs(model, h, prefix)
            assert not features['input_ids'][0, positions].eq(model.tokenizer.eos_token_id).any()
            assert int(target.sum()) == 135 - len(prefix)
            a = eos.decode(model, features, target, positions, seed=42, steps=cell['steps'])
            assert a['raw_light_token_ids'][:len(prefix)] == model.tokenizer.encode_residues(prefix)
            reports.append(dict(**cell, status=a['status'], length=a.get('length')))
        assert a == eos.decode(model, features, target, positions, seed=42, steps=cell['steps'])
        from dllm.pipelines.immune_llada.fixed_chain.generation import parse_chain
        assert parse_chain(model.tokenizer, model.tokenizer.encode_residues('A'*135))['status'] == 'capacity_exhausted'
        assert parse_chain(model.tokenizer, [model.tokenizer.eos_token_id])['status'] == 'empty_chain'
    core.write(core.RUN / f'{device}_checks.json', dict(
        status='passed', identity=identity, layouts_checked=1000,
        no_reference_length=True, no_forced_eos=True, deterministic=True,
        same_input_reference_sampler_token_parity=True, cells=reports))
    print('CHECK PASSED', device, flush=True)


def driver(plan):
    for device in ('cpu', 'cuda'):
        result = json.loads((core.RUN / f'{device}_checks.json').read_text())
        assert result['status'] == 'passed' and result['identity']['step'] == 57500
        assert result['identity']['model_sha256'] == plan['checkpoint_sha256']
    old_driver(plan)


core.prepare, core.load, core.check, core.driver = prepare, load, check, driver

if __name__ == '__main__':
    core.main()
