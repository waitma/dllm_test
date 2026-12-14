"""Repair only step59500's failed reference-length pairing work item.

Activate pllm/protenix_abtcr. Run the frozen repair bundle's entrypoint.sh;
--check --device cpu|cuda validates real weights, --verify-only checks bindings.
The original plan, driver, checkpoint and 132 successful task receipts stay fixed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
RUN = ROOT / 'output/downstream_generation/diffusion_cdr59500_all_4gpu_20261029'
TASK = 'pairing-reference'
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def original():
    spec = importlib.util.spec_from_file_location('cdr59500_original_pairing_repair', RUN / 'driver.py')
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


def apply_prefix(model, features, target, positions, prefix):
    """Apply integer prefix tokens; an empty prefix leaves both inputs untouched."""
    import torch
    if prefix:
        tokens = torch.tensor(model.tokenizer.encode_residues(prefix),
                              dtype=features['input_ids'].dtype,
                              device=features['input_ids'].device)
        features['input_ids'][0, positions[:len(prefix)]] = tokens
        target[0, positions[:len(prefix)]] = False


def verify(bundle, core):
    manifest = read(bundle / 'manifest.json')
    if sha(RUN / 'plan.json') != manifest['original_plan_sha256']:
        raise ValueError('Original evaluation plan changed')
    if sha(RUN / 'driver.py') != manifest['original_driver_sha256']:
        raise ValueError('Original frozen driver changed')
    for path, digest in manifest['files_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Repair implementation changed: ' + path)
    plan = core.assets(RUN)
    if plan['task_specs'][TASK] != manifest['task_spec']:
        raise ValueError('Reference pairing protocol changed')
    for task, expected in manifest['preserved_receipts_sha256'].items():
        if sha(RUN / task / 'completion.json') != expected or not core.completed(RUN, task):
            raise ValueError('Previously successful task changed: ' + task)
    if len(manifest['preserved_receipts_sha256']) != 132:
        raise ValueError('Repair requires all 132 existing task receipts')
    return manifest, plan


def check(bundle, core, device):
    import pandas as pd
    import torch
    manifest, plan = verify(bundle, core)
    torch.set_num_threads(4)
    loader, model, identity = core.load_model(RUN, device)
    from scripts.downstream.run_fixed_chain_pairing_reference import reference_input
    from downstream.fixed_chain_pairing import decode as reference_decode
    eos = core.module(ROOT / 'scripts/downstream/explore_diffusion_pairing_eos.py', 'reference_repair_check_eos')
    frame = pd.read_csv(plan['benchmark']['path'], keep_default_na=False)
    if len(frame) != 500:
        raise ValueError('Unexpected benchmark coverage')
    row = frame.iloc[0]
    heavy, light = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
    baseline = reference_input(model, heavy, len(light))
    old_error = None
    try:
        baseline[0]['input_ids'][0, baseline[2][:0]] = torch.tensor(model.tokenizer.encode_residues(''))
    except RuntimeError as error:
        old_error = str(error)
    if old_error is None or 'dtypes match' not in old_error:
        raise ValueError('The diagnosed empty-prefix failure did not reproduce')
    cases = []
    with loader.sequence_vocabulary(model):
        for prefix in ('', light[:3]):
            features, target, positions = reference_input(model, heavy, len(light))
            expected_features = {k: v.clone() for k, v in features.items()}
            expected_target = target.clone()
            if prefix:
                expected_features['input_ids'][0, positions[:len(prefix)]] = torch.tensor(model.tokenizer.encode_residues(prefix))
                expected_target[0, positions[:len(prefix)]] = False
            apply_prefix(model, features, target, positions, prefix)
            if any(not torch.equal(v, expected_features[k]) for k, v in features.items()) or not torch.equal(target, expected_target):
                raise ValueError('Prefix repair changed intended features or target mask')
            actual = eos.decode(model, features, target, positions, seed=42, steps=16)
            expected = reference_decode(model, expected_features, expected_target, positions, seed=42, steps=16)
            if actual['raw_light_token_ids'] != expected['raw_light_token_ids']:
                raise ValueError('Repair differs from validated reference sampler')
            cases.append(dict(prefix=len(prefix), features_exact=True, raw_token_sampler_parity=True,
                              token_dtype=str(features['input_ids'].dtype), status=actual['status']))
    write(bundle / (device + '_checks.json'), dict(status='passed', checked_utc=now(),
          manifest_sha256=sha(bundle / 'manifest.json'), identity=identity,
          original_empty_prefix_error=old_error, cases=cases, model_parameters_changed=False))
    print('REFERENCE_PAIRING_REPAIR_CHECK_PASSED', device, flush=True)


def pairing(core, bundle, run, task, spec, model, identity):
    """Keep the frozen generator/scorer; fix only the optional-prefix assignment."""
    import pandas as pd
    import torch
    if task != TASK or spec != read(bundle / 'manifest.json')['task_spec']:
        raise ValueError('Repair is restricted to the original failed pairing task')
    eos = core.module(ROOT / 'scripts/downstream/explore_diffusion_pairing_eos.py', 'step59500_repaired_reference_eos')
    loader = sys.modules['downstream.diffusion_edit_eval']
    frame = pd.read_csv(read(run / 'plan.json')['benchmark']['path'], keep_default_na=False)
    if len(frame) != 500:
        raise ValueError('Wrong pairing input count')
    from scripts.downstream.run_fixed_chain_pairing_reference import reference_input
    from dllm.pipelines.immune_llada.fixed_chain.generation import parse_chain
    out = run / task
    journal = out / 'predictions.jsonl'
    saved = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if len(saved) > 4000:
        raise ValueError('Unexpected saved candidate count')
    for index, item in enumerate(saved):
        source = frame.iloc[index // 8]
        raw = item['raw']
        if ((item['row_index'], item['variant_idx']) != (index // 8, index % 8)
                or item['h_sequence'] != source.h_sequence.replace('-', '')
                or item['raw_l_sequence'] != source.l_sequence.replace('-', '')):
            raise ValueError('Saved candidate order or benchmark input differs')
        ids = raw['raw_light_token_ids']
        length = len(item['raw_l_sequence'])
        if (len(ids) != model.config.second_chain_capacity
                or ids[length] != model.tokenizer.eos_token_id
                or any(token != model.tokenizer.mask_token_id for token in ids[length + 1:])):
            raise ValueError('Saved reference EOS or fixed tail differs')
        parsed = parse_chain(model.tokenizer, ids)
        if (raw['status'] != parsed['status'] or item['gen_l_sequence'] != (parsed.get('sequence') or '')
                or not raw['conditions_unchanged']):
            raise ValueError('Saved raw token parsing differs from scored sequence')
    rows = [{key: value for key, value in item.items() if key != 'raw'} for item in saved]
    if saved:
        manifest = read(bundle / 'manifest.json')
        prefix = journal.read_bytes()[:manifest['saved_candidate_prefix_bytes']]
        if hashlib.sha256(prefix).hexdigest() != manifest['saved_candidate_prefix_sha256']:
            raise ValueError('Previously saved candidate prefix changed')
        print(f'RESUME_VERIFIED {len(saved)}/4000 saved candidates; appending only', flush=True)
    with loader.sequence_vocabulary(model), journal.open('a' if saved else 'x') as stream:
        for i, row in frame.iterrows():
            if 8 * (i + 1) <= len(saved):
                continue
            heavy, reference = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
            prefix = reference[:spec['prefix']]
            features, target, positions = reference_input(model, heavy, len(reference))
            apply_prefix(model, features, target, positions, prefix)
            for variant in range(8):
                if 8 * i + variant < len(saved):
                    continue
                result = eos.decode(model, features, target, positions,
                                    seed=42 + 8 * i + variant, steps=spec['steps'])
                result['length_condition'] = spec['length_condition']
                item = dict(row_index=int(i), variant_idx=variant, h_sequence=heavy,
                            raw_l_sequence=reference, gen_l_sequence=result.get('sequence') or '', raw=result)
                rows.append({k: v for k, v in item.items() if k != 'raw'})
                stream.write(json.dumps(item) + '\n')
            stream.flush()
            write(out / 'progress.json', dict(heavy_completed=int(i) + 1, total=500))
            if (i + 1) % 25 == 0:
                print(f'{now()} REPAIRED_PAIRING {i + 1}/500 ({len(rows)}/4000 candidates)', flush=True)
    if len(rows) != 4000:
        raise ValueError('Incomplete pairing candidates')
    pd.DataFrame(rows).to_csv(out / 'generated.csv', index=False)
    write(out / 'model_identity.json', identity)
    write(bundle / 'status.json', dict(status='running', phase='ANARCI_ImmunoMatch_scoring', updated_utc=now()))
    del model
    torch.cuda.empty_cache()
    eos.core.RUN = run
    eos.core.score_cell({}, dict(name=task, **spec))


def finish(bundle, core, manifest, plan):
    if not all(core.completed(RUN, task) for task in plan['tasks']):
        raise ValueError('Suite still has an incomplete work item')
    # Receipt hashes and every referenced result of the existing 132 jobs must
    # remain exactly as observed before the repair.
    verify(bundle, core)
    core.report(RUN)
    core.aggregate(RUN, plan)
    counts = core.report(RUN)['counts']
    write(RUN / 'COMPLETE.json', dict(status='success', finished_utc=now(),
          plan_sha256=sha(RUN / 'plan.json'), summary=counts,
          repair_manifest=str(bundle / 'manifest.json'), repair_manifest_sha256=sha(bundle / 'manifest.json')))
    write(bundle / 'completion.json', dict(status='success', finished_utc=now(),
          work_items=133, successful=133, preserved_successful_tasks=132,
          task=TASK, task_completion_sha256=sha(RUN / TASK / 'completion.json'),
          independent_scoring_verification=read(RUN / TASK / 'verification.json'),
          suite_complete_sha256=sha(RUN / 'COMPLETE.json')))
    write(bundle / 'status.json', dict(status='success', completed_utc=now(), task=TASK, suite_success=133))
    print('SUITE_COMPLETE 133/133; original 132 successful task artifacts preserved', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--verify-only', action='store_true')
    modes.add_argument('--check', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--resume', action='store_true', help='Resume this repair from an audited candidate journal')
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    core = original()
    manifest, plan = verify(bundle, core)
    if args.check:
        check(bundle, core, args.device)
        return
    gate = read(bundle / 'cpu_checks.json')
    if gate['status'] != 'passed' or gate['manifest_sha256'] != sha(bundle / 'manifest.json'):
        raise ValueError('Matching CPU repair qualification is required')
    if args.verify_only:
        print('VERIFIED single-task repair; 132 previous completions preserved; no GPU work started', flush=True)
        return
    with (RUN / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if core.completed(RUN, TASK):
            finish(bundle, core, manifest, plan)
            return
        check(bundle, core, 'cuda')
        prior = RUN / TASK
        state = read(prior / 'dispatch_status.json')
        if args.resume:
            if not manifest.get('saved_candidate_prefix_sha256'):
                raise ValueError('A frozen partial-journal binding is required for resume')
            execution = read(prior / 'repair_execution.json')
            execution.setdefault('resumptions', []).append(dict(
                manifest=str(bundle / 'manifest.json'), manifest_sha256=sha(bundle / 'manifest.json'),
                implementation_sha256=sha(__file__), resumed_utc=now(),
                saved_candidates=manifest['saved_candidates'],
                saved_candidate_prefix_sha256=manifest['saved_candidate_prefix_sha256']))
            write(prior / 'repair_execution.json', execution)
            write(bundle / 'status.json', dict(status='running', phase='resumed_generation', started_utc=now(),
                  pid=os.getpid(), saved_candidates=manifest['saved_candidates']))
        else:
            if state['status'] != 'failed' or (prior / 'predictions.jsonl').stat().st_size:
                raise ValueError('Inspect a nonempty or nonfailed attempt before retry')
            archive = RUN / 'attempt_history' / ('pairing-reference_failed_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f'))
            archive.parent.mkdir(exist_ok=True)
            prior.rename(archive)
            prior.mkdir()
            write(bundle / 'status.json', dict(status='running', phase='generation', started_utc=now(), pid=os.getpid(), archived_attempt=str(archive)))
            write(prior / 'repair_execution.json', dict(
                original_plan_sha256=manifest['original_plan_sha256'], manifest=str(bundle / 'manifest.json'),
                manifest_sha256=sha(bundle / 'manifest.json'), implementation_sha256=sha(__file__),
                change='Empty prefix is a no-op; nonempty prefix uses token dtype and device',
                protocol='Original p0/reference-length/16 steps, 500 heavy inputs x8, identical candidate seeds',
                archived_failed_attempt=str(archive)))
        dispatch = dict(status='running', task=TASK, started_utc=now(), repair=True,
                        visible_device=os.environ.get('CUDA_VISIBLE_DEVICES', ''), pid=os.getpid())
        write(prior / 'dispatch_status.json', dispatch)
        try:
            core.pairing = lambda run, task, spec, model, identity: pairing(core, bundle, run, task, spec, model, identity)
            core.worker(RUN, TASK)
            dispatch.update(status='success', returncode=0, finished_utc=now())
            write(prior / 'dispatch_status.json', dispatch)
            finish(bundle, core, manifest, plan)
        except BaseException as error:
            dispatch.update(status='failed', returncode=1, finished_utc=now(), error=repr(error))
            write(prior / 'dispatch_status.json', dispatch)
            write(bundle / 'status.json', dict(status='failed', failed_utc=now(), error=repr(error)))
            core.report(RUN)
            raise


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
