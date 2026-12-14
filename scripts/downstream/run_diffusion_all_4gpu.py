"""Run the frozen step59500 AB/TCR suite on one four-GPU worker.

Activate pllm/protenix_abtcr; use the generated entrypoint.sh. This module also
supports --verify-only, --cpu-check, --dry-run and explicit --retry-failed.
Four independent processes consume a shared queue; this is not DDP training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def assets(run):
    plan = read(run / 'plan.json')
    if plan['step'] != 59500 or len(plan['tasks']) != len(set(plan['tasks'])):
        raise ValueError('Invalid frozen checkpoint/task identity')
    for section in ('code_sha256', 'data_sha256'):
        for path, digest in plan[section].items():
            if sha(path) != digest:
                raise ValueError('Frozen evaluation asset changed: ' + path)
    receipt = read(run / 'checkpoint/checkpoint_receipt.json')
    if (receipt['status'] != 'complete' or receipt['step'] != 59500
            or receipt['world_size'] != 4 or len(receipt['rank_parameter_sha256']) != 4
            or len(set(receipt['rank_parameter_sha256'])) != 1):
        raise ValueError('Incomplete four-rank checkpoint')
    for name in plan['inference_files']:
        if sha(run / 'checkpoint' / name) != receipt['files'][name]:
            raise ValueError('Changed checkpoint file: ' + name)
    if receipt['files']['model.safetensors'] != plan['model_sha256']:
        raise ValueError('Wrong model weights')
    for path, digest in read(run / 'checkpoint/run_provenance.json')['sources'].items():
        if sha(path) != digest:
            raise ValueError('Changed checkpoint-bound training source: ' + path)
    return plan


def bound(run):
    loader = module(run / 'bound_diffusion_eval.py', 'downstream.diffusion_edit_eval')
    sys.modules['downstream.diffusion_edit_eval'] = loader
    return loader


def load_model(run, device):
    loader = bound(run)
    model, identity = loader.load(run / 'checkpoint', device)
    if identity['step'] != 59500 or identity['model_sha256'] != read(run / 'plan.json')['model_sha256']:
        raise ValueError('Loaded a different model')
    return loader, model, identity


def invoke(mod, *args):
    old = sys.argv
    try:
        sys.argv = [mod.__file__, *map(str, args)]
        mod.main()
    finally:
        sys.argv = old


def cdr(run, task, spec, model, identity):
    suite = module(run / 'run_suite.py', 'step59500_core_suite')
    evaluator = suite.evaluator(run, model, identity)
    evaluator.OUT = run / task
    evaluator.STEPS[spec['dataset']] = spec['steps']
    invoke(evaluator, '--audit')
    invoke(evaluator, '--dataset', spec['dataset'])
    output = evaluator.OUT / spec['dataset']
    rows = [json.loads(line) for line in (output / 'predictions.jsonl').open()]
    expected, _ = evaluator.records(spec['dataset'])
    if len(rows) != len(expected):
        raise ValueError('Incomplete CDR predictions')
    for saved, original in zip(rows, expected):
        if (saved['mode'], saved['fold'], saved['row'], saved['key']) != (
                original['mode'], original['fold'], original['row'], original['key']):
            raise ValueError('CDR row identity mismatch')
        correct = sum(a == b for a, b in zip(saved['reference_ids'], saved['prediction_ids']))
        if len(saved['reference_ids']) != len(saved['prediction_ids']) or abs(
                correct / len(saved['reference_ids']) - saved['aar']) > 1e-6:
            raise ValueError('CDR saved prediction/score mismatch')
    write(run / task / 'metrics.json', {**read(output / 'metrics.json'), 'identity': identity})
    write(run / task / 'verification.json', dict(status='passed', rows=len(rows),
          independently_recomputed_per_sequence_aar=True, predictions_sha256=sha(output / 'predictions.jsonl')))


def pairing(run, task, spec, model, identity):
    import pandas as pd
    import torch
    eos = module(ROOT / 'scripts/downstream/explore_diffusion_pairing_eos.py', 'step59500_free_eos')
    loader = sys.modules['downstream.diffusion_edit_eval']
    frame = pd.read_csv(read(run / 'plan.json')['benchmark']['path'], keep_default_na=False)
    if len(frame) != 500:
        raise ValueError('Wrong pairing input count')
    out = run / task
    completed = []
    with loader.sequence_vocabulary(model), (out / 'predictions.jsonl').open('x') as stream:
        for i, row in frame.iterrows():
            heavy, reference = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
            prefix = reference[:spec['prefix']]
            if spec['length_condition'] == 'reference':
                from scripts.downstream.run_fixed_chain_pairing_reference import reference_input
                features, target, positions = reference_input(model, heavy, len(reference))
                features['input_ids'][0, positions[:len(prefix)]] = torch.tensor(model.tokenizer.encode_residues(prefix))
                target[0, positions[:len(prefix)]] = False
            else:
                features, target, positions = eos.inputs(model, heavy, prefix)
            for variant in range(8):
                result = eos.decode(model, features, target, positions,
                                    seed=42 + 8 * i + variant, steps=spec['steps'])
                item = dict(row_index=int(i), variant_idx=variant, h_sequence=heavy,
                            raw_l_sequence=reference, gen_l_sequence=result.get('sequence') or '', raw=result)
                completed.append({k: v for k, v in item.items() if k != 'raw'})
                stream.write(json.dumps(item) + '\n')
            stream.flush()
            write(out / 'progress.json', dict(heavy_completed=int(i) + 1, total=500))
    if len(completed) != 4000:
        raise ValueError('Incomplete pairing candidates')
    pd.DataFrame(completed).to_csv(out / 'generated.csv', index=False)
    write(out / 'model_identity.json', identity)
    del model
    torch.cuda.empty_cache()
    # Reuse the full ANARCI/ImmunoMatch scorer and its independent aggregation.
    eos.core.RUN = run
    eos.core.score_cell({}, dict(name=task, **spec))


def tcr(run, task, spec, model, identity):
    from downstream.tcr_beta_context import beta_batch, generate_beta
    from downstream.v7_tcr_scoring import score_saved_candidates
    from downstream.benchmark.tcr_generation_bench.scoring import extract_cdr3b_anarci, is_valid_cdr3b
    loader = sys.modules['downstream.diffusion_edit_eval']
    entries = {k: v for k, v in read(read(run / 'plan.json')['tcr']['data']).items()
               if v['category'] == spec['category']}
    out = run / task
    variants = ('full_beta', 'generated_scaffold_cdr3')
    all_rows = {variant: [] for variant in variants}
    for variant in variants:
        (out / variant).mkdir()
    with loader.sequence_vocabulary(model):
        for key, entry in entries.items():
            batch = beta_batch(model, entry['epitope'], entry['mhc_pseudo'])
            raw = [generate_beta(model, batch, 42 + i, greedy=i == 100) for i in range(101)]
            # Framework and target length come only from this checkpoint's
            # independent greedy generation; no reference sequence is accepted.
            scaffold, reason = generated_scaffold(raw[100]['chains'][0])
            second = []
            if scaffold is not None:
                from downstream.tcr_cdr3_only import beta_batch as cdr_batch, generate_beta as generate_cdr
                target = cdr_batch(model, entry['epitope'], entry['mhc_pseudo'], scaffold)
                second = [generate_cdr(model, target, 42 + i, greedy=i == 100) for i in range(101)]
            else:
                second = [dict(status='invalid', chains=[''], seed=42 + i,
                               failure_reason=reason, scaffold_failed=True) for i in range(101)]
            for variant, attempts in zip(variants, (raw, second)):
                extracted = extract_cdr3b_anarci([r['chains'][0] if r['status'] == 'ok' else '' for r in attempts])
                for i, (item, sequence) in enumerate(zip(attempts, extracted)):
                    good = bool(sequence and is_valid_cdr3b(sequence))
                    item.update(sequence=sequence if good else '', valid=good, candidate_index=i)
                record = dict(pmhc=key, candidates=attempts[:100], greedy_raw=attempts[100],
                              sequences=[r['sequence'] for r in attempts[:100]], greedy=attempts[100]['sequence'],
                              n_requested=100, n_valid=sum(r['valid'] for r in attempts[:100]),
                              generated_scaffold=scaffold, scaffold_failure=reason)
                with (out / variant / 'designs.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False) + '\n')
                all_rows[variant].append(record)
            write(out / 'progress.json', dict(targets_done=len(all_rows['full_beta']), targets=len(entries), pmhc=key))
    results = {}
    for variant, rows in all_rows.items():
        if [r['pmhc'] for r in rows] != list(entries) or any(len(r['candidates']) != 100 for r in rows):
            raise ValueError('Incomplete TCR target/candidate coverage')
        metrics = score_saved_candidates({r['pmhc']: r['sequences'] for r in rows},
                                        {r['pmhc']: r['greedy'] for r in rows}, entries)
        metrics.update(identity=identity, protocol=spec, variant=variant,
                       generation_validity={r['pmhc']: dict(requested=100, valid=r['n_valid']) for r in rows},
                       pretraining_overlap_audit='not established for this V7 checkpoint')
        write(out / variant / 'metrics.json', metrics)
        results[variant] = metrics
    write(out / 'metrics.json', results)
    write(out / 'verification.json', dict(status='passed', targets=len(entries),
          attempts_per_variant=101 * len(entries), all_failures_retained=True,
          scaffold_from_same_checkpoint_greedy=True, reference_sequences_not_model_inputs=True))


def generated_scaffold(sequence):
    from anarci import anarci
    if not sequence:
        return None, 'independent_greedy_beta_invalid'
    numbered, _, _ = anarci([('generated_beta', sequence)], scheme='imgt', allow=['B'], output=False)
    if not numbered[0] or len(numbered[0]) != 1:
        return None, 'independent_greedy_beta_not_one_numbered_domain'
    numbering, start, end = numbered[0][0]
    position, indices = start, []
    for (number, _), residue in numbering:
        if residue == '-':
            continue
        if sequence[position] != residue:
            raise ValueError('ANARCI scaffold sequence mapping differs')
        if 104 <= number <= 118:
            indices.append(position)
        position += 1
    if not indices or indices != list(range(indices[0], indices[-1] + 1)):
        return None, 'independent_greedy_beta_missing_contiguous_cdr3'
    return dict(sequence=sequence, cdr3_indices=indices,
                numbering='IMGT104:118 including anchors', reference_used=False), None


def paper(run, task, spec, model, identity):
    import numpy as np
    import pandas as pd
    loader = sys.modules['downstream.diffusion_edit_eval']
    extractor = module(ROOT / 'scripts/downstream/extract_tcr_paper_features.py', 'step59500_paper_extractor')
    from downstream.grammar.tcr_features import TCRRepresentationProtocol
    backbone = loader.DiffusionBackbone(model, identity, batch_size=64)
    protocols = {name: TCRRepresentationProtocol(input_mode=name) for name in ('cdr3b', 'cdr3ab')}
    paper_run = run / 'paper'
    frame = pd.read_csv(paper_run / 'data' / spec['paper_task'] / 'inputs.csv').fillna('')
    gate = extractor.check_ours(backbone, protocols, frame)
    feature_out = paper_run / 'features/diffusion_cdr59500' / spec['paper_task']
    feature_out.mkdir(parents=True, exist_ok=True)
    write(feature_out / 'cuda_checks.json', gate)
    input_sha = sha(paper_run / 'data' / spec['paper_task'] / 'inputs.csv')
    extraction_identity = dict(input_sha256=input_sha, model_sha256=identity['model_sha256'],
                               rows=len(frame), dim=backbone.dim, driver_sha256=sha(__file__))
    manifest_path = feature_out / 'manifest.json'
    if manifest_path.exists():
        previous = read(manifest_path)
        if (previous['input_sha256'] != input_sha or previous['checkpoint_identity']['model_sha256'] != identity['model_sha256']
                or previous['vectors_sha256'] != sha(feature_out / 'vectors.npy')):
            raise ValueError('Completed paper feature cache differs from this model/data')
    else:
        progress_path = feature_out / 'progress.json'
        start = 0
        if progress_path.exists():
            previous = read(progress_path)
            if previous['identity'] != extraction_identity:
                raise ValueError('Partial paper feature cache has different inputs/code')
            start = previous['rows_done']
        vectors = np.lib.format.open_memmap(feature_out / 'vectors.npy', mode='r+' if start else 'w+',
                                           dtype=np.float32, shape=(len(frame), backbone.dim))
        for left in range(start, len(frame), 2048):
            chunk = frame.iloc[left:left + 2048]
            values = backbone.vectors([extractor.record_from_cdrs(row, protocols) for row in chunk.to_dict('records')])
            if values.shape != (len(chunk), backbone.dim) or not np.isfinite(values).all():
                raise ValueError('Invalid paper-protocol feature batch')
            vectors[left:left + len(chunk)] = values
            vectors.flush()
            progress = dict(rows_done=left + len(chunk), total=len(frame), identity=extraction_identity)
            write(feature_out / 'progress.json', progress)
            write(run / task / 'progress.json', progress)
        del vectors
        write(manifest_path, dict(model='diffusion_cdr59500', task=spec['paper_task'],
              input_sha256=input_sha, rows=len(frame), dim=backbone.dim,
              checkpoint_identity=identity, vectors_sha256=sha(feature_out / 'vectors.npy')))
    scorer = module(ROOT / 'scripts/downstream/run_tcr_paper_scores.py', 'step59500_paper_scorer')
    invoke(scorer, '--run', paper_run, '--task', spec['paper_task'], '--method', 'diffusion_cdr59500')
    target = paper_run / 'results/diffusion_cdr59500' / spec['paper_task']
    filename = 'metrics.json' if spec['paper_task'] == 'sceptr' else 'manifest.json'
    metrics = read(target / filename)
    if spec['paper_task'] == 'tcrvalid' and metrics.get('splits_complete') != 102:
        raise ValueError('Incomplete TCR-VALID splits')
    write(run / task / 'metrics.json', metrics)
    write(run / task / 'result_location.json', dict(path=str(target)))


def abag(run, task, model, identity):
    import numpy as np
    import torch
    from downstream.benchmark.ab_antigen import pooled_ridge_cv as pooled, ridge_cv as lineage
    from downstream.benchmark.ab_antigen.sequence_data import DATA
    from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
    loader = sys.modules['downstream.diffusion_edit_eval']
    backbone = loader.DiffusionBackbone(model, identity)
    datasets = {name: lineage.read_rows(DATA / (name + '.jsonl')) for name in ('binding', 'spr')}
    folds = pooled.make_folds(datasets, 42)
    cache = {}
    for key in sorted({tuple(row[k] for k in ('antigen', 'heavy', 'light')) for rows in datasets.values() for row in rows}):
        ag, heavy, light = key
        record = BioSeqRecord([BioSeqChain(ag, 'antigen'), BioSeqChain(heavy, 'antibody_heavy'),
                               BioSeqChain(light, 'antibody_light')], task_type='antibody_antigen', source='native_ab_ag')
        batch = backbone.collator([record])
        observed = batch['residue_mask'].bool()
        receptor = observed & batch['target_slot_mask'].bool()
        pos = receptor[0].nonzero().flatten()
        if len(pos) != len(heavy) + len(light) or int((observed & ~batch['target_slot_mask'].bool()).sum()) != len(ag):
            raise ValueError('Truncated AB–Ag input')
        masks = [observed & ~batch['target_slot_mask'].bool()]
        for indices in (pos[:len(heavy)], pos[len(heavy):]):
            mask = torch.zeros_like(observed)
            mask[0, indices] = True
            masks.append(mask)
        batch = {k: v.to(backbone.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        hidden, _ = backbone._final_hidden(batch)
        cache[key] = torch.cat([hidden.float()[mask.to(backbone.device)].mean(0) for mask in masks]).cpu().numpy()
    results = {}
    for name, rows in datasets.items():
        x = np.stack([cache[tuple(row[k] for k in ('antigen', 'heavy', 'light'))] for row in rows])
        global_metrics, predictions = pooled.evaluate(rows, x, folds[name], name, 1.)
        local_folds, excluded = lineage.make_folds(rows, 42)
        local_metrics, local_predictions = lineage.evaluate(rows, x, local_folds, name, 1.)
        write(run / task / (name + '_pooled_oof.json'), predictions)
        write(run / task / (name + '_lineage_oof.json'), local_predictions)
        results[name] = dict(pooled=global_metrics, per_lineage=local_metrics, excluded_lineages=excluded)
    np.savez_compressed(run / task / 'features.npz', keys=np.asarray(list(cache)), values=np.stack(list(cache.values())))
    write(run / task / 'folds.json', folds)
    write(run / task / 'metrics.json', dict(status='complete', identity=identity, tasks=results,
          protocol='Ag/H/L final observed means; Ridge alpha1; train-fold StandardScaler; seed42',
          limitation='Local five-fold protocols; author fold IDs and pretraining isolation not established'))


def abbibench(run, task, spec, model, identity):
    from downstream.benchmark.ab_antigen.sequence_data import DATA
    from downstream.v5_native_generation_eval import score_pair
    loader = sys.modules['downstream.diffusion_edit_eval']
    backbone = loader.DiffusionBackbone(model, identity)
    rows = [json.loads(line) for line in (DATA / 'abbibench.jsonl').open()]
    rows = [row for row in rows if row['assay'] == spec['assay']][spec['start']:spec['end']]
    if len(rows) != spec['end'] - spec['start']:
        raise ValueError('AbBiBench shard coverage mismatch')
    cache, wt_cache = {}, {}
    with (run / task / 'predictions.jsonl').open('x') as stream:
        for offset, row in enumerate(rows):
            key = (row['antigen'], row['heavy'], row['light'])
            wt = (row['antigen'], row['wt_heavy'], row['wt_light'])
            if wt not in wt_cache:
                wt_cache[wt] = score_pair(backbone, *wt, batch_size=spec['pll_batch_size'], features=False)[0]
            if key not in cache:
                cache[key] = score_pair(backbone, *key, batch_size=spec['pll_batch_size'], features=False)[0]
            item = {**row, 'score': cache[key] - wt_cache[wt], 'features': None,
                    'assay_row_index': spec['start'] + offset}
            stream.write(json.dumps(item, allow_nan=False) + '\n')
            stream.flush()
            if offset % 25 == 0:
                write(run / task / 'progress.json', dict(done=offset + 1, total=len(rows)))
    write(run / task / 'metrics.json', dict(status='complete', n=len(rows), identity=identity,
          protocol='antigen-conditioned masked H/L mean PLL minus WT; no test-time tuning', shard=spec))


def worker(run, task):
    plan = assets(run)
    spec = plan['task_specs'][task]
    import torch
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise ValueError('Task worker must see exactly one assigned GPU')
    loader, model, identity = load_model(run, 'cuda')
    out = run / task
    write(out / 'model_identity.json', identity)
    kind = spec['kind']
    if kind == 'representation':
        # The established runner installs the frozen model before task imports.
        del model
        torch.cuda.empty_cache()
        suite = module(run / 'run_suite.py', 'step59500_core_suite')
        suite.representation(run, task)
    elif kind == 'cdr':
        with loader.sequence_vocabulary(model):
            cdr(run, task, spec, model, identity)
    elif kind == 'pairing':
        pairing(run, task, spec, model, identity)
    elif kind == 'tcr':
        tcr(run, task, spec, model, identity)
    elif kind == 'paper':
        paper(run, task, spec, model, identity)
    elif kind == 'abag':
        abag(run, task, model, identity)
    elif kind == 'abbibench':
        abbibench(run, task, spec, model, identity)
    elif kind == 'chimera':
        from downstream.benchmark.ab_antigen.chimera_h3 import run as run_chimera
        with loader.sequence_vocabulary(model):
            run_chimera(out, model, identity, candidates=1, steps=32, scheme='imgt')
    else:
        raise ValueError('Unknown task type: ' + kind)
    metrics = out / 'metrics.json'
    if kind != 'representation' and not metrics.exists():
        raise ValueError('No completed task metric artifact')
    artifact_paths = [p for p in out.rglob('*') if p.is_file() and p.name not in (
        'dispatch_status.json', 'run.log', 'completion.json') and p.suffix in ('.json', '.jsonl', '.csv')]
    if kind == 'paper':
        for directory in (run / 'paper/features/diffusion_cdr59500' / spec['paper_task'],
                          run / 'paper/results/diffusion_cdr59500' / spec['paper_task']):
            artifact_paths.extend(p for p in directory.rglob('*') if p.is_file())
    write(out / 'completion.json', dict(status='success', task=task, step=59500,
          model_sha256=plan['model_sha256'], plan_sha256=sha(run / 'plan.json'), completed_utc=now(),
          artifacts_sha256={str(p.relative_to(run)): sha(p) for p in artifact_paths}))


def qualification(run, device, gpu_slot=None):
    plan = assets(run)
    loader = bound(run)
    import torch
    torch.set_num_threads(4)
    if device == 'cuda' and torch.cuda.device_count() != 1:
        raise ValueError('Each GPU qualification process must see exactly one card')
    adapter = loader.check(run / 'checkpoint', device)
    model, identity = loader.load(run / 'checkpoint', device)
    suite = module(run / 'run_suite.py', 'step59500_core_suite')
    evaluator = suite.evaluator(run, model, identity)
    from downstream.fixed_chain_eval import airgen_inputs
    from copy import deepcopy
    with loader.sequence_vocabulary(model):
        rows, _ = evaluator.records('sab23')
        samples = [next(row for row in rows if row['mode'] == mode) for mode in evaluator.MODES['sab23']]
        features, virtual, gold, target, maps = airgen_inputs(model, samples)
        altered = [{**row, 'gold_h': 'G' * len(row['gold_h']), 'gold_l': 'G' * len(row['gold_l'])} for row in samples]
        other = airgen_inputs(model, altered)
        if any(not torch.equal(value, other[0][key]) for key, value in features.items()):
            raise ValueError('CDR reference labels affect model input')
        features = {k: v.to(device) for k, v in features.items()}
        virtual = {k: v.to(device) for k, v in virtual.items()}
        target = target.to(device)
        bridge = evaluator.decoder(model, features, maps)
        with torch.inference_mode():
            tokens, _ = bridge.generate(virtual, max_iter=2, temperature=1.,
                partial_masks=~target & virtual['input_ids'].ne(bridge.bos_id), sampling_strategy='argmax', cfg_scale=0.)
        if not torch.equal(tokens[~target], virtual['input_ids'][~target]):
            raise ValueError('CDR sampler changes fixed context')
        from downstream.tcr_beta_context import beta_batch, generate_beta
        entry = next(iter(read(plan['tcr']['data']).values()))
        batch = beta_batch(model, entry['epitope'], entry['mhc_pseudo'])
        first = generate_beta(model, batch, 42, greedy=True)
        second = generate_beta(model, batch, 42, greedy=True)
        if first != second:
            raise ValueError('Corrected TCR sampler is not deterministic')
        scaffold, _ = generated_scaffold(first['chains'][0])
        if scaffold:
            from downstream.tcr_cdr3_only import beta_batch as local_batch, generate_beta as local_generate
            local = local_batch(model, entry['epitope'], entry['mhc_pseudo'], scaffold)
            changed = deepcopy(scaffold)
            seq = list(changed['sequence'])
            for index in changed['cdr3_indices']:
                seq[index] = 'G' if seq[index] != 'G' else 'A'
            changed['sequence'] = ''.join(seq)
            other = local_batch(model, entry['epitope'], entry['mhc_pseudo'], changed)
            if any(not torch.equal(value, other[key]) for key, value in local.items()):
                raise ValueError('CDR3 scaffold target letters leak')
            local_generate(model, local, 42)
        # Check the actual free-EOS sampler and the reference control on the same input.
        import pandas as pd
        eos = module(ROOT / 'scripts/downstream/explore_diffusion_pairing_eos.py', 'step59500_eos_gate')
        row = pd.read_csv(plan['benchmark']['path'], keep_default_na=False).iloc[0]
        for prefix in (0, 3):
            f, t, pos = eos.inputs(model, row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')[:prefix])
            result = eos.decode(model, f, t, pos, seed=42, steps=16)
            if not result['conditions_unchanged']:
                raise ValueError('Pairing context changed')
    extractor = module(ROOT / 'scripts/downstream/extract_tcr_paper_features.py', 'step59500_paper_gate')
    from downstream.grammar.tcr_features import TCRRepresentationProtocol
    import pandas as pd
    protocols = {name: TCRRepresentationProtocol(input_mode=name) for name in ('cdr3b', 'cdr3ab')}
    for name in ('sceptr', 'tcrvalid'):
        frame = pd.read_csv(run / 'paper/data' / name / 'inputs.csv').fillna('')
        extractor.check_ours(loader.DiffusionBackbone(model, identity, batch_size=4), protocols, frame)
    # Validate the additional AB–Ag frontends with the same checkpoint, keeping
    # unsupported official CHIMERA rows as explicit failures during evaluation.
    from downstream.benchmark.ab_antigen import chimera_h3
    chimera_rows, _ = chimera_h3.load_dataset()
    chimera_compatible = 0
    first_chimera = None
    for row in chimera_rows:
        try:
            features, target = chimera_h3.model_inputs(model, row)
        except ValueError:
            continue
        chimera_compatible += 1
        if first_chimera is None:
            first_chimera = (features, target)
    if first_chimera is None:
        raise ValueError('No compatible CHIMERA input')
    chimera_h3.sample_h3(model, *first_chimera, seed=42, steps=1, temperature=0.)
    profile = None
    if device == 'cuda':
        from downstream.benchmark.ab_antigen.sequence_data import DATA
        from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
        longest = max((json.loads(line) for line in (DATA / 'abbibench.jsonl').open()),
                      key=lambda row: sum(len(row[key]) for key in ('antigen', 'heavy', 'light')))
        record = BioSeqRecord([BioSeqChain(longest['antigen'], 'antigen'),
            BioSeqChain(longest['heavy'], 'antibody_heavy'), BioSeqChain(longest['light'], 'antibody_light')],
            task_type='antibody_antigen', source='pll_max_shape_check')
        backbone = loader.DiffusionBackbone(model, identity)
        native = backbone.collator([record])
        features = {k: v.repeat(32, 1).to(device) for k, v in model.feature_args(native).items()}
        target = (native['residue_mask'] & native['target_slot_mask'])[0].nonzero().flatten()
        for index in range(32):
            features['input_ids'][index, target[index % len(target)]] = model.tokenizer.mask_token_id
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model.denoise(**features)
        if not torch.isfinite(logits[:, :, model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')]).all():
            raise ValueError('Nonfinite max-shape PLL logits')
        profile = dict(pll_batch_size=32, sequence_length=features['input_ids'].shape[1],
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    result = dict(status='passed', identity=identity, adapter=adapter, checked_utc=now(),
                  plan_sha256=sha(run / 'plan.json'), cdr_context_and_labels=True,
                  tcr_missing_alpha=True, tcr_generated_scaffold_numbered=scaffold is not None,
                  free_eos_prefixes=[0, 3], paper_observed_cdr_inputs=True,
                  chimera_total=len(chimera_rows), chimera_compatible=chimera_compatible,
                  pll_memory_profile=profile,
                  gpu_slot=gpu_slot, device=device)
    if device == 'cpu':
        old_driver = module(run / 'legacy_driver.py', 'step59500_scoring_gate')
        old_driver.scoring_check(run, plan)
    write(run / ('cpu_qualification.json' if device == 'cpu' else f'gpu_qualification_{gpu_slot}.json'), result)
    print('QUALIFICATION_PASSED', device, gpu_slot, flush=True)


def assigned_devices(mask, available):
    tokens = mask.split(',') if mask else [str(i) for i in range(available)]
    if len(tokens) < 4 or len(set(tokens)) != len(tokens) or any(not item.strip() for item in tokens):
        raise ValueError('One node with four distinct visible GPUs is required')
    return tokens[:4]


def completed(run, task):
    path = run / task / 'completion.json'
    if not path.exists():
        return False
    record = read(path)
    plan = read(run / 'plan.json')
    if record['status'] != 'success' or record['plan_sha256'] != sha(run / 'plan.json') or record['model_sha256'] != plan['model_sha256']:
        raise ValueError('Task completion is bound to different inputs: ' + task)
    for name, digest in record['artifacts_sha256'].items():
        if sha(run / name) != digest:
            raise ValueError('Completed artifact changed: ' + name)
    return True


def report(run):
    plan = read(run / 'plan.json')
    states = {}
    for task in plan['tasks']:
        path = run / task / 'dispatch_status.json'
        states[task] = read(path) if path.exists() else dict(status='pending')
    result = dict(updated_utc=now(), step=59500, model_sha256=plan['model_sha256'],
                  counts=dict(Counter(item['status'] for item in states.values())), tasks=states)
    write(run / 'summary.json', result)
    return result


def aggregate(run, plan):
    from downstream.benchmark.ab_antigen import sequence_eval, abbibench_scope
    scores = {}
    for assay in abbibench_scope.ASSAYS:
        jobs = [task for task, spec in plan['task_specs'].items() if spec.get('assay') == assay]
        if not all(completed(run, task) for task in jobs):
            continue
        rows = [json.loads(line) for task in jobs for line in (run / task / 'predictions.jsonl').open()]
        if [row['assay_row_index'] for row in rows] != list(range(plan['abbibench_counts'][assay])):
            raise ValueError('AbBiBench aggregate row order/coverage mismatch')
        metrics = sequence_eval.group_metrics(rows, group_key='assay')
        write(run / 'abbibench' / assay / 'metrics.json', dict(status='complete', n=len(rows), per_assay=metrics))
        scores[assay] = metrics['macro']['spearman']['mean']
    write(run / 'abbibench/metrics.json', abbibench_scope.summarize_scores(scores))
    artifacts = {}
    for task in plan['tasks']:
        if completed(run, task):
            artifacts[task] = dict(completion=str(run / task / 'completion.json'),
                                   metrics=[str(p) for p in (run / task).rglob('metrics.json')])
    write(run / 'results_index.json', dict(step=59500, model_sha256=plan['model_sha256'], tasks=artifacts,
          expected_tasks=len(plan['tasks']), complete=len(artifacts) == len(plan['tasks'])))


def schedule(run, plan, devices, retry_failed):
    stop = threading.Event()
    active, mutex = {}, threading.Lock()
    pending = queue.Queue()
    failures = []
    for task in plan['tasks']:
        if completed(run, task):
            continue
        folder = run / task
        previous = folder / 'dispatch_status.json'
        if previous.exists():
            if not retry_failed:
                failures.append(task)
                continue
            archive = run / 'attempt_history' / (task + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f'))
            archive.parent.mkdir(exist_ok=True)
            folder.rename(archive)
        folder.mkdir(exist_ok=True)
        pending.put(task)

    def signal_stop(signum, _frame):
        stop.set()
        with mutex:
            for process in active.values():
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal_stop)

    def launch(slot):
        while not stop.is_set() and not (run / 'STOP').exists():
            try:
                task = pending.get_nowait()
            except queue.Empty:
                return
            folder = run / task
            state = dict(status='running', task=task, gpu_slot=slot, visible_device=devices[slot], started_utc=now())
            write(folder / 'dispatch_status.json', state)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[slot])
            with (folder / 'run.log').open('x') as log:
                process = subprocess.Popen([sys.executable, '-u', '-B', str(run / 'driver.py'),
                    '--run', str(run), '--task', task], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                with mutex:
                    active[slot] = process
                code = process.wait()
                with mutex:
                    active.pop(slot, None)
            good = code == 0 and completed(run, task)
            state.update(status='success' if good else 'failed', returncode=code, finished_utc=now())
            write(folder / 'dispatch_status.json', state)
            print(f'{now()} GPU{slot} {task}: {state["status"]}', flush=True)
            if not good:
                failures.append(task)
            pending.task_done()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(launch, slot) for slot in range(4)]
        while futures:
            done, _ = wait(futures, timeout=15)
            for future in done:
                future.result()
                futures.remove(future)
            report(run)
    report(run)
    aggregate(run, plan)
    return not failures and not stop.is_set() and pending.empty() and all(completed(run, t) for t in plan['tasks'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--verify-only', action='store_true')
    modes.add_argument('--cpu-check', action='store_true')
    modes.add_argument('--dry-run', action='store_true')
    modes.add_argument('--gpu-check', type=int)
    modes.add_argument('--task')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    plan = assets(run)
    if args.task:
        if args.task not in plan['tasks']:
            parser.error('Task outside the frozen registry')
        worker(run, args.task)
        return 0
    if args.cpu_check:
        qualification(run, 'cpu')
        return 0
    if args.gpu_check is not None:
        qualification(run, 'cuda', args.gpu_check)
        return 0
    if args.dry_run:
        print(json.dumps(dict(step=59500, workers=4, tasks=plan['task_specs']), indent=2))
        return 0
    gate = read(run / 'cpu_qualification.json')
    if gate['status'] != 'passed' or gate['plan_sha256'] != sha(run / 'plan.json'):
        raise ValueError('Run --cpu-check for this exact frozen plan first')
    if args.verify_only:
        print(f'VERIFIED step59500; {len(plan["tasks"])} work items; four GPU workers; no GPU work started')
        return 0
    with (run / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        probe = subprocess.check_output([sys.executable, '-c',
            'import torch; print(torch.cuda.device_count())'], text=True)
        devices = assigned_devices(os.environ.get('CUDA_VISIBLE_DEVICES', ''), int(probe.strip()))
        write(run / 'launch_receipt.json', dict(started_utc=now(), visible_devices=devices,
              plan_sha256=sha(run / 'plan.json'), checkpoint_step=59500, pid=os.getpid()))
        def gpu_gate(slot):
            with (run / f'gpu_qualification_{slot}.log').open('a') as log:
                subprocess.run([sys.executable, '-u', '-B', str(run / 'driver.py'), '--run', str(run),
                    '--gpu-check', str(slot)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[slot]),
                    stdout=log, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(gpu_gate, range(4)))
        success = schedule(run, plan, devices, args.retry_failed)
        write(run / 'COMPLETE.json', dict(status='success' if success else 'incomplete_or_failed',
              finished_utc=now(), plan_sha256=sha(run / 'plan.json'), summary=report(run)['counts']))
        return 0 if success else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
