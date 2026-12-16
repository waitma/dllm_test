"""V14.2 contract-faithful full paper generation evaluation suite.

Reuses all unchanged official benchmark datasets, readers, and scorers from
`scripts/downstream/evaluate_v12_generation_benchmark.py`, `search_v12_cdr_inference.py`,
`search_v12_standard_inference.py`, `search_v12_conditional_inference.py`, and
`scripts/research/v14_diffusion_gen_eval.py`, while strictly enforcing the V14.2
contract:
  - `V142FixedContextDiffusionModel` via `downstream.v13_v14_eval.load_any`
  - `V142DiffusionCollator` (all-`<eos>` trailing fill + `<ab>`/`<nb>`/`<tcr>` type tokens)
  - `sample_v141` (all-`<eos>` post-EOS finalization, zero `<mask>` black-hole tail)

Tasks (fast-first):
  1. `v14_cadd_32step` : Ab 6-CDR & H3, unknown-length H->L / L->H, TCR CDR-b3/a3 (32-step CADD)
  2. `sab23`           : Full SAb23H2 60 Ab x 6 CDRs (1-step argmax paper protocol)
  3. `kong`            : Full Kong 3,127 Ab x 6 CDRs (1-step argmax paper protocol)
  4. `chimera-imgt`    : Full 292 Ab-Ag complexes CDR-H3 design (1-step argmax, official AAR/CAAR)
  5. `tcr-benchmark14` : Full 14 pMHC x (100 stochastic + 1 greedy) TCR-beta generation (32-step CADD)
  6. `pairing_p3`      : Full 500 OAS holdout heavies x 8 lights (32-step CFG=1.5 T=0.1 prefix-3, ImmunoMatch)
  7. `pairing`         : Full 500 OAS holdout heavies x 8 lights (128-step CFG=1.5 T=0.1 prefix-0, ImmunoMatch)

Usage (protenix_abtcr env):
  PYTHONPATH=. /project_c20250601/251105016/conda/envs/protenix_abtcr/bin/python -u \
    scripts/research/distill_v14_2/eval_v14_2_paper_gen.py \
    --checkpoint /abs/path/to/checkpoint \
    --out-dir /abs/path/to/gen_eval \
    --tasks v14_cadd_32step sab23 kong chimera-imgt pairing_p3 pairing
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import pandas as pd
import torch

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import sample_v141
from dllm.pipelines.immune_llada.fixed_chain.v14_2 import V142DiffusionCollator
from downstream import v13_v14_eval as adapter
from downstream.v12_diffusion_eval import SamplingControl
from scripts.downstream import evaluate_v12_generation_benchmark as b
from scripts.downstream import search_v12_cdr_inference as cdr
from scripts.downstream import search_v12_conditional_inference as cond
from scripts.downstream import search_v12_standard_inference as pair
from scripts.research import v14_diffusion_gen_eval as v14_cadd


ALL_TASKS = (
    'v14_cadd_32step',
    'sab23',
    'kong',
    'chimera-imgt',
    'tcr-benchmark14',
    'pairing_p3',
    'pairing',
)
FAST_TASKS = ('v14_cadd_32step', 'sab23', 'kong', 'chimera-imgt')


def _setup_env() -> None:
    for kind in ('kappa', 'lambda'):
        os.environ['IMMUNOMATCH_' + kind.upper() + '_PATH'] = str(
            ROOT / 'data/downstream/immunomatch' / ('immunomatch-' + kind)
        )
    py_bin = str(Path(sys.executable).resolve().parent)
    if py_bin not in os.environ.get('PATH', '').split(os.pathsep):
        os.environ['PATH'] = py_bin + os.pathsep + os.environ.get('PATH', '')


def input_cdr_v142(model, rows):
    records = []
    for row in rows:
        chains = []
        if 'antigen' in row:
            chains.append(BioSeqChain(row['antigen'], 'antigen'))
        for role, key in (('antibody_heavy', 'h'), ('antibody_light', 'l')):
            seq = row['heavy' if key == 'h' else 'light']
            hidden = set(row['mask_' + key])
            if seq:
                chains.append(BioSeqChain(''.join('A' if i in hidden else c for i, c in enumerate(seq)), role))
        records.append(BioSeqRecord(
            chains,
            task_type='antibody_antigen' if 'antigen' in row else 'antibody',
            source='v14_2_paper_gen',
        ))
    batch = V142DiffusionCollator(model.config)(records)
    scope = torch.zeros_like(batch['attention_mask'])
    refs = []
    for i, row in enumerate(rows):
        ref = []
        for role, key in (('antibody_heavy', 'h'), ('antibody_light', 'l')):
            positions = ((batch['role_ids'][i] == CHAIN_ROLE_TO_ID[role]) & batch['residue_mask'][i]).nonzero().flatten()
            seq = row['heavy' if key == 'h' else 'light']
            assert len(positions) == len(seq), 'Truncated CDR condition'
            for idx in row['mask_' + key]:
                scope[i, positions[idx]] = True
                ref.append(row['gold_' + key][idx])
        refs.append(''.join(ref))
    batch['input_ids'].masked_fill_(scope, model.tokenizer.mask_token_id)
    assert scope.any(1).all()
    return model.feature_args(batch), scope, refs


def input_pair_v142(model, heavy: str, length: int, count: int):
    assert 0 < length < model.config.second_chain_capacity
    records = [
        BioSeqRecord(
            [BioSeqChain(heavy, 'antibody_heavy'), BioSeqChain('A' * length, 'antibody_light')],
            task_type='antibody',
            source='v14_2_pairing_reference',
        )
        for _ in range(count)
    ]
    batch = V142DiffusionCollator(model.config)(records)
    scope = batch['residue_mask'] & batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light'])
    slots = batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light']) & batch['attention_mask']
    batch['input_ids'].masked_fill_(scope, model.tokenizer.mask_token_id)
    assert scope.sum(1).eq(length).all()
    # V14.2 contract: all trailing light slots [length:] are <eos>
    assert batch['input_ids'][0, slots[0]][length:].eq(model.tokenizer.eos_token_id).all()
    return model.feature_args(batch), scope, slots


def input_tcr_v142(model, entry: dict, count: int):
    records = [
        BioSeqRecord(
            [
                BioSeqChain(entry['mhc_pseudo'], 'mhc'),
                BioSeqChain(entry['epitope'], 'peptide'),
                BioSeqChain('A', 'tcr_beta'),
                BioSeqChain('A', 'tcr_alpha'),
            ],
            task_type='tcr',
            source='v14_2_tcr_generation',
        )
        for _ in range(count)
    ]
    collator = V142DiffusionCollator(model.config)
    collator.mode = 'generation'
    collator.target_roles = {'tcr_beta', 'tcr_alpha'}
    batch = collator(records)
    scope = batch['target_slot_mask'] & batch['role_ids'].eq(CHAIN_ROLE_TO_ID['tcr_beta'])
    assert scope.sum(1).eq(model.config.first_chain_capacity).all()
    return model.feature_args(batch), scope


def infer_v142(model, features, scope, *, steps: int, temperature: float, continuous: bool,
               greedy: bool, seed: int, fp32: bool = False, allow_eos: bool = False):
    device = next(model.parameters()).device
    features = {k: v.to(device) for k, v in features.items()}
    scope = scope.to(device)
    precision = nullcontext() if fp32 else torch.autocast('cuda', dtype=torch.bfloat16)
    with torch.inference_mode(), precision, b.argmax_proposals(greedy):
        res = sample_v141(
            SamplingControl(model, enabled=continuous),
            features,
            scope,
            steps=steps,
            seed=seed,
            temperature=temperature,
            estimator='weighted',
            algorithm='entropy',
            allow_eos=allow_eos,
        )
    assert torch.equal(res['input_ids'][~scope], features['input_ids'][~scope])
    return res['input_ids'].cpu()


def run_cdr_task(model, task: str, rows: list[dict], out_dir: Path, config: dict) -> dict:
    out = out_dir / task
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'VERIFIED.json').is_file():
        print(f'SKIP_GEN {task}', flush=True)
        return b.read(out / 'metrics.json')
    t0 = time.time()
    print(f'START_GEN {task} (n={len(rows)})', flush=True)
    units = list(b.units(task, rows))
    truth, preds = [], []
    for i, (name, sub, seed) in enumerate(units):
        features, scope, refs = input_cdr_v142(model, sub)
        ids = infer_v142(
            model, features, scope,
            steps=config['steps'], temperature=config['temperature'],
            continuous=config['continuous'], greedy=config['greedy'],
            seed=seed, fp32=(task == 'sab23'), allow_eos=False,
        )
        for j, (row, ref) in enumerate(zip(sub, refs)):
            seq = ''.join(model.tokenizer.token(t) for t in ids[j, scope[j]].tolist())
            assert len(seq) == len(ref) and set(seq) <= set('ACDEFGHIKLMNPQRSTVWY')
            preds.append(dict(
                mode=row['mode'], fold=row['fold'], row=row['row'], key=row['key'],
                reference=ref, sequence=seq, batch_seed=seed, conditions_unchanged=True,
            ))
        truth.extend(sub)
        if (i + 1) % 100 == 0 or i + 1 == len(units):
            print(f'GEN {task} {i + 1}/{len(units)}', flush=True)
    (out / 'predictions.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in preds))
    m = cdr.metrics(truth, preds, task)
    m['elapsed_seconds'] = round(time.time() - t0, 2)
    b.write(out / 'metrics.json', m)
    b.write(out / 'VERIFIED.json', dict(status='passed', task=task, updated_utc=b.now()))
    print(f'DONE_GEN {task} elapsed={m["elapsed_seconds"]}s', flush=True)
    return m


def run_chimera_task(model, rows: list[dict], out_dir: Path, config: dict) -> dict:
    out = out_dir / 'chimera-imgt'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'VERIFIED.json').is_file():
        print('SKIP_GEN chimera-imgt', flush=True)
        return b.read(out / 'metrics.json')
    t0 = time.time()
    print(f'START_GEN chimera-imgt (n={len(rows)})', flush=True)
    preds = []
    for i, row in enumerate(rows):
        attempt_seed = 42 + int(hashlib.sha256(row['complex_id'].encode()).hexdigest()[:8], 16)
        features, scope, _ = input_cdr_v142(model, [b.chimera_row(row)])
        ids = infer_v142(
            model, features, scope,
            steps=config['steps'], temperature=config['temperature'],
            continuous=config['continuous'], greedy=config['greedy'],
            seed=attempt_seed, fp32=False, allow_eos=False,
        )
        seq = ''.join(model.tokenizer.token(t) for t in ids[0, scope[0]].tolist())
        preds.append(dict(
            complex_id=row['complex_id'], candidate=0, pred_sequence=seq,
            status='ok', seed=attempt_seed, conditions_unchanged=True,
        ))
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print(f'GEN chimera-imgt {i + 1}/{len(rows)}', flush=True)
    (out / 'predictions.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in preds))
    m = cond.score('chimera-imgt', rows, preds)
    m['elapsed_seconds'] = round(time.time() - t0, 2)
    b.write(out / 'metrics.json', m)
    b.write(out / 'VERIFIED.json', dict(status='passed', task='chimera-imgt', updated_utc=b.now()))
    print(f'DONE_GEN chimera-imgt elapsed={m["elapsed_seconds"]}s', flush=True)
    return m


def run_pairing_task(model, task: str, rows: list[dict], out_dir: Path, config: dict) -> dict:
    out = out_dir / task
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'VERIFIED.json').is_file():
        print(f'SKIP_GEN {task}', flush=True)
        return b.read(out / 'metrics.json')
    t0 = time.time()
    prefix = int(config.get('prefix', 0))
    print(f'START_GEN {task} (n={len(rows)}, steps={config["steps"]}, cfg={config["cfg"]}, prefix={prefix})', flush=True)
    preds = []
    device = next(model.parameters()).device
    for i, row in enumerate(rows):
        bpath = out / 'batches' / f'{i:05d}.json'
        if bpath.is_file():
            values = b.read(bpath)['records']
        else:
            heavy, ref = row['h_sequence'].replace('-', ''), row['l_sequence'].replace('-', '')
            f, target, slots = input_pair_v142(model, heavy, len(ref), 8)
            drop = f['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy']) & f['position_ids'].ge(1) & f['position_ids'].le(len(heavy))
            if prefix > 0:
                for j in range(8):
                    positions = target[j].nonzero().flatten()[:prefix]
                    f['input_ids'][j, positions] = torch.tensor(
                        model.tokenizer.encode_residues(ref[:prefix]), dtype=f['input_ids'].dtype
                    )
                    target[j, positions] = False
                    drop[j, positions] = True
            assert not (drop & target).any()
            f_dev = {k: v.to(device) for k, v in f.items()}
            scope_dev = target.to(device)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                result = sample_v141(
                    pair.GuidedNative(model, drop, config['cfg']),
                    f_dev,
                    scope_dev,
                    steps=config['steps'],
                    seed=42 + 8 * i,
                    temperature=config['temperature'],
                    estimator='weighted',
                    algorithm='entropy',
                    allow_eos=True,
                )
            assert torch.equal(result['input_ids'][~scope_dev], f_dev['input_ids'][~scope_dev])
            ids = result['input_ids'].cpu()
            values = []
            for j in range(8):
                raw = b.parse(model, ids[j, slots[j]].tolist())
                assert all(x == model.tokenizer.eos_token_id for x in raw['raw_token_ids'][len(ref):])
                if prefix > 0:
                    assert raw['sequence'].startswith(ref[:prefix])
                values.append(dict(
                    row_index=i, variant_idx=j, h_sequence=heavy, raw_l_sequence=ref,
                    gen_l_sequence=raw['sequence'], raw=raw, batch_seed=42 + 8 * i,
                    conditions_unchanged=True,
                ))
            b.write(bpath, dict(records=values))
        preds.extend(values)
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(f'GEN {task} {i + 1}/{len(rows)} ({time.time() - t0:.1f}s)', flush=True)
    (out / 'predictions.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in preds))
    pair.RUN = out_dir
    pair.score(out, rows, list(range(len(rows))), config)
    m = b.read(out / 'metrics.json')
    m['elapsed_seconds'] = round(time.time() - t0, 2)
    b.write(out / 'metrics.json', m)
    b.write(out / 'VERIFIED.json', dict(status='passed', task=task, updated_utc=b.now()))
    print(f'DONE_GEN {task} immunomatch={m.get("gen_immunomatch_mean"):.4f} valid={m.get("gen_valid_rate"):.4f} elapsed={m["elapsed_seconds"]}s', flush=True)
    return m


def run_tcr14_task(model, rows: list[dict], out_dir: Path, config: dict) -> dict:
    from downstream.benchmark.tcr_generation_bench.scoring import extract_cdr3b_anarci, is_valid_cdr3b
    out = out_dir / 'tcr-benchmark14'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'VERIFIED.json').is_file():
        print('SKIP_GEN tcr-benchmark14', flush=True)
        return b.read(out / 'metrics.json')
    t0 = time.time()
    print(f'START_GEN tcr-benchmark14 (n={len(rows)}, steps={config["steps"]}, T={config["temperature"]})', flush=True)
    preds = []
    for i, row in enumerate(rows):
        bpath = out / 'batches' / f'{i:05d}.json'
        if bpath.is_file():
            rec = b.read(bpath)['records']
        else:
            raw = []
            for left in range(0, 100, 8):
                features, scope = input_tcr_v142(model, row, min(8, 100 - left))
                ids = infer_v142(
                    model, features, scope,
                    steps=config['steps'], temperature=config['temperature'],
                    continuous=config['continuous'], greedy=False,
                    seed=42 + left, fp32=False, allow_eos=True,
                )
                raw += [
                    dict(b.parse(model, ids[j, scope[j]].tolist()), candidate_index=left + j, batch_seed=42 + left)
                    for j in range(len(ids))
                ]
            features, scope = input_tcr_v142(model, row, 1)
            ids = infer_v142(
                model, features, scope,
                steps=config['steps'], temperature=config['temperature'],
                continuous=config['continuous'], greedy=True,
                seed=142, fp32=False, allow_eos=True,
            )
            raw.append(dict(b.parse(model, ids[0, scope[0]].tolist()), candidate_index=100, batch_seed=142, categorical_argmax=True))
            extracted = extract_cdr3b_anarci([r['sequence'] if r['eos_found'] else '' for r in raw])
            for item, cdr_seq in zip(raw, extracted):
                item.update(
                    full_sequence=item['sequence'],
                    sequence=cdr_seq if cdr_seq and is_valid_cdr3b(cdr_seq) else '',
                    valid=bool(cdr_seq and is_valid_cdr3b(cdr_seq)),
                )
            rec = [dict(
                pmhc=row['key'],
                sequences=[r['sequence'] for r in raw[:100]],
                greedy=raw[100]['sequence'],
                candidates=raw[:100],
                greedy_raw=raw[100],
                n_requested=100,
                n_valid=sum(r['valid'] for r in raw[:100]),
            )]
            b.write(bpath, dict(records=rec))
        preds.extend(rec)
        print(f'GEN tcr-benchmark14 {i + 1}/{len(rows)} valid={rec[0]["n_valid"]}/100 ({time.time() - t0:.1f}s)', flush=True)
    (out / 'predictions.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in preds))
    m = cond.score('tcr-benchmark14', rows, preds)
    m['elapsed_seconds'] = round(time.time() - t0, 2)
    b.write(out / 'metrics.json', m)
    b.write(out / 'VERIFIED.json', dict(status='passed', task='tcr-benchmark14', updated_utc=b.now()))
    print(f'DONE_GEN tcr-benchmark14 valid_rate={m["selection_metrics"]["valid_rate"]:.4f} d_edit={m["selection_metrics"]["d_edit"]} elapsed={m["elapsed_seconds"]}s', flush=True)
    return m


def run_v14_cadd_32step(model, out_dir: Path) -> dict:
    out = out_dir / 'v14_cadd_32step'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'VERIFIED.json').is_file():
        print('SKIP_GEN v14_cadd_32step', flush=True)
        return b.read(out / 'metrics.json')
    t0 = time.time()
    print('START_GEN v14_cadd_32step (full SAb23H2 + H<->L + TCR CDR3)', flush=True)
    device = next(model.parameters()).device
    m = v14_cadd.generative_validation(model, device, rank=0, world=1, steps=32)
    m['elapsed_seconds'] = round(time.time() - t0, 2)
    b.write(out / 'metrics.json', m)
    b.write(out / 'VERIFIED.json', dict(status='passed', task='v14_cadd_32step', updated_utc=b.now()))
    print(f'DONE_GEN v14_cadd_32step elapsed={m["elapsed_seconds"]}s', flush=True)
    return m


def main() -> None:
    _setup_env()
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--tasks', nargs='+', default=list(ALL_TASKS))
    args = ap.parse_args()

    expanded = []
    for t in args.tasks:
        if t == 'all':
            expanded.extend(ALL_TASKS)
        elif t == 'fast':
            expanded.extend(FAST_TASKS)
        else:
            expanded.append(t)
    tasks = list(dict.fromkeys(expanded))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, identity = adapter.load_any(args.checkpoint, device='cuda')
    model.eval()
    step = int(identity['step'])
    b.write(args.out_dir / 'snapshots.json', {
        str(step): {
            'snapshot': str(args.checkpoint),
            'files': {'model.safetensors': identity['model_sha256']},
        }
    })
    configs = {
        'kong': dict(continuous=False, greedy=True, cfg=0, estimator='weighted', checkpoint=step, steps=1, temperature=1.0),
        'sab23': dict(continuous=False, greedy=True, cfg=0, estimator='weighted', checkpoint=step, steps=1, temperature=1.0),
        'chimera-imgt': dict(continuous=False, greedy=True, cfg=0, estimator='weighted', checkpoint=step, steps=1, temperature=1.0),
        'tcr-benchmark14': dict(continuous=True, greedy=False, cfg=0, estimator='weighted', checkpoint=step, steps=32, temperature=0.3),
        'pairing_p3': dict(continuous=True, greedy=False, cfg=1.5, estimator='weighted', checkpoint=step, steps=32, temperature=0.1, prefix=3),
        'pairing': dict(continuous=True, greedy=False, cfg=1.5, estimator='weighted', checkpoint=step, steps=128, temperature=0.1, prefix=0),
    }
    if not (args.out_dir / 'plan.json').is_file():
        b.write(args.out_dir / 'plan.json', dict(
            frozen_utc=b.now(),
            identity=identity,
            checkpoint=str(args.checkpoint),
            tasks=list(ALL_TASKS),
            configs=configs,
            protocol='v14_2_all_eos_tail_typegate_native_cadd',
        ))

    data = {}
    if any(t in ('kong', 'sab23') for t in tasks):
        d_cdr, _ = cdr.datasets()
        data.update(d_cdr)
    if any(t in ('chimera-imgt', 'tcr-benchmark14') for t in tasks):
        d_cond, _ = cond.datasets()
        data.update(d_cond)
    if any(t in ('pairing', 'pairing_p3') for t in tasks):
        rows_pair = pd.read_csv(b.PAIR_DATA, keep_default_na=False).to_dict('records')
        data['pairing'] = rows_pair
        data['pairing_p3'] = rows_pair

    summary = b.read(args.out_dir / 'summary.json') if (args.out_dir / 'summary.json').is_file() else {}
    print(f'PAPER_GEN_START step={step} sha={identity["model_sha256"][:12]} tasks={tasks}', flush=True)
    for task in tasks:
        if task == 'v14_cadd_32step':
            summary[task] = run_v14_cadd_32step(model, args.out_dir)
        elif task in ('sab23', 'kong'):
            summary[task] = run_cdr_task(model, task, data[task], args.out_dir, configs[task])
        elif task == 'chimera-imgt':
            summary[task] = run_chimera_task(model, data[task], args.out_dir, configs[task])
        elif task == 'tcr-benchmark14':
            summary[task] = run_tcr14_task(model, data[task], args.out_dir, configs[task])
        elif task in ('pairing', 'pairing_p3'):
            summary[task] = run_pairing_task(model, task, data[task], args.out_dir, configs[task])
        else:
            raise ValueError(f'Unknown task: {task}')
        b.write(args.out_dir / 'summary.json', summary)
    print(f'PAPER_GEN_DONE step={step} tasks={list(summary.keys())}', flush=True)


if __name__ == '__main__':
    main()
