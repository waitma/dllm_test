"""Evaluate frozen V12 relation logits on the public, labelled IMMREP25 release.

Activate pllm, then use protenix_abtcr/bin/python -B THIS_FILE --phase prepare,
--phase predict, --phase score, or --phase exposure. Defaults use absolute paths.
Predict never reads labels into model records. No fitting or Kaggle submission.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
DATA = ROOT / 'data/downstream/immrep25/immrep2025_for_release.tsv'
RUN = ROOT / 'output/immrep25_v12_82688_zeroshot_20261115'
CHECKPOINT = ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688'
SOURCE = ROOT / 'output/bert_v12_data_v10_8gpu_vnar_readerfix_20261110/bundle/source'
INDEX = ROOT / 'output/immune_v10_nbheldout_20261106/data/index.json'
INFERENCE_FILES = ('model.safetensors', 'research_config.json', 'immune_config.json',
                   'vocabulary.json', 'run_provenance.json', 'state.json')
DATA_SHA = 'd8fe2c70b015e4594e98d527079ea76c6ec4636c2e1f70428704f1fb8d5bfb2a'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def rows():
    if sha(DATA) != DATA_SHA:
        raise ValueError('IMMREP25 public release changed')
    with DATA.open() as handle:
        result = list(csv.DictReader(handle, delimiter='\t'))
    if len(result) != 10000:
        raise ValueError('Expected all 10000 public release records')
    for row in result:
        for column in ('tcra_trimmed', 'tcrb_trimmed', 'peptide', 'hla_sequence'):
            if not row[column] or set(row[column]) - set('ACDEFGHIKLMNPQRSTVWY'):
                raise ValueError('Invalid observed sequence: ' + column)
        for chain in ('a', 'b'):
            if row['tcr' + chain + '_cdr3'] not in row['tcr' + chain + '_trimmed']:
                raise ValueError('CDR3 absent from provided variable domain')
    groups = Counter((r['hla'], r['peptide']) for r in result)
    positive = Counter((r['hla'], r['peptide']) for r in result if r['label'] == '1')
    if len(groups) != 20 or set(groups.values()) != {500} or set(positive.values()) != {50}:
        raise ValueError('Public release group sizes changed')
    if Counter(r['label'] for r in result) != {'0': 9000, '1': 1000}:
        raise ValueError('Unexpected label counts')
    return result


def audit_source(checkpoint, source):
    """Apply the existing V12 source gate to an explicitly selected frozen tree.

    Path replacement below is solely a digest comparison, never a runtime
    prefix adapter. Imported files keep their actual absolute filesystem paths.
    """
    provenance = read(checkpoint / 'run_provenance.json')
    prefix = provenance['source_root'] + '/'
    historical_root = provenance['source_root'].split('/output/')[0]
    files = {}
    for historical, expected in provenance['sources'].items():
        relative = historical.removeprefix(prefix)
        if not (relative.startswith(('dllm/', 'examples/'))
                or relative == 'scripts/research/immune_v10_data.py'):
            continue
        path = source / relative
        data = path.read_bytes()
        actual = sha(path)
        if relative == 'dllm/pipelines/immune_llada/release_versions.py':
            constants = {}
            for node in ast.parse(data).body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    constants.update({t.id: node.value.value for t in node.targets if isinstance(t, ast.Name)})
            required = dict(MODEL_VERSION='V12', MODEL_ARCHITECTURE='airgen_mint_v12',
                            MODEL_CHECKPOINT_SCHEMA='immune.fixed_chain.v12_airgen.v1')
            if any(constants.get(k) != v for k, v in required.items()):
                raise ValueError('V12 inference constants changed')
            match = 'inference_constants_verified; machine_launch_metadata_unused'
        elif actual == expected:
            match = 'exact'
        elif hashlib.sha256(data.replace(str(ROOT).encode(), historical_root.encode())).hexdigest() == expected:
            match = 'absolute_path_relocation_only'
        else:
            raise ValueError('Inference source differs from training: ' + relative)
        files[relative] = dict(path=str(path), sha256=actual, training_sha256=expected, match=match)
    if 'dllm/pipelines/immune_llada/fixed_chain/v12_airgen.py' not in files:
        raise ValueError('V12 implementation missing from provenance')
    return dict(status='passed', source=str(source), files=files)


def prepare(run, checkpoint, source):
    if (run / 'plan.json').exists():
        raise FileExistsError('Existing immutable plan; use predict/score/exposure')
    data = rows()
    receipt = read(checkpoint / 'checkpoint_receipt.json')
    ranks = receipt['rank_parameter_sha256']
    if (receipt['status'] != 'complete' or receipt['world_size'] != 8
            or len(ranks) != 8 or len(set(ranks)) != 1):
        raise ValueError('Incomplete distributed checkpoint')
    for name in INFERENCE_FILES:
        if sha(checkpoint / name) != receipt['files'][name]:
            raise ValueError('Changed checkpoint: ' + name)
    if read(checkpoint / 'state.json')['step'] != receipt['step']:
        raise ValueError('Checkpoint cursor mismatch')
    audit = audit_source(checkpoint, source)
    write(run / 'training_source_audit.json', audit)
    plan = dict(schema='immune.immrep25.zero_shot.v1', created_utc=now(),
        checkpoint=str(checkpoint), step=receipt['step'], model_sha256=receipt['files']['model.safetensors'],
        inference_files={name: receipt['files'][name] for name in INFERENCE_FILES},
        source=str(source), source_audit_sha256=sha(run / 'training_source_audit.json'),
        script=str(Path(__file__).resolve()), script_sha256=sha(__file__),
        data=str(DATA), data_sha256=DATA_SHA, n_rows=len(data), n_pmhc=20,
        input_columns=['tcra_trimmed', 'tcrb_trimmed', 'peptide', 'hla_sequence'],
        mhc_input='full HLA sequence verbatim; no lookup or cropping',
        receptor_input='provided paired variable domains verbatim; no synthetic completion',
        relation_input='both presentation and recognition tokens MASK, as training hide_relation',
        score='recognition logit(binding) minus logit(nonbinding); higher predicts positive',
        query='last of exactly two relations: pMHC-to-TCR recognition, not MHC-to-peptide presentation',
        selection='82688 chosen before IMMREP25 scores; existing training/development selected checkpoint',
        fitting=False, test_time_clustering=False, score_direction_tuning=False,
        precision='CUDA BF16 autocast; FP32 logits before margin subtraction',
        metric='mean over 20 pMHCs of sklearn roc_auc_score(max_fpr=0.1), McClish standardized',
        comparison_scope='full public labelled release; NOT original Kaggle private leaderboard subset',
        pretraining_index=str(INDEX), pretraining_index_sha256=sha(INDEX))
    write(run / 'plan.json', plan)
    print(json.dumps(dict(status='prepared', plan=str(run / 'plan.json'), step=plan['step'])), flush=True)


def bound_plan(run):
    plan = read(run / 'plan.json')
    if plan['script_sha256'] != sha(__file__) or plan['data_sha256'] != sha(DATA):
        raise ValueError('Frozen script/data changed')
    if plan['source_audit_sha256'] != sha(run / 'training_source_audit.json'):
        raise ValueError('Source audit changed')
    for info in read(run / 'training_source_audit.json')['files'].values():
        if sha(info['path']) != info['sha256']:
            raise ValueError('Frozen inference source changed: ' + info['path'])
    return plan


def predict(run, batch_size):
    import numpy as np
    import torch
    plan = bound_plan(run)
    checkpoint, source = Path(plan['checkpoint']), Path(plan['source'])
    for name, expected in plan['inference_files'].items():
        if sha(checkpoint / name) != expected:
            raise ValueError('Checkpoint file changed: ' + name)
    sys.path.insert(0, str(source))
    from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Model, V12Collator
    torch.set_num_threads(4)
    model = V12Model.from_pretrained(checkpoint).to('cuda').eval().requires_grad_(False)
    if sum(p.numel() for p in model.parameters()) != 77476073:
        raise ValueError('Expected 77M V12 architecture')
    collator = V12Collator(model.config, hide_relation=True)
    tok = model.tokenizer
    binding, nonbinding = tok.special_id('<binding>'), tok.special_id('<nonbinding>')

    def record(row):
        return BioSeqRecord([
            BioSeqChain(row['hla_sequence'], 'mhc'),
            BioSeqChain(row['peptide'], 'peptide'),
            BioSeqChain(row['tcrb_trimmed'], 'tcr_beta'),
            BioSeqChain(row['tcra_trimmed'], 'tcr_alpha'),
        ], task_type='tcr_pmhc', source='immrep25_public_zero_shot')

    def features(records):
        batch = collator(records)
        relations = batch['relation_mask']
        if not relations.sum(1).eq(2).all() or not batch['input_ids'][relations].eq(tok.mask_token_id).all():
            raise ValueError('Expected two hidden relation tokens per pMHC query')
        positions = torch.arange(relations.shape[1]).expand_as(relations).masked_fill(~relations, -1).max(1).values
        # The recognition relation immediately precedes the receptor block.
        for i, pos in enumerate(positions.tolist()):
            if (batch['input_ids'][i, pos + 1] != tok.special_id('<prots>')
                    or batch['input_ids'][i, pos + 2] != tok.special_id('<tcr>')):
                raise ValueError('Selected edge is not pMHC-to-TCR recognition')
        if 'scope_ids' in batch or 'family_labels' in batch:
            raise ValueError('Unexpected V12 input')
        return model.feature_args(batch), positions, batch

    data = rows()
    sample = record(data[0])
    variants = [replace(sample, labels={'relation': label}) for label in ('binding', 'nonbinding', 'unknown')]
    inputs, positions, batch = features(variants)
    for key, value in inputs.items():
        if any(not torch.equal(value[0], value[i]) for i in (1, 2)):
            raise ValueError('Gold label changed encoder inputs: ' + key)
    for role, column in [('mhc', 'hla_sequence'), ('peptide', 'peptide'),
                         ('tcr_beta', 'tcrb_trimmed'), ('tcr_alpha', 'tcra_trimmed')]:
        mask = batch['residue_mask'][0] & batch['role_ids'][0].eq(CHAIN_ROLE_TO_ID[role])
        if batch['input_ids'][0, mask].tolist() != tok.encode_residues(data[0][column]):
            raise ValueError('Observed input cropped or altered: ' + role)
    gpu = {key: value.to('cuda') for key, value in inputs.items()}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        logits, _ = model.denoise(**gpu)
    margins = logits[torch.arange(3, device='cuda'), positions.to('cuda')].float()
    margins = (margins[:, binding] - margins[:, nonbinding]).cpu().numpy()
    if not np.isfinite(margins).all() or np.max(np.abs(margins - margins[0])) > 1e-5:
        raise ValueError('Nonfinite or label-dependent score')
    active = {}
    for name, module in tuple(sys.modules.items()):
        filename = getattr(module, '__file__', None)
        if filename and name.split('.')[0] in ('dllm', 'examples') and filename.endswith('.py'):
            path = Path(filename).resolve()
            if not path.is_relative_to(source):
                raise ValueError('Inference imported live workspace code: ' + str(path))
            active[name] = dict(path=str(path), sha256=sha(path))
    write(run / 'cuda_checks.json', dict(status='passed', parameter_count=77476073,
        label_invariant_features_and_scores=True, observed_sequences_preserved=True,
        hidden_presentation_and_recognition=True, correct_recognition_query=True,
        no_fitting=True, active_model_modules=active, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(), check_margins=margins.tolist()))
    output = run / 'predictions.csv'
    if output.exists():
        raise FileExistsError('Predictions already complete; use score')
    partial = run / 'predictions.partial.csv'
    completed = []
    if partial.exists():
        completed = list(csv.DictReader(partial.open()))
        if [int(r['row_index']) for r in completed] != list(range(len(completed))):
            raise ValueError('Invalid partial predictions')
    started = time.monotonic()
    with partial.open('a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['row_index', 'hla', 'peptide', 'margin'])
        if not completed:
            writer.writeheader()
        for start in range(len(completed), len(data), batch_size):
            subset = data[start:start + batch_size]
            records = [record(r) for r in subset]
            inputs, pos, _ = features(records)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                logits, _ = model.denoise(**{key: value.to('cuda') for key, value in inputs.items()})
            selected = logits[torch.arange(len(subset), device='cuda'), pos.to('cuda')].float()
            values = (selected[:, binding] - selected[:, nonbinding]).cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite prediction')
            for index, (row, value) in enumerate(zip(subset, values), start):
                writer.writerow(dict(row_index=index, hla=row['hla'], peptide=row['peptide'], margin=float(value)))
            handle.flush()
            done = start + len(subset)
            if start == len(completed) or done % 512 == 0 or done == len(data):
                status = dict(status='predicting', completed=done, total=len(data), elapsed_seconds=time.monotonic()-started)
                write(run / 'status.json', status)
                print(json.dumps(status), flush=True)
    partial.replace(output)
    write(run / 'prediction_receipt.json', dict(status='complete', completed_utc=now(),
        plan_sha256=sha(run / 'plan.json'), predictions_sha256=sha(output), rows=len(data),
        cuda_checks_sha256=sha(run / 'cuda_checks.json'), peak_memory_bytes=torch.cuda.max_memory_allocated()))


def score(run):
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    plan = bound_plan(run)
    receipt = read(run / 'prediction_receipt.json')
    if receipt['plan_sha256'] != sha(run / 'plan.json') or receipt['predictions_sha256'] != sha(run / 'predictions.csv'):
        raise ValueError('Prediction binding changed')
    data = rows()
    predictions = list(csv.DictReader((run / 'predictions.csv').open()))
    if len(predictions) != len(data):
        raise ValueError('Predictions do not cover full dataset')
    for i, (row, pred) in enumerate(zip(data, predictions)):
        if int(pred['row_index']) != i or (row['hla'], row['peptide']) != (pred['hla'], pred['peptide']):
            raise ValueError('Prediction row alignment changed')
    y = np.array([int(r['label']) for r in data])
    s = np.array([float(r['margin']) for r in predictions])
    groups = np.array([r['hla'] + '|' + r['peptide'] for r in data])
    sys.path.insert(0, str(ROOT))
    from downstream.benchmark.common.metrics import binding_metrics
    metrics = binding_metrics(y, s, groups)
    independent = []
    for group in sorted(set(groups)):
        mask = groups == group
        independent.append(float(roc_auc_score(y[mask], s[mask], max_fpr=.1)))
    if abs(metrics['macro_auc01'] - float(np.mean(independent))) > 1e-12:
        raise ValueError('Macro partial AUC failed independent verification')
    controls = dict(constant_macro_auc01=float(roc_auc_score(y, np.zeros_like(s), max_fpr=.1)),
                    oracle_macro_auc01=float(roc_auc_score(y, y, max_fpr=.1)),
                    constant_average_precision=float(average_precision_score(y, np.zeros_like(s))))
    assert controls == dict(constant_macro_auc01=.5, oracle_macro_auc01=1., constant_average_precision=.1)
    result = dict(status='complete', completed_utc=now(), model_step=plan['step'],
        model_sha256=plan['model_sha256'], plan_sha256=sha(run / 'plan.json'),
        predictions_sha256=sha(run / 'predictions.csv'), data_sha256=DATA_SHA,
        rows=len(data), positive=int(y.sum()), negative=int((1-y).sum()),
        protocol='zero-shot native recognition margin; paired variable TCR + peptide + full HLA',
        fitting=False, leaderboard_comparable=False,
        comparison_scope=plan['comparison_scope'], metrics=metrics, controls=controls,
        verification=dict(row_alignment=True, all_rows_scored=True, finite_predictions=bool(np.isfinite(s).all()),
            independent_per_pmhc_sklearn_match=True, positive_score_direction_fixed_before_scoring=True))
    write(run / 'metrics.json', result)
    write(run / 'status.json', dict(status='complete', completed_utc=now(), rows=len(data)))
    print(json.dumps({k: v for k, v in metrics.items() if k != 'per_epitope'}), flush=True)


def scan_exposure(spec):
    """Hash each original shard, inspect only indexed rows matching a test peptide."""
    import numpy as np
    shard, peptides = spec
    offsets = np.load(shard['index'], allow_pickle=False)
    if len(offsets) != shard['records'] or sha(shard['index']) != shard['index_sha256']:
        raise ValueError('Training membership changed')
    pattern = re.compile(b'|'.join(p.encode() for p in peptides))
    h = hashlib.sha256()
    counts, hits = Counter(), Counter()
    cursor = position = 0
    with Path(shard['path']).open('rb') as handle:
        for raw in handle:
            h.update(raw)
            selected = cursor < len(offsets) and position == int(offsets[cursor])
            if selected:
                cursor += 1
                if pattern.search(raw):
                    row = json.loads(raw)
                    for role, sequence in zip(row['chain_roles'], row['chains']):
                        if role == 'peptide' and sequence in peptides:
                            hits[sequence] += 1
                            counts[row.get('labels', {}).get('relation', 'unlabelled')] += 1
            position += len(raw)
    if cursor != len(offsets) or h.hexdigest() != shard['sha256']:
        raise ValueError('Indexed training shard changed: ' + shard['path'])
    return dict(path=shard['path'], split=shard['split'], records=cursor, sha256=h.hexdigest(),
                peptide_hits=dict(hits), relation_labels=dict(counts))


def exposure(run, workers):
    plan = bound_plan(run)
    if sha(INDEX) != plan['pretraining_index_sha256']:
        raise ValueError('Pretraining data index changed')
    peptides = sorted({r['peptide'] for r in rows()})
    index = read(INDEX)
    # All indexed shards, including non-TCR context, are scanned and hashed.
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(scan_exposure, [(s, peptides) for s in index['shards']]):
            results.append(result)
            if len(results) % 40 == 0:
                print(json.dumps(dict(exposure_shards=len(results), total=len(index['shards']))), flush=True)
    counts = {}
    for split in ('train', 'valid'):
        hits = Counter()
        for result in results:
            if result['split'] == split:
                hits.update(result['peptide_hits'])
        counts[split] = dict(records=sum(r['records'] for r in results if r['split'] == split),
                             distinct_test_peptides=len(hits), peptide_row_hits=dict(hits))
    write(run / 'pretraining_exposure.json', dict(status='complete', completed_utc=now(),
        index=str(INDEX), index_sha256=sha(INDEX), splits=counts, shards=results,
        scope='exact peptide-chain sequence in all indexed V10 train/valid rows; no corpus removal',
        limitations='No near-neighbour or receptor-only exposure claim; index membership is not batch-use proof'))
    print(json.dumps(counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare', 'predict', 'score', 'exposure'), required=True)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if any(not p.is_absolute() for p in (args.run, args.checkpoint, args.source)):
        parser.error('Absolute paths are required')
    if args.phase == 'prepare':
        prepare(args.run, args.checkpoint, args.source)
    elif args.phase == 'predict':
        predict(args.run, args.batch_size)
    elif args.phase == 'score':
        score(args.run)
    else:
        exposure(args.run, args.workers)


if __name__ == '__main__':
    main()
