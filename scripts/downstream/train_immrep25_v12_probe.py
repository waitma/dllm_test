"""Train/validate a frozen-V12 IMMREP25 probe, then score its held-out test set.

Activate pllm. Use protenix_abtcr/bin/python -B THIS_FILE --phase prepare,
encode-train, fit, encode-test, or evaluate, in that order. All defaults are
absolute. Only supervised heads are trained; the base checkpoint is read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import evaluate_immrep25_v12 as zero

RUN = ROOT / 'output/downstream_generation/immrep25_v12_82688_supervised_20261115'
RAW = ROOT / 'data/downstream/immrep25/training_raw'
HLA = ROOT / 'data/tcr/PIRD_alt/tcrpmhcdataset/refs/2field_hla_consensus_seqs.csv'
HELPER = ROOT / 'downstream/benchmark/tcr_binding/run_retrained_ours.py'
AA = set('ACDEFGHIKLMNPQRSTVWY')
FIELDS = ['row_id', 'partition', 'alpha', 'beta', 'peptide', 'hla', 'mhc',
          'cdr3a', 'cdr3b', 'label', 'source']


def now():
    return datetime.now(timezone.utc).isoformat()


def save_csv(path, records):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)


def load_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def receptor(row):
    return row['cdr3a'], row['cdr3b']


def known_key(row):
    return row['cdr3a'], row['cdr3b'], row['peptide'], row['hla']


def prepare(run):
    import numpy as np
    if (run / 'plan.json').exists():
        raise FileExistsError('Immutable plan already exists')
    run.mkdir(parents=True, exist_ok=True)
    references = defaultdict(set)
    for row in load_csv(HLA):
        references[row['Allele']].add(row['Full Sequence'])
    hla = {name: next(iter(values)) for name, values in references.items()
           if len(values) == 1 and not (set(next(iter(values))) - AA)}
    # Independently corroborate the public Kaggle mirror against primary data.
    author_keys = {(r['CDR3a_extended'], r['CDR3b_extended'], r['Peptide'], r['HLA'])
                   for r in load_csv(RAW / 'iedb_positives_author.csv')}
    official_vdjdb = set()
    with ZipFile(RAW / 'vdjdb-2025-02-21.zip') as archive:
        name = next(n for n in archive.namelist() if n.endswith('/vdjdb_full.txt'))
        import io
        for r in csv.DictReader(io.TextIOWrapper(archive.open(name)), delimiter='\t'):
            if r['species'] == 'HomoSapiens' and r['mhc.class'] == 'MHCI':
                official_vdjdb.add((r['cdr3.alpha'], r['cdr3.beta'], r['antigen.epitope'], r['mhc.a']))
    test = zero.rows()
    test_peptides = {r['peptide'] for r in test}
    test_receptors = {(r['tcra_cdr3'], r['tcrb_cdr3']) for r in test}
    counters, positives, seen = Counter(), [], set()
    for filename, primary in [('iedb_positives.csv', author_keys), ('vdjdb_positives.csv', official_vdjdb)]:
        for source_index, r in enumerate(load_csv(RAW / filename)):
            counters['raw/' + filename] += 1
            vdjdb = filename == 'vdjdb_positives.csv'
            row = dict(alpha=r['TCRa'], beta=r['TCRb'], peptide=r['Peptide'], hla=r['HLA'],
                       cdr3a=r['CDR3a' if vdjdb else 'CDR3a_extended'],
                       cdr3b=r['CDR3b' if vdjdb else 'CDR3b_extended'], label='1', source=filename)
            if known_key(row) not in primary:
                counters['excluded/primary_source_not_corroborated'] += 1
                continue
            if vdjdb:
                # The released VDJdb CDR3 columns already contain the anchors.
                # The supplied reconstruction incorrectly wraps another C/F.
                # Remove exactly that documented wrapper, using the original
                # fixed-release CDR3 as the authoritative replacement.
                for chain, column in [('a', 'alpha'), ('b', 'beta')]:
                    extended = r['CDR3' + chain + '_extended']
                    original = row['cdr3' + chain]
                    if extended == 'C' + original + 'F' and row[column].count(extended) == 1:
                        row[column] = row[column].replace(extended, original, 1)
                        counters['corrected/vdjdb_artificial_anchor_wrapper/' + chain] += 1
            if any(not row[k] or set(row[k]) - AA for k in ('alpha', 'beta', 'peptide', 'cdr3a', 'cdr3b')):
                counters['excluded/missing_or_nonstandard_sequence'] += 1
                continue
            if row['cdr3a'] not in row['alpha'] or row['cdr3b'] not in row['beta']:
                counters['excluded/cdr3_not_in_provided_variable_domain'] += 1
                continue
            if len(row['alpha']) + 1 > 135 or len(row['beta']) + 1 > 167:
                counters['excluded/receptor_capacity'] += 1
                continue
            if row['hla'] not in hla:
                counters['excluded/no_exact_unique_full_HLA_reference'] += 1
                continue
            if row['peptide'] in test_peptides or receptor(row) in test_receptors:
                counters['excluded/test_peptide_or_paired_CDR3_overlap'] += 1
                continue
            row['mhc'] = hla[row['hla']]
            key = row['alpha'], row['beta'], row['peptide'], row['hla']
            if key in seen:
                counters['excluded/duplicate_model_visible_positive'] += 1
                continue
            seen.add(key)
            row['row_id'] = filename + ':' + str(source_index)
            positives.append(row)
    if not positives:
        raise ValueError('No corroborated paired human training records')
    # Global peptide separation also prevents the same peptide crossing HLAs.
    peptides = sorted({r['peptide'] for r in positives})
    rng = np.random.default_rng(42)
    order = rng.permutation(len(peptides))
    val_peptides = {peptides[i] for i in order[:max(2, int(np.ceil(.2 * len(peptides))))]}
    valid_receptors = {receptor(r) for r in positives if r['peptide'] in val_peptides}
    known = author_keys | official_vdjdb | {known_key(r) for r in positives}
    partitions = {'train': [], 'valid': []}
    for row in positives:
        part = 'valid' if row['peptide'] in val_peptides else 'train'
        if part == 'train' and receptor(row) in valid_receptors:
            counters['excluded/train_receptor_seen_in_validation'] += 1
            continue
        partitions[part].append(dict(row, partition=part))
    # Match one shuffled-receptor negative to each positive within its own
    # partition and HLA; these are assumed negatives, not experimental labels.
    output = []
    for part, positive_rows in partitions.items():
        pools = defaultdict(set)
        for row in positive_rows:
            pools[row['hla']].add(row['peptide'])
        pools = {h: sorted(p) for h, p in pools.items()}
        used_negative = set()
        for row in sorted(positive_rows, key=lambda r: r['row_id']):
            candidates = [p for p in pools[row['hla']]
                          if (row['cdr3a'], row['cdr3b'], p, row['hla']) not in known
                          and (row['alpha'], row['beta'], p, row['hla']) not in used_negative]
            if not candidates:
                counters['excluded/no_same_HLA_partition_negative/' + part] += 1
                continue
            peptide = candidates[int(rng.integers(len(candidates)))]
            used_negative.add((row['alpha'], row['beta'], peptide, row['hla']))
            output.append(row)
            output.append(dict(row, peptide=peptide, label='0', source='synthetic_same_HLA_swap',
                               row_id=row['row_id'] + ':negative'))
    sets = {p: [r for r in output if r['partition'] == p] for p in ('train', 'valid')}
    if not all(sets.values()):
        raise ValueError('Empty training/validation partition')
    assert not ({r['peptide'] for r in sets['train']} & {r['peptide'] for r in sets['valid']})
    assert not ({receptor(r) for r in sets['train']} & {receptor(r) for r in sets['valid']})
    assert not ({r['peptide'] for r in output} & test_peptides)
    assert not ({receptor(r) for r in output} & test_receptors)
    assert all(known_key(r) not in known for r in output if r['label'] == '0')
    for part, records in sets.items():
        counters[part + '/rows'] = len(records)
        counters[part + '/positive'] = sum(r['label'] == '1' for r in records)
        counters[part + '/unique_peptides'] = len({r['peptide'] for r in records})
        counters[part + '/unique_HLA'] = len({r['hla'] for r in records})
    save_csv(run / 'train_valid.csv', output)
    test_output = [dict(row_id=str(i), partition='test', alpha=r['tcra_trimmed'], beta=r['tcrb_trimmed'],
                       peptide=r['peptide'], hla='HLA-' + r['hla'], mhc=r['hla_sequence'],
                       cdr3a=r['tcra_cdr3'], cdr3b=r['tcrb_cdr3'], label=r['label'], source='official_Adaptive_release')
                   for i, r in enumerate(test)]
    save_csv(run / 'test.csv', test_output)
    audit = zero.audit_source(zero.CHECKPOINT, zero.SOURCE)
    zero.write(run / 'training_source_audit.json', audit)
    inputs = [RAW / n for n in ('iedb_positives.csv', 'vdjdb_positives.csv', 'iedb_positives_author.csv',
                                'vdjdb-2025-02-21.zip', 'download_receipt.json')]
    inputs += [HLA, zero.DATA]
    plan = dict(schema='immune.immrep25.frozen_v12_mlp.v1', created_utc=now(),
        checkpoint=str(zero.CHECKPOINT), step=82688, source=str(zero.SOURCE),
        base_inference_files={n: zero.sha(zero.CHECKPOINT / n) for n in zero.INFERENCE_FILES},
        script=str(Path(__file__).resolve()), script_sha256=zero.sha(__file__),
        code_sha256={str(p): zero.sha(p) for p in (Path(zero.__file__), HELPER,
            ROOT / 'downstream/benchmark/common/metrics.py')},
        inputs_sha256={str(p): zero.sha(p) for p in inputs},
        source_audit_sha256=zero.sha(run / 'training_source_audit.json'),
        train_valid_sha256=zero.sha(run / 'train_valid.csv'), test_sha256=zero.sha(run / 'test.csv'),
        counts=dict(counters), source_policy='Kaggle mirror; retain rows corroborated by official author IEDB or fixed 2025-02-21 VDJdb release',
        split='seed42; global 20% unique peptide holdout; remove train paired-CDR3 seen in validation; test peptide/paired-CDR3 disjoint',
        negative_policy='1:1 same-HLA, within-partition peptide swaps; exclude all retained known positives; synthetic assumed nonbinders',
        feature_protocol='frozen original V12; hide both relations; mean final hidden over observed residue tokens including MHC/peptide/receptors',
        input_policy='IEDB variable domains verbatim; VDJdb remove exact extra C/F wrapper around fixed-release CDR3; exact allele full-HLA reference; no cropping or imputation',
        head=dict(seeds=[1, 2, 3], hidden=256, dropout=.3, learning_rate=1e-3, weight_decay=1e-5,
                  batch_size=512, max_epochs=200, patience=15, val_fraction=.2),
        selection='early stop independently by held-out validation BCE only; fixed 3-seed probability ensemble',
        fitting_scope='MLP only; no V12 parameter updates; train-only feature normalization',
        test_scope='all 10000 public labelled release rows; original private leaderboard not reproduced',
        prior_test_exposure='native zero-shot results already observed; no hyperparameter search in this supervised run')
    zero.write(run / 'plan.json', plan)
    zero.write(run / 'status.json', dict(status='prepared', counts=dict(counters)))
    print(json.dumps(dict(status='prepared', counts=dict(counters))), flush=True)


def check(run):
    p = zero.read(run / 'plan.json')
    if zero.sha(__file__) != p['script_sha256']:
        raise ValueError('Frozen training runner changed')
    for group in ('code_sha256', 'inputs_sha256'):
        for path, digest in p[group].items():
            if zero.sha(path) != digest:
                raise ValueError('Bound input changed: ' + path)
    for name in ('train_valid', 'test'):
        if zero.sha(run / (name + '.csv')) != p[name + '_sha256']:
            raise ValueError('Prepared data changed')
    for name, digest in p['base_inference_files'].items():
        if zero.sha(Path(p['checkpoint']) / name) != digest:
            raise ValueError('Original V12 checkpoint changed')
    if zero.sha(run / 'training_source_audit.json') != p['source_audit_sha256']:
        raise ValueError('Frozen source audit changed')
    for info in zero.read(run / 'training_source_audit.json')['files'].values():
        if zero.sha(info['path']) != info['sha256']:
            raise ValueError('Frozen inference source changed')
    return p


def encode(run, part, batch_size):
    import numpy as np
    import torch
    p = check(run)
    if part == 'test' and not (run / 'fit_complete.json').exists():
        raise ValueError('Finish validation-selected training before encoding test inputs')
    records = load_csv(run / ('train_valid.csv' if part == 'train' else 'test.csv'))
    dest = run / (part + '_features.npy')
    receipt = run / (part + '_features.json')
    if receipt.exists():
        if zero.read(receipt)['sha256'] != zero.sha(dest):
            raise ValueError('Feature cache changed')
        return
    sys.path.insert(0, p['source'])
    from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Model, V12Collator
    from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord, CHAIN_ROLE_TO_ID
    from dataclasses import replace
    torch.set_num_threads(4)
    model = V12Model.from_pretrained(p['checkpoint']).to('cuda').eval().requires_grad_(False)
    assert sum(q.numel() for q in model.parameters()) == 77476073
    collator = V12Collator(model.config, hide_relation=True)

    def record(row):
        return BioSeqRecord([BioSeqChain(row['mhc'], 'mhc'), BioSeqChain(row['peptide'], 'peptide'),
                             BioSeqChain(row['beta'], 'tcr_beta'), BioSeqChain(row['alpha'], 'tcr_alpha')],
                            task_type='tcr_pmhc', source='immrep25_supervised_frozen')

    def pool(rows, validate=False):
        batch = collator(rows)
        relation = batch['relation_mask']
        assert relation.sum(1).eq(2).all()
        assert batch['input_ids'][relation].eq(model.tokenizer.mask_token_id).all()
        inputs = model.feature_args(batch)
        if validate:
            assert all(torch.equal(v[0], v[1]) for v in inputs.values())
            for role, column in [('mhc', 'mhc'), ('peptide', 'peptide'), ('tcr_beta', 'beta'), ('tcr_alpha', 'alpha')]:
                mask = batch['residue_mask'][0] & batch['role_ids'][0].eq(CHAIN_ROLE_TO_ID[role])
                assert batch['input_ids'][0, mask].tolist() == model.tokenizer.encode_residues(records[0][column])
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            _, hidden = model.denoise(**{k: v.to('cuda') for k, v in inputs.items()}, output_hidden_states=True)
        observed = (batch['attention_mask'] & batch['residue_mask']).to('cuda')
        values = hidden.float().masked_fill(~observed[..., None], 0.).sum(1) / observed.sum(1, keepdim=True)
        return values.cpu().numpy()

    sample = record(records[0])
    vectors = pool([replace(sample, labels={'relation': label}) for label in ('binding', 'nonbinding')], True)
    assert np.isfinite(vectors).all() and np.max(np.abs(vectors[0] - vectors[1])) < 1e-5
    for name, module in tuple(sys.modules.items()):
        filename = getattr(module, '__file__', None)
        if filename and name.split('.')[0] in ('dllm', 'examples'):
            if not Path(filename).resolve().is_relative_to(Path(p['source'])):
                raise ValueError('Imported live model source: ' + filename)
    partial = run / (part + '_features.partial.npy')
    progress = run / (part + '_encoding_progress.json')
    start = zero.read(progress)['completed'] if partial.exists() and progress.exists() else 0
    features = np.lib.format.open_memmap(partial, mode='r+' if start else 'w+', dtype=np.float32,
                                       shape=(len(records), 1280))
    started = time.monotonic()
    for i in range(start, len(records), batch_size):
        stop = min(i + batch_size, len(records))
        values = pool([record(r) for r in records[i:stop]])
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite features')
        features[i:stop] = values
        if i == start or stop % 512 == 0 or stop == len(records):
            features.flush()
            state = dict(status='encoding_' + part, completed=stop, total=len(records), seconds=time.monotonic()-started)
            zero.write(progress, state)
            zero.write(run / 'status.json', state)
            print(json.dumps(state), flush=True)
    features.flush()
    del features
    partial.replace(dest)
    zero.write(receipt, dict(status='complete', sha256=zero.sha(dest), rows=len(records), dim=1280,
        plan_sha256=zero.sha(run / 'plan.json'), label_invariant=True, observed_inputs_preserved=True,
        base_checkpoint_unchanged=zero.sha(Path(p['checkpoint']) / 'model.safetensors') == p['base_inference_files']['model.safetensors']))


def fit(run):
    import numpy as np
    import torch
    from sklearn.metrics import log_loss, roc_auc_score, average_precision_score
    p = check(run)
    sys.path.insert(0, str(ROOT))
    from downstream.benchmark.tcr_binding.run_retrained_ours import train_head, predict_head
    torch.set_num_threads(4)
    receipt = zero.read(run / 'train_features.json')
    assert zero.sha(run / 'train_features.npy') == receipt['sha256']
    x = np.load(run / 'train_features.npy', mmap_mode='r')
    data = load_csv(run / 'train_valid.csv')
    y = np.array([int(r['label']) for r in data])
    mask = np.array([r['partition'] == 'valid' for r in data])
    history = {}
    for seed in p['head']['seeds']:
        path = run / ('head_seed' + str(seed) + '.pt')
        if path.exists():
            raise FileExistsError('Existing head; do not overwrite fitted training')
        args = {k: v for k, v in p['head'].items() if k != 'seeds'}
        head = train_head(x, np.arange(len(data)), y, seed=seed, validation_mask=mask, **args)
        pred = predict_head(head, x, np.flatnonzero(mask), batch_size=4096)
        valid_loss = float(log_loss(y[mask], pred))
        if abs(valid_loss - head['best_val_loss']) > 3e-5:
            raise ValueError('Saved best head does not reproduce validation loss')
        mean = np.asarray(x[~mask], dtype=np.float64).mean(0).astype(np.float32)
        assert np.allclose(mean, head['feature_mean'], atol=1e-6, rtol=0)
        torch.save(dict(plan_sha256=zero.sha(run / 'plan.json'), feature_sha256=receipt['sha256'], head=head), path)
        history[str(seed)] = dict(best_validation_bce=valid_loss, epochs_run=head['epochs_run'],
            validation_auroc=float(roc_auc_score(y[mask], pred)), validation_ap=float(average_precision_score(y[mask], pred)),
            head_sha256=zero.sha(path), history=head['history'])
        np.save(run / ('validation_seed' + str(seed) + '.npy'), pred)
        zero.write(run / 'fit_progress.json', dict(status='training', completed_seeds=history))
    assert zero.sha(run / 'train_features.npy') == receipt['sha256']
    zero.write(run / 'fit_complete.json', dict(status='complete', completed_utc=now(),
        plan_sha256=zero.sha(run / 'plan.json'), seeds=history, backbone_updated=False,
        normalization_train_only=True, selection_test_labels_used=False))
    print(json.dumps(dict(status='trained', validation={k: {a: b for a, b in v.items() if a != 'history'} for k, v in history.items()})), flush=True)


def evaluate(run):
    import numpy as np
    import torch
    from sklearn.metrics import roc_auc_score
    p = check(run)
    sys.path.insert(0, str(ROOT))
    from downstream.benchmark.tcr_binding.run_retrained_ours import predict_head
    from downstream.benchmark.common.metrics import binding_metrics
    torch.set_num_threads(4)
    fits = zero.read(run / 'fit_complete.json')
    assert fits['plan_sha256'] == zero.sha(run / 'plan.json') and not fits['selection_test_labels_used']
    data = load_csv(run / 'test.csv')
    features = np.load(run / 'test_features.npy', mmap_mode='r')
    assert zero.sha(run / 'test_features.npy') == zero.read(run / 'test_features.json')['sha256']
    y = np.array([int(r['label']) for r in data])
    groups = np.array([r['hla'] + '|' + r['peptide'] for r in data])
    scores, per_seed = [], {}
    for seed in p['head']['seeds']:
        path = run / ('head_seed' + str(seed) + '.pt')
        assert zero.sha(path) == fits['seeds'][str(seed)]['head_sha256']
        packet = torch.load(path, map_location='cpu', weights_only=False)
        assert packet['plan_sha256'] == zero.sha(run / 'plan.json')
        values = predict_head(packet['head'], features, np.arange(len(data)), batch_size=4096)
        assert np.isfinite(values).all()
        scores.append(values)
        per_seed[str(seed)] = binding_metrics(y, values, groups)
    mean = np.mean(scores, axis=0, dtype=np.float64)
    metrics = binding_metrics(y, mean, groups)
    with (run / 'test_predictions.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['row_index', 'hla', 'peptide', 'label', 'seed1', 'seed2', 'seed3', 'ensemble'])
        for i, row in enumerate(data):
            writer.writerow([i, row['hla'], row['peptide'], row['label'], *[float(s[i]) for s in scores], float(mean[i])])
    independent = [float(roc_auc_score(y[groups == g], mean[groups == g], max_fpr=.1)) for g in sorted(set(groups))]
    assert abs(np.mean(independent) - metrics['macro_auc01']) < 1e-12
    result = dict(status='complete', completed_utc=now(), plan_sha256=zero.sha(run / 'plan.json'),
        predictions_sha256=zero.sha(run / 'test_predictions.csv'), fit_sha256=zero.sha(run / 'fit_complete.json'),
        method='V12 77M/82688 frozen observed-residue mean + supervised MLP; three-seed probability ensemble',
        rows=len(data), pMHC=len(set(groups)), ensemble=metrics, per_seed=per_seed,
        seed_mean={k: float(np.mean([s[k] for s in per_seed.values()])) for k in metrics if k != 'per_epitope'},
        seed_std={k: float(np.std([s[k] for s in per_seed.values()], ddof=1)) for k in metrics if k != 'per_epitope'},
        validation={k: {a: b for a, b in v.items() if a != 'history'} for k, v in fits['seeds'].items()},
        limitations=['synthetic training/validation negatives; test negatives follow official experimental design',
                     'full public release differs from original private leaderboard',
                     'base pretraining receptor-only overlap not audited; native zero-shot test result previously observed'])
    zero.write(run / 'metrics.json', result)
    zero.write(run / 'status.json', dict(status='complete', completed_utc=now()))
    print(json.dumps(dict(status='complete', ensemble={k: v for k, v in metrics.items() if k != 'per_epitope'})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('prepare', 'encode-train', 'fit', 'encode-test', 'evaluate'))
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if not args.run.is_absolute():
        parser.error('Use an absolute run path')
    if args.phase == 'prepare':
        prepare(args.run)
    elif args.phase.startswith('encode-'):
        encode(args.run, args.phase.removeprefix('encode-'), args.batch_size)
    elif args.phase == 'fit':
        fit(args.run)
    else:
        evaluate(args.run)


if __name__ == '__main__':
    main()
