"""Check a frozen V10 BERT checkpoint locally, without parameter updates.

Activate pllm, then use protenix_abtcr/bin/python -B THIS_FILE
--checkpoint ABS --output ABS (the latter environment includes sklearn).
Reuses the checkpoint-bound full fixed-noise validation and adds clean,
zero-shot relation scoring on its existing development probe validation set.
The V9 same-step comparison uses saved validation, with no checkpoint selection.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time


ROOT = Path('/project_c20250601/251105016/project/dllm_test')
INFERENCE_FILES = ('model.safetensors', 'research_config.json', 'immune_config.json',
                   'vocabulary.json', 'run_provenance.json', 'state.json')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-token-run', type=Path,
                        help='Reuse completed fixed-noise validation after checking its bound identity')
    args = parser.parse_args()
    if not args.checkpoint.is_absolute() or not args.output.is_absolute():
        raise ValueError('Absolute checkpoint and output paths required')
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'status.json', dict(status='checking', started_utc=now()))
    started = time.monotonic()
    receipt = read(args.checkpoint / 'checkpoint_receipt.json')
    assert receipt['status'] == 'complete'
    assert len(receipt['rank_parameter_sha256']) == receipt['world_size'] == 8
    assert len(set(receipt['rank_parameter_sha256'])) == 1
    snapshot = args.output / 'checkpoint'
    snapshot.mkdir()
    for name in (*INFERENCE_FILES, 'checkpoint_receipt.json'):
        shutil.copy2(args.checkpoint / name, snapshot / name)
        if name in INFERENCE_FILES:
            assert sha(snapshot / name) == receipt['files'][name], name
    provenance = read(snapshot / 'run_provenance.json')
    assert provenance['architecture'] == 'airgen_mint_v10'
    assert sha(provenance['data_index']) == provenance['data_index_sha256']
    for path, digest in provenance['sources'].items():
        if sha(path) != digest:
            raise ValueError('Frozen source changed: ' + path)
    source = Path(provenance['source_root'])
    sys.path.insert(0, str(source))
    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
    from scripts.research.bert_mlm_eval import token_validation, read_samples, autocast
    from scripts.research.bert_mlm_objectives import components
    assert Path(sys.modules['scripts.research.bert_mlm_eval'].__file__).resolve().is_relative_to(source)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    device = torch.device('cuda:0')
    collator_cls, model_cls, _, _ = components(provenance['objective'], architecture=provenance['architecture'])
    model = model_cls.from_pretrained(snapshot).to(device).eval().requires_grad_(False)
    index = read(provenance['data_index'])
    assert read(snapshot / 'state.json')['step'] == receipt['step']
    identity = dict(architecture=provenance['architecture'], step=receipt['step'],
                    checkpoint_source=str(args.checkpoint), inference_snapshot=str(snapshot),
                    model_sha256=receipt['files']['model.safetensors'], source_root=str(source),
                    data_index_sha256=provenance['data_index_sha256'],
                    parameters=sum(p.numel() for p in model.parameters()),
                    torch_version=torch.__version__, device=torch.cuda.get_device_name(),
                    precision='CUDA bf16 autocast; fp32 weights',
                    evaluation_script=str(Path(__file__).resolve()), evaluation_script_sha256=sha(__file__))
    write(args.output / 'manifest.json', dict(identity=identity, data=index['files'],
          scope='BERT development diagnostic; no fine-tuning or generation',
          fixed_noise_seed=41016, batch_size=8, model_frozen=True))
    print(json.dumps(dict(phase='full_token_validation', **identity)), flush=True)
    write(args.output / 'status.json', dict(status='token_validation', at_utc=now()))
    if args.reuse_token_run:
        cached = read(args.reuse_token_run / 'manifest.json')
        for key in ('model_sha256', 'data_index_sha256', 'source_root', 'torch_version', 'precision'):
            assert cached['identity'][key] == identity[key], key
        assert cached['data'] == index['files']
        assert sha(args.reuse_token_run / 'evaluation_script.py') == cached['identity']['evaluation_script_sha256']
        token = read(args.reuse_token_run / 'token_metrics.json')
        write(args.output / 'token_reuse.json', dict(source=str(args.reuse_token_run),
            manifest_sha256=sha(args.reuse_token_run / 'manifest.json'),
            token_metrics_sha256=sha(args.reuse_token_run / 'token_metrics.json'),
            original_script_sha256=cached['identity']['evaluation_script_sha256']))
    else:
        token = token_validation(model, index, device, batch_size=8)
    write(args.output / 'token_metrics.json', token)
    print(json.dumps(dict(phase='token_complete', metrics=token['all'])), flush=True)

    # Keep all development rows and their original labels; no fitted head,
    # resampling, threshold search, or class-prior adjustment.
    samples = read_samples(index['files']['probe_valid'])
    collator = collator_cls(model.config, family_spec=model.family_spec, hide_relation=True)
    labelled_collator = collator_cls(model.config, family_spec=model.family_spec)
    first = deepcopy(samples[0]['record'])
    variants = []
    for label in ('binding', 'nonbinding', 'unknown'):
        row = deepcopy(first)
        row.setdefault('labels', {})['relation'] = label
        variants.append(row)
    features = model.feature_args(collator(variants))
    assert all(torch.equal(value[0], value[i]) for value in features.values() for i in (1, 2))
    bind_id = model.tokenizer.special_id('<binding>')
    nonbind_id = model.tokenizer.special_id('<nonbinding>')
    predictions = []
    write(args.output / 'status.json', dict(status='clean_relation_validation', at_utc=now()))
    with torch.inference_mode():
        for start in range(0, len(samples), 8):
            part = samples[start:start+8]
            records = [sample['record'] for sample in part]
            batch = collator(records)
            labelled = labelled_collator(records)
            assert batch['relation_mask'].sum(1).ge(1).all()
            assert batch['input_ids'][batch['relation_mask']].eq(model.tokenizer.mask_token_id).all()
            # The final relation before the receptor block is recognition;
            # earlier MHC->peptide presentation relations are never scored.
            positions = torch.arange(batch['input_ids'].shape[1])
            recognition_position = (positions[None, :] * batch['relation_mask']).max(1).values
            for i, sample in enumerate(part):
                expected = bind_id if sample['record']['labels']['relation'] == 'binding' else nonbind_id
                assert int(labelled['input_ids'][i, recognition_position[i]]) == expected
            batch = {key: value.to(device) for key, value in batch.items()}
            with autocast(device):
                logits, _ = model.denoise(**model.feature_args(batch))
            relation = logits[torch.arange(len(part), device=device), recognition_position.to(device)].float()
            margins = (relation[:, bind_id] - relation[:, nonbind_id]).cpu().tolist()
            for offset, (sample, margin) in enumerate(zip(part, margins)):
                label = sample['record']['labels']['relation']
                assert label in ('binding', 'nonbinding')
                predictions.append(dict(sample_index=start+offset, source=sample['source_group'],
                    label=int(label == 'binding'), logit_margin=margin,
                    receptor_key=sample['receptor_key']))
    groups = defaultdict(list)
    for row in predictions:
        groups['all'].append(row)
        groups[row['source']].append(row)
    relation_metrics = {}
    for name, rows in groups.items():
        labels = [row['label'] for row in rows]
        margins = [row['logit_margin'] for row in rows]
        assert np.isfinite(margins).all() and len(set(labels)) == 2
        relation_metrics[name] = dict(records=len(rows), positive=sum(labels), negative=len(rows)-sum(labels),
            auroc=float(roc_auc_score(labels, margins)),
            auprc=float(average_precision_score(labels, margins)),
            accuracy_at_zero_margin=float(accuracy_score(labels, np.asarray(margins) >= 0)))
    relation_result = dict(metrics=relation_metrics,
        macro_auroc=float(np.mean([m['auroc'] for k, m in relation_metrics.items() if k != 'all'])),
        label_invariant_encoder_features=True, clean_sequence_context=True,
        scored_site='final recognition relation before receptor; excludes earlier presentation relations',
        score='raw logit(binding) - logit(nonbinding)', trained_head=False,
        scope='Existing frozen probe_valid development examples; not a downstream test result')
    write(args.output / 'relation_metrics.json', relation_result)
    write(args.output / 'relation_predictions.json', predictions)

    # Same-data, same-step historical V9 validation: its model was pruned.
    reference_run = ROOT / 'output/bert_v9_75m_scratch_300k_20261029'
    reference = reference_run / f'train/validation_step{receipt["step"]}.json'
    reference_plan = read(reference_run / 'bundle/plan.json')
    assert reference_plan['data_index_sha256'] == provenance['data_index_sha256']
    reference_token = read(reference)
    for group in token:
        for key in ('records', 'selected_tokens', 'mask_tokens', 'random_other_tokens', 'unchanged_tokens'):
            assert token[group][key] == reference_token[group][key], (group, key)
    write(args.output / 'v9_same_step_saved_validation.json', reference_token)
    comparison = dict(reference=str(reference), reference_sha256=sha(reference),
        reference_kind='historical saved V9 validation, not rerun; same-step weights pruned',
        same_data_index=True, same_step=True, same_token_counts_all_sources=True,
        v10=token['all'], v9=reference_token['all'],
        v10_minus_v9={key: token['all'][key]-reference_token['all'][key]
                     for key in ('loss', 'mask_accuracy', 'receptor_aa_accuracy', 'relation_accuracy')})
    write(args.output / 'comparison.json', comparison)
    for name in INFERENCE_FILES:
        assert sha(snapshot / name) == receipt['files'][name]
    write(args.output / 'verification.json', dict(status='passed', at_utc=now(),
        checkpoint_and_frozen_source_sha256=True, data_hashes_and_counts=True,
        label_invariance=True, finite_relation_predictions=True, inference_snapshot_unchanged=True,
        optimizer_updates=0, files={p.name: sha(p) for p in args.output.glob('*.json')
                                   if p.name not in ('status.json', 'verification.json')}))
    write(args.output / 'status.json', dict(status='success', finished_utc=now(),
        elapsed_seconds=time.monotonic()-started, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
    print(json.dumps(dict(phase='complete', relation=relation_result, comparison=comparison['v10_minus_v9'])), flush=True)


if __name__ == '__main__':
    main()
