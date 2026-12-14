"""Queue V8 binding token-head versus last-block adaptation on one local GPU.

Activate pllm, then use this file's absolute path with --run ABS --prepare,
--check, or --queue. Workers are launched by the queue. Frozen pretraining
assets and official benchmark rows are read only; each fitted model is separate.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path[:0] = [str(ROOT), str(ROOT / 'downstream/benchmark')]
import numpy as np
import torch
import torch.nn.functional as F
from downstream.v8_family_eval import BertBackbone, load, sha

REFERENCE = ROOT / 'output/downstream_generation/bert_v8_vfamily_step40000_20261027'
TASKS = ['t1-others_cdr3b', 't1-cdr3ab', 't1-others_longab',
         'uptcr-few-shot', 't1-cdr3b', 'uptcr-majority', 'uptcr-zero-shot']
VARIANTS = ['token_head', 'last_block_token_head']
FEATURES = ['input_ids', 'attention_mask', 'role_ids', 'scope_ids',
            'chain_ids', 'position_ids', 'target_slot_mask']


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()


def token_ids(model):
    return [model.tokenizer.special_id('<nonbinding>'), model.tokenizer.special_id('<binding>')]


def model_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def configure(model, variant, plan):
    """Keep the original vocabulary layer, with only its two relation rows mutable."""
    model.requires_grad_(False)
    output = model.backbone.transformer.ff_out
    ids = token_ids(model)
    handles = []
    for parameter in output.parameters():
        parameter.requires_grad_(True)
        mask = torch.zeros_like(parameter)
        mask[ids] = 1
        handles.append(parameter.register_hook(lambda grad, mask=mask: grad * mask))
    groups = [{'params': list(output.parameters()), 'lr': plan['head_lr'], 'weight_decay': 0.0}]
    block = model.backbone.transformer.blocks[-1]
    if variant == 'last_block_token_head':
        block.requires_grad_(True)
        groups.append({'params': list(block.parameters()), 'lr': plan['block_lr'],
                       'weight_decay': plan['block_weight_decay']})
    elif variant != 'token_head':
        raise ValueError(variant)
    effective = sum(2 * p[0].numel() for p in output.parameters())
    if variant == 'last_block_token_head':
        effective += sum(p.numel() for p in block.parameters())
    manifest = {'variant': variant, 'effective_trainable_parameters': effective,
                'trainable_parameter_names': [n for n, p in model.named_parameters() if p.requires_grad],
                'token_ids_nonbinding_binding': ids, 'last_block_index': model.config.n_layers - 1,
                'final_ln_f_frozen': True, 'family_head_frozen': True,
                'unselected_vocabulary_rows': 'gradient zero, head weight decay zero'}
    return torch.optim.AdamW(groups), handles, manifest


def assert_updates(model, before, variant):
    """Check actual post-optimizer tensors, including unselected output rows."""
    changed = []
    prefix = f'backbone.transformer.blocks.{model.config.n_layers - 1}.'
    ids = token_ids(model)
    for name, value in model.state_dict().items():
        current = value.detach().cpu()
        if name.startswith('backbone.transformer.ff_out.'):
            keep = torch.ones(value.shape[0], dtype=torch.bool)
            keep[ids] = False
            assert torch.equal(current[keep], before[name][keep]), name
        elif not (variant == 'last_block_token_head' and name.startswith(prefix)):
            assert torch.equal(current, before[name]), name
        if not torch.equal(current, before[name]):
            changed.append(name)
    return changed


def task_data(task):
    """Load untouched source rows; T1's internal validation reproduces the old seed."""
    from sklearn.model_selection import train_test_split
    from tcr_binding.query_protocol import TCRBindingQueryProtocol
    from tcr_binding.run_retrained_ours import load_protocol, input_columns, input_mode_for_track
    from tcr_binding.run_uptcr_ours import load_frames, DEFAULT_DATA
    if task.startswith('t1-'):
        track = task[3:]
        folds, provenance = load_protocol('AS', track)
        columns = input_columns(track)
        protocol = TCRBindingQueryProtocol(input_mode=input_mode_for_track(track))
        cases = {}
        for fold, frames in folds.items():
            frame = frames['train']
            train_rows, valid_rows = train_test_split(np.arange(len(frame)), test_size=.1,
                random_state=fold, shuffle=True, stratify=frame.Affinity.to_numpy())
            parts = {'train': frame.iloc[train_rows], 'valid': frame.iloc[valid_rows],
                     **{k: v for k, v in frames.items() if k != 'train'}}
            cases[f'fold_{fold}'] = {'seed': fold, 'parts': parts,
                'source_rows': {'train': train_rows, 'valid': valid_rows,
                    **{k: np.arange(len(v)) for k, v in frames.items() if k != 'train'}},
                'labels': {k: v.Affinity.to_numpy(dtype=np.int64) for k, v in parts.items()}}
    else:
        setting = task[len('uptcr-'):]
        frames, provenance = load_frames(DEFAULT_DATA, setting)
        columns = ['Epitope', 'FV_beta', 'FV_alpha']
        protocol = TCRBindingQueryProtocol(input_mode='longab')
        parts = {s: f for s, (f, _) in frames.items()}
        cases = {'released': {'seed': 0, 'parts': parts,
            'source_rows': {k: np.arange(len(v)) for k, v in parts.items()},
            'labels': {k: f[label].to_numpy(dtype=np.int64) for k, (f, label) in frames.items()}}}
    pairs, lookup = [], {}
    for case in cases.values():
        case['indices'] = {}
        for part, frame in case.pop('parts').items():
            indices = []
            for pair in frame[columns].astype(str).itertuples(index=False, name=None):
                if pair not in lookup:
                    lookup[pair] = len(pairs)
                    pairs.append(pair)
                indices.append(lookup[pair])
            case['indices'][part] = np.asarray(indices, dtype=np.int64)
    return protocol, cases, pairs, provenance


def encode_pairs(model, identity, protocol, pairs, output):
    """Tokenize once without labels; sharing identical inputs preserves all source rows."""
    path = output / 'tokens.pt'
    pair_sha = hashlib.sha256(json.dumps(pairs, separators=(',', ':')).encode()).hexdigest()
    expected = {'model_sha256': identity['model_sha256'], 'pairs_sha256': pair_sha,
                'protocol_sha256': protocol.sha256, 'unique_inputs': len(pairs)}
    if path.exists():
        meta = read(output / 'tokens.json')
        assert all(meta[k] == v for k, v in expected.items())
        assert sha(path) == meta['sha256']
        return torch.load(path, weights_only=True), expected
    adapter = BertBackbone(model, identity)
    rows = {k: [] for k in FEATURES + ['query_position']}
    started = time.monotonic()
    for start in range(0, len(pairs), 256):
        records = [protocol.record(*p) for p in pairs[start:start+256]]
        batch = protocol.collate(records, adapter.collator, decoder_mask_token_id=model.tokenizer.mask_token_id)
        query = batch['relation_target_mask']
        assert query.sum(1).eq(1).all() and not (query & batch['target_slot_mask']).any()
        for i in range(len(records)):
            length = int(batch['attention_mask'][i].nonzero()[-1]) + 1
            for key in FEATURES:
                rows[key].append(batch[key][i, :length].to(torch.bool if 'mask' in key else torch.int16))
            rows['query_position'].append(int(query[i].nonzero()[0]))
        if start % 10000 < 256:
            print(f'tokenized {start+len(records)}/{len(pairs)} in {time.monotonic()-started:.1f}s', flush=True)
    max_length = max(len(v) for v in rows['input_ids'])
    tokens = {}
    for key in FEATURES:
        dtype = torch.bool if 'mask' in key else torch.int16
        values = torch.full((len(pairs), max_length), -1 if key == 'chain_ids' else 0, dtype=dtype)
        for i, value in enumerate(rows[key]):
            values[i, :len(value)] = value
        tokens[key] = values
    tokens['query_position'] = torch.tensor(rows['query_position'], dtype=torch.long)
    temp = path.with_suffix('.tmp')
    torch.save(tokens, temp)
    temp.replace(path)
    write(output / 'tokens.json', {**expected, 'sha256': sha(path), 'max_length': max_length})
    return tokens, expected


def batch_tokens(tokens, indices, device):
    rows = torch.as_tensor(indices, dtype=torch.long)
    # Fixed slots can contain internal padding; a count of valid tokens is
    # not the last occupied position and would silently crop a later chain.
    width = int(tokens['attention_mask'][rows].nonzero()[:, 1].max()) + 1
    batch = {k: tokens[k][rows, :width].to(device=device,
             dtype=torch.bool if 'mask' in k else torch.long) for k in FEATURES}
    query = tokens['query_position'][rows].to(device)
    assert batch['attention_mask'][torch.arange(len(rows), device=device), query].all()
    return batch, query


def logits_for(model, tokens, indices, device, hidden=None):
    ids = token_ids(model)
    with autocast(device):
        if hidden is not None:
            value = hidden[torch.as_tensor(indices, dtype=torch.long)].to(device)
            return model.backbone.transformer.ff_out(value)[:, ids].float()
        batch, query = batch_tokens(tokens, indices, device)
        logits, _ = model.denoise(**batch)
        return logits[torch.arange(len(indices), device=device), query][:, ids].float()


def extract_hidden(model, tokens, output, batch_size, identity, device='cuda'):
    path = output / 'query_hidden.pt'
    if path.exists():
        meta = read(output / 'query_hidden.json')
        assert meta['model_sha256'] == identity['model_sha256']
        assert meta['tokens_sha256'] == sha(output / 'tokens.pt')
        assert meta['sha256'] == sha(path)
        return torch.load(path, weights_only=True)
    n = len(tokens['query_position'])
    hidden = torch.empty(n, model.config.d_model)
    model.eval()
    with torch.no_grad(), autocast(device):
        for start in range(0, n, batch_size):
            indices = np.arange(start, min(n, start+batch_size))
            batch, query = batch_tokens(tokens, indices, device)
            _, values = model.denoise(**batch, output_hidden_states=True)
            hidden[start:start+len(indices)] = values[torch.arange(len(indices), device=device), query].float().cpu()
            if start % (batch_size*100) == 0:
                print(f'query features {start+len(indices)}/{n}', flush=True)
    torch.save(hidden, path)
    write(output / 'query_hidden.json', {'model_sha256': identity['model_sha256'],
        'tokens_sha256': sha(output / 'tokens.pt'), 'sha256': sha(path), 'dtype': 'float32',
        'meaning': 'post-ln_f at the single masked peptide-to-TCR recognition relation'})
    return hidden


@torch.no_grad()
def predict(model, tokens, indices, labels, batch_size, device, hidden=None):
    model.eval()
    outputs, loss_sum = [], 0.0
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start+batch_size]
        logits = logits_for(model, tokens, selected, device, hidden)
        y = torch.as_tensor(labels[start:start+batch_size], device=device)
        assert torch.isfinite(logits).all()
        loss_sum += float(F.cross_entropy(logits, y, reduction='sum'))
        outputs.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    return np.concatenate(outputs), loss_sum / len(indices)


def score(labels, margins):
    from scipy.special import expit
    from sklearn.metrics import roc_auc_score, average_precision_score
    from common.metrics import precrec_pr_auc
    from tcr_binding.run_retrained_ours import paper_metrics
    result = paper_metrics(labels, expit(margins))
    result.update(auroc=float(roc_auc_score(labels, margins)),
                  auprc_precrec=float(precrec_pr_auc(labels, margins)),
                  average_precision_sklearn=float(average_precision_score(labels, margins)),
                  n=len(labels), prevalence=float(np.mean(labels)))
    return result


def save_predictions(folder, part, case, margins, val_loss):
    import pandas as pd
    from scipy.special import expit
    path = folder / part / 'predictions.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'source_row': case['source_rows'][part],
                  'input_index': case['indices'][part], 'label': case['labels'][part],
                  'margin': margins, 'binding_probability': expit(margins)}).to_csv(path, index=False)
    saved = pd.read_csv(path)
    metrics = score(saved.label.to_numpy(), saved.margin.to_numpy())
    direct = score(case['labels'][part], margins)
    assert all(abs(metrics[k]-direct[k]) < 1e-10 for k in direct), part
    metrics.update(loss=val_loss, predictions_sha256=sha(path))
    write(path.with_name('metrics.json'), metrics)
    return metrics


def fit(model, initial, tokens, hidden, case, variant, folder, plan, identity):
    if (folder / 'metrics.json').exists():
        previous = read(folder / 'metrics.json')
        assert previous['status'] == 'complete' and previous['plan_sha256'] == plan['_sha256']
        return previous
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'history.jsonl').exists():
        raise RuntimeError(f'Unfinished fit already exists: {folder}; preserve it before retrying')
    model.load_state_dict(initial, strict=True)
    seed = case['seed']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = np.random.default_rng(seed)
    optimizer, handles, trainable = configure(model, variant, plan)
    cached = hidden if variant == 'token_head' else None
    write(folder / 'trainable.json', trainable)
    np.savez(folder / 'split_indices.npz', **case['source_rows'])
    best_loss, best_epoch, bad_epochs = float('inf'), 0, 0
    best_state = None
    history = []
    started = time.monotonic()
    n = len(case['indices']['train'])
    trainable_names = trainable['trainable_parameter_names']
    for epoch in range(1, plan['max_epochs']+1):
        model.train()
        order = generator.permutation(n)
        total, max_grad = 0.0, 0.0
        for start in range(0, n, plan['batch_size']):
            effective = order[start:start+plan['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            for micro in range(0, len(effective), plan['micro_batch_size']):
                rows = effective[micro:micro+plan['micro_batch_size']]
                logits = logits_for(model, tokens, case['indices']['train'][rows], 'cuda', cached)
                labels = torch.as_tensor(case['labels']['train'][rows], device='cuda')
                loss = F.cross_entropy(logits, labels, reduction='sum') / len(effective)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                total += float(loss.detach()) * len(effective)
            grad = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                  1.0, error_if_nonfinite=True)
            max_grad = max(max_grad, float(grad))
            optimizer.step()
        _, val_loss = predict(model, tokens, case['indices']['valid'], case['labels']['valid'],
                              plan['micro_batch_size'], 'cuda', cached)
        record = {'epoch': epoch, 'train_loss': total/n, 'val_loss': val_loss,
                  'max_preclip_grad_norm': max_grad, 'elapsed_seconds': time.monotonic()-started}
        history.append(record)
        with (folder / 'history.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        print(f'{folder.name} {variant} epoch={epoch} train={total/n:.6f} valid={val_loss:.6f}', flush=True)
        if val_loss < best_loss - plan['min_delta']:
            best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.named_parameters()
                          if name in trainable_names}
            torch.save({'state_dict': best_state, 'identity': identity, 'variant': variant,
                        'epoch': epoch, 'valid_loss': val_loss, 'plan_sha256': plan['_sha256'],
                        'trainable': trainable}, folder / 'best.pt')
        else:
            bad_epochs += 1
        write(folder / 'status.json', {'status': 'training', **record, 'best_epoch': best_epoch,
                                      'best_valid_loss': best_loss, 'updated_utc': now()})
        if bad_epochs >= plan['patience']:
            break
    assert best_state is not None
    model.load_state_dict(best_state, strict=False)
    changed = assert_updates(model, initial, variant)
    assert any('ff_out' in name for name in changed)
    if variant == 'last_block_token_head':
        assert any('blocks.7.' in name for name in changed)
    results = {}
    for part in case['indices']:
        if part in ('train', 'valid'):
            continue
        margins, loss = predict(model, tokens, case['indices'][part], case['labels'][part],
                                plan['micro_batch_size'], 'cuda', cached)
        results[part] = save_predictions(folder, part, case, margins, loss)
    for handle in handles:
        handle.remove()
    result = {'status': 'complete', 'model_sha256': identity['model_sha256'],
              'plan_sha256': plan['_sha256'], 'variant': variant, 'seed': seed,
              'n_train': n, 'n_valid': len(case['indices']['valid']), 'best_epoch': best_epoch,
              'epochs_run': len(history), 'best_val_loss': best_loss, 'tests': results,
              'changed_parameters': changed, 'frozen_parameters_verified': True,
              'best_sha256': sha(folder / 'best.pt'), 'updated_utc': now()}
    write(folder / 'metrics.json', result)
    write(folder / 'status.json', {'status': 'complete', 'updated_utc': now()})
    return result


def verify_plan(run):
    plan = read(run / 'plan.json')
    for section in ('code_sha256', 'data_sha256'):
        for path, expected in plan[section].items():
            if sha(path) != expected:
                raise ValueError('Frozen asset changed: '+path)
    plan['_sha256'] = sha(run / 'plan.json')
    return plan


def prepare(run):
    run.mkdir(parents=True, exist_ok=True)
    assert not (run / 'plan.json').exists()
    source = read(REFERENCE / 'plan.json')
    plan = {'created_utc': now(), 'checkpoint': str(REFERENCE / 'checkpoint'),
        'model_sha256': source['model_sha256'], 'step': 40000,
        'tasks': TASKS, 'variants': VARIANTS, 'max_epochs': 30, 'patience': 5,
        'min_delta': 1e-4, 'head_lr': 1e-3, 'block_lr': 1e-5, 'block_weight_decay': .01,
        'batch_size': 128, 'micro_batch_size': 64, 'precision': 'bf16 autocast; fp32 parameters/loss',
        'validation': 'minimum validation CE; no test-based checkpoint or hyperparameter selection',
        'seeds': 'T1 fold number 1..5; UpTCR 0', 'readout': 'masked recognition original token logits',
        'trainable': 'two original output rows, optionally block 7; ln_f and family head frozen',
        'reference': str(REFERENCE), 'reference_budget_note': 'old MLP used max200/patience15; new two arms max30/patience5',
        'code_sha256': {**source['code_sha256'], str(Path(__file__).resolve()): sha(__file__)},
        'data_sha256': source['data_sha256'],
        'execution': 'local single GPU sequential; each fit starts from the same checkpoint',
        'pretraining_overlap': 'no new exhaustive V8 downstream overlap audit'}
    write(run / 'plan.json', plan)
    write(run / 'queue_status.json', {'status': 'prepared', 'tasks': TASKS, 'updated_utc': now()})


def check(run):
    plan = verify_plan(run)
    model, identity = load(plan['checkpoint'], 'cuda')
    from dataclasses import replace
    from tcr_binding.query_protocol import TCRBindingQueryProtocol
    torch.set_num_threads(4)
    adapter = BertBackbone(model, identity)
    protocol = TCRBindingQueryProtocol(input_mode='cdr3ab')
    record = protocol.record('GILGFVFTL', 'CASSIRSSYEQYF', 'CAVRDSNYQLIW')
    batch = protocol.collate([record]*plan['micro_batch_size'], adapter.collator,
                             decoder_mask_token_id=model.tokenizer.mask_token_id)
    variants = adapter.collator([replace(record, labels={'relation': v})
                                for v in ('binding', 'nonbinding', 'unknown')])
    assert all(torch.equal(v[0], v[i]) for v in model.feature_args(variants).values() for i in (1, 2))
    tokens = {k: v.cpu() for k, v in model.feature_args(batch).items()}
    tokens['query_position'] = batch['relation_target_mask'].long().argmax(1)
    ids = np.arange(plan['micro_batch_size'])
    initial = model_state(model)
    checked = {}
    for variant in VARIANTS:
        model.load_state_dict(initial, strict=True)
        model.eval()
        with torch.no_grad(), autocast('cuda'):
            features, query = batch_tokens(tokens, ids, 'cuda')
            logits, hidden = model.denoise(**features, output_hidden_states=True)
            cached = hidden[torch.arange(len(ids), device='cuda'), query].float().cpu()
            expected = logits[torch.arange(len(ids), device='cuda'), query][:, token_ids(model)].float()
            actual = logits_for(model, tokens, ids, 'cuda', cached)
            assert torch.equal(actual, expected), float((actual-expected).abs().max())
        optimizer, handles, manifest = configure(model, variant, plan)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            values = logits_for(model, tokens, ids, 'cuda', cached if variant == 'token_head' else None)
            loss = F.cross_entropy(values, torch.arange(len(ids), device='cuda') % 2)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                  1., error_if_nonfinite=True)
            optimizer.step()
        torch.cuda.synchronize()
        changed = assert_updates(model, initial, variant)
        assert changed
        if variant == 'last_block_token_head':
            assert any('blocks.7.' in n for n in changed)
        checked[variant] = {'trainable': manifest, 'loss': float(loss.detach()),
            'preclip_grad_norm': float(grad), 'changed_parameters': changed,
            'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30,
            'seconds_two_updates': time.monotonic()-start,
            'cached_head_equals_full_forward': True, 'frozen_weights_unchanged': True}
        for handle in handles:
            handle.remove()
    write(run / 'gpu_check.json', {'status': 'passed', 'identity': identity,
          'label_invariant_inputs': True, 'single_masked_recognition_query': True,
          'checks': checked, 'plan_sha256': plan['_sha256'], 'updated_utc': now()})
    print(json.dumps(checked, indent=2), flush=True)


def worker(run, task):
    plan = verify_plan(run)
    assert task in plan['tasks']
    torch.set_num_threads(4)
    model, identity = load(plan['checkpoint'], 'cuda')
    assert identity['model_sha256'] == plan['model_sha256']
    initial = model_state(model)
    output = run / task
    output.mkdir(exist_ok=True)
    write(output / 'status.json', {'status': 'loading_data', 'updated_utc': now()})
    protocol, cases, pairs, provenance = task_data(task)
    write(output / 'data_provenance.json', {'source': provenance, 'protocol': protocol.provenance,
        'cases': {name: {part: len(ix) for part, ix in c['indices'].items()} for name, c in cases.items()},
        'source_rows_preserved': True, 'cache_sharing': 'identical model inputs only; all source rows retained'})
    tokens, token_identity = encode_pairs(model, identity, protocol, pairs, output)
    hidden = extract_hidden(model, tokens, output, plan['micro_batch_size'], identity)
    results = {variant: {} for variant in VARIANTS}
    for name, case in cases.items():
        model.load_state_dict(initial, strict=True)
        zero_folder = output / 'frozen_token' / name
        if not (zero_folder / 'metrics.json').exists():
            tests = {}
            for part in case['indices']:
                if part in ('train', 'valid'):
                    continue
                margins, loss = predict(model, tokens, case['indices'][part], case['labels'][part],
                                        plan['micro_batch_size'], 'cuda', hidden)
                tests[part] = save_predictions(zero_folder, part, case, margins, loss)
            write(zero_folder / 'metrics.json', {'tests': tests, 'status': 'complete',
                  'note': 'unadapted token scores; repeated test partitions are not independent model fits'})
        for variant in VARIANTS:
            write(output / 'status.json', {'status': 'training', 'case': name, 'variant': variant,
                                          'updated_utc': now()})
            results[variant][name] = fit(model, initial, tokens, hidden, case, variant,
                                        output / variant / name, plan, identity)
    summary = {'status': 'complete', 'task': task, 'model_sha256': identity['model_sha256'],
               'plan_sha256': plan['_sha256'], 'variants': {}, 'updated_utc': now()}
    for variant, folds in results.items():
        tests = next(iter(folds.values()))['tests'].keys()
        summary['variants'][variant] = {part: {key+'_mean': float(np.mean([f['tests'][part][key] for f in folds.values()]))
            for key in ('auroc', 'auprc_precrec', 'average_precision_sklearn')}
            for part in tests}
        summary['variants'][variant]['cases_complete'] = list(folds)
    write(output / 'summary.json', summary)
    write(output / 'status.json', {'status': 'complete', 'updated_utc': now()})


def publish_task(run, task):
    """Append only complete task results, with the adaptation budget disclosed."""
    from scripts.downstream.publish_diffusion_edit_results import render_rows, number
    path = run / task / 'summary.json'
    result = read(path)
    assert result['status'] == 'complete'
    rows = []
    for variant, tests in result['variants'].items():
        label = ('Ours BERT V8 V-family / 40000，'
                 + ('仅关系输出层' if variant == 'token_head' else '末 block＋关系输出层')
                 + '微调（30ep上限）')
        if task.startswith('t1-'):
            track = task[3:]
            index = {'cdr3b': 1, 'others_cdr3b': 2, 'cdr3ab': 3, 'others_longab': 4}[track]
            assert tests['cases_complete'] == [f'fold_{i}' for i in range(1, 6)]
            values = [number(tests[split]['auroc_mean'])+' / '+number(tests[split]['auprc_precrec_mean'])
                      for split in ('seen_test', 'seen_independent', 'unseen_independent')]
            heading = f'#### T1-{index} '
        else:
            setting = task[len('uptcr-'):]
            label += ' / '+setting
            heading = '#### Ours：作者发布包划分'
            case = read(run / task / variant / 'released/metrics.json')
            values = [str(case['tests']['test']['n']), number(tests['test']['auroc_mean']),
                      number(tests['test']['average_precision_sklearn_mean'])]
        rows.append((heading, label, path, values))
    bench = ROOT / 'downstream/benchmark'
    lock_path = ROOT / 'output/downstream_generation/v5_native_best_20261008/results_update.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for filename in ('RESULTS.md', 'RESULTS_SUMMARY.md'):
            target = bench / filename
            original = target.read_text()
            text = render_rows(original, rows)
            note = ('V8 40000 的关系 token 微调消融采用同一初始化与划分、有效 batch128、'
                    '最多30epoch/patience5，按 valid CE 选模；仅输出层与末 block＋输出层均不加 MLP。'
                    '旧冻结 MLP 为200epoch/patience15，预算不同。'
                    f'[协议]({ROOT / "downstream/tasks/TCR_T1_BINDING.md"}#v8-token-ablation-20261028)。')
            if text != original:
                section = text.index(heading)
                end = text.index('\n', section)
                next_section = text.find('\n#### ', end)
                section_text = text[section:next_section if next_section >= 0 else len(text)]
                if note not in section_text:
                    text = text[:end] + '\n\n' + note + text[end:]
                temp = target.with_suffix('.binding.tmp')
                temp.write_text(text)
                temp.replace(target)
        entry = f'{now()} V8 token微调消融 {task} 完整结果已回填原任务表；[指标]({path})。\n'
        if not (run / task / 'publication.json').exists():
            for target in (bench / 'PROGRESS.md', ROOT / 'docs/EXPERIMENT_LOG.md'):
                with target.open('a') as stream:
                    stream.write('\n'+entry)
            write(run / task / 'publication.json', {'status': 'published',
                  'metrics_sha256': sha(path), 'updated_utc': now()})


def queue(run):
    plan = verify_plan(run)
    gate = read(run / 'gpu_check.json')
    assert gate['status'] == 'passed' and gate['plan_sha256'] == plan['_sha256']
    with (run / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = []
        for task in plan['tasks']:
            if (run / task / 'summary.json').exists():
                assert read(run / task / 'summary.json')['plan_sha256'] == plan['_sha256']
                publish_task(run, task)
                done.append(task)
                continue
            write(run / 'queue_status.json', {'status': 'running', 'active_task': task,
                  'completed': done, 'pid': os.getpid(), 'updated_utc': now()})
            with (run / (task+'.log')).open('a') as log:
                result = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                    '--run', str(run), '--worker', task], stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                write(run / 'queue_status.json', {'status': 'failed', 'failed_task': task,
                    'exit_code': result.returncode, 'completed': done, 'updated_utc': now()})
                raise RuntimeError('Worker failed: '+task)
            done.append(task)
            publish_task(run, task)
        write(run / 'queue_status.json', {'status': 'complete', 'completed': done, 'updated_utc': now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--check', action='store_true')
    group.add_argument('--queue', action='store_true')
    group.add_argument('--worker', choices=TASKS)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.prepare:
        prepare(run)
    elif args.check:
        check(run)
    elif args.queue:
        queue(run)
    else:
        try:
            worker(run, args.worker)
        except Exception:
            write(run / args.worker / 'status.json', {'status': 'failed',
                  'traceback': traceback.format_exc(), 'updated_utc': now()})
            raise


if __name__ == '__main__':
    main()
