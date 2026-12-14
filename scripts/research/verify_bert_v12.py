"""Qualify V12 on real V10 rows and length-2048 input without formal training.

Activate pllm; USE_TF=0 python -B -m scripts.research.verify_bert_v12 --output ABS_NEW_DIRECTORY
Runs temporary random-model BF16 optimizer updates on one GPU; no W&B or checkpoints.
Eight-rank profiling and replay remain mandatory in launch.sh on the target node.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import (
    ARCHITECTURE, RECIPE, V12Collator, V12Model, components, corrupt, parameter_count, swiglu_hidden_size)
from dllm.pipelines.immune_llada.release_versions import ROOT, DATA_INDEX, DATA_INDEX_SHA256, verify_local_data
from scripts.research.bert_mlm_data import IndexedPreparedDataset, sha, write_json
from scripts.research.prepare_bert_v12 import select_smoke
from scripts.research.verify_v12_vnar_reader import verify_vnar_reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.output.is_absolute() or args.output.exists():
        raise ValueError('Use a new absolute output directory')
    verify_local_data()
    index = json.loads(DATA_INDEX.read_text())
    cfg = replace(FixedChainConfig(**json.loads((Path(index['data_dir'])/'immune_config.json').read_text())),
                  d_model=1280, n_layers=3, n_heads=20, mlp_hidden_size=swiglu_hidden_size(1280))
    dataset = IndexedPreparedDataset(DATA_INDEX)
    collator = V12Collator(cfg)
    wanted = {'oas', 'ots', 'asd_antibody', 'trait', 'tcr_native',
              'vhh_repertoire', 'vnar_repertoire', 'inferred_tcr_pmhc'}
    examples, regions = {}, {}
    for i in select_smoke(index, 1536):
        record = dataset[i]
        source = record.source.split('/')[0]
        source = {'oas_paired': 'oas', 'ots_paired': 'ots'}.get(source, source)
        if source not in wanted:
            continue
        raw = collator([record])
        examples.setdefault(source, (i, record, raw))
        if raw['cdr_region_ids'].gt(0).any():
            regions.setdefault(source, (i, record, raw))
        if set(examples) == wanted and {'oas', 'ots', 'vhh_repertoire', 'vnar_repertoire'} <= set(regions):
            break
    if set(examples) != wanted or not {'oas', 'ots', 'vhh_repertoire', 'vnar_repertoire'} <= set(regions):
        raise ValueError('Real qualification rows do not cover required inputs and regional tasks')
    vnar_audit = verify_vnar_reader(DATA_INDEX, cfg)
    numbered_cases = [dataset[i] for i in vnar_audit['nonempty_CDR2_indices']['train']]
    if not numbered_cases:
        raise ValueError('Qualification must exercise the real nonempty-CDR2 records')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = torch.device('cuda')
    model = V12Model(cfg).to(device).train()
    model.backbone.set_activation_checkpointing('whole_layer')
    for block in model.backbone.transformer.blocks:
        block.sdpa_backend = 'efficient'
    assert sum(p.numel() for p in model.parameters()) == parameter_count(cfg) == 77476073
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    checks = []

    def update(raw, *, mode=None):
        noisy = corrupt(raw, collator.tokenizer, torch.Generator().manual_seed(42001), mode=mode)
        batch = {key: value.to(device) for key, value in noisy.items()}
        if mode is not None:
            span = noisy['span_mask']
            assert span.any() and torch.equal(noisy['labels'][span], raw['input_ids'][span])
            assert torch.equal(noisy['input_ids'][~span & ~raw['explicit_relation_mask']],
                               raw['input_ids'][~span & ~raw['explicit_relation_mask']])
            if mode == 'span_mutation':
                assert noisy['input_ids'][span].ne(collator.tokenizer.encode_residues('C')[0]).all()
                assert noisy['input_ids'][span].ne(raw['input_ids'][span]).all()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = model(**batch)
            loss = result['loss_sum']/batch['labels'].ne(-100).sum().clamp_min(1)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert 'family_labels' not in batch and 'scope_ids' not in batch
        gradients = {name: [float(getattr(block, name).grad.norm())
                           for block in model.backbone.transformer.blocks]
                     for name in ('inter_score_bias', 'pair_score_bias', 'recognition_score_bias', 'type_feature_gate')}
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize(device)
        return dict(length=batch['input_ids'].shape[1], loss=float(loss.detach()), gradient_norm=float(norm),
                    gradients=gradients, mode=mode or 'mixed',
                    selected_tokens=int(batch['labels'].ne(-100).sum()),
                    span_residues=int(noisy['span_mask'].sum()),
                    peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30)

    for source, (i, record, raw) in examples.items():
        check = dict(update(raw), kind='real_record', source=source, index=i,
                     roles=record.chain_roles, relation=record.labels.get('relation'))
        checks.append(check)
        print(json.dumps(check), flush=True)
    for source in ('oas', 'ots', 'vhh_repertoire', 'vnar_repertoire'):
        i, record, raw = regions[source]
        if source == 'vnar_repertoire':
            assert not record.chains[0].regions['CDR2']
            assert set(raw['cdr_region_ids'].flatten().tolist()) == {0, 1, 3}
        for mode in ('span_mask', 'span_mutation'):
            check = dict(update(raw, mode=mode), kind='real_region_task', source=source, index=i)
            checks.append(check)
            print(json.dumps(check), flush=True)
    for pick in (min, max):
        record = pick(numbered_cases, key=lambda r: len(r.chains[0].regions['CDR2']))
        raw = collator([record])
        for mode in ('span_mask', 'span_mutation'):
            check = dict(update(raw, mode=mode), kind='real_nonempty_CDR2_VNAR',
                         source=record.source, CDR2_length=len(record.chains[0].regions['CDR2']))
            checks.append(check)
            print(json.dumps(check), flush=True)
    from scripts.research import profile_bert_mlm as profile
    profile.BertMLMCollator, _, profile.corrupt, _ = components()
    raw, _ = profile.synthetic_batch(cfg, 1, cfg.max_length)
    check = dict(update(raw), kind='synthetic_length_stress')
    assert check['length'] == 2048
    assert all(value > 0 for values in check['gradients'].values() for value in values)
    checks.append(check)
    print(json.dumps(check), flush=True)
    files = ['dllm/pipelines/immune_llada/fixed_chain/region_mlm.py',
             'dllm/pipelines/immune_llada/fixed_chain/v12_airgen.py',
             'dllm/pipelines/immune_llada/release_versions.py',
             'scripts/research/run_bert_mlm.py', 'scripts/research/prepare_bert_v12.py',
             'scripts/research/verify_bert_v12.py', 'scripts/research/immune_v10_data.py',
             'scripts/research/verify_v12_vnar_reader.py']
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'qualification.json', dict(status='passed', architecture=ARCHITECTURE,
        model_version='V12', data_version='V10', data_revision=index['revision'],
        data_index_sha256=DATA_INDEX_SHA256, recipe=RECIPE, parameters=parameter_count(cfg),
        vnar_reader_qualification=vnar_audit,
        device=torch.cuda.get_device_name(device), dtype='bfloat16_autocast', checks=checks,
        created_utc=datetime.now(timezone.utc).isoformat(), sources={str(ROOT/p): sha(ROOT/p) for p in files},
        scope='single_GPU_random_model_temporary_updates; not_eight_rank_qualification',
        formal_training_started=False))


if __name__ == '__main__':
    main()
