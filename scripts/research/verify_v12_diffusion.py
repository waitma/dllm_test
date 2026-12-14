"""Verify actual BERT82688 inheritance and one CPU diffusion optimizer update.

Activate pllm, then run from the repository:
CUDA_VISIBLE_DEVICES='' USE_TF=0 python -B -m scripts.research.verify_v12_diffusion
Writes diagnostic JSON only; the parent checkpoint and training run are untouched.
"""
import gc
import json
from pathlib import Path

import torch

from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Model, INPUT_FEATURES
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import V12Collator, V12DiffusionModel, corrupt, sample
from dllm.pipelines.immune_llada.release_versions import DATA_INDEX
from dllm.pipelines.llada.models.configuration_llada import ActivationCheckpointingStrategy
from scripts.research.bert_mlm_data import IndexedPreparedDataset, write_json
from scripts.research.train_v12_diffusion import ROOT, PARENT, verify_parent, maximum_length_batch


def main():
    torch.set_num_threads(8)
    torch.manual_seed(42)
    parent = verify_parent(PARENT)
    bert = V12Model.from_pretrained(PARENT).eval()
    model = V12DiffusionModel.from_parent(PARENT)
    strict_equal = all(torch.equal(value, model.state_dict()[key]) for key, value in bert.state_dict().items())
    assert strict_equal
    dataset = IndexedPreparedDataset(DATA_INDEX)
    collator = V12Collator(model.config)
    index = json.loads(Path(DATA_INDEX).read_text())
    rows, origins = [], []
    offset = 0
    for shard in index['shards']:
        if shard['split'] != 'train':
            continue
        if shard['source'] not in origins and shard['records']:
            record = dataset[offset]
            if collator([record])['input_ids'].shape[1] <= 512:
                rows.append(record)
                origins.append(shard['source'])
        offset += shard['records']
        if len(rows) == 2:
            break
    assert len(rows) == 2
    raw = collator(rows)
    noise = torch.Generator().manual_seed(700)
    batch = corrupt(raw, model.tokenizer, noise, model.diffusion_recipe, scope='chain', chain_task='joint', time=.7)
    model.eval()
    features = {key: batch[key] for key in INPUT_FEATURES}
    with torch.no_grad():
        original = bert.denoise(**features)[0]
        disabled = model.denoise_continuous(features, torch.zeros((*batch['input_ids'].shape, model.config.d_model)),
                                            batch['continuous_mask'])
        assert torch.equal(original, disabled)
        active = model(**batch)
        finite = torch.isfinite(original) & torch.isfinite(active['logits'])
        continuous_delta = float((original[finite]-active['logits'][finite]).abs().max())
        assert continuous_delta > 0
        initial_loss = float(active['loss_sum']/len(batch['input_ids']))
    del bert, original, disabled, active
    gc.collect()
    model.train()
    model.backbone.set_activation_checkpointing(ActivationCheckpointingStrategy.whole_layer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
    before = model.backbone.transformer.wte.weight.detach().clone()
    loss = torch.zeros(())
    for row in range(len(batch['input_ids'])):
        part = {key: value[row:row+1] for key, value in batch.items()}
        value = model(**part)['loss_sum']/len(batch['input_ids'])
        value.backward()
        loss += value.detach()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    delta = float((model.backbone.transformer.wte.weight-before).abs().max())
    assert delta > 0 and torch.isfinite(loss)
    del optimizer
    gc.collect()
    scope = batch['target_scope'][:len(rows)] & raw['residue_mask']
    generated = sample(model, raw, scope, steps=2)
    fixed = ~scope & ~raw['explicit_relation_mask']
    assert torch.equal(generated['input_ids'][fixed], raw['input_ids'][fixed])
    assert not generated['input_ids'][scope].eq(model.tokenizer.mask_token_id).any()
    profile_length = maximum_length_batch(model.config, 1)['input_ids'].shape[1]
    report = dict(status='passed', device='cpu', parent=parent,
        parameters=sum(p.numel() for p in model.parameters()), strict_weight_inheritance=strict_equal,
        zero_continuous_logits_bitwise_equal=True, active_continuous_logit_max_delta=continuous_delta,
        sources=origins, records=len(rows), views=len(batch['input_ids']), padded_length=raw['input_ids'].shape[1],
        initial_loss=initial_loss, update_loss=float(loss), gradient_norm=float(grad_norm),
        embedding_max_update=delta, optimizer_updates=1, activation_checkpointing=True,
        sample_steps=2, sampled_targets=int(scope.sum()), fixed_conditions_unchanged=True,
        maximum_length_layout=profile_length, gpu_memory_and_topology_qualification='pending; launch smoke required')
    destination = ROOT/'output/diagnostics/v12_diffusion_cadd_20261115/actual_parent.json'
    write_json(destination, report)
    print(json.dumps(report, indent=2))


if __name__=='__main__':
    main()
