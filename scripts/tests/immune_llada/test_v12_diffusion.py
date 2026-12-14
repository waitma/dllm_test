"""Activate pllm; CUDA_VISIBLE_DEVICES='' USE_TF=0 python -B -m pytest THIS_FILE -q.

Check conditional corruption, gradient accumulation, checkpoint identity and
sampling without clean-target leakage. All routine tests use a small V12.
"""
from dataclasses import replace
import json

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import functional as F

from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import V12Model, INPUT_FEATURES
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import (
    DiffusionRecipe, V12Collator, V12DiffusionModel, choose_targets, corrupt,
    focal_token_loss, generation_batch, sample)
from scripts.tests.immune_llada.test_v10_airgen_qk_swiglu_bias import config as tiny_config
from scripts.tests.immune_llada.test_v10_region_mlm import record
from scripts.tests.immune_llada.test_v12_data import native_vnar


@pytest.fixture(autouse=True)
def small_threads():
    torch.set_num_threads(2)
    torch.manual_seed(31)


def config():
    return replace(tiny_config(), second_chain_capacity=65, full_capacity=132)


def raw_batch():
    return V12Collator(config())([record(), record(relation='nonbinding')])


def recipe(**kwargs):
    return replace(DiffusionRecipe(), continuous_dropout=0., **kwargs)


@pytest.mark.parametrize('scope', ['chain', 'cdr_single', 'cdr_multi'])
def test_whole_scope_shared_time_complement_and_clean_conditions(scope):
    raw = raw_batch()
    c = V12Collator(config())
    out = corrupt(raw, c.tokenizer, torch.Generator().manual_seed(7), recipe(), scope=scope, time=.6)
    n = len(raw['input_ids'])
    assert out['diffusion_time'].shape == (2*n, 1)
    assert torch.allclose(out['diffusion_time'][:n], torch.full((n,1), .6))
    assert torch.allclose(out['diffusion_time'][n:], torch.full((n,1), .4))
    assert torch.equal(out['continuous_mask'][:n] | out['continuous_mask'][n:], out['target_scope'][:n])
    assert not (out['continuous_mask'][:n] & out['continuous_mask'][n:]).any()
    fixed = ~(out['target_scope'] | out['hidden_condition'] | out['explicit_relation_mask'])
    assert torch.equal(out['input_ids'][fixed], out['clean_input_ids'][fixed])
    # Negative records retain identical input policy but only relation labels.
    for row in (1, n+1):
        assert torch.equal(out['labels'][row].ne(-100), out['explicit_relation_mask'][row])
    if scope != 'chain':
        for row in range(n):
            target = out['target_scope'][row]
            groups = torch.stack((out['chain_ids'][row,target], out['cdr_region_ids'][row,target]), -1).unique(dim=0)
            assert len(groups) == 1 if scope=='cdr_single' else len(groups) >= 2
            for chain, cdr in groups:
                whole = raw['chain_ids'][row].eq(chain) & raw['cdr_region_ids'][row].eq(cdr)
                assert target[whole].all()
            assert not (target & raw['terminal_mask'][row]).any()


@pytest.mark.parametrize('task,fixed_role', [('first_to_second','antibody_heavy'), ('second_to_first','antibody_light')])
def test_directional_task_never_noises_fixed_chain(task, fixed_role):
    raw = raw_batch()
    out = corrupt(raw, V12Collator(config()).tokenizer, torch.Generator().manual_seed(2),
                  recipe(), scope='chain', chain_task=task, time=1.)
    fixed = out['role_ids'].eq(CHAIN_ROLE_TO_ID[fixed_role])
    assert not out['target_scope'][fixed].any()
    assert not out['continuous_mask'][fixed].any()
    assert torch.equal(out['input_ids'][fixed], out['clean_input_ids'][fixed])
    assert out['labels'][fixed].eq(-100).all()


def test_full_cdr_endpoint_and_missing_annotation_fallback():
    raw = raw_batch()
    out = corrupt(raw, V12Collator(config()).tokenizer, torch.Generator().manual_seed(9),
                  recipe(cdr_full_mask_probability=1.), scope='cdr_multi')
    assert out['diffusion_time'].eq(1).all()
    assert torch.equal(out['continuous_mask'], out['target_scope'])
    raw['cdr_region_ids'].zero_()
    out = corrupt(raw, V12Collator(config()).tokenizer, torch.Generator().manual_seed(9),
                  recipe(scope_probabilities=(0.,0.,1.)))
    assert out['mask_scope'].eq(0).all()
    with pytest.raises(ValueError):
        choose_targets(raw, torch.Generator(), recipe(), scope='cdr_multi')


@pytest.mark.parametrize('roles,contexts', [
    (('tcr_beta','tcr_alpha'), ('peptide','mhc')),
    (('nanobody_vhh',), ('antigen',)),
    (('nanobody_vnar',), ()),
])
def test_receptor_families_and_vnar_excluded_cdr2(roles, contexts):
    c = V12Collator(config())
    item = native_vnar('WYPC') if roles==('nanobody_vnar',) else record(roles, contexts=contexts)
    raw = c([item])
    out = corrupt(raw, c.tokenizer, torch.Generator().manual_seed(91), recipe(), scope='cdr_multi', time=1.)
    assert out['continuous_mask'].any()
    assert out['target_scope'][~out['cdr_region_ids'].gt(0)].eq(False).all()
    if roles==('nanobody_vnar',):
        assert not out['cdr_region_ids'].eq(2).any()
    if roles[0]=='tcr_beta':
        out = corrupt(raw, c.tokenizer, torch.Generator().manual_seed(91), recipe(),
                      scope='chain', chain_task='first_to_second', time=1.)
        assert out['target_scope'][out['role_ids'].ne(CHAIN_ROLE_TO_ID['tcr_alpha'])].eq(False).all()
    fixed = ~(out['target_scope'] | out['explicit_relation_mask'])
    assert torch.equal(out['input_ids'][fixed], out['clean_input_ids'][fixed])
    assert torch.isfinite(V12DiffusionModel(config())(**out)['loss_sum'])


def test_positive_and_negative_noising_are_identical():
    c = V12Collator(config())
    batches = [corrupt(c([record(relation=label)]), c.tokenizer,
                      torch.Generator().manual_seed(111), recipe())
               for label in ('binding', 'nonbinding')]
    for key in (*INPUT_FEATURES, 'target_scope', 'continuous_mask', 'diffusion_time', 'continuous_seed'):
        assert torch.equal(batches[0][key], batches[1][key]), key
    assert batches[1]['labels'].ne(-100).equal(batches[1]['explicit_relation_mask'])


def test_full_chain_generation_hides_reference_length_and_resolves_eos(monkeypatch):
    model = V12DiffusionModel(config())
    first = record()
    changed = replace(first, chains=[*first.chains[:-1], replace(first.chains[-1], sequence='W', regions={})])
    raw = generation_batch(config(), [first], ('antibody_light',))
    altered = generation_batch(config(), [changed], ('antibody_light',))
    assert all(torch.equal(raw[key], altered[key]) for key in INPUT_FEATURES)
    scope = raw['target_slot_mask']
    assert scope.sum()==config().second_chain_capacity
    calls = []
    def eos_logits(features, state, mask):
        calls.append(mask.clone())
        logits = torch.full((*mask.shape, model.tokenizer.vocab_size), -10000.)
        logits[..., model.tokenizer.eos_token_id] = 0.
        return logits
    monkeypatch.setattr(model, 'denoise_continuous', eos_logits)
    result = sample(model, raw, scope, steps=4, allow_eos=True)
    assert result['input_ids'][result['active_scope']].eq(model.tokenizer.eos_token_id).all()
    assert result['input_ids'][scope & ~result['active_scope']].eq(model.tokenizer.mask_token_id).all()
    assert result['active_scope'].sum()==1
    assert calls


def test_focal_formula_gradient_ignored_labels_and_forbidden_vocab():
    logits = torch.randn(2,5,8,requires_grad=True)
    masked = logits.masked_fill(torch.arange(8).eq(7), float('-inf'))
    labels = torch.tensor([[1,2,-100,3,-100], [2,3,4,-100,-100]])
    weights = torch.rand(2,5)
    selected = labels.ne(-100)
    result = focal_token_loss(masked, labels, weights, 1.)
    p = masked[selected].softmax(-1).gather(-1,labels[selected].unsqueeze(-1)).squeeze(-1)
    expected = (-(1-p)*p.log()*weights[selected]).sum()
    assert torch.allclose(result['loss_sum'], expected, atol=1e-6)
    first = torch.autograd.grad(result['loss_sum'], logits, retain_graph=True)[0]
    second = torch.autograd.grad(expected, logits)[0]
    assert torch.allclose(first, second, atol=1e-6)
    assert first[~selected].eq(0).all()
    ce = focal_token_loss(masked, labels, weights, 0.)
    assert torch.allclose(ce['loss_sum'], (F.cross_entropy(masked[selected],labels[selected],reduction='none')*weights[selected]).sum())
    empty = focal_token_loss(masked, torch.full_like(labels,-100), weights, 1.)
    assert torch.isfinite(empty['loss_sum']) and empty['loss_sum'].item()==0


def test_bert_weights_and_zero_continuous_path_are_identical(tmp_path):
    bert = V12Model(config())
    bert.save_pretrained(tmp_path/'bert')
    model = V12DiffusionModel.from_parent(tmp_path/'bert')
    assert all(torch.equal(value, model.state_dict()[key]) for key,value in bert.state_dict().items())
    batch = corrupt(raw_batch(), model.tokenizer, torch.Generator().manual_seed(5), recipe(), time=.7)
    features = {key:batch[key] for key in INPUT_FEATURES}
    before = bert.denoise(**features)[0]
    zeros = torch.zeros((*batch['input_ids'].shape, config().d_model))
    after = model.denoise_continuous(features, zeros, batch['continuous_mask'])
    assert torch.equal(before, after)
    model.save_pretrained(tmp_path/'diffusion')
    restored = V12DiffusionModel.from_pretrained(tmp_path/'diffusion')
    assert all(torch.equal(value, restored.state_dict()[key]) for key,value in model.state_dict().items())
    with pytest.raises(ValueError):
        V12Model.from_pretrained(tmp_path/'diffusion')
    with pytest.raises(ValueError):
        V12DiffusionModel.from_pretrained(tmp_path/'bert')


def test_continuous_is_detached_and_microbatch_gradients_match():
    model = V12DiffusionModel(config(), recipe())
    batch = corrupt(raw_batch(), model.tokenizer, torch.Generator().manual_seed(23), recipe(), time=.7)
    state = model.training_continuous_state(batch)
    assert not state.requires_grad
    loss = model(**batch)['loss_sum']/len(batch['input_ids'])
    loss.backward()
    expected = {name:p.grad.clone() for name,p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    for idx in range(len(batch['input_ids'])):
        part = {key:value[idx:idx+1] for key,value in batch.items()}
        (model(**part)['loss_sum']/len(batch['input_ids'])).backward()
    for name,p in model.named_parameters():
        assert torch.allclose(expected[name], p.grad, atol=3e-6, rtol=3e-4), name
    assert model.backbone.transformer.wte.weight.grad.abs().sum()>0


@pytest.mark.parametrize('algorithm', ['origin','entropy'])
@pytest.mark.parametrize('estimator', ['weighted','argmax'])
def test_sampler_preserves_conditions_and_does_not_read_reference_targets(algorithm, estimator):
    model = V12DiffusionModel(config())
    raw = raw_batch()
    scope, _, _, _ = choose_targets(raw, torch.Generator().manual_seed(7), recipe(), scope='cdr_single')
    output = sample(model, raw, scope, steps=3, algorithm=algorithm, estimator=estimator)
    fixed = ~scope & ~raw['explicit_relation_mask']
    assert torch.equal(output['input_ids'][fixed],raw['input_ids'][fixed])
    assert not output['input_ids'][scope].eq(model.tokenizer.mask_token_id).any()
    altered = {key:value.clone() for key,value in raw.items()}
    altered['input_ids'][scope] = model.tokenizer.encode_residues('W')[0]
    assert torch.equal(output['input_ids'], sample(model, altered, scope, steps=3, algorithm=algorithm, estimator=estimator)['input_ids'])
    assert model.training


def test_distributed_update_and_checkpoint_next_step_replay(tmp_path):
    from scripts.research.train_v12_diffusion import update, scheduler_for
    from scripts.research.run_bert_mlm import save_checkpoint, load_checkpoint
    rendezvous = tmp_path/'rendezvous'
    dist.init_process_group('gloo', init_method='file://'+str(rendezvous), rank=0, world_size=1)
    try:
        model = V12DiffusionModel(config(), recipe())
        ddp = DDP(model, broadcast_buffers=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scheduler = scheduler_for(optimizer, dict(warmup_steps=2,max_steps=10))
        noise = torch.Generator().manual_seed(42)
        raw = raw_batch()
        first = update(ddp, corrupt(raw,model.tokenizer,noise,recipe()), optimizer,scheduler,1,bf16=False)
        assert math_is_finite(first)
        state = dict(step=1,best_step=1)
        provenance = dict(recipe=recipe().to_dict(), world_size=1)
        save_checkpoint(tmp_path,model,optimizer,scheduler,noise,state,provenance,0,1)
        batch = corrupt(raw,model.tokenizer,noise,recipe())
        result = update(ddp,batch,optimizer,scheduler,1,bf16=False)
        expected = {key:value.clone() for key,value in model.state_dict().items()}
        load_checkpoint(tmp_path/'checkpoint-1',model,optimizer,scheduler,noise,provenance,0)
        replay = corrupt(raw,model.tokenizer,noise,recipe())
        assert all(torch.equal(value,replay[key]) for key,value in batch.items())
        repeated = update(ddp,replay,optimizer,scheduler,1,bf16=False)
        assert result==repeated
        assert all(torch.equal(value,model.state_dict()[key]) for key,value in expected.items())
    finally:
        dist.destroy_process_group()


def math_is_finite(values):
    import math
    return all(math.isfinite(x) for x in values.values())


def _uneven_rank_worker(rank, directory):
    """Exercise unequal view counts and unequal no_sync microstep counts."""
    from pathlib import Path
    from scripts.research.train_v12_diffusion import update, scheduler_for
    torch.set_num_threads(1)
    directory = Path(directory)
    dist.init_process_group('gloo', init_method='file://'+str(directory/'rendezvous'), rank=rank, world_size=2)
    try:
        model = V12DiffusionModel.from_pretrained(directory/'initial')
        ddp = DDP(model, broadcast_buffers=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scheduler = scheduler_for(optimizer, dict(warmup_steps=2,max_steps=10))
        batch = torch.load(directory/'batch.pt', weights_only=True)
        indices = slice(0,4) if rank==0 else slice(4,6)
        metrics = update(ddp, {key:value[indices] for key,value in batch.items()},
                         optimizer, scheduler, 3, bf16=False)
        torch.save(dict(state=model.state_dict(), metrics=metrics), directory/f'rank{rank}.pt')
    finally:
        dist.destroy_process_group()


def test_two_rank_uneven_accumulation_matches_global_objective(tmp_path):
    from scripts.research.train_v12_diffusion import scheduler_for
    model = V12DiffusionModel(config(), recipe())
    model.save_pretrained(tmp_path/'initial')
    raw = V12Collator(config())([record(), record(relation='nonbinding'), record()])
    batch = corrupt(raw, model.tokenizer, torch.Generator().manual_seed(83), recipe())
    torch.save(batch, tmp_path/'batch.pt')
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = scheduler_for(optimizer, dict(warmup_steps=2,max_steps=10))
    loss = model(**batch)['loss_sum']/len(batch['input_ids'])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    scheduler.step()
    torch.multiprocessing.spawn(_uneven_rank_worker, args=(str(tmp_path),), nprocs=2, join=True)
    ranks = [torch.load(tmp_path/f'rank{rank}.pt',weights_only=True) for rank in range(2)]
    assert ranks[0]['metrics']==ranks[1]['metrics']
    assert abs(ranks[0]['metrics']['loss']-float(loss.detach())) < 1e-6
    for key,value in model.state_dict().items():
        assert torch.equal(ranks[0]['state'][key], ranks[1]['state'][key]), key
        assert torch.allclose(value,ranks[0]['state'][key],atol=2e-6,rtol=2e-5), key
