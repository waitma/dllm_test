"""Activate pllm; USE_TF=0 python -B -m pytest THIS_FILE -q."""
from dataclasses import replace
import torch

from downstream.v12_diffusion_eval import view_inputs, continuous_hidden, SamplingControl
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import V12DiffusionModel, V12Collator, sample
from scripts.tests.immune_llada.test_v12_diffusion import config, raw_batch
from scripts.tests.immune_llada.test_v10_region_mlm import record


def setup():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = V12DiffusionModel(config()).eval()
    return model, raw_batch()


def test_continuous_readout_matches_training_logits_and_zero_matches_discrete():
    model, batch = setup()
    f, z, mask = view_inputs(model, batch, 0, continuous=True)
    hidden, logits = continuous_hidden(model, f, z, mask)
    assert torch.equal(logits, model.denoise_continuous(f, z, mask))
    _, zero = continuous_hidden(model, f, torch.zeros_like(z), mask)
    direct, expected = model.denoise(**f, output_hidden_states=True)
    assert torch.equal(zero, direct)
    assert torch.isfinite(hidden).all()


def test_views_protect_context_and_share_masks_between_controls():
    model, batch = setup()
    f, z, mask = view_inputs(model, batch, 1, continuous=True)
    off, zero, off_mask = view_inputs(model, batch, 1, continuous=False)
    assert torch.equal(mask, off_mask) and torch.equal(f['input_ids'], off['input_ids'])
    assert torch.equal(f['input_ids'][~mask], batch['input_ids'][~mask])
    assert not z[~mask].any() and not zero.any()
    assert not (mask & ~batch['residue_mask']).any()


def test_views_are_label_blind_and_microbatch_invariant():
    model, batch = setup()
    collator = V12Collator(config(), hide_relation=True)
    records = [record(relation='binding'), record(relation='nonbinding')]
    b = collator(records)
    f, z, mask = view_inputs(model, b, 2, continuous=True)
    assert torch.equal(f['input_ids'][0], f['input_ids'][1])
    assert torch.equal(z[0], z[1]) and torch.equal(mask[0], mask[1])
    one = collator(records[:1])
    ff, zz, mm = view_inputs(model, one, 2, continuous=True)
    assert torch.equal(z[0], zz[0]) and torch.equal(mask[0], mm[0])


def test_generation_never_reads_masked_reference_values():
    model, batch = setup()
    scope = batch['residue_mask'] & batch['target_slot_mask']
    changed = {k: v.clone() for k, v in batch.items()}
    changed['input_ids'][scope] = model.tokenizer.encode_residues('W')[0]
    for enabled in (True, False):
        wrapper = SamplingControl(model, enabled)
        a = sample(wrapper, batch, scope, steps=3, seed=9)
        b = sample(wrapper, changed, scope, steps=3, seed=9)
        assert torch.equal(a['input_ids'], b['input_ids'])
        fixed = ~scope & ~batch['explicit_relation_mask']
        assert torch.equal(a['input_ids'][fixed], batch['input_ids'][fixed])


def test_record_noise_is_unchanged_by_longer_batch_padding_and_input_order():
    from dllm.pipelines.immune_llada.data.records import BioSeqRecord, BioSeqChain
    model, _ = setup()
    records = [BioSeqRecord([BioSeqChain('ACDE' * size, 'antigen'),
        BioSeqChain('ACDEFGHIKLMNPQRSTVWY', 'antibody_heavy'),
        BioSeqChain('ACDEFGHIKLMNPQRSTVWY', 'antibody_light')],
        task_type='antibody_antigen', source='padding_control') for size in (2, 8)]
    collator = V12Collator(config(), hide_relation=True)
    single, combined = collator(records[:1]), collator(records[::-1])
    f, z, mask = view_inputs(model, single, 0, continuous=True)
    ff, zz, mm = view_inputs(model, combined, 0, continuous=True)
    first, second = single['attention_mask'][0], combined['attention_mask'][1]
    assert torch.equal(f['input_ids'][0, first], ff['input_ids'][1, second])
    assert torch.equal(z[0, first], zz[1, second])
    assert torch.equal(mask[0, first], mm[1, second])
