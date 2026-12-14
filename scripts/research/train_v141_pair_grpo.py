"""Run python -Bu -m scripts.research.train_v141_pair_grpo in pllm, then use --gdpa1 in protenix_abtcr."""
import argparse
import fcntl
import json
from pathlib import Path

import torch

from scripts.research import train_v141_pair_rank_only as rank
from scripts.research import train_v141_hl_similarity_pilot as pilot
from scripts.research.bert_mlm_data import IndexedPreparedDataset, sha, write_json

OUT = pilot.ROOT / 'output/diagnostics/v141_bert62k_pair_grpo_20261203'
GROUP = 8
ROLLOUT_BATCHES = 4
CLIP = 0.2
KL_WEIGHT = 0.05


def action_logprobs(model, collator, candidates):
    positive, other = rank.pair_scores(model, collator, candidates).chunk(2)
    logits = torch.stack((positive, other), dim=1) / rank.TEMP
    return logits.log_softmax(dim=1)


def sample_rollout(logprobs, generator):
    actions = torch.multinomial(logprobs.exp(), GROUP, replacement=True, generator=generator)
    rewards = actions.eq(0).float()
    advantages = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)
    return actions, advantages, logprobs.gather(1, actions)


def grpo_loss(logprobs, reference, actions, advantages, old_selected):
    ratio = (logprobs.gather(1, actions) - old_selected).exp()
    clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
    objective = torch.minimum(ratio * advantages, clipped * advantages).mean()
    # Two actions allow exact forward KL to the fixed starting policy for each H.
    kl = (logprobs.exp() * (logprobs - reference)).sum(1).mean()
    return -objective + KL_WEIGHT * kl, kl, ratio


def run():
    src = rank.OUT / 'plan.json'
    baseline = pilot.read(src)
    held, perms, digest = rank.geometry.heldout_and_shuffles()
    heldout_plan = Path(baseline['heldout_plan'])
    assert sha(heldout_plan) == baseline['heldout_plan_sha256']
    frozen = pilot.read(heldout_plan)
    assert frozen['permutations'] == perms and digest == frozen['heldout_sha256']
    assert sha(pilot.PARENT / 'model.safetensors') == baseline['parent_sha256']
    train_rows = Path(baseline['train_rows'])
    assert sha(train_rows) == baseline['train_rows_sha256']
    assert (baseline['batch'], baseline['steps'], baseline['temperature'], baseline['lr']) == (
        pilot.BATCH, pilot.STEPS, rank.TEMP, pilot.LR)
    plan = dict(rank_plan=str(src), rank_plan_sha256=sha(src), parent=baseline['parent'],
                parent_sha256=baseline['parent_sha256'], group_size=GROUP, clip=CLIP, kl_weight=KL_WEIGHT,
                kl='exact KL(current || frozen parent) on the two candidates', temperature=rank.TEMP,
                rollout_batches=ROLLOUT_BATCHES, steps=pilot.STEPS, batch=pilot.BATCH, learning_rate=pilot.LR,
                seed=pilot.SEED, reward='1 on observed partner, 0 on exchanged partner', sampling='categorical with replacement',
                normalization='within heavy chain, sample standard deviation + 1e-4', initialization='weights only, fresh AdamW')
    if (OUT / 'plan.json').exists() and pilot.read(OUT / 'plan.json') != plan:
        raise ValueError('Settings differ from saved experiment')
    write_json(OUT / 'plan.json', plan)
    ptr = OUT / 'latest_checkpoint.json'
    if not ptr.exists():
        dataset = IndexedPreparedDataset(pilot.OUT / 'oas_index.json')
        rows = [dataset[i] for i in pilot.read(train_rows)]
        observed = {tuple(r.sequences) for r in rows}
        assert len(rows) == len(observed) == pilot.BATCH * pilot.STEPS
        assert observed.isdisjoint(tuple(r.sequences) for r in held)
        batches = []
        for step, perm in enumerate(baseline['negative_indices']):
            batch = rows[step * pilot.BATCH:(step + 1) * pilot.BATCH]
            negative = rank.exchanged(batch, perm)
            assert sorted(perm) == list(range(pilot.BATCH))
            assert all(tuple(r.sequences) not in observed for r in negative)
            batches.append(batch + negative)
        assert len(batches) == pilot.STEPS
        fit(batches)
    ckpt = Path(pilot.read(ptr)['path'])
    assert pilot.read(ckpt / 'state.json')['step'] == pilot.STEPS
    result = rank.evaluate(ckpt, held, perms, 'grpo', out_dir=OUT)
    write_json(OUT / 'pairing.json', result)
    print('grpo', result, flush=True)


def fit(batches):
    # Disable dropout in both rollout and update so policy ratios use the same scoring rule.
    model = pilot.load_model(pilot.PARENT).eval()
    reference = pilot.load_model(pilot.PARENT).eval().requires_grad_(False)
    collator = pilot.V141BERTCollator(model.config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=pilot.LR, betas=(0.9, 0.98), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
    generator = torch.Generator(device=pilot.DEVICE).manual_seed(pilot.SEED)
    with (OUT / 'train.jsonl').open('w') as log:
        for start in range(0, len(batches), ROLLOUT_BATCHES):
            rollout = []
            with torch.no_grad():
                for batch in batches[start:start+ROLLOUT_BATCHES]:
                    old = action_logprobs(model, collator, batch)
                    ref = action_logprobs(reference, collator, batch)
                    actions, advantages, old_selected = sample_rollout(old, generator)
                    rollout.append((batch, ref, actions, advantages, old_selected))
            for offset, (batch, ref, actions, advantages, old_selected) in enumerate(rollout):
                optimizer.zero_grad(set_to_none=True)
                logprobs = action_logprobs(model, collator, batch)
                loss, kl, ratio = grpo_loss(logprobs, ref, actions, advantages, old_selected)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                row = dict(step=start+offset+1, loss=loss.item(), kl=kl.item(), grad_norm=norm.item(),
                           rollout_step=start, sampled_correct=int(actions.eq(0).sum()), samples=actions.numel(),
                           mixed_groups=int(advantages.abs().sum(1).gt(0).sum()), groups=len(actions),
                           ratio_deviation=(ratio-1).abs().max().item(),
                           outside_clip=int(((ratio<1-CLIP) | (ratio>1+CLIP)).sum()))
                log.write(json.dumps(row, allow_nan=False) + '\n')
                log.flush()
    state = dict(step=len(batches), parent_step=62000, next_batch=len(batches), epoch=0, seen_records=len(batches)*pilot.BATCH)
    pilot.save_full_checkpoint(OUT, model, optimizer, scheduler, state, 0, 1)


def formal():
    current = pilot.read(OUT / 'pairing.json')
    metrics = rank.run_gdpa1(Path(current['ckpt']), OUT / 'formal', 'v141_bert_62k_pair_grpo')
    current.update(gdpa1=rank.property_scores(metrics, current['sha256']), formal_metrics=str(metrics))
    results = pilot.read(rank.OUT / 'comparison.json')
    assert results['parent']['sha256'] == pilot.read(OUT / 'plan.json')['parent_sha256']
    for arm in results.values():
        assert rank.property_scores(Path(arm['formal_metrics']), arm['sha256']) == arm['gdpa1']
    results['grpo'] = current
    write_json(OUT / 'comparison.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gdpa1', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'pilot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.gdpa1:
            formal()
        else:
            run()
