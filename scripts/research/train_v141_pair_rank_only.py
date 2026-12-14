"""Run python -Bu -m scripts.research.train_v141_pair_rank_only in pllm, then use --gdpa1 in protenix_abtcr."""
import fcntl
import json
from dataclasses import replace
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F

from scripts.research import eval_external_hl_similarity as geometry
from scripts.research import train_v141_hl_similarity_pilot as pilot
from scripts.research.bert_mlm_data import IndexedPreparedDataset, sha, write_json

OUT = pilot.ROOT / 'output/diagnostics/v141_bert62k_pair_rank_only_20261203'
TEMP = 0.1
CONTROL = Path(pilot.read(pilot.OUT / 'control/latest_checkpoint.json')['path'])


def exchanged(rows, permutation):
    return [replace(r, chains=[r.chains[0], rows[j].chains[1]]) for r, j in zip(rows, permutation)]


def pair_scores(model, collator, rows):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h, l = pilot.chain_vectors(model, collator(rows))
    return (h * l).sum(dim=1)


def train(held):
    old = pilot.read(pilot.OUT / 'plan.json')
    assert sha(pilot.PARENT / 'model.safetensors') == old['sha256']
    ids_path = pilot.OUT / 'train_rows.json'
    assert sha(ids_path) == old['train_rows_sha256']
    dataset = IndexedPreparedDataset(pilot.OUT / 'oas_index.json')
    rows = [dataset[i] for i in pilot.read(ids_path)]
    observed = {tuple(r.sequences) for r in rows}
    assert len(observed) == len(rows) == pilot.STEPS * pilot.BATCH
    assert all(r.source == 'oas_paired' and r.split == 'train' and r.chain_roles == pilot.ROLES for r in rows)
    assert observed.isdisjoint(tuple(r.sequences) for r in held)
    rng = random.Random(pilot.SEED)
    negative_indices = []
    for start in range(0, len(rows), pilot.BATCH):
        batch = rows[start:start + pilot.BATCH]
        while True:
            perm = rng.sample(range(len(batch)), k=len(batch))
            if all((r.chains[0].sequence, batch[j].chains[1].sequence) not in observed for r, j in zip(batch, perm)):
                negative_indices.append(perm)
                break
    plan = dict(parent=str(pilot.PARENT), parent_sha256=old['sha256'], initialization='weights only, fresh AdamW',
                train_rows=str(ids_path), train_rows_sha256=old['train_rows_sha256'], batch=pilot.BATCH,
                steps=pilot.STEPS, seed=pilot.SEED, lr=pilot.LR, temperature=TEMP, negative_indices=negative_indices,
                loss='mean(softplus((s_neg-s_pos)/temperature))', score='jointly encoded, pooled H/L cosine',
                heldout_plan=str(geometry.OUT / 'plan.json'), heldout_plan_sha256=sha(geometry.OUT / 'plan.json'))
    plan_path = OUT / 'plan.json'
    if plan_path.exists() and pilot.read(plan_path) != plan:
        raise ValueError('Experiment settings have changed')
    write_json(plan_path, plan)
    ptr = OUT / 'latest_checkpoint.json'
    if ptr.exists():
        return Path(pilot.read(ptr)['path'])

    model = pilot.load_model(pilot.PARENT).train()
    collator = pilot.V141BERTCollator(model.config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=pilot.LR, betas=(0.9, 0.98), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
    with (OUT / 'train.jsonl').open('w') as log:
        for step, perm in enumerate(negative_indices):
            torch.manual_seed(pilot.SEED + step)
            batch = rows[step * pilot.BATCH:(step + 1) * pilot.BATCH]
            optimizer.zero_grad(set_to_none=True)
            pos, neg = pair_scores(model, collator, batch + exchanged(batch, perm)).chunk(2)
            loss = F.softplus((neg - pos) / TEMP).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            line = dict(step=step+1, loss=loss.item(), mean_gap=(pos-neg).mean().item(), grad_norm=norm.item())
            log.write(json.dumps(line, allow_nan=False) + '\n')
            log.flush()
    state = dict(step=pilot.STEPS, parent_step=62000, epoch=0, next_batch=pilot.STEPS, seen_records=len(rows))
    return pilot.save_full_checkpoint(OUT, model, optimizer, scheduler, state, 0, 1)


@torch.inference_mode()
def evaluate(ckpt, held, perms, name, out_dir=OUT):
    model = pilot.load_model(ckpt).eval()
    collator = pilot.V141BERTCollator(model.config)
    scores = []
    for perm in [list(range(len(held))), *perms]:
        group = exchanged(held, perm)
        parts = [pair_scores(model, collator, group[i:i+pilot.BATCH]).cpu() for i in range(0, len(group), pilot.BATCH)]
        scores.append(torch.cat(parts))
    differences = scores[0] - torch.stack(scores[1:])
    assert differences.shape == (4, 256) and torch.isfinite(differences).all()
    write_json(out_dir / (name + '_paired_deltas.json'), differences.tolist())
    return dict(matched_cos=scores[0].mean().item(), swapped_cos=torch.stack(scores[1:]).mean().item(),
                mean_gap=differences.mean().item(), wins=int((differences > 0).sum()), comparisons=differences.numel(),
                wins_per_shuffle=(differences > 0).sum(1).tolist(), ckpt=str(ckpt), sha256=sha(ckpt / 'model.safetensors'))


def run():
    held, perms, digest = geometry.heldout_and_shuffles()
    ref = pilot.read(geometry.OUT / 'plan.json')
    assert ref['permutations'] == perms and ref['heldout_sha256'] == digest
    ckpt = train(held)
    assert pilot.read(ckpt / 'state.json')['step'] == pilot.STEPS
    results = {}
    for name, path in [('parent', pilot.PARENT), ('control', CONTROL), ('rank_only', ckpt)]:
        results[name] = evaluate(path, held, perms, name)
        print(name, results[name], flush=True)
    parent = pilot.read(geometry.OUT / 'results.json')['models']['V14.1 BERT 77M 62k']
    assert abs(results['parent']['mean_gap'] - parent['input_gap']) < 2e-4 and results['parent']['wins'] == parent['matched_wins']
    write_json(OUT / 'pairing.json', results)


def run_gdpa1(ckpt, folder, label):
    from downstream import v13_v14_eval as adapter
    from scripts.downstream import run_v13_v14_paper_eval as base
    from scripts.downstream import run_v9_representation_suite as suite

    model, identity = adapter.load_any(ckpt, 'cuda')
    base._prepare_repr_dir(folder, ckpt, identity, label)
    suite.V9Backbone = adapter.backbone_cls_for(identity)
    suite.report = lambda path: {}
    (folder / 'gdp_a1').mkdir(exist_ok=True)
    suite.core(folder, 'gdp_a1', model, identity)
    return folder / 'gdp_a1/metrics.json'


def property_scores(metrics_path, digest):
    metrics = pilot.read(metrics_path)
    assert metrics['feature_manifest']['model_sha256'] == digest
    assert metrics['properties']['Titer']['n'] == 239
    scores = {p:metrics['properties'][p]['legacy_reference']['cv_mean_spearman'] for p in ('AC-SINS_pH7.4', 'HIC', 'PR_CHO', 'Titer')}
    scores['main4'] = sum(scores.values()) / len(scores)
    return scores


def formal():
    results = pilot.read(OUT / 'pairing.json')
    ckpt = Path(results['rank_only']['ckpt'])
    rank_metrics = run_gdpa1(ckpt, OUT / 'formal', 'v141_bert_62k_rank_only')
    history = pilot.read(pilot.OUT / 'formal_comparison.json')['arms']
    for name, arm in results.items():
        metrics_path = rank_metrics if name == 'rank_only' else Path(history[name]['formal_metrics'])
        scores = property_scores(metrics_path, arm['sha256'])
        arm.update(gdpa1=scores, formal_metrics=str(metrics_path))
    write_json(OUT / 'comparison.json', results)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'pilot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1:] == ['--gdpa1']:
            formal()
        elif not sys.argv[1:]:
            run()
        else:
            raise SystemExit(__doc__)
