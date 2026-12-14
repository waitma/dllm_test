"""Run the matched 62k BERT H/L pilot in pllm: python -Bu -m scripts.research.train_v141_hl_similarity_pilot."""
from datetime import datetime, timezone
import fcntl
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from dllm.pipelines.immune_llada.data.preprocessing.validators import validate_prepared_row
from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
from dllm.pipelines.immune_llada.fixed_chain.region_mlm import AMINO_ACIDS
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import V141BERTCollator, V141BERTModel, v141_bert_corrupt
from scripts.research.bert_mlm_data import IndexedPreparedDataset, sha, write_json
from scripts.research.eval_ab_opd_multi import eval_gdpa1_main4
from scripts.research.gdpa1_reference import DATA
from scripts.research.train_v14_1_bert_ddp import save_full_checkpoint

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/diagnostics/v141_bert62k_hl_similarity_20261203'
ROLE = 'v14_1_bert_77m'
PARENT_RUN = ROOT / 'output/downstream_generation/v14_1_all_checkpoints_20261202' / ROLE / 'step-62000'
PARENT = PARENT_RUN / 'checkpoints' / ROLE
DATA_DIR = ROOT / 'output/bert_v141_77m_fullab_six_teacher_opd_20261203/data'
STEPS, BATCH, SEED = 64, 16, 20261203
LR, MARGIN = 1e-5, 0.75
ROLES = ['antibody_heavy', 'antibody_light']
DEVICE = torch.device('cuda')


def read(f):
    return json.loads(f.read_text())


def load_model(checkpoint):
    model = V141BERTModel.from_pretrained(checkpoint).to(DEVICE)
    for block in model.backbone.transformer.blocks:
        block.sdpa_backend = 'efficient'
    return model


def inputs():
    audit = read(DATA_DIR / 'audit.json')
    assert sha(DATA_DIR / 'index.json') == audit['train_index_sha256']
    assert sha(DATA_DIR / 'heldout_512.json') == audit['heldout_sha256']
    assert sha(DATA) == audit['gdpa1_sha256']
    index = read(DATA_DIR / 'index.json')
    index['shards'] = [s for s in index['shards'] if s['source'] == 'oas' and s['split'] == 'train']
    write_json(OUT / 'oas_index.json', index)
    train = IndexedPreparedDataset(OUT / 'oas_index.json')
    held = [validate_prepared_row(row) for row in read(DATA_DIR / 'heldout_512.json') if row['source'] == 'oas_paired']
    held = held[:256]
    assert len(held) >= 128 and all(r.chain_roles == ROLES for r in held)
    seen = {tuple(c.sequence for c in r.chains) for r in held}
    pairs, ids = [], []
    rng = random.Random(SEED)
    while len(pairs) < STEPS * BATCH:
        i = rng.randrange(len(train))
        r = train[i]
        key = tuple(c.sequence for c in r.chains)
        if r.chain_roles != ROLES or key in seen:
            continue
        if any(not set(c.sequence).issubset(AMINO_ACIDS) or any(c.metadata.get('synthetic_residue_mask', [])) for c in r.chains):
            continue
        pairs.append(r)
        ids.append(i)
        seen.add(key)
    write_json(OUT / 'train_rows.json', ids)
    return pairs, held


def gpu(batch):
    return {k: v.to(DEVICE) for k, v in batch.items()}


def chain_vectors(model, raw):
    batch = gpu(raw)
    # Representation forward hides explicit relation labels as in the standard probe.
    batch['input_ids'] = batch['input_ids'].masked_fill(batch['explicit_relation_mask'], model.tokenizer.mask_token_id)
    _, hidden = model.denoise(**model.feature_args(batch), output_hidden_states=True)
    vectors = []
    for role in ROLES:
        mask = batch['attention_mask'] & batch['residue_mask'] & (batch['role_ids'] == CHAIN_ROLE_TO_ID[role])
        n = mask.sum(dim=1, keepdim=True)
        if not n.all():
            raise ValueError('Missing observed chain')
        pooled = (hidden.float() * mask.unsqueeze(-1)).sum(dim=1) / n
        vectors.append(F.normalize(pooled, dim=1))
    return vectors


def supervised_tokens(model, raw, seed):
    noisy = v141_bert_corrupt(dict(raw), model.tokenizer, torch.Generator().manual_seed(seed))
    count = int(noisy['labels'].ne(-100).sum())
    if not count:
        raise ValueError('No BERT training targets')
    return model(**gpu(noisy))['loss_sum'], count


@torch.no_grad()
def assess(model, held, directory):
    model.eval()
    collator = V141BERTCollator(model.config)
    hs, ls = [], []
    total_nll = 0.
    targets = 0
    for start in range(0, len(held), BATCH):
        raw = collator(held[start:start+BATCH])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, n = supervised_tokens(model, raw, SEED + 10000 + start)
            h, l = chain_vectors(model, raw)
        hs.append(h)
        ls.append(l)
        total_nll += loss.item()
        targets += n
    sims = torch.cat(hs) @ torch.cat(ls).T
    matched = sims.diag()
    other = (sims.sum() - matched.sum()) / (sims.numel() - len(matched))
    geometry = dict(n=len(held), matched_cos=matched.mean().item(), mismatched_cos=other.item(),
                    matched_minus_mismatched=(matched.mean()-other).item(), frac_over_margin=(matched>MARGIN).float().mean().item(),
                    masked_nll=total_nll/targets, targets=targets)
    write_json(directory / 'geometry.json', geometry)
    print(directory.name, geometry, flush=True)
    scores = eval_gdpa1_main4(model, DEVICE, batch_size=16)
    write_json(directory / 'results.json', dict(geometry=geometry, gdpa1=scores))
    print(directory.name, scores['paper_main4'], scores['Titer'], flush=True)


def fit(name, weight, pairs, held):
    arm = OUT / name
    arm.mkdir(exist_ok=True)
    if (arm / 'results.json').is_file():
        return
    ptr = arm / 'latest_checkpoint.json'
    if not ptr.exists():
        model = load_model(PARENT).train()
        collator = V141BERTCollator(model.config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
        with (arm / 'train.jsonl').open('w') as log:
            for step in range(STEPS):
                torch.manual_seed(SEED + step)
                raw = collator(pairs[step*BATCH:(step+1)*BATCH])
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss_sum, n = supervised_tokens(model, raw, SEED + step)
                    ce = loss_sum / n
                    with torch.set_grad_enabled(bool(weight)):
                        h, l = chain_vectors(model, raw)
                        cos = (h*l).sum(dim=1)
                        penalty = F.relu(cos - MARGIN).square().mean()
                    loss = ce + weight * penalty
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                log.write(json.dumps(dict(step=step+1, nll=ce.item(), cos=cos.detach().mean().item(),
                                          auxiliary=penalty.item(), grad_norm=norm.item()), allow_nan=False)+'\n')
                log.flush()
        state = dict(step=STEPS, parent_step=62000, next_batch=STEPS, seen_records=len(pairs), epoch=0)
        save_full_checkpoint(arm,model,optimizer,scheduler,state,0,1)
        del model, optimizer, scheduler
    ck = Path(read(ptr)['path'])
    assert read(ck/'state.json')['step'] == STEPS
    assess(load_model(ck), held, arm)


def run():
    pairs, held = inputs()
    sig = sha(PARENT / 'model.safetensors')
    assert sig == read(PARENT_RUN / 'complete.json')['model_sha256']
    plan = dict(parent=str(PARENT), sha256=sig, initialization='weights only, fresh AdamW', steps=STEPS, batch=BATCH,
                lr=LR, seed=SEED, train_rows_sha256=sha(OUT/'train_rows.json'), heldout_source='V11 valid oas_paired',
                heldout_rows=len(held), margin=MARGIN, regularizer='mean(relu(cos(VH,VL)-margin)**2)',
                weights=dict(control=0., hl_loss=1.), preset_endpoint=STEPS)
    if (OUT/'plan.json').exists() and read(OUT/'plan.json') != plan:
        raise ValueError('This run already contains a different plan')
    write_json(OUT/'plan.json',plan)
    parent = OUT / 'parent'
    parent.mkdir(exist_ok=True)
    if not (parent/'results.json').exists():
        assess(load_model(PARENT), held, parent)
    for name, weight in plan['weights'].items():
        fit(name, weight, pairs, held)
    results = {name:read(OUT/name/'results.json') for name in ('parent','control','hl_loss')}
    write_json(OUT/'comparison.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(), results=results))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'pilot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
