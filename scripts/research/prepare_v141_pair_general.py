"""In pllm, run python -Bu -m scripts.research.prepare_v141_pair_general before the paired training runs."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
import random

import numpy as np

from scripts.research import train_v141_hl_similarity_pilot as base
from scripts.research.bert_mlm_data import IndexedPreparedDataset, sha, write_json
from dllm.pipelines.immune_llada.data.records import BioSeqRecord

OUT = base.ROOT / 'output/diagnostics/v141_bert62k_pair_general_20261203'
SEED = 93217
STEPS, BATCH, TEST_N = 512, 16, 512


@dataclass
class Pair:
    record: dict
    h: str
    l: str
    h3: str
    group: tuple


def clean(r):
    roles = r.chain_roles
    if not all(role in roles for role in base.ROLES):
        return None
    h, l = [r.chains[roles.index(role)] for role in base.ROLES]
    h3 = r.identifiers.get('heavy_h3_core')
    if not h3 or h3 not in h.sequence:
        return None
    for c, limit in [(h, 166), (l, 134)]:
        if not 65 <= len(c.sequence) <= limit or set(c.sequence)-set(base.AMINO_ACIDS) or any(c.metadata.get('synthetic_residue_mask', [])):
            return None
    # The model receives the same receptor-only format across sources; metadata used to select decoys stays outside.
    chains = [type(c)(sequence=c.sequence, role=c.role, regions=c.regions) for c in (h, l)]
    row = BioSeqRecord(chains=chains, task_type='antibody', source='paired_repertoire', split=r.split)
    return Pair(row.to_dict(), h.sequence, l.sequence, h3,
                (r.metadata.get('species', ''), r.metadata.get('l_locus', ''), len(l.sequence)))


def select_distinct(pairs, previous):
    used = [s.copy() for s in previous]
    chosen = []
    for p in pairs:
        keys = (p.h, p.l, p.h3)
        if any(key in s for s, key in zip(used, keys)):
            continue
        chosen.append(p)
        for s, key in zip(used, keys):
            s.add(key)
    return chosen


def panel(pool, n, training, known, rng):
    groups = defaultdict(list)
    for j, p in enumerate(pool):
        groups[p.group].append(j)
    output = []
    for i, p in enumerate(pool):
        same = [j for j in groups[p.group] if pool[j].l not in known[p.h] and j != i]
        if len(same) < 7:
            continue
        # Hard distractors have the same length and, for OAS, species and light locus.
        # Rank a fixed random subset by full-chain sequence identity, then sample from its nearest neighbours.
        sample = rng.sample(same, min(96, len(same)))
        letters = np.frombuffer(''.join(pool[j].l for j in sample).encode(), dtype='S1').reshape(len(sample), -1)
        matches = (letters == np.frombuffer(p.l.encode(), dtype='S1')).sum(1)
        nearest = [sample[k] for k in np.argsort(-matches, kind='stable')[:max(7, (len(sample)+3)//4)]]
        hard = rng.sample(nearest, 2 if training else 7)
        if training:
            j = rng.randrange(len(pool))
            while j in hard or pool[j].l in known[p.h]:
                j = rng.randrange(len(pool))
            hard.append(j)
        output.append([i, *hard])
        if len(output) == n:
            return output
    raise ValueError(f'Only {len(output)} eligible anchors for {n} requested')


def save(name, pool, candidates):
    path = OUT / (name + '.json')
    used = sorted({j for row in candidates for j in row})
    lookup = {j:i for i,j in enumerate(used)}
    write_json(path, dict(records=[pool[j].record for j in used], candidates=[[lookup[j] for j in row] for row in candidates]))
    return dict(path=str(path), sha256=sha(path), anchors=len(candidates), candidates=len(candidates[0]), used_pairs=len(used))


def prepare():
    master = base.DATA_DIR / 'index.json'
    audit = base.read(base.DATA_DIR / 'audit.json')
    assert sha(master) == audit['train_index_sha256'] and sha(base.DATA) == audit['gdpa1_sha256']
    idx = base.read(master)
    rng = random.Random(SEED)
    forbidden = [set(), set(), set()]
    with base.DATA.open() as f:
        for r in csv.DictReader(f):
            forbidden[0].add(r['vh_protein_sequence'])
            forbidden[1].add(r['vl_protein_sequence'])
    for raw in base.read(base.DATA_DIR / 'heldout_512.json'):
        r = clean(base.validate_prepared_row(raw))
        if r:
            for s, key in zip(forbidden, (r.h, r.l, r.h3)):
                s.add(key)
    test_exclude = [s.copy() for s in forbidden]
    all_info = {}
    for source, name in [('oas','oas'), ('asd_antibody','asd')]:
        valid = []
        known = defaultdict(set)
        for shard in idx['shards']:
            if (shard['source'],shard['split']) != (source,'valid'):
                continue
            with open(shard['path']) as f:
                for line in f:
                    p = clean(base.validate_prepared_row(json.loads(line)))
                    if p:
                        valid.append(p)
                        known[p.h].add(p.l)
        rng.shuffle(valid)
        pool = select_distinct(valid, test_exclude)
        candidates = panel(pool, TEST_N, False, known, rng)
        all_info[name] = save(name, pool, candidates)
        for p in valid:
            for s,key in zip(forbidden,(p.h,p.l,p.h3)):
                s.add(key)
        for row in candidates:
            for j in row:
                p=pool[j]
                for s,key in zip(test_exclude,(p.h,p.l,p.h3)):
                    s.add(key)
    train_index = OUT / 'oas_index.json'
    idx['shards'] = [s for s in idx['shards'] if (s['source'],s['split']) == ('oas','train')]
    write_json(train_index,idx)
    data = IndexedPreparedDataset(train_index)
    pool = []
    seen = [s.copy() for s in forbidden]
    for i in rng.sample(range(len(data)), 4*STEPS*BATCH):
        p = clean(data[i])
        if not p or any(k in s for k,s in zip((p.h,p.l,p.h3),seen)):
            continue
        for k,s in zip((p.h,p.l,p.h3),seen):
            s.add(k)
        pool.append(p)
        if len(pool) == 10000:
            break
    groups = Counter(p.group for p in pool)
    pool = [p for p in pool if groups[p.group] >= 18][:STEPS*BATCH]
    known = {p.h:{p.l} for p in pool}
    candidates = panel(pool, STEPS*BATCH, True, known, rng)
    assert len(pool) == len(candidates) == STEPS*BATCH
    all_info['train'] = save('train',pool,candidates)
    write_json(OUT/'data.json',dict(seed=SEED, sets=all_info, master_index_sha256=sha(master),
                                  gdpa1_sha256=sha(base.DATA), train_selection='OAS only',
                                  separation='no individual heavy, light or heavy CDR3 exact match across experiment sets',
                                  oas_hard='same species / light locus / light length, closest quartile of up to 96',
                                  asd_hard='same light length, closest quartile of up to 96'))
    print(all_info,flush=True)


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    prepare()
