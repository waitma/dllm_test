"""In pllm run python -Bu -m scripts.research.filter_v141_pair_candidates to score the frozen training candidates."""
from collections import Counter, defaultdict
import csv
import fcntl
import hashlib
import json

import numpy as np
import torch
from transformers import RoFormerForSequenceClassification, RoFormerTokenizer

from scripts.research import train_v141_pair_general as exp
from scripts.research.bert_mlm_data import sha, write_json

OUT = exp.FILTER_DIR
LOCI = {'K': 'kappa', 'L': 'lambda'}
AA = set('ACDEFGHIKLMNPQRSTVWY')
N_PER_SPLIT = 512
TAIL = .05


def collect(bundle):
    records = [tuple(row['chains']) for row in bundle['records']]
    blocked_h = {h for h, _ in records}
    blocked_l = {l for _, l in records}
    for name in ('oas', 'asd'):
        held, _ = exp.inputs(name)
        blocked_h.update(r.sequences[0] for r in held)
        blocked_l.update(r.sequences[1] for r in held)
    fixed = exp.base.read(exp.OUT.parent/'v141_shared_light_bank_20261203/plan.json')
    for cohort in fixed['sets'].values():
        blocked_h.update(cohort['queries'])
        blocked_h.update(cohort.get('calibration', []))
        blocked_l.update(cohort['bank'])
        blocked_l.update(cohort.get('native', []))
    with exp.base.DATA.open() as handle:
        for row in csv.DictReader(handle):
            blocked_h.add(row['vh_protein_sequence'])
            blocked_l.add(row['vl_protein_sequence'])
    labels = {pair: set() for pair in records}
    known = defaultdict(set)
    train_h = {h for h, _ in records}
    reservoir = set()
    for shard in exp.base.read(exp.OUT/'oas_index.json')['shards']:
        assert (shard['source'], shard['split']) == ('oas', 'train')
        with open(shard['path'], 'rb') as handle:
            for line in handle:
                row = json.loads(line)
                roles = row['chain_roles']
                if 'antibody_heavy' not in roles or 'antibody_light' not in roles:
                    continue
                h, l = (row['chains'][roles.index(role)] for role in exp.base.ROLES)
                meta = row['metadata']
                species, locus = meta.get('species'), meta.get('l_locus')
                if h in train_h:
                    known[h].add(l)
                    if (h, l) in labels:
                        labels[h, l].add((species, locus))
                if species != 'human' or locus not in LOCI or h in blocked_h or l in blocked_l:
                    continue
                tag = hashlib.sha256(('immunomatch-filter-v1/' + h + '/' + l).encode()).digest()
                if tag[0] >= 8 or len(h)+len(l)+3 > 256 or (set(h)|set(l))-AA:
                    continue
                if any(any(c.get('synthetic_residue_mask', [])) for c in row.get('chain_metadata', {}).values()):
                    continue
                reservoir.add((tag, h, l, locus))
    used_h, used_l = set(), set()
    samples = {k: [] for k in LOCI}
    for _, h, l, locus in sorted(reservoir):
        if len(samples[locus]) == 2*N_PER_SPLIT or h in used_h or l in used_l:
            continue
        used_h.add(h)
        used_l.add(l)
        samples[locus].append((h, l))
    assert all(len(s) == 2*N_PER_SPLIT for s in samples.values())
    assert all(values for values in labels.values())
    metadata = [next(iter(labels[p])) if len(labels[p]) == 1 else (None, None) for p in records]
    return records, metadata, known, samples


@torch.inference_mode()
def score(locus, examples):
    path = exp.base.ROOT/'data/downstream/immunomatch'/('immunomatch-'+LOCI[locus])
    tok = RoFormerTokenizer.from_pretrained(path, local_files_only=True)
    model = RoFormerForSequenceClassification.from_pretrained(path, local_files_only=True).cuda().eval()
    result = []
    # These are canonical, single-residue vocab tokens. Check the paired encoding against the model tokenizer.
    vocab = {aa: tok.convert_tokens_to_ids(aa) for aa in AA}
    assert tok.unk_token_id not in vocab.values()
    ids = {}
    for h, l in examples:
        for s in (h, l):
            if s not in ids:
                ids[s] = [vocab[aa] for aa in s]
    for start in range(0, len(examples), 48):
        batch = examples[start:start+48]
        enc = [tok.prepare_for_model(ids[h], ids[l], padding='max_length', max_length=256,
                                     truncation=False, return_attention_mask=True) for h,l in batch]
        x = {k: torch.tensor([row[k] for row in enc], device='cuda') for k in enc[0]}
        if start == 0:
            h,l = batch[0]
            official = tok(' '.join(h),' '.join(l),padding='max_length',max_length=256,return_tensors='pt')
            assert all(torch.equal(x[k][0].cpu(), official[k][0]) for k in x)
        probs = model(**x).logits.float().softmax(1)[:,1].cpu().numpy()
        assert np.isfinite(probs).all()
        result.extend(probs.tolist())
    return np.array(result), {name: sha(path/name) for name in ('config.json','vocab.txt','pytorch_model.bin')}


def run():
    spec = exp.base.read(exp.OUT/'data.json')['sets']['train']
    panel_path = exp.OUT/'train.json'
    assert sha(panel_path) == spec['sha256']
    bundle = exp.base.read(panel_path)
    rows = bundle['candidates']
    records, metadata, known, samples = collect(bundle)
    print('metadata and calibration pairs ready', flush=True)
    scores = np.full((len(rows),4), np.nan)
    allowed = np.zeros_like(scores, dtype=bool)
    allowed[:,0] = True
    stats, cuts, manifests, reference_scores = {}, {}, {}, {}
    for locus in LOCI:
        examples = list(samples[locus])
        coordinates = []
        for i, candidates in enumerate(rows):
            source = candidates[0]
            h, _ = records[source]
            for col, j in enumerate(candidates):
                l = records[j][1]
                if col and l in known[h]:
                    continue
                if metadata[source][0] != 'human' or metadata[j] != ('human', locus):
                    continue
                if len(h)+len(l)+3 > 256 or (set(h)|set(l))-AA:
                    continue
                examples.append((h,l))
                coordinates.append((i,col))
        preds, manifests[locus] = score(locus, examples)
        calibration, audit, candidate_scores = np.split(preds,[N_PER_SPLIT,2*N_PER_SPLIT])
        cutoff = float(np.quantile(calibration, TAIL))
        cuts[locus] = cutoff
        for (i,col), value in zip(coordinates,candidate_scores):
            scores[i,col] = value
            if col:
                allowed[i,col] = value < cutoff
        reference_scores[locus] = dict(pairs=samples[locus], scores=preds[:2*N_PER_SPLIT].tolist(),
                                       first_n_calibration=N_PER_SPLIT)
        stats[locus] = dict(cutoff=cutoff, calibration_n=len(calibration), audit_n=len(audit),
                            audit_native_below=int((audit < cutoff).sum()), scored_pairs=len(coordinates))
        print(locus,stats[locus],flush=True)
    score_path = OUT/'scores.npz'
    tmp = score_path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, scores=scores, allowed=allowed)
    tmp.replace(score_path)
    write_json(OUT/'reference_scores.json', reference_scores)
    report = dict(train_sha256=spec['sha256'], scores_sha256=sha(score_path), weights=manifests,
                  calibration_reference_sha256=sha(OUT/'reference_scores.json'), native_tail_quantile=TAIL,
                  model_by_light=stats, cutoffs=cuts, n_heavies=len(rows), weak_negative_count=int(allowed[:,1:].sum()),
                  unscored_alternatives=int((~np.isfinite(scores[:,1:])).sum()),
                  unknown_count=int((~allowed[:,1:]).sum()), groups_by_weak_negative_count=dict(sorted(Counter(map(int,allowed[:,1:].sum(1))).items())),
                  hard_kept=int(allowed[:,1:3].sum()), random_kept=int(allowed[:,3].sum()))
    write_json(OUT/'filter.json',report)
    print({k:v for k,v in report.items() if k not in ('weights','model_by_light')},flush=True)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'filter.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_float32_matmul_precision('high')
        run()
