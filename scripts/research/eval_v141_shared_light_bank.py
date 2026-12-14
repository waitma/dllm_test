"""In pllm, run python -Bu -m scripts.research.eval_v141_shared_light_bank. Add --filtered to compare the filtered checkpoint on the frozen banks."""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from scripts.research import train_v141_pair_general as exp
from scripts.research.prepare_v141_pair_general import clean
from scripts.research.bert_mlm_data import sha, write_json
from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord

OUT = exp.base.ROOT / 'output/diagnostics/v141_shared_light_bank_20261203'
ARMS = ('parent', 'control', 'joint')
BANK_SIZE, MAX_QUERIES, CALIBRATION = 128, 128, 32
BLOCK, BATCH = 8, 64


def ordered(values, namespace):
    def key(seq):
        return hashlib.sha256(('fixed-light-bank-v1/' + namespace + '/' + seq).encode()).digest()
    return sorted(values, key=key)


def cohort(source, index, excluded):
    partners, h3 = {}, {}
    for shard in index['shards']:
        if (shard['source'], shard['split']) != (source, 'valid'):
            continue
        with open(shard['path']) as handle:
            for line in handle:
                row = exp.base.validate_prepared_row(json.loads(line))
                if source == 'oas' and row.metadata.get('species') != 'human':
                    continue
                p = clean(row)
                if p is None or p.h in excluded[0] or p.l in excluded[1] or p.h3 in excluded[2]:
                    continue
                partners.setdefault(p.h, set()).add(p.l)
                h3.setdefault(p.h, set()).add(p.h3)
    lights = set().union(*partners.values())
    bank = ordered(lights, source + '/L')[:BANK_SIZE]
    refs = ordered(partners, source + '/reference-H')[:CALIBRATION]
    ref_clusters = set().union(*(h3[h] for h in refs))
    eligible = [h for h in partners if h not in refs and ref_clusters.isdisjoint(h3[h])]
    positions = {l:i for i,l in enumerate(bank)}
    available = {h:sorted(positions[l] for l in partners[h] if l in positions) for h in eligible}
    covered = [h for h in eligible if available[h]]
    queries, used_clusters = [], set()
    for h in ordered(covered, source + '/query-H'):
        if used_clusters.isdisjoint(h3[h]):
            queries.append(h)
            used_clusters.update(h3[h])
        if len(queries) == MAX_QUERIES:
            break
    assert len(bank)==BANK_SIZE and len(refs)==CALIBRATION and queries
    assert len(set(bank))==BANK_SIZE and set(queries).isdisjoint(refs)
    return dict(bank=bank, calibration=refs, queries=queries, truth=[available[h] for h in queries],
                eligible_unique_lights=len(lights), eligible_queries=len(eligible), covered_queries=len(covered))


def freeze():
    base = exp.base
    train, _ = exp.inputs('train')
    with base.DATA.open() as handle:
        properties = list(csv.DictReader(handle))
    excluded = ({r.chains[0].sequence for r in train}, {r.chains[1].sequence for r in train},
                {r.chains[0].regions['CDR3'] for r in train})
    excluded[0].update(r['vh_protein_sequence'] for r in properties)
    excluded[1].update(r['vl_protein_sequence'] for r in properties)
    index_path = base.DATA_DIR/'index.json'
    assert sha(index_path)==base.read(base.DATA_DIR/'audit.json')['train_index_sha256']
    index = base.read(index_path)
    sets = {k:cohort(src, index, excluded) for k,src in [('oas','oas'),('asd','asd_antibody')]}
    sets['gdp'] = dict(queries=[r['vh_protein_sequence'] for r in properties],
                       bank=sets['oas']['bank'][:32], native=[r['vl_protein_sequence'] for r in properties],
                       ids=[r['antibody_id'] for r in properties])
    assert set(sets['gdp']['bank']).isdisjoint(sets['gdp']['native'])
    previous = base.read(exp.OUT/'comparison.json')['arms']
    models = {}
    for arm in ARMS:
        ckpt = exp.checkpoint(arm)
        digest = sha(ckpt/'model.safetensors')
        assert previous[arm]['sha256']==digest
        models[arm] = dict(path=str(ckpt), sha256=digest)
    plan = dict(sets=sets, models=models, training_data_hash=sha(exp.OUT/'train.json'),
                gdp_sha256=sha(base.DATA), scoring='joint final hidden means; cosine; all candidates; equal ties rank last',
                secondary='subtract mean score per light across 32 disjoint H from same source',
                gdp='native-minus-mean of fixed 32 human OAS lights; Spearman on available Titer')
    path = OUT/'plan.json'
    if path.exists() and base.read(path)!=plan:
        raise ValueError('Existing bank, queries, weights, or protocol differ')
    write_json(path,plan)
    return plan


def record(h, l):
    chains = [BioSeqChain(h,exp.base.ROLES[0]), BioSeqChain(l,exp.base.ROLES[1])]
    return BioSeqRecord(chains,'antibody','paired_repertoire')


@torch.inference_mode()
def score_all(plan, out=OUT, arms=ARMS):
    models = {arm:exp.base.load_model(Path(plan['models'][arm]['path'])).eval() for arm in arms}
    collator = exp.base.V141BERTCollator(next(iter(models.values())).config)
    plan_sha = sha(out/'plan.json')
    for name, data in plan['sets'].items():
        hs = data.get('calibration',[]) + data['queries']
        width = len(data['bank']) + int(name=='gdp')
        directory = out/name
        directory.mkdir(exist_ok=True)
        blocks = []
        for start in range(0,len(hs),BLOCK):
            path = directory/f'block_{start:04d}.npz'
            chunk = hs[start:start+BLOCK]
            if not path.exists():
                entries = [record(h,l) for i,h in enumerate(chunk,start)
                           for l in (data['bank']+[data['native'][i]] if name=='gdp' else data['bank'])]
                values = {arm:[] for arm in arms}
                for j in range(0,len(entries),BATCH):
                    raw = collator(entries[j:j+BATCH])
                    for arm,model in models.items():
                        values[arm].append(exp.scores(model,raw,1).flatten().cpu().numpy())
                matrices = {arm:np.concatenate(parts).reshape(len(chunk),width) for arm,parts in values.items()}
                temp = path.with_suffix('.tmp.npz')
                np.savez(temp,plan_sha=plan_sha,**matrices)
                temp.replace(path)
            with np.load(path,allow_pickle=False) as cache:
                assert cache['plan_sha'].item()==plan_sha
                block = {arm:cache[arm] for arm in arms}
            assert all(m.shape==(len(chunk),width) and np.isfinite(m).all() for m in block.values())
            blocks.append(block)
            if start%32==0:
                print(name,start+len(chunk),len(hs),flush=True)
        np.savez_compressed(directory/'scores.npz',plan_sha=plan_sha,
                            **{arm:np.concatenate([b[arm] for b in blocks]) for arm in arms})


def ranks(scores, truth):
    out = []
    for row, correct in zip(scores,truth):
        negative = np.ones(len(row),dtype=bool)
        negative[correct] = False
        out.append(1+int(np.sum(row[negative]>=max(row[correct]))))
    return np.array(out)


def describe(r):
    return dict(n=len(r),top1=int((r==1).sum()),top5=int((r<=5).sum()),top10=int((r<=10).sum()),
                mrr=float((1/r).mean()),median_rank=float(np.median(r)))


def shuffled_query_control(scores, truth, permutations, observed_mrr):
    # Reassign score rows to H without disturbing the bank or the marginal popularity of any L.
    reciprocal = np.empty((len(truth),len(truth)))
    for i, labels in enumerate(truth):
        reciprocal[i] = 1/ranks(scores,[labels]*len(scores))
    null = reciprocal[np.arange(len(truth)),permutations].mean(1)
    return dict(mean_mrr=float(null.mean()), upper95=float(np.quantile(null,.95)),
                one_sided_p=float((1+np.count_nonzero(null>=observed_mrr))/(1+len(null))))


def summarize(plan, out=OUT):
    rng = np.random.default_rng(739)
    results = {}
    for name in ('oas','asd'):
        data = plan['sets'][name]
        truth = data['truth']
        stats, by_arm = {}, {}
        permutations = np.stack([rng.permutation(len(truth)) for _ in range(5000)])
        with np.load(out/name/'scores.npz') as store:
            assert store['plan_sha'].item()==sha(out/'plan.json')
            for arm in plan['models']:
                ref, test = np.split(store[arm],[CALIBRATION])
                bias = ref.mean(0,dtype=np.float64)
                by_arm[arm] = {}
                stats[arm] = {}
                for mode,matrix in [('raw',test),('calibrated',test-bias),
                                    ('light_only',np.broadcast_to(bias,test.shape))]:
                    rank = ranks(matrix,truth)
                    by_arm[arm][mode] = rank
                    stats[arm][mode] = describe(rank)
                    stats[arm][mode]['unique_top_choices'] = len(set(matrix.argmax(1).tolist()))
                    if mode!='light_only':
                        stats[arm][mode]['shuffled_H']=shuffled_query_control(matrix,truth,permutations,stats[arm][mode]['mrr'])
        delta = {}
        draws = rng.integers(len(truth),size=(10000,len(truth)))
        comparisons = [('joint','control')]
        if 'joint_filtered' in by_arm:
            comparisons.extend([('joint_filtered','control'), ('joint_filtered','joint')])
        for model, baseline in comparisons:
            contrasts = {}
            for mode in ('raw','calibrated'):
                d = 1/by_arm[model][mode] - 1/by_arm[baseline][mode]
                contrasts[mode] = dict(mrr=float(d.mean()), paired_query_interval95=np.quantile(d[draws].mean(1),[.025,.975]).tolist())
            delta[f'{model}_minus_{baseline}'] = contrasts
        results[name] = dict(arms=stats, **delta, n_queries=len(truth), bank=len(data['bank']),
                             covered_queries=data['covered_queries'], eligible_queries=data['eligible_queries'],
                             eligible_unique_lights=data['eligible_unique_lights'],
                             uniform_random_top1=float(np.mean([len(x)/len(data['bank']) for x in truth])),
                             multi_positive_queries=sum(len(x)>1 for x in truth))
    with exp.base.DATA.open() as handle:
        frame = list(csv.DictReader(handle))
    assert [r['antibody_id'] for r in frame]==plan['sets']['gdp']['ids']
    titer = np.array([float(r['Titer']) if r['Titer'] else np.nan for r in frame])
    mask = np.isfinite(titer)
    assert mask.sum()==239
    partners = {}
    for row, valid in zip(frame,mask):
        if valid:
            partners.setdefault(row['vh_protein_sequence'],set()).add(row['vl_protein_sequence'])
    results['titer_dataset'] = dict(unique_heavies=len(partners), unique_pairs=sum(map(len,partners.values())),
                                     heavy_with_multiple_measured_lights=sum(len(ls)>1 for ls in partners.values()))
    results['titer'] = {}
    with np.load(out/'gdp/scores.npz') as store:
        assert store['plan_sha'].item()==sha(out/'plan.json')
        for arm in plan['models']:
            scores = store[arm]
            assert scores.shape==(len(titer),33)
            margin = scores[:,-1]-scores[:,:-1].mean(1)
            with np.load(exp.OUT/arm/'titer_pair_scores.npz') as old:
                assert list(old['ids'])==plan['sets']['gdp']['ids']
                drift=float(np.max(np.abs(old['scores'][:,0]-scores[:,-1])))
                matched_margin=old['scores'][:,0]-old['scores'][:,1:].mean(1)
            assert drift<.002
            results['titer'][arm] = dict(n=int(mask.sum()), fixed_background_spearman=float(spearmanr(margin[mask],titer[mask]).statistic),
                                         previous_matched_background_spearman=float(spearmanr(matched_margin[mask],titer[mask]).statistic),
                                         native_score_max_abs_change=drift)
    write_json(out/'results.json',dict(plan_sha256=sha(out/'plan.json'),results=results))
    print('complete',flush=True)


def evaluate_filtered(out):
    arm = 'joint_filtered'
    plan = exp.base.read(OUT/'plan.json')
    original_hash = sha(OUT/'plan.json')
    assert original_hash == exp.base.read(OUT/'results.json')['plan_sha256']
    assert plan['training_data_hash'] == sha(exp.OUT/'train.json') and plan['gdp_sha256'] == sha(exp.base.DATA)
    ckpt = exp.checkpoint(arm)
    digest = sha(ckpt/'model.safetensors')
    assert exp.base.read(exp.OUT/arm/'result.json')['sha256'] == digest
    plan['models'][arm] = dict(path=str(ckpt), sha256=digest)
    plan['baseline_plan_sha256'] = original_hash
    path = out/'plan.json'
    if path.exists() and exp.base.read(path) != plan:
        raise ValueError('Frozen filtered evaluation inputs differ')
    write_json(path,plan)
    score_all(plan,out,(arm,))
    for name in plan['sets']:
        path = out/name/'scores.npz'
        with np.load(path) as new, np.load(OUT/name/'scores.npz') as old:
            assert new['plan_sha'].item()==sha(out/'plan.json') and old['plan_sha'].item()==original_hash
            matrices = {key:old[key] for key in ARMS}
            matrices[arm] = new[arm]
        assert all(matrix.shape == matrices[arm].shape for matrix in matrices.values())
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,plan_sha=sha(out/'plan.json'),**matrices)
        tmp.replace(path)
    summarize(plan,out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--filtered', action='store_true')
    args = parser.parse_args()
    out = exp.OUT/'joint_filtered'/'fixed_bank' if args.filtered else OUT
    out.mkdir(exist_ok=True,parents=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.filtered:
            evaluate_filtered(out)
        else:
            frozen = freeze()
            score_all(frozen)
            summarize(frozen)
