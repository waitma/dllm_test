"""Replicate a development-frozen H3 profile on 2048 new connected groups.

Activate pllm; python /project_c20250601/251105016/project/dllm_test/scripts/
downstream/replicate_cdr_retrieval.py --run ABS --action prepare|execute|audit.
One cold model query per case; no edit queries, tuning, or optional stopping.
"""
import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import sha, write, verified, load, inputs, Oracle
from scripts.downstream.prepare_cdr_edit_rounds import receptor_key
from scripts.downstream.run_cdr_edit_continuation_control import digest
from downstream.cdr_retrieval import ALPHABET, REGIONS, encode_visible, nearest, profile, decode

HISTORICAL = ROOT/'output/downstream_generation/diffusion_cdr58000_edit_rounds_20261029'
SALT = 'cdr-profile-replication-20261031-v1:'


def pool(run):
    """Rebuild original full-H/H3/heavy-cluster connected components."""
    parent_audit = json.loads((HISTORICAL/'data_audit.json').read_text())
    source = next(Path(p) for p in parent_audit['files'] if p.endswith('/valid/oas-00000.jsonl'))
    oldfile = next(Path(p) for p in parent_audit['files'] if p.endswith('/token_valid_disjoint.jsonl'))
    assert sha(source) == parent_audit['files'][str(source)]
    assert sha(oldfile) == parent_audit['files'][str(oldfile)]
    old = [json.loads(line)['record'] for line in oldfile.read_text().splitlines()]
    old_h = {x['chains'][x['chain_roles'].index('antibody_heavy')] for x in old if 'antibody_heavy' in x['chain_roles']}
    old_h3 = {x['regions']['0']['CDR3'] for x in old if x.get('source') == 'oas_paired' and 'regions' in x}
    candidates = {}
    for i, line in enumerate(source.read_text().splitlines()):
        x = json.loads(line)
        if x['chain_roles'] != ['antibody_heavy', 'antibody_light']:continue
        h, light = x['chains']
        if len(h) >= 167 or len(light) >= 135 or not set(h+light) <= set(ALPHABET):continue
        if not all(x.get('regions', {}).get(str(c), {}).get(n) for c in (0, 1) for n in REGIONS):continue
        if h in old_h or x['regions']['0']['CDR3'] in old_h3:continue
        k = receptor_key(x);candidates[k] = dict(key=k, record=x, source_row=i)
    assert len(candidates) == parent_audit['candidate_records']
    parent = {k:k for k in candidates};seen = {}
    def find(k):
        while parent[k] != k:parent[k] = parent[parent[k]];k = parent[k]
        return k
    for k, item in candidates.items():
        x = item['record'];cluster = ast.literal_eval(x['metadata']['ab_cluster_key'])[0]
        for tag in ['h:'+x['chains'][0], 'h3:'+x['regions']['0']['CDR3'], 'cluster:'+cluster]:
            if tag in seen:parent[find(k)] = find(seen[tag])
            else:seen[tag] = k
    groups = defaultdict(list)
    for k in sorted(candidates):groups[find(k)].append(k)
    assert len(groups) == parent_audit['heavy_groups']
    previous_files = [HISTORICAL/'cohorts.json', HISTORICAL/'round3_transition/cohorts.json',
        HISTORICAL/'continuation_control/heldout.json', HISTORICAL/'extended_1024/continuation_control/heldout.json',
        run/'retrieval_search/confirmation.json']
    previous = [row for p in previous_files for row in json.loads(p.read_text())]
    used = {x['group'] for x in previous};assert len(used) == 2816
    selected = []
    for members in groups.values():
        group = digest('|'.join(sorted(members)))
        if group in used:continue
        key = min(members, key=lambda k:digest(SALT+'representative:'+k))
        selected.append(dict(**candidates[key], group=group, mode='H3', case_id=key+':H3', seed=20261031))
    selected.sort(key=lambda x:digest(SALT+x['group']))
    assert len(selected) >= 2048
    return selected[:2048], {str(p):sha(p) for p in previous_files+[source, oldfile, HISTORICAL/'data_audit.json']}


def prepare(args):
    verified(args)
    original = args.run/'retrieval_search';selection = json.loads((original/'selection.json').read_text())
    spec = json.loads((original/'plan.json').read_text())
    assert selection['plan_sha'] == sha(original/'plan.json')
    name = selection['development_winners']['profile']['config']
    assert name == 'profile_k256_t4.0_w0.1'
    assert json.loads((original/'audit.json').read_text())['status'] == 'passed'
    assert json.loads((original/'independent_bank_audit.json').read_text())['status'] == 'passed'
    rows, bindings = pool(args.run)
    out = args.run/'profile_replication_2048';out.mkdir(exist_ok=False)
    write(out/'cases.json', rows)
    paths = [Path(__file__), ROOT/'downstream/cdr_retrieval.py', ROOT/'scripts/downstream/summarize_cdr_edit_evidence.py',
        original/'plan.json', original/'selection.json', original/'bank.npz', original/'independent_bank_audit.json']
    plan = dict(schema='cdr_profile_independent_replication_v1', utc=datetime.now(timezone.utc).isoformat(),
        model_sha=verified(args)['snapshot']['model_sha256'], model_step=62500,
        sources={str(p):sha(p) for p in paths}, data_bindings=bindings, cases_sha=sha(out/'cases.json'),
        method=name, config=spec['configs'][name], n=2048, prior_groups_excluded=2816,
        selection='profile family and overall development winner fixed on original512 development; original512 confirmation already observed, report separately',
        primary='one new2048 grouped H3 macro AAR contrast vs same62500 FP32 cold1; paired-record99% percentile bootstrap10000, seed20261029; no optional stopping or tuning',
        precision='fp32', batch=16, cost='one cold sample-forward/case shared by both; train-bank CPU lookup extra; no edit queries',
        scope='train-bank augmented fixed-length H3; bank65363 fixed; original training is not chain/homology-unseen; no historical edit-loss causal claim')
    write(out/'plan.json', plan);print('FROZEN', plan['n'], plan['method'], flush=True)


def verify(args):
    out = args.run/'profile_replication_2048';plan = json.loads((out/'plan.json').read_text())
    assert plan['model_sha'] == verified(args)['snapshot']['model_sha256']
    for path, value in {**plan['sources'], **plan['data_bindings']}.items():assert sha(path) == value, path
    assert sha(out/'cases.json') == plan['cases_sha']
    return out, plan


def execute(args):
    import copy
    import torch
    out, plan = verify(args);rows = json.loads((out/'cases.json').read_text())
    assert len(rows) == plan['n']
    result = out/'evaluation';result.mkdir(exist_ok=False)
    write(result/'opened.json', dict(utc=datetime.now(timezone.utc).isoformat(), plan_sha=sha(out/'plan.json')))
    model, _, _ = load(args)
    allowed = torch.tensor(sorted(model.tokenizer.encode_residues(ALPHABET)), device=args.device)
    order = [ALPHABET.index(model.tokenizer.token(int(i))) for i in allowed]
    bank = dict(np.load(args.run/'retrieval_search/bank.npz'));stats = defaultdict(list);started = time.time()
    with (result/'predictions.jsonl').open('x') as stream, (result/'queries.jsonl').open('x') as queries, torch.inference_mode():
        for offset in range(0, len(rows), 16):
            chunk = rows[offset:offset+16];f, target, gold = inputs(model, chunk, args.device)
            if offset == 0:
                changed = copy.deepcopy(chunk)
                for c in changed:
                    h = c['record']['regions']['0'];h['CDR3'] = 'A'*len(h['CDR3'])
                    c['record']['chains'][0] = ''.join(h[n] for n in REGIONS)
                ff, tt, _ = inputs(model, changed, args.device)
                assert torch.equal(tt, target) and all(torch.equal(v, ff[k]) for k, v in f.items())
                assert all(all(np.array_equal(a,b) for a,b in zip(encode_visible(x['record']),encode_visible(y['record']))) for x,y in zip(chunk,changed))
                write(out/'gate.json', dict(status='passed', native_features_and_retrieval_invariant_to_gold_substitution=True))
            oracle = Oracle(model, f, target, chunk, queries);oracle.config_name = 'frozen_profile_and_cold1'
            probs = oracle(f['input_ids'], torch.arange(len(chunk), device=args.device), purpose='cold_prior')
            cache = []
            for i, case in enumerate(chunk):
                h, light = encode_visible(case['record']);length = int(target[i].sum())
                idx, distances = nearest(bank, h, light, length)
                loops = [str(x) for x in bank['loops'][idx]]
                q = profile(loops, distances, length, 256, 4.)[:, order]
                row = dict(case_id=case['case_id'], allowed=allowed.cpu().numpy(), prior=probs[i,target[i]][:,allowed].cpu().numpy(),
                    available=bool(loops), profiles={'256:4.0':q}, neighbor_keys=bank['keys'][idx].tolist(), distances=distances.tolist())
                cache.append(row);truth = gold[i,target[i]].tolist()
                for name, config in [('cold1', dict(kind='baseline')), ('frozen_profile', plan['config'])]:
                    pred = row['allowed'][decode(row,config)].tolist();correct = sum(a==b for a,b in zip(pred,truth))
                    x = dict(case_id=case['case_id'], group=case['group'], method=name, prediction=pred, truth=truth,
                        correct=correct, length=length, aar=correct/length, forwards=oracle.counts[i], available=bool(loops))
                    stream.write(json.dumps(x)+'\n');stats[name].append(x['aar'])
            np.savez_compressed(result/f'cache-{offset:04d}.npz', rows=np.array(cache,dtype=object))
            stream.flush();queries.flush()
            write(result/'status.json', dict(status='running', completed=offset+len(chunk), total=len(rows)))
            if (offset+len(chunk)) % 128 == 0:print('REPLICATION', offset+len(chunk), '/', len(rows), flush=True)
    write(result/'summary.json',dict(status='complete', n=len(rows), results={k:float(np.mean(v)) for k,v in stats.items()},
        total_sample_forwards=len(rows), elapsed_seconds=time.time()-started, predictions_sha=sha(result/'predictions.jsonl'), queries_sha=sha(result/'queries.jsonl')))


def audit(args):
    import torch
    from scripts.downstream.summarize_cdr_edit_evidence import intervals
    out, plan = verify(args);result = out/'evaluation'
    rows, bindings = pool(args.run);assert rows == json.loads((out/'cases.json').read_text()) and bindings == plan['data_bindings']
    summary = json.loads((result/'summary.json').read_text());assert summary['status'] == 'complete'
    assert summary['predictions_sha'] == sha(result/'predictions.jsonl') and summary['queries_sha'] == sha(result/'queries.jsonl')
    vocab = json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup = {v:i for i,v in enumerate(vocab)}
    cases = {x['case_id']:x for x in rows};predictions = defaultdict(dict);counts = defaultdict(int)
    for line in (result/'predictions.jsonl').open():
        x = json.loads(line);truth = [lookup[a] for a in cases[x['case_id']]['record']['regions']['0']['CDR3']]
        assert x['truth'] == truth and x['length'] == len(truth) and x['group'] == cases[x['case_id']]['group']
        assert x['correct'] == sum(a==b for a,b in zip(x['prediction'],truth)) and x['aar'] == x['correct']/len(truth)
        assert x['case_id'] not in predictions[x['method']];predictions[x['method']][x['case_id']] = x
    for line in (result/'queries.jsonl').open():
        x = json.loads(line);assert set(x['target_ids']) == {lookup['<mask>']} and not x['scored_offsets']
        counts[x['case_id']] += 1
    assert set(counts) == set(cases) and all(v == 1 for v in counts.values())
    bank = dict(np.load(args.run/'retrieval_search/bank.npz'));allowed = np.array(sorted(lookup[a] for a in ALPHABET))
    order = [ALPHABET.index(vocab[i]) for i in allowed];cache_rows = []
    for path in sorted(result.glob('cache-*.npz')):
        for row in np.load(path,allow_pickle=True)['rows']:
            key = row['case_id'];c = cases[key];h, light = encode_visible(c['record'])
            idx, distances = nearest(bank,h,light,len(c['record']['regions']['0']['CDR3']))
            assert bank['keys'][idx].tolist() == row['neighbor_keys'] and distances.tolist() == row['distances']
            assert np.array_equal(allowed,row['allowed'])
            # Independently rebuild the weighted histogram and arithmetic mixture.
            length = len(c['record']['regions']['0']['CDR3']);q = np.zeros((length,20))
            if len(idx):
                weight = np.exp(-(distances-distances.min())/4.);weight /= weight.sum()
                for loop,w in zip(bank['loops'][idx],weight):
                    for position,a in enumerate(str(loop)):q[position,ALPHABET.index(a)] += w
                q = ((q+.001/20)/1.001).astype(np.float32)[:,order]
            else:q[:] = 1/20
            assert np.array_equal(q,row['profiles']['256:4.0'])
            for name, probability in [('cold1',row['prior']),('frozen_profile',.9*row['prior']+.1*q if len(idx) else row['prior'])]:
                assert allowed[probability.argmax(-1)].tolist() == predictions[name][key]['prediction']
            cache_rows.append(row)
    assert len(cache_rows) == len(cases) == plan['n']
    model,_,_ = load(args);chunk = rows[:16];features,target,_ = inputs(model,chunk,args.device)
    with torch.inference_mode(), (out/'reload_queries.jsonl').open('w') as stream:
        oracle = Oracle(model,features,target,chunk,stream);p = oracle(features['input_ids'],torch.arange(len(chunk),device=args.device))
    cached = {r['case_id']:r for r in cache_rows}
    for i,c in enumerate(chunk):assert np.array_equal(p[i,target[i]][:,allowed].cpu().numpy(),cached[c['case_id']]['prior'])
    keys = sorted(cases);delta = [100*(predictions['frozen_profile'][k]['aar']-predictions['cold1'][k]['aar']) for k in keys]
    contrast = intervals(delta)
    report = dict(status='passed', n=len(keys), contrast=contrast, successful=contrast['ci99_pp'][0]>0,
        cohort_rebuilt_and_prior2816_groups_excluded=True, source_truths_and_all_predictions_replayed=True,
        all_neighbors_and_profiles_recomputed=True, fp32_reloaded16_exact=True, main_sample_forwards=len(keys), audit_sample_forwards=16,
        plan_sha=sha(out/'plan.json'), scope=plan['scope'])
    write(out/'audit.json',report);print(json.dumps(dict(summary=summary,audit=report)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--action',choices=['prepare','execute','audit'],required=True);p.add_argument('--device',default='cuda:0')
    args=p.parse_args();assert args.run.is_absolute();globals()[args.action](args)


if __name__ == '__main__':main()
