"""Run with the absolute entrypoint.sh in RUN after activating pllm.

Audit the frozen V7/V12 candidate sets, the randomized-length archive and
a V12 length control with one common framework and no pMHC identities.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import evaluate_v12_sampling_ablation as previous

base = previous.base
GEN = ROOT/'output/downstream_generation'
RUN = GEN/'v12_103000_length_validation_20261124'
ARCH = previous.OLD
V7 = GEN/'diffusion_edit_v7_76500_cdr3_only_local_20261027'
SEEDS = (4201, 5201, 6201, 7201)
TASKS = ('benchmark14', 'held20')
read, write, sha = base.read, base.write, base.sha


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def distance(seq, refs):
    return min(Levenshtein.distance(seq, ref) for ref in refs)


def paired(a, b):
    assert len(a) == len(b)
    d = np.asarray(b, dtype=float) - a
    draws = np.random.default_rng(311).choice(d, size=(10000, len(d)), replace=True).mean(1)
    return dict(n=len(d), baseline=mean(a), changed=mean(b), delta=float(d.mean()),
                improved=int((d < -1.e-10).sum()), bootstrap95=np.quantile(draws, [.025,.975]).tolist())


def verify_paths(mapping):
    for path, digest in mapping.items():
        assert sha(path) == digest, path


def audit(rows, task, prior_mode, old_frames, v12_frames, hashes):
    task_dir = 'tcr-' + task
    old = V7/task_dir
    old_receipt = read(old/'verification.json')
    assert old_receipt['status'] == 'passed'
    verify_paths({old/file: digest for file, digest in old_receipt['files'].items()})
    variants = {'76500': (old, 'designs.jsonl'), 'native_entropy': (ARCH/'gen_scaffold_T1.0_off'/task_dir, 'predictions.jsonl'),
                'random_length': (ARCH/'masked_scaffold_T1.0_off'/task_dir, 'predictions.jsonl')}
    if task == 'benchmark14':
        variants['sample_prob'] = previous.RUN/'s32_sampled_probability_off_ceil'/task_dir, 'predictions.jsonl'
    result = {}
    by_length = []
    for name, (folder, file) in variants.items():
        pred = read_lines(folder/file)
        hashes[str(folder/file)] = sha(folder/file)
        scores = read(folder/'metrics.json')
        if name != '76500':
            assert scores['predictions_sha256'] == hashes[str(folder/file)]
        keyed = {r['pmhc']: r for r in pred}
        assert len(keyed) == len(rows) == len(pred) and set(keyed) == set(rows)
        per, lengths, lower = [], [], []
        v = 0
        for key, entry in rows.items():
            item = keyed[key]
            candidates = item['candidates']
            assert len(candidates) == item['n_requested'] == 100
            assert item['sequences'] == [c['sequence'] for c in candidates]
            refs = entry['ref_binders']
            valid = [c for c in candidates if c['sequence']]
            assert len(valid) == item['n_valid']
            vals = [distance(c['sequence'], refs) for c in valid]
            v += len(valid)
            if vals:
                d = mean(vals)
                assert abs(d - scores['per_pmhc'][key]['d_edit']) < 1e-9
                per.append(d)
                lengths.append(mean(len(c['sequence']) for c in valid))
                lower.append(mean(min(abs(len(c['sequence'])-len(r)) for r in refs) for c in valid))
            if name == 'random_length':
                assigned = np.array([c['sampled_length'] == prior_mode for c in candidates])
                assert assigned.any() and not assigned.all()
                ds = np.array([distance(c['sequence'], refs) if c['sequence'] else np.nan for c in candidates])
                by_length.append(dict(target=key, attempts=int(assigned.sum()), n=int(np.isfinite(ds[assigned]).sum()),
                                      n_all=len(valid), mode=float(np.nanmean(ds[assigned])) if np.isfinite(ds[assigned]).any() else None,
                                      other=float(np.nanmean(ds[~assigned])) if np.isfinite(ds[~assigned]).any() else None,
                                      original=mean(vals) if vals else None))
        assert abs(mean(per)-scores['summary']['overall']['d_edit']) < 1e-9
        result[name] = dict(d_edit=mean(per), scored=len(per), requested=100*len(rows), valid=v,
                            mean_output_length=mean(lengths), mean_nearest_length_lower_bound=mean(lower))
    common = [x for x in by_length if x['mode'] is not None and x['original'] is not None and x['other'] is not None]
    result['randomized_length_replay'] = dict(
        against_original=paired([x['original'] for x in common], [x['mode'] for x in common]),
        against_other_lengths=paired([x['other'] for x in common], [x['mode'] for x in common]),
        mode_valid=sum(x['n'] for x in by_length), mode_requested=sum(x['attempts'] for x in by_length),
        original_valid=sum(x['n_all'] for x in by_length), original_requested=100*len(rows),
        mode_per_target_nvalid_range=[min(x['n'] for x in by_length),max(x['n'] for x in by_length)],
        paired_target_count=len(common), total_targets=len(rows), per_target=by_length)
    result['window_length'] = {name: mean(len(frames[k]['cdr3_indices']) for k in rows if frames.get(k))
                               for name, frames in [('76500',old_frames), ('103000',v12_frames)]}
    result['macro_median_ref_length'] = mean(median(map(len,v['ref_binders'])) for v in rows.values())
    return result


def neutral_bank(model, scaffold, length, seed):
    # Fixed FR residues on both sides. Replace only the number of hidden slots.
    lo, hi = scaffold['cdr3_indices'][0], scaffold['cdr3_indices'][-1]+1
    prefix, suffix = scaffold['sequence'][:lo], scaffold['sequence'][hi:]
    canvas = dict(sequence=prefix+'A'*length+suffix, cdr3_indices=list(range(lo,lo+length)))
    ids = []
    for offset in (0, 50):
        f, scope, beta = base.build_generated_scaffold_batch(model, dict(mhc_pseudo='A'*34, epitope='A'*9), canvas, 50)
        role = f['role_ids']
        cond = (role.eq(base.CHAIN_ROLE_TO_ID['mhc']) | role.eq(base.CHAIN_ROLE_TO_ID['peptide'])) & f['input_ids'].eq(model.tokenizer.encode_residues('A')[0])
        assert cond.sum(1).eq(43).all()
        f['input_ids'][cond] = model.tokenizer.mask_token_id
        assert scope.sum(1).eq(length).all() and f['input_ids'][scope].eq(model.tokenizer.mask_token_id).all()
        out = previous.sample_window(model,f,scope,continuous=False,steps=32,temperature=1.,seed=seed+offset)
        for i in range(len(out)):
            full = ''.join(model.tokenizer.token(t) for t in out[i,beta[i]][:len(canvas['sequence'])].tolist())
            assert full.startswith(prefix) and full.endswith(suffix) and len(full) == len(canvas['sequence'])
            ids.append(full)
    cdr = base.extract_cdr3b_anarci(ids)
    assert len(cdr) == 100
    return [s for s in cdr if base.is_valid_cdr3b(s)]


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), Path(previous.__file__), Path(base.__file__), ROOT/'downstream/v12_sampling_ablation.py',
               base.bench.TCR_DATA, ARCH/'training_length_prior.json', ARCH/'scaffolds_103k.json', V7/'scaffolds.json']
    hashes = {str(p):sha(p) for p in sources}
    original = read(ARCH/'plan.json')
    assert read(ARCH/'FINAL_VERIFIED.json')['plan_sha256'] == sha(ARCH/'plan.json')
    assert read(previous.RUN/'FINAL_VERIFIED.json')['status'] == 'passed'
    verify_paths({ARCH/'training_length_prior.json':original['prior_sha256'], ARCH/'scaffolds_103k.json':original['scaffolds_sha256'],
                  base.bench.TCR_DATA:original['tcr_data_sha256'],Path(base.__file__):original['script_sha256']})
    prior = read(ARCH/'training_length_prior.json')
    mode = int(max(prior['histogram'],key=prior['histogram'].get))
    assert prior['mode_junction_length'] == mode
    # Only task membership and previously generated FRs select the common input.
    tasks = {t:{r['key']:r for r in base.load_tasks()['tcr-'+t]} for t in TASKS}
    assert not {x['epitope'] for x in tasks[TASKS[0]].values()} & {x['epitope'] for x in tasks[TASKS[1]].values()}
    frames = read(ARCH/'scaffolds_103k.json')['scaffolds']
    old_frames = read(V7/'scaffolds.json')['scaffolds']
    native_length = Counter(len(frames[k]['cdr3_indices']) for k in tasks['benchmark14']).most_common(1)[0][0]
    pool = [frames[k] for k in tasks['benchmark14'] if len(frames[k]['cdr3_indices'])==native_length]
    exemplar = min(pool,key=lambda row:hashlib.sha256(row['sequence'].encode()).hexdigest())
    plan = dict(checkpoint=original['checkpoint'], native_length=native_length, training_mode=mode, seeds=SEEDS,
                common_framework_sha256=hashlib.sha256(exemplar['sequence'].encode()).hexdigest(),
                conditional_replay='T1/continuous off randomized train-prior length in masked-scaffold archive; all comparable targets; per-target nonempty edit and separate validity',
                intervention='Neutral fixed FR, all pMHC amino acids hidden, same 100 candidate bank scored for every target per seed and length; same sampled-probability/32/ceil/T1 decoder',
                limitations='Archive length strata have fewer than 100 attempts per target. Neutral lengths are compared on one common framework. Historical reference and target overlap can affect absolute edit.',
                inputs=dict(hashes))
    plan_path = RUN/'plan.json'
    if plan_path.exists():
        assert read(plan_path) == json.loads(json.dumps(plan))
    else:
        write(plan_path, plan)
    results = {task:audit(rows,task,mode,old_frames,frames,hashes) for task,rows in tasks.items()}
    print('Archive replay verified on both panels',flush=True)
    previous.CURRENT = dict(algorithm='sampled_probability', schedule='ceil')
    model, identity = previous.adapter.load(base.CKPT)
    assert identity == original['checkpoint']
    neutral = {}
    for seed in SEEDS:
        contrasts = {}
        for length in (native_length,mode):
            previous.TRACES.clear()
            seqs = neutral_bank(model, exemplar, length, seed)
            assert seqs
            controls = {t:[mean(distance(seq, r['ref_binders']) for seq in seqs) for r in rows.values()] for t,rows in tasks.items()}
            contrasts[length] = dict(d_edit={t:mean(ds) for t,ds in controls.items()}, valid=len(seqs), unique=len(set(seqs)),
                                     macro_by_target=controls)
        neutral[seed] = contrasts
        print('Neutral length control',seed,[(n,v['valid'],v['d_edit']) for n,v in contrasts.items()],flush=True)
    for t in tasks:
        cm = {n:np.mean([neutral[s][n]['macro_by_target'][t] for s in SEEDS],axis=0).tolist() for n in (native_length,mode)}
        results[t]['neutral_length_control'] = paired(cm[native_length],cm[mode])
    verify_paths(hashes)
    write(RUN/'results.json',dict(status='passed',results=results,neutral_seeds=neutral,sha256=hashes,
                                  plan_sha256=sha(plan_path), completed_utc=base.now()))
    print('Verified aggregate results',RUN/'results.json',flush=True)


if __name__ == '__main__':
    import fcntl
    RUN.mkdir(exist_ok=True, parents=True)
    with (RUN/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
