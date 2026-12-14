"""Activate pllm; run the absolute entrypoint.sh saved in RUN below.

Fixed checkpoint103000, T1, generated beta framework, benchmark14 x K100.
Compare discrete step counts and confidence rules; pair continuous on/off at
32 steps and isolate legacy floor scheduling. Reuse existing input/scoring.
"""
import csv
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
import traceback

import torch

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from downstream.v12_sampling_ablation import sample
from downstream import v12_diffusion_eval as adapter
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample as native

OLD = ROOT/'output/downstream_generation/v12_diffusion103000_tcr_cdr3_protocols_20261124'
RUN = ROOT/'output/downstream_generation/v12_diffusion103000_sampling_ablation_20261124'
spec = importlib.util.spec_from_file_location('cdr_protocol103000', OLD/'evaluate.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
read, write, sha = base.read, base.write, base.sha
TASK = 'tcr-benchmark14'
CONFIGS = []
for steps in (1, 8, 16, 32, 64):
    for algorithm in ('entropy', 'sampled_probability'):
        if steps == 1 and algorithm == 'sampled_probability':
            continue  # With one step every position is committed: exact parity checked.
        CONFIGS.append(dict(steps=steps, algorithm=algorithm, continuous=False, schedule='ceil'))
for algorithm in ('entropy', 'sampled_probability'):
    CONFIGS.append(dict(steps=32, algorithm=algorithm, continuous=True, schedule='ceil'))
for enabled in (False, True):
    CONFIGS.append(dict(steps=32, algorithm='sampled_probability', continuous=enabled, schedule='floor'))
for cfg in CONFIGS:
    cfg.update(name=f"s{cfg['steps']}_{cfg['algorithm']}_{'on' if cfg['continuous'] else 'off'}_{cfg['schedule']}",
               protocol='generated_scaffold_cdr3', temperature=1.)
CURRENT = None
TRACES = []


def sample_window(model, features, scope, *, continuous, steps, temperature, seed, greedy=False):
    device = next(model.parameters()).device
    feats = {k: v.to(device) for k, v in features.items()}
    target = scope.to(device)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16), base.bench.argmax_proposals(greedy):
        result = sample(adapter.SamplingControl(model, continuous), feats, target, steps=steps,
                        temperature=temperature, seed=seed, algorithm=CURRENT['algorithm'],
                        schedule=CURRENT['schedule'], allow_eos=False)
    ids = result['input_ids'].cpu()
    assert torch.equal(ids[~scope], features['input_ids'][~scope])
    assert not ids[scope].eq(model.tokenizer.mask_token_id).any()
    assert sum(x['selected_count'] for x in result['trace']) == int(scope.sum())
    TRACES.append(dict(seed=seed, greedy=greedy, lengths=scope.sum(1).tolist(), trace=result['trace']))
    return ids


def preflight(model, rows, scaffolds):
    entry = rows[0]
    scaffold = scaffolds['scaffolds'][entry['key']]
    f, scope, _ = base.build_generated_scaffold_batch(model, entry, scaffold, 2)
    other, other_scope, _ = base.build_generated_scaffold_batch(
        model, {**entry, 'ref_binders': ['FAKE']}, scaffold, 2)
    assert all(torch.equal(f[k], other[k]) for k in f) and torch.equal(scope, other_scope)
    f = {k: v.cuda() for k, v in f.items()}
    scope = scope.cuda()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        state = model.backbone.transformer.wte.weight.new_zeros((*scope.shape, model.config.d_model))
        logits = model.denoise_continuous(f, state, scope)
        discrete, _ = model.denoise(**f)
        assert torch.equal(logits, discrete), 'Zero continuous state is not pure discrete denoising'
        for enabled in (False, True):
            wrapped = adapter.SamplingControl(model, enabled)
            a = native(wrapped, f, scope, steps=64, seed=42)
            z = sample(wrapped, f, scope, steps=64, seed=42)
            for key in a:
                assert torch.equal(a[key], z[key]), (enabled, key)
        wrapped = adapter.SamplingControl(model, False)
        a = sample(wrapped, f, scope, steps=1, seed=42, algorithm='entropy')
        z = sample(wrapped, f, scope, steps=1, seed=42, algorithm='sampled_probability')
        assert torch.equal(a['input_ids'], z['input_ids'])
    write(RUN/'preflight.json', dict(status='passed', native64_exact_replay_off_on=True,
        zero_state_bitwise_equal_to_discrete=True, one_step_ranking_equivalent=True,
        reference_invariant=True, updated_utc=base.now()))


def verify_inputs(plan):
    for group in ('sources', 'inputs'):
        for path, digest in plan[group].items():
            assert sha(path) == digest, path


def main():
    global CURRENT
    RUN.mkdir(parents=True, exist_ok=True)
    assert read(OLD/'FINAL_VERIFIED.json')['status'] == 'passed'
    old_plan = read(OLD/'plan.json')
    assert sha(OLD/'evaluate.py') == old_plan['script_sha256']
    assert sha(OLD/'scaffolds_103k.json') == old_plan['scaffolds_sha256']
    assert sha(base.bench.TCR_DATA) == old_plan['tcr_data_sha256']
    scaffolds = read(OLD/'scaffolds_103k.json')
    for src in scaffolds['sources'].values():
        assert sha(src['path']) == src['sha256']
    rows = base.load_tasks()[TASK]
    assert len(rows) == 14 and all(scaffolds['scaffolds'][r['key']] for r in rows)
    model, identity = adapter.load(base.CKPT)
    assert identity == old_plan['checkpoint']
    paths = [Path(__file__), ROOT/'downstream/v12_sampling_ablation.py', OLD/'evaluate.py',
             Path(base.bench.__file__), Path(adapter.__file__),
             ROOT/'downstream/v7_tcr_scoring.py',
             ROOT/'downstream/benchmark/tcr_generation_bench/scoring.py']
    inputs = [OLD/'plan.json', OLD/'FINAL_VERIFIED.json', OLD/'scaffolds_103k.json', base.bench.TCR_DATA]
    plan = dict(checkpoint=identity, configs=CONFIGS, task=TASK, targets=[r['key'] for r in rows],
                sources={**adapter.audit_source(base.CKPT), **{str(p): sha(p) for p in paths}},
                inputs={str(p): sha(p) for p in inputs}, candidates=100, batch_size=50,
                seeds=[42, 92, 142], temperature=1., cfg=0,
                scope='Full benchmark14; fixed own-weight generated scaffold; 100 stochastic + independent greedy',
                rng='Native draws retained including unused Gaussian draws for off; same seed/batch across arms',
                limitations='Test-set diagnostic; not independent selection, not a 76500 model replay, no binding assay; held20 not evaluated')
    if (RUN/'plan.json').exists():
        assert read(RUN/'plan.json') == plan
    else:
        write(RUN/'plan.json', plan)
    verify_inputs(plan)
    preflight(model, rows, scaffolds)
    print('PREFLIGHT PASSED: native replay, discrete equality, one-step parity', flush=True)
    base.RUN = RUN
    base.sample_window = sample_window
    summary = []
    artifacts = {}
    for i, cfg in enumerate(CONFIGS):
        CURRENT = cfg
        TRACES.clear()
        out = RUN/cfg['name']/TASK
        write(RUN/'status.json', dict(status='running', configuration=cfg, completed=i,
                                      total=len(CONFIGS), updated_utc=base.now()))
        m = base.run_config_task(model, cfg, TASK, rows, None, scaffolds)
        if TRACES:
            write(out/'traces.json', TRACES)
        preds = [json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
        assert [p['pmhc'] for p in preds] == plan['targets']
        entries = {r['key']: {k: v for k, v in r.items() if k != 'key'} for r in rows}
        replay = base.score_saved_candidates({p['pmhc']: p['sequences'] for p in preds},
                                            {p['pmhc']: p['greedy'] for p in preds}, entries)
        assert replay['summary'] == m['summary']
        assert sha(out/'predictions.jsonl') == m['predictions_sha256']
        for p in preds:
            assert len(p['candidates']) == p['n_requested'] == 100
            assert p['sequences'] == [c['sequence'] for c in p['candidates']]
            assert p['n_valid'] == sum(c['valid'] for c in p['candidates'])
        traces = read(out/'traces.json')
        stochastic = [t for t in traces if not t['greedy']]
        assert len(stochastic) == 28 and len(traces) == 42
        commits = sum(s['selected_count'] for t in stochastic for s in t['trace'])
        effective = [sum(s['committed'][j] > 0 for s in t['trace'])
                     for t in stochastic for j in range(len(t['lengths']))]
        ov = m['summary']['overall']
        summary.append(dict(**cfg, coverage=ov['n_scored_by_metric']['d_edit'], d_edit=ov['d_edit'],
                            seq_recovery=ov['seq_recovery'], diversity=ov['diversity'],
                            diversity_edit=ov['diversity_edit'], valid_rate=m['generation_validity']['valid_rate'],
                            selected_probability=sum(s['selected_probability_sum'] for t in stochastic for s in t['trace'])/commits,
                            mean_commit_rounds=sum(effective)/len(effective), elapsed_seconds=m['elapsed_seconds']))
        for name in ('predictions.jsonl', 'metrics.json', 'traces.json'):
            artifacts[str(out/name)] = sha(out/name)
        write(RUN/'summary.json', summary)
        with (RUN/'comparison.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    # Full unchanged native entropy64 arm must replay the previous saved run.
    prev = OLD/'gen_scaffold_T1.0_off'/TASK/'predictions.jsonl'
    curr = RUN/'s64_entropy_off_ceil'/TASK/'predictions.jsonl'
    assert [json.loads(s) for s in prev.read_text().splitlines()] == [json.loads(s) for s in curr.read_text().splitlines()]
    verify_inputs(plan)
    write(RUN/'FINAL_VERIFIED.json', dict(status='passed', groups=len(CONFIGS),
        stochastic_candidates=14*100*len(CONFIGS), full_baseline_exact_replay=True,
        saved_predictions_rescored=True, artifacts=artifacts, plan_sha256=sha(RUN/'plan.json'),
        summary_sha256=sha(RUN/'summary.json'), comparison_sha256=sha(RUN/'comparison.csv'), updated_utc=base.now()))
    write(RUN/'status.json', dict(status='complete', groups=len(CONFIGS), updated_utc=base.now()))
    print('ALL VERIFIED COMPLETE', flush=True)


if __name__ == '__main__':
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except BaseException:
            write(RUN/'failure.json', dict(traceback=traceback.format_exc(), updated_utc=base.now()))
            raise
