"""Activate pllm; run this absolute file after evaluate_v12_sampling_ablation.py.

Verify saved artifacts, independently recompute edit/validity/diversity, and
report paired per-pMHC changes. No generation, model changes, or test selection.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
RUN = ROOT/'output/downstream_generation/v12_diffusion103000_sampling_ablation_20261124'


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@lru_cache(maxsize=200000)
def distance(a, b):
    """Independent unit-cost dynamic-programming Levenshtein distance."""
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(curr[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = curr
    return prev[-1]


def main():
    proof = read(RUN/'FINAL_VERIFIED.json')
    assert proof['status'] == 'passed'
    for path, digest in proof['artifacts'].items():
        assert sha(path) == digest
    for name, field in [('plan.json', 'plan_sha256'), ('summary.json', 'summary_sha256'),
                        ('comparison.csv', 'comparison_sha256')]:
        assert sha(RUN/name) == proof[field]
    plan = read(RUN/'plan.json')
    data = read(ROOT/'downstream/benchmark/data/tcr_generation_bench/eval_conditional.json')
    metrics = {}
    schedules = {}
    for cfg in plan['configs']:
        out = RUN/cfg['name']/plan['task']
        m = read(out/'metrics.json')
        metrics[cfg['name']] = m
        rows = [json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
        assert [p['pmhc'] for p in rows] == plan['targets']
        for row in rows:
            seqs = [s for s in row['sequences'] if s]
            refs = data[row['pmhc']]['ref_binders']
            direct = mean(min(distance(s, r) for r in refs) for s in seqs)
            saved = m['per_pmhc'][row['pmhc']]
            assert abs(direct-saved['d_edit']) < 1e-12
            assert abs(len(set(seqs))/len(seqs)-saved['diversity']) < 1e-12
        assert abs(mean(m['per_pmhc'][p]['d_edit'] for p in plan['targets'])-m['summary']['overall']['d_edit']) < 1e-12
        assert m['generation_validity']['valid'] == sum(bool(c['sequence']) for p in rows for c in p['candidates'])
        traces = [t for t in read(out/'traces.json') if not t['greedy']]
        schedules[cfg['name']] = dict(
            maximum_target_length=max(n for t in traces for n in t['lengths']),
            maximum_commit_per_record_round=max(n for t in traces for s in t['trace'] for n in s['committed']),
            mean_forward_rounds=mean(len(t['trace']) for t in traces),
            mean_commit_rounds=mean(sum(s['committed'][j] > 0 for s in t['trace'])
                                   for t in traces for j in range(len(t['lengths']))))
        print('INDEPENDENT EDIT VERIFIED', cfg['name'], flush=True)

    def compare(a, b):
        values = np.array([metrics[b]['per_pmhc'][p]['d_edit']-metrics[a]['per_pmhc'][p]['d_edit']
                           for p in plan['targets']])
        rng = np.random.default_rng(20261124)
        draws = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
        return dict(baseline=a, changed=b, delta_d_edit=float(values.mean()),
                    improved_targets=int((values < 0).sum()), worsened_targets=int((values > 0).sum()),
                    paired_pmhc_bootstrap95=np.quantile(draws, [.025, .975]).tolist(),
                    per_pmhc_delta=dict(zip(plan['targets'], values.tolist())))

    comparisons = [compare(f's{s}_entropy_off_ceil', f's{s}_sampled_probability_off_ceil')
                   for s in (8, 16, 32, 64)]
    comparisons.append(compare('s32_entropy_on_ceil', 's32_sampled_probability_on_ceil'))
    for algorithm in ('entropy', 'sampled_probability'):
        comparisons.append(compare(f's32_{algorithm}_off_ceil', f's32_{algorithm}_on_ceil'))
    for onoff in ('off', 'on'):
        comparisons.append(compare(f's32_sampled_probability_{onoff}_ceil',
                                   f's32_sampled_probability_{onoff}_floor'))
    for n in ('s32_entropy_off_ceil', 's64_entropy_off_ceil',
              's32_sampled_probability_off_ceil', 's64_sampled_probability_off_ceil'):
        assert schedules[n]['maximum_commit_per_record_round'] == 1
    result = dict(status='passed', independently_verified_groups=len(metrics), comparisons=comparisons,
                  schedules=schedules,
                  discrete_step_interpretation='32/64 both commit one token per nonempty round; no time input and zero continuous state. Empty rounds only consume RNG, so their small metric differences do not establish a 64-step advantage in distribution.',
                  scope='Complete benchmark14 x100, generated scaffold, T1; conditional on fixed batch seeds',
                  limits='Bootstrap resamples pMHC only; excludes seed uncertainty; no multiplicity correction or independent heldout selection',
                  verifier_sha256=sha(__file__), final_verified_sha256=sha(RUN/'FINAL_VERIFIED.json'))
    (RUN/'paired_analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps([{k: v for k, v in x.items() if k != 'per_pmhc_delta'} for x in comparisons], indent=2))


if __name__ == '__main__':
    main()
