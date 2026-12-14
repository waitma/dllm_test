"""Activate pllm and use protenix_abtcr Python to run this file after the length validation.

Score archived benchmark14 candidate sets against every target's reference
set. Reuse the same random label permutations across all three methods.
"""
import json
from pathlib import Path

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
GEN = ROOT/'output/downstream_generation'
RUN = GEN/'v12_103000_length_validation_20261124'
ABLATION = GEN/'v12_diffusion103000_sampling_ablation_20261124'
HIST = GEN/'diffusion_edit_v7_76500_cdr3_only_local_20261027'
N_PERMUTATIONS = 20000


def main():
    length = json.loads((RUN/'results.json').read_text())
    assert length['status'] == 'passed'
    data = json.loads((ROOT/'downstream/benchmark/data/tcr_generation_bench/eval_conditional.json').read_text())
    keys = [k for k, v in data.items() if v['category'] == 'benchmark14']
    refs = [data[k]['ref_binders'] for k in keys]
    n = len(keys)
    ids = np.arange(n)
    rng = np.random.default_rng(42424)
    perm = np.stack([rng.permutation(n) for _ in range(N_PERMUTATIONS)])
    paths = dict(entropy=ABLATION/'s32_entropy_off_ceil/tcr-benchmark14/predictions.jsonl',
                 sampled_probability=ABLATION/'s32_sampled_probability_off_ceil/tcr-benchmark14/predictions.jsonl',
                 historical=HIST/'tcr-benchmark14/designs.jsonl')
    scores = {}
    matrices = {}
    for name, path in paths.items():
        rows = {r['pmhc']:r for r in map(json.loads,path.read_text().splitlines())}
        assert set(rows) == set(keys)
        matrix = np.empty((n,n))
        for i, key in enumerate(keys):
            sequences = [s for s in rows[key]['sequences'] if s]
            assert sequences
            for j, ref in enumerate(refs):
                matrix[i,j] = process.cdist(sequences,ref,scorer=Levenshtein.distance,
                                             dtype=np.int32).min(axis=1).mean()
        matrices[name] = matrix
        correct = matrix.diagonal().mean()
        historical = json.loads((path.parent/'metrics.json').read_text())['summary']['overall']['d_edit']
        assert abs(correct-historical) < 1.e-9
        wrong = matrix[~np.eye(n,dtype=bool)].mean()
        shuffled = matrix[ids,perm].mean(axis=1)
        scores[name] = dict(correct=float(correct),all_off_diagonal=float(wrong),matching_advantage=float(wrong-correct),
                            permutation_lower_tail_p=float((1+(shuffled<=correct+1.e-12).sum())/(len(perm)+1)))
    diff = matrices['sampled_probability'] - matrices['entropy']
    closed = np.eye(n,dtype=bool)
    output = dict(status='passed', panel='benchmark14', targets=n, permutations=N_PERMUTATIONS,
                  scores=scores, same_target_gain=float(-diff[closed].mean()), wrong_target_gain=float(-diff[~closed].mean()),
                  interpretation='Aggregate nearest-reference distance on the same archived candidate sets. Matching advantage = off-diagonal mean minus diagonal mean. Permutations shuffle reference identities one-to-one, with fixed points allowed in null draws. Differences include generated-framework and length effects; this control alone cannot establish binding or isolate the pMHC input.')
    (RUN/'matching_control.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__ == '__main__':
    main()
