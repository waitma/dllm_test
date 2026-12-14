"""Bound possible paired CDR3 hits for the 47 unresolved observed alpha rows.

Activate the absolute pllm environment; from repository root run:
  USE_TF=0 python -m scripts.downstream.bound_tcr_unresolved_cdr3
The alpha search tries every observed-chain substring of feasible length. It is
an upper bound and never annotates a substring as a genuine CDR3 or edits data.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from scripts.downstream import audit_tcr_cdr3_similarity as audit


@lru_cache(maxsize=None)
def windows(sequence):
    # Published core lengths are <=35; include all feasible windows for 80%.
    return tuple({sequence[i:i+n] for n in range(1, 45)
                  for i in range(len(sequence)-n+1)})


@lru_cache(maxsize=None)
def possible_alpha_cores(sequence):
    choices = audit.CHOICES['cdr3a']
    matrix = process.cdist(choices, windows(sequence),
        scorer=Levenshtein.normalized_similarity, score_cutoff=.8,
        dtype=np.float32, workers=2)
    best = matrix.max(axis=1)
    # Conservative rounding tolerance: this is an upper bound only.
    return {str(t): frozenset(choices[i] for i in np.flatnonzero(best >= t/100 - 1e-6))
            for t in (80,95)}


def main():
    refs, _, _ = audit.old.load_refs()
    audit.init(refs)
    rows = json.loads((audit.PRIOR / 'exact_stage/alpha_fallback_verification.json').read_text())['unresolved']
    possible = {v: {s: {str(t): set() for t in (80, 95)} for s in ('train','valid')}
                for v in ('v8','v9')}
    witnesses = []
    alpha_possible = {v:{s:{str(t):set() for t in (80,95)} for s in ('train','valid')}
                      for v in ('v8','v9')}
    by_b = {}
    for pair in audit.UNION['cdr3ab']:
        a, b = pair.split('|'); by_b.setdefault(b, []).append((a, pair))
    assert max(map(len, audit.UNION['cdr3a'])) <= 35
    for row in rows:
        alpha_bounds = possible_alpha_cores(row['observed_alpha'])
        for version, split in row['members']:
            for threshold in (80,95):
                alpha_possible[version][split][str(threshold)].update(alpha_bounds[str(threshold)])
        beta = row['beta']
        for b, sb in audit.near('cdr3b', beta):
            for a, pair in by_b.get(b, ()):
                found = process.extractOne(a, windows(row['observed_alpha']),
                    scorer=Levenshtein.normalized_similarity, score_cutoff=.8)
                if not found:
                    continue
                sequence, sa, _ = found
                minimum = min(sa, sb)
                for version, split in row['members']:
                    for threshold in (80,95):
                        if minimum >= threshold/100:
                            possible[version][split][str(threshold)].add(pair)
                witnesses.append(dict(row, reference_pair=pair, alpha_substring=sequence,
                                      alpha_substring_score=sa, beta_score=sb))
    result = dict(status='passed', scope='Upper bound for same-row paired hits; alpha substring need not be CDR3',
        unresolved_index_memberships=len(rows), source_sha256=audit.old.sha(__file__),
        possible_pairs={v:{s:{t:sorted(x) for t,x in d.items()} for s,d in splits.items()}
                        for v,splits in possible.items()},
        possible_alpha_cores={v:{s:{t:sorted(x) for t,x in d.items()} for s,d in splits.items()}
                              for v,splits in alpha_possible.items()}, witnesses=witnesses)
    audit.old.write(audit.OUT / 'unresolved_alpha_pair_upper_bound.json', result)
    print(json.dumps({v:{s:{t:len(x) for t,x in d.items()} for s,d in splits.items()}
                      for v,splits in possible.items()}), flush=True)


if __name__ == '__main__':
    main()
