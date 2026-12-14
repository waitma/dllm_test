"""Independently screen fallback/unresolved alpha cores by exact containment.

Activate the absolute pllm environment; run from repository root:
  USE_TF=0 python -m scripts.downstream.verify_tcr_longab_alpha_fallback
Uses a trie/failure-link string search, independent of CDR3 motif extraction.
Only audit evidence is written; a substring is an upper bound, not numbering.
"""
from collections import Counter, deque
import json
from pathlib import Path

import numpy as np

from scripts.downstream.audit_tcr_longab_exposure import OUT, load_refs, training_keys, sha, write


def automaton(patterns):
    transitions, failure, outputs = [{}], [0], [set()]
    for pattern in patterns:
        state = 0
        for char in pattern:
            if char not in transitions[state]:
                transitions[state][char] = len(transitions)
                transitions.append({}); failure.append(0); outputs.append(set())
            state = transitions[state][char]
        outputs[state].add(pattern)
    queue = deque(transitions[0].values())
    while queue:
        state = queue.popleft()
        for char, child in transitions[state].items():
            queue.append(child)
            back = failure[state]
            while back and char not in transitions[back]:
                back = failure[back]
            failure[child] = transitions[back].get(char, 0)
            outputs[child].update(outputs[failure[child]])
    return transitions, failure, outputs


def search(sequence, machine):
    transitions, failure, outputs = machine
    state, hits = 0, set()
    for char in sequence:
        while state and char not in transitions[state]:
            state = failure[state]
        state = transitions[state].get(char, 0)
        hits.update(outputs[state])
    return hits


def main():
    toy = automaton(('ASS', 'SS', 'AAS'))
    assert search('CASSF', toy) == {'ASS', 'SS'}
    assert search('CAGGF', toy) == set()
    refs, _, _ = load_refs()
    alpha = set().union(*(r['cdr3a'] for r in refs.values()))
    pairs = set().union(*(r['cdr3ab'] for r in refs.values()))
    machine = automaton(alpha)
    receipts = json.loads((OUT / 'exact_stage/shard_verification.json').read_text())
    counts, unresolved, additions = Counter(), [], []
    specs = [r for r in receipts if r['issues'].get('motif_cdr3a') or r['issues'].get('unresolved_cdr3a')]
    for item in specs:
        spec = item['spec']
        offsets = set(map(int, np.load(spec['index'], allow_pickle=False)))
        position = 0
        with open(spec['path'], 'rb') as handle:
            for line, raw in enumerate(handle, 1):
                offset = position; position += len(raw)
                if offset not in offsets:
                    continue
                row = json.loads(raw)
                keys, warnings = training_keys(row)
                if not ('motif_cdr3a' in warnings or 'unresolved_cdr3a' in warnings):
                    continue
                counts['fallback_or_unresolved_rows'] += 1
                actual = keys.get('longa', '')
                found = search(actual, machine)
                extra = found - {keys.get('cdr3a', '')}
                anchored_extra = {a for a in extra if 'C' + a + 'F' in actual or 'C' + a + 'W' in actual}
                candidate_pairs = {a + '|' + keys['cdr3b'] for a in found
                    if keys.get('cdr3b') and a + '|' + keys['cdr3b'] in pairs}
                witness = dict(path=spec['path'], line=line, byte_offset=offset,
                    members=item['members'], observed_alpha=actual,
                    parsed_alpha=keys.get('cdr3a'), beta=keys.get('cdr3b'),
                    contained_reference_alphas=sorted(found), extra_alphas=sorted(extra),
                    anchored_additional=sorted(anchored_extra),
                    potential_test_pairs=sorted(candidate_pairs))
                if 'unresolved_cdr3a' in warnings:
                    unresolved.append(witness)
                    counts['unresolved_alpha_rows'] += 1
                if extra or candidate_pairs:
                    additions.append(witness)
                counts['extra_alpha_substring_rows'] += bool(extra)
                counts['anchored_extra_alpha_rows'] += bool(anchored_extra)
                counts['potential_test_pair_rows'] += bool(candidate_pairs)
        assert sha(spec['path']) == spec['sha256']
        print('verified fallback shard', Path(spec['path']).name, flush=True)
    result = dict(status='passed', method='Aho-Corasick exact core containment in observed alpha; upper-bound screen',
        counts=dict(counts), unresolved=unresolved, additional_candidates=additions,
        indexed_shards_rechecked=len(specs), source_sha256=sha(__file__),
        exact_summary_sha256=sha(OUT / 'exact_stage/summary.json'))
    result['unresolved_with_any_reference_core'] = sum(bool(w['contained_reference_alphas']) for w in unresolved)
    write(OUT / 'exact_stage/alpha_fallback_verification.json', result)
    print(json.dumps(result['counts']), flush=True)


if __name__ == '__main__':
    main()
