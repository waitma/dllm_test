"""Audit saved full-beta candidates without generating or changing scores.

Activate conda pllm; run this file with --run ABSOLUTE_RUN --output ABSOLUTE_JSON.
Optional --reannotate needs ANARCI and hmmscan (the protenix_abtcr environment).
The audit checks all stochastic and greedy rows against the saved raw tokens.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', default='tcr-held20')
    parser.add_argument('--reannotate', action='store_true')
    args = parser.parse_args()
    assert args.run.is_absolute() and args.output.is_absolute()
    folder = args.run / args.task
    paths = [folder / 'designs.jsonl', folder / 'metrics.json',
             args.run / 'checkpoint/vocabulary.json', folder / 'model_identity.json']
    hashes = {str(p): sha(p) for p in paths}
    vocab = json.loads(paths[2].read_text())
    eos, mask, tag, end = map(vocab.index, ('<eos>', '<mask>', '<tcr>', '<protd>'))
    metrics = json.loads(paths[1].read_text())
    identity = json.loads(paths[3].read_text())
    capacity = identity['first_chain_capacity']
    if args.reannotate:
        import anarci
        import shutil
        assert shutil.which('hmmscan'), 'ANARCI reannotation requires hmmscan on PATH'
        sys.path.insert(0, str(ROOT))
        from downstream.benchmark.tcr_generation_bench.scoring import (
            extract_cdr3b_anarci, is_valid_cdr3b)
    targets = []
    total = Counter()
    for row in map(json.loads, paths[0].read_text().splitlines()):
        candidates = row['candidates'] + [row['greedy_raw']]
        assert len(candidates) == 101
        assert row['sequences'] == [c['sequence'] for c in candidates[:100]]
        assert row['greedy'] == candidates[100]['sequence']
        lengths, empty_lengths, reasons, steps = Counter(), Counter(), Counter(), Counter()
        chain_nonempty = tail_residues = checked = 0
        extracted = None
        if args.reannotate:
            extracted = extract_cdr3b_anarci([
                c['chains'][0] if c['status'] == 'ok' else '' for c in candidates])
        for i, c in enumerate(candidates):
            ids = c['raw_input_ids']
            assert ids.count(tag) == 1 and ids[-1] == end
            slots = ids[ids.index(tag) + 1:-1]
            assert len(slots) == capacity
            pos = slots.index(eos) if eos in slots else None
            content = slots[:pos] if pos is not None else slots
            # Replay parse_chain's success rule, independently of ANARCI.
            ok = (pos is not None and bool(content) and mask not in content
                  and all(vocab[t] in set('LAGVSERTIDPKQNFYMHWCXBUZO') for t in content))
            assert ok == (c['status'] == 'ok')
            if ok:
                chain = ''.join(vocab[t] for t in content)
                assert chain == c['chains'][0] == c['chain_details'][0]['sequence']
                assert pos == c['chain_details'][0]['length']
            if extracted is not None:
                valid = bool(extracted[i] and is_valid_cdr3b(extracted[i]))
                assert c['valid'] == valid and c['sequence'] == (extracted[i] if valid else '')
                if i < 100:
                    reason = ('accepted' if valid else 'no_extracted_cdr3' if not extracted[i]
                              else 'extracted_cdr3_failed_syntax')
                    reasons[reason] += 1
            checked += 1
            if i == 100:
                continue
            length = len(c['chains'][0]) if c['chains'] else 0
            lengths[length] += 1
            steps[c['steps']] += 1
            chain_nonempty += bool(length)
            if not c['sequence']:
                empty_lengths[length] += 1
            tail_residues += (pos is not None and any(
                len(vocab[t]) == 1 and vocab[t].isalpha() for t in slots[pos + 1:]))
        scored = sum(bool(c['sequence']) for c in candidates[:100])
        assert scored == row['n_valid'] == metrics['per_pmhc'][row['pmhc']]['n_generated']
        total.update(raw_rows_checked=checked, stochastic=100, nonempty_raw_chains=chain_nonempty,
                     accepted_cdr3=scored, empty_scoring_strings=100-scored,
                     targets_scored=int(scored > 0))
        targets.append(dict(target=row['pmhc'], accepted_cdr3=scored,
                            raw_chain_length_histogram=dict(lengths),
                            empty_scoring_string_chain_lengths=dict(empty_lengths),
                            candidates_with_residues_after_first_eos=tail_residues,
                            iterations=dict(steps), reannotation_outcomes=dict(reasons)))
    if args.task == 'tcr-held20':
        assert total['targets_scored'] == metrics['summary']['held20']['n_pmhc_scored']
    assert all(sha(p) == hashes[str(p)] for p in paths), 'Input artifact changed during audit'
    report = dict(at_utc=datetime.now(timezone.utc).isoformat(), run=str(args.run),
                  input_sha256=hashes, totals=dict(total), targets=targets,
                  reannotation_performed=args.reannotate,
                  annotation_module=anarci.__file__ if args.reannotate else None,
                  limitations=['Saved final tokens cannot identify the iteration when EOS was committed.',
                               'Residues after first EOS are outside the parsed chain; they are not repaired candidates.',
                               'No new generation, model forward, or benchmark rescoring.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(output=str(args.output), totals=dict(total))))


if __name__ == '__main__':
    main()
