"""Activate pllm; python THIS_FILE --run /absolute/editable_generation_run.

Independently replay saved edits and recompute CDR scores and pairing aggregates.
No new model inference, writes to old runs, or alternate threshold selection.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream.run_editable_generation import BASE, sha, write


def replay(sampling, expected):
    states, initial = {}, set()
    edits, unmasked, posts = 0, 0, 0
    for step in sampling['trace']:
        assert len(step['positions']) == len(set(step['positions']))
        assert len(step['positions']) == len(step['before']) == len(step['after']) == len(step['confidence'])
        new, changed = 0, 0
        for pos, before, after, confidence in zip(step['positions'], step['before'], step['after'], step['confidence']):
            assert 0 <= confidence <= 1 and before != after
            if pos not in states:
                assert not step['post']
                initial.add(pos)
                new += 1
            else:
                assert states[pos] == before and confidence > .5
                changed += 1
            states[pos] = after
        assert new == step['unmasked'] and changed == step['edited']
        edits += changed
        unmasked += new
        posts += int(step['post'])
    assert edits == sampling['edits'] and unmasked == sampling['unmasked'] == len(expected)
    assert posts <= 16 and len(sampling['trace']) == sampling['forward_calls']
    assert [states[p] for p in sorted(initial)] == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.run / 'plan.json').read_text())
    assert plan['model_sha256'] == sha(BASE / 'checkpoint/model.safetensors')
    assert plan['pairing_data_sha256'] == sha(plan['pairing_data'])
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest, path
    sources = json.loads((args.run / 'cdr/data_identity.json').read_text())
    for path, digest in sources['files'].items():
        assert sha(path) == digest
    rows = [json.loads(line) for line in (args.run / 'cdr/predictions.jsonl').read_text().splitlines()]
    groups, pairwise = defaultdict(list), defaultdict(dict)
    for row in rows:
        expected = row['prediction_ids']
        correct = sum(a == b for a, b in zip(expected, row['reference_ids']))
        assert correct == row['correct'] and len(expected) == row['tokens']
        assert abs(correct / len(expected) - row['aar']) < 1e-12
        groups[(row['dataset'], row['mode'], row['arm'])].append(row)
        pairwise[(row['dataset'], row['mode'], row['fold'], row['row'], row['key'])][row['arm']] = row
        if row['arm'] != 'legacy':
            replay(row['sampling'], expected)
    assert all(set(v) == {'legacy', 'm2t_only', 'm2t_t2t'} for v in pairwise.values())
    metrics = json.loads((args.run / 'cdr/metrics.json').read_text())
    assert metrics['predictions_sha256'] == sha(args.run / 'cdr/predictions.jsonl')
    for item in metrics['results']:
        members = groups[(item['dataset'], item['mode'], item['arm'])]
        folds = defaultdict(list)
        for row in members:
            folds[row['fold']].append(row['aar'])
        actual = 100 * sum(sum(v)/len(v) for v in folds.values()) / len(folds)
        assert abs(actual - item['aar_percent']) < 1e-10 and item['n'] == len(members)
    edit_effects = defaultdict(lambda: dict(corrected_tokens=0, damaged_tokens=0, changed_tokens=0))
    for key, arms in pairwise.items():
        before, after = arms['m2t_only']['prediction_ids'], arms['m2t_t2t']['prediction_ids']
        gold = arms['m2t_only']['reference_ids']
        d = edit_effects[key[0] + '/' + key[1]]
        d['changed_tokens'] += sum(a != b for a, b in zip(before, after))
        d['corrected_tokens'] += sum(a != g and b == g for a, b, g in zip(before, after, gold))
        d['damaged_tokens'] += sum(a == g and b != g for a, b, g in zip(before, after, gold))
    from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
    pairing_count, reports = 0, []
    for folder in sorted((args.run / 'pairing').glob('*/*')):
        rows = [json.loads(line) for line in (folder / 'predictions.jsonl').read_text().splitlines()]
        receipt = json.loads((folder / 'generation_receipt.json').read_text())
        assert receipt['predictions_sha256'] == sha(folder / 'predictions.jsonl')
        assert receipt['model_sha256'] == plan['model_sha256']
        d = json.loads((folder / 'metrics.json').read_text())
        assert len(rows) == d['total_pairs'] == receipt['candidates']
        for row in rows:
            if folder.name != 'legacy':
                info = row['raw']['sampling']
                assert info['seed'] == 42 + 8*row['row_index'] + row['variant_idx']
                replay(info, row['raw']['raw_light_token_ids'][:info['target_count']])
        details = d['detailed_results']
        assert [v['index'] for v in details] == list(range(len(rows)))
        for field, key in [('gen_valid', 'gen_valid_rate'), ('chain_match', 'overall_chain_match_rate')]:
            assert abs(sum(bool(v[field]) for v in details)/len(rows) - d[key]) < 1e-10
        scores = json.loads((folder / 'immunomatch_scores.json').read_text())['gen_l_sequence']
        assert len(scores) == len(rows) and abs(sum(scores)/len(rows) - d['gen_immunomatch_mean']) < 1e-10
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['h_sequence']].append(row['gen_l_sequence'])
        diversity = sum(independent_diversity(v) for v in grouped.values())/len(grouped)
        assert abs(diversity - d['diversity_mean']) < 1e-10
        pairing_count += len(rows)
        reports.append(dict(path=str(folder), candidates=len(rows), status='passed'))
    result = dict(status='passed', cdr_rows=len(pairwise), cdr_prediction_rows=len(pairwise)*3,
                  pairing_candidates=pairing_count, trace_replay=True, source_and_data_sha=True,
                  cdr_scores_recomputed=True, pairing_aggregates_recomputed=True,
                  edit_effects=dict(edit_effects), pairing=reports,
                  limitation='ImmunoMatch individual scores reused; aggregation independently recomputed')
    write(args.run / 'verification.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
