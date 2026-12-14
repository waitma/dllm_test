"""Independently link soft-feedback query logs to all cached native arrays.

Activate pllm; python THIS_FILE --run ABS. Run after the main evaluation and
audit. No model inference, score-based selection, or output overwriting.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(data):return hashlib.sha256(data).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();assert args.run.is_absolute();folder=args.run/'soft_feedback';out=folder/'evaluation'
    report=json.loads((folder/'audit.json').read_text());assert report['status']=='passed'
    plan=json.loads((folder/'plan.json').read_text());cases=json.loads((folder/'cases.json').read_text())
    if (folder/'logging_recovery_plan.json').exists():
        recovery=json.loads((folder/'logging_recovery_plan.json').read_text())
        equivalence=json.loads((folder/'logging_equivalence.json').read_text())
        source=Path(__file__).with_name('resume_cdr_soft_feedback.py')
        assert equivalence['status']=='passed'
        assert digest(source.read_bytes())==equivalence['new_source_sha']==recovery['source_sha']
        assert digest((folder/'plan.json').read_bytes())==equivalence['parent_plan_sha']==recovery['parent_plan_sha']
    vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());canonical=sorted(vocab.index(a) for a in 'ACDEFGHIKLMNPQRSTVWY')
    cache={}
    for path in sorted(out.glob('cache-*.npz')):
        for row in np.load(path,allow_pickle=True)['rows']:
            key=row['case_id'];assert key not in cache;cache[key]=row
            assert row['allowed'].tolist()==canonical and len(row['events'])==49
            assert set(row['events'][0]['target_ids'])=={vocab.index('<mask>')}
            for event in row['events']:
                assert np.isfinite(event['posterior']).all() and (event['posterior']>=0).all()
                np.testing.assert_allclose(event['posterior'].sum(-1),1,atol=1e-6)
                weights=event['weights'];active=event['active']
                assert np.isfinite(weights).all() and (weights>=0).all() and (weights[~active]==0).all()
                np.testing.assert_allclose(weights[active].sum(-1),1,atol=1e-6)
    counters=defaultdict(int)
    for line in (out/'queries.jsonl').open():
        logged=json.loads(line);key=logged['case_id'];i=counters[key];counters[key]+=1
        actual=cache[key]['events'][i]
        assert logged['config']==actual['config'] and logged['step']==actual['step']
        assert logged['context_sha']==actual['context_sha']
        assert logged['active_offsets']==np.flatnonzero(actual['active']).tolist()
        assert logged['weights_sha']==digest(actual['weights'].tobytes())
        assert logged['posterior_sha']==digest(actual['posterior'].tobytes())
    assert set(counters)==set(cache)=={c['case_id'] for c in cases}
    assert all(n==49 for n in counters.values())
    groups={c['group'] for c in cases};assert len(groups)==len(cases)
    predictions=defaultdict(dict)
    for line in (out/'predictions.jsonl').open():
        x=json.loads(line);predictions[x['config']][x['case_id']]=x
    assert set(predictions)==set(plan['configs']) and all(set(v)==set(cache) for v in predictions.values())
    summary=json.loads((out/'summary.json').read_text());recomputed={}
    for split in ['historically_unseen','historical_diagnostic']:
        keys=[c['case_id'] for c in cases if c['split']==split]
        recomputed[split]={}
        for name,items in predictions.items():
            mean=float(np.mean([sum(a==b for a,b in zip(items[k]['prediction'],items[k]['truth']))/items[k]['length'] for k in keys]))
            assert abs(mean-summary['scores'][split][name])<1e-12;recomputed[split][name]=mean
    result=dict(status='passed',records=len(cases),queries=sum(counters.values()),predictions=len(cases)*len(plan['configs']),
        all_query_hashes_match_cached_inputs_and_outputs=True,all_probability_supports_and_means_checked=True,
        source_sha=digest(Path(__file__).read_bytes()),plan_sha=digest((folder/'plan.json').read_bytes()),
        main_audit_sha=digest((folder/'audit.json').read_bytes()))
    path=folder/'independent_trace_audit.json';assert not path.exists();path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
