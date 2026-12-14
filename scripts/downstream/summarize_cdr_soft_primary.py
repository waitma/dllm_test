"""Audit the complete predeclared primary cohort while diagnostics continue.

Activate pllm; python THIS_FILE --run ABS. Requires every primary case and
all its17 fixed settings, queries and caches; never stops or retunes inference.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_soft_feedback import verify,replay
from scripts.downstream.run_cdr_edit_rounds import write,sha
from scripts.downstream.summarize_cdr_edit_evidence import intervals


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    folder,plan=verify(args);out=folder/'evaluation'
    cases={c['case_id']:c for c in json.loads((folder/'cases.json').read_text()) if c['split']=='historically_unseen'}
    by=defaultdict(dict);vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup={v:i for i,v in enumerate(vocab)}
    for line in (out/'predictions.jsonl').open():
        try:x=json.loads(line)
        except json.JSONDecodeError:continue
        if x['case_id'] not in cases:continue
        c=cases[x['case_id']];truth=[lookup[a] for a in c['record']['regions']['0']['CDR3']]
        assert x['truth']==truth and x['group']==c['group'] and x['split']==c['split']
        assert x['length']==len(truth) and x['correct']==sum(a==b for a,b in zip(x['prediction'],truth))
        assert x['aar']==x['correct']/len(truth) and x['case_id'] not in by[x['config']]
        by[x['config']][x['case_id']]=x
    assert set(by)==set(plan['configs']) and all(set(v)==set(cases) for v in by.values())
    cached={}
    for offset in range(0,len(cases),16):
        for row in np.load(out/f'cache-{offset:04d}.npz',allow_pickle=True)['rows']:
            key=row['case_id']
            if key not in cases:continue
            assert key not in cached;cached[key]=row
            assert len(row['events'])==49 and len({e['context_sha'] for e in row['events']})==1
            assert row['allowed'].tolist()==sorted(lookup[a] for a in 'ACDEFGHIKLMNPQRSTVWY')
            for name,config in plan['configs'].items():assert replay(row,config,name)==by[name][key]['prediction']
    assert set(cached)==set(cases)
    counters=defaultdict(int)
    for line in (out/'queries.jsonl').open():
        try:q=json.loads(line)
        except json.JSONDecodeError:continue
        key=q['case_id']
        if key not in cases:continue
        event=cached[key]['events'][counters[key]];counters[key]+=1
        assert q['config']==event['config'] and q['step']==event['step'] and q['context_sha']==event['context_sha']
        assert q['active_offsets']==np.flatnonzero(event['active']).tolist()
        assert q['weights_sha']==hashlib.sha256(event['weights'].tobytes()).hexdigest()
        assert q['posterior_sha']==hashlib.sha256(event['posterior'].tobytes()).hexdigest()
    assert set(counters)==set(cases) and all(n==49 for n in counters.values())
    gate=json.loads((folder/'gate.json').read_text());equivalence=json.loads((folder/'logging_equivalence.json').read_text())
    assert gate['status']==equivalence['status']=='passed'
    assert gate['plan_sha']==equivalence['parent_plan_sha']==sha(folder/'plan.json')
    keys=sorted(cases);contrasts=[]
    for kind in ['progressive','refine']:
        name=f'soft_{kind}_t1.0_s1.0'
        for reference in [f'hard_{kind}_s1.0','cold1']:
            contrasts.append(dict(config=name,reference=reference,
                **intervals([100*(by[name][k]['aar']-by[reference][k]['aar']) for k in keys])))
    report=dict(status='primary_complete_and_replayed_diagnostics_continue',n=len(keys),
        scores={k:float(np.mean([x['aar'] for x in records.values()])) for k,records in by.items()},
        comparisons=contrasts,primary_queries=sum(counters.values()),source_sha=sha(__file__),plan_sha=sha(folder/'plan.json'),
        all_truths_inputs_feedback_probabilities_query_hashes_and_predictions_replayed=True,
        full_first16_real_model_equivalence=str(folder/'logging_equivalence.json'),
        scope='All primary471 complete; supplemental historical1024 inference continues unchanged. No selection/optional stopping.')
    write(folder/'primary_report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
