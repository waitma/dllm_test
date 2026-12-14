"""Independently replay reference labels, cached decisions and frozen choices.

Activate pllm; python THIS_FILE --run ABS after transition confirmation.
Does not run the model or select/tune any method.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import write,sha
from downstream.cdr_edit_transition import predict
from scripts.downstream.calibrate_cdr_edit_transition import data,matrix,delta_scores


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    r=args.run;f=r/'round3_transition';opening=json.loads((f/'confirmation_open.json').read_text())
    for path,digest in opening['files'].items():assert sha(f/path)==digest,path
    cohorts=json.loads((f/'cohorts.json').read_text());vocab=json.loads((r/'checkpoint/vocabulary.json').read_text())
    lookup={v:i for i,v in enumerate(vocab)}
    truth={x['key']+':H3':[lookup[a] for a in x['record']['regions']['0']['CDR3']] for x in cohorts}
    results=[]
    for stage in ['development','confirmation']:
        source=f/stage;configs=json.loads((source/'configs.json').read_text());by={}
        for line in (source/'predictions.jsonl').open():
            item=json.loads(line);assert item['truth']==truth[item['case_id']]
            by[item['case_id'],item['config']]=item
        cache_cases=set();active_count=0
        for path in sorted(source.glob('cache-*.npz')):
            for row in np.load(path,allow_pickle=True)['rows']:
                case=row['case_id'];assert case not in cache_cases;cache_cases.add(case)
                active_count+=len(row['active']);allowed=row['allowed']
                assert set(allowed)=={lookup[a] for a in 'ACDEFGHIKLMNPQRSTVWY'}
                for intervention in row['active']:
                    assert np.allclose(intervention['matrix'].sum(-1),1,atol=1e-5)
                    assert np.allclose(intervention['masked'].sum(),1,atol=1e-5)
                for name,config in configs.items():
                    pred=allowed[predict(row['prior'],row['active'],config)].tolist()
                    item=by[case,name];assert pred==item['prediction']
                    assert len(pred)==len(truth[case])
                    assert abs(item['aar']-sum(a==b for a,b in zip(pred,truth[case]))/len(pred))<1e-12
        assert len(cache_cases)==512 and len(by)==512*len(configs)
        results.append(dict(stage=stage,cases=512,predictions=len(by),intervened_sites=active_count,
            source_labels_replayed=True,cached_decisions_replayed=True))
    # Recompute heldout controller outputs from frozen coefficients too.
    d=data(f,'confirmation');selection=json.loads((f/'calibration_selection.json').read_text())
    score_report=json.loads((f/'calibration_confirmation.json').read_text())
    for item in score_report['models']:
        family=item['family'];theta=np.array(selection['models'][family]['coefficients'])
        pred=(d['base']+np.einsum('nvf,f->nv',matrix(d,family),theta)).argmax(-1)
        assert abs(float(delta_scores(d,pred).mean()*100)-item['baseline_delta_pp'])<1e-12
    write(f/'independent_replay.json',dict(status='passed',stages=results,
        confirmation_frozen_files_checked=True,controller_scores_replayed=True,
        model_sha=json.loads((f/'plan.json').read_text())['model_sha'],source_sha=sha(__file__)))
    print('INDEPENDENT TRANSITION REPLAY PASSED',flush=True)


if __name__=='__main__':main()
