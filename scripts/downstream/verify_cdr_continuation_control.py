"""Replay controlled CDR continuation metrics and real saved checkpoints.

Activate pllm; python THIS_FILE --run ABS. Verifies every saved prediction
against source labels and reloads each endpoint for exact FP32 batch parity.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import load,write,sha
from scripts.downstream.run_cdr_edit_continuation_control import evaluate


def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');args=p.parse_args();folder=args.run/'continuation_control'
    plan=json.loads((folder/'plan.json').read_text());summary=json.loads((folder/'summary.json').read_text())
    assert summary['status']=='complete' and summary['plan_sha']==sha(folder/'plan.json')
    assert sha(ROOT/'scripts/downstream/run_cdr_edit_continuation_control.py')==plan['source_sha']
    for n in ['train','heldout']:assert sha(folder/f'{n}.json')==plan[n+'_sha']
    train=json.loads((folder/'train.json').read_text());held=json.loads((folder/'heldout.json').read_text())
    previous=json.loads((args.run/'cohorts.json').read_text())+json.loads((args.run/'round3_transition/cohorts.json').read_text())
    assert not {r['group'] for r in held}&{r['group'] for r in previous}
    train_h={r['record']['chains'][0] for r in train};train_h3={r['record']['regions']['0']['CDR3'] for r in train}
    assert all(c['record']['chains'][0] not in train_h and c['record']['regions']['0']['CDR3'] not in train_h3 for c in held)
    vocab=json.loads((args.run/'checkpoint/vocabulary.json').read_text());lookup={v:i for i,v in enumerate(vocab)}
    truths={c['case_id']:[lookup[a] for a in c['record']['regions']['0']['CDR3']] for c in held}
    by={};reports=[]
    for arm in ['unadapted']+plan['arms']:
        path=folder/'unadapted_predictions.json' if arm=='unadapted' else folder/arm/'predictions.json'
        rows=json.loads(path.read_text());assert len(rows)==1024
        if arm!='unadapted':assert sha(path)==summary['prediction_files'][arm]
        for row in rows:
            assert row['truth']==truths[row['case_id']]
            expected=sum(a==b for a,b in zip(row['prediction'],row['truth']))/len(row['truth'])
            assert abs(row['aar']-expected)<1e-12
            by[arm,row['decoder'],row['case_id']]=row
        if arm!='unadapted':
            logs=json.loads((folder/arm/'train_log.json').read_text());assert len(logs)==plan['steps']
            assert all(x['grad_norm_pre_clip']>0 and x['loss']>0 for x in logs)
    for x in summary['comparisons']:
        delta=sum(by[x['arm'],x['decoder'],c['case_id']]['aar']-by[x['reference'],x['decoder'],c['case_id']]['aar'] for c in held)/len(held)*100
        assert abs(delta-x['delta_pp'])<1e-10
    parent,bridge,identity=load(args);cls=parent.__class__;del parent;torch.cuda.empty_cache()
    for arm in plan['arms']:
        output=folder/arm;receipt=json.loads((output/'adaptation_receipt.json').read_text())
        assert receipt['plan_sha']==sha(folder/'plan.json') and sha(output/'checkpoint/model.safetensors')==receipt['model_sha']
        model=cls.from_pretrained(output/'checkpoint').to(args.device).eval().requires_grad_(False)
        actual=evaluate(model,held[:16],args.device)
        for row in actual:assert row['prediction']==by[arm,row['decoder'],row['case_id']]['prediction']
        reports.append(dict(arm=arm,checkpoint_sha=receipt['model_sha'],fp32_replay_records=16,exact=True))
        del model;torch.cuda.empty_cache()
    write(folder/'independent_audit.json',dict(status='passed',fresh_groups=len(held),train_records=len(train),steps=plan['steps'],
        source_truths_replayed=True,metrics_recomputed=True,endpoint_weight_replays=reports,
        official_checkpoint_unchanged=sha(args.run/'checkpoint/model.safetensors')==plan['parent_model_sha'],
        source_sha=sha(__file__),limitations='Single training seed; local H3 continuation, no full-history edit-loss attribution'))
    print('CONTROLLED CONTINUATION AUDIT PASSED',flush=True)


if __name__=='__main__':main()
