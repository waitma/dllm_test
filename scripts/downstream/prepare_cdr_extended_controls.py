"""Prepare a larger fresh-confirmation continuation using the existing runner.

Activate pllm; python THIS_FILE --parent ABS_CDR58000_RUN. Creates an isolated
profile with 16384 training records,1024 updates and two fixed arms. Does not
change the original experiment or run GPU queries during preparation.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import write,sha
from scripts.downstream.run_cdr_edit_continuation_control import prepare,digest
from scripts.downstream.prepare_cdr_edit_rounds import receptor_key


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);args=p.parse_args()
    parent=args.parent;assert parent.is_absolute()
    assert json.loads((parent/'continuation_control/independent_audit.json').read_text())['status']=='passed'
    out=parent/'extended_1024';out.mkdir(exist_ok=False)
    for name in ['checkpoint','snapshot_receipt.json','bound_diffusion_eval.py','sab23']:(out/name).symlink_to(parent/name,target_is_directory=(parent/name).is_dir())
    (out/'round3_transition').mkdir();(out/'round3_transition/cohorts.json').symlink_to(parent/'round3_transition/cohorts.json')
    previous=json.loads((parent/'cohorts.json').read_text())
    extra=json.loads((parent/'continuation_control/heldout.json').read_text())
    previous.extend(dict(**x,split='control_previous') for x in extra)
    assert len(previous)==768 and len({x['group'] for x in previous})==768
    write(out/'cohorts.json',previous)
    audit=json.loads((parent/'data_audit.json').read_text());audit.update(cohorts_sha=sha(out/'cohorts.json'),
        split_counts=dict(Counter(x['split'] for x in previous)),
        original_audit_sha=sha(parent/'data_audit.json'),additional_prior_control_groups=512)
    write(out/'data_audit.json',audit)
    plan=json.loads((parent/'plan.json').read_text());plan.update(cohorts_sha=sha(out/'cohorts.json'),data_audit_sha=sha(out/'data_audit.json'))
    write(out/'plan.json',plan)
    prepare(SimpleNamespace(run=out))
    folder=out/'continuation_control';spec=json.loads((folder/'plan.json').read_text())
    write(folder/'initial_template_plan.json',spec)
    valid_path=next(Path(p) for p in audit['files'] if p.endswith('/valid/oas-00000.jsonl'))
    valid=[json.loads(l) for l in valid_path.read_text().splitlines()]
    forbidden_h={r['chains'][0] for r in valid};forbidden_h3={r['regions']['0']['CDR3'] for r in valid}
    for r in json.loads((out/'sab23/cases.json').read_text()):
        forbidden_h.add(r['gold_h'])
        if r['mode']=='H3':forbidden_h3.add(''.join(r['gold_h'][i] for i in r['mask_h']))
    pool={}
    with Path(spec['train_source']).open() as stream:
        for i,line in enumerate(stream):
            if i>=65536:break
            r=json.loads(line)
            if r['chain_roles']!=['antibody_heavy','antibody_light']:continue
            h,l=r['chains'];h3=r.get('regions',{}).get('0',{}).get('CDR3')
            if not h3 or len(h)>=167 or len(l)>=135 or not set(h+l)<=set('ACDEFGHIKLMNPQRSTVWY'):continue
            if h in forbidden_h or h3 in forbidden_h3:continue
            key=receptor_key(r);pool[key]=dict(key=key,record=r,source_row=i,mode='H3',case_id=key+':H3',seed=20261029)
    train=sorted(pool.values(),key=lambda x:digest('cdr-continuation-train-v1:'+x['key']))[:16384]
    assert len(train)==16384
    original=json.loads((parent/'continuation_control/train.json').read_text())
    assert train[:4096]==original
    write(folder/'train.json',train)
    spec.update(train_sha=sha(folder/'train.json'),steps=1024,arms=['mask_only','self_edit_keep1'],
        profile='extended_1024',preparer_sha=sha(__file__),initial_control_audit_sha=sha(parent/'continuation_control/independent_audit.json'),
        previous_groups_excluded=1792,
        claim='Larger H3 continuation from58000, new512 confirmation groups excluding all previous1792; same optimizer/data/update budget across two arms, single seed; not original whole-run causal attribution',
        evaluation='fresh512 H3 cold1/post-T2T at endpoint1024 only; compare both to unadapted and each other with paired99% intervals; no best-step or test hyperparameter tuning')
    write(folder/'plan.json',spec)
    held=json.loads((folder/'heldout.json').read_text())
    assert not {x['group'] for x in held}&({x['group'] for x in previous}|{x['group'] for x in json.loads((parent/'round3_transition/cohorts.json').read_text())})
    write(out/'profile_receipt.json',dict(status='prepared',parent=str(parent),train_records=16384,heldout=512,
        previous_groups_excluded=1792,source_sha=sha(__file__),control_plan_sha=sha(folder/'plan.json')))
    print('EXTENDED PROFILE FROZEN',out,flush=True)


if __name__=='__main__':main()
