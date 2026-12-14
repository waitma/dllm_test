"""Activate pllm; run with protenix_abtcr Python: evaluate_v12_pairing32.py.

Fixed 64k continuous pairing, 32 steps, T0.1, CFG1.5, prefix0/3.
Reuses native CADD and existing full benchmark scoring, with atomic resume.
"""
import json
import os
from pathlib import Path
import sys
import traceback
ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import search_v12_standard_inference as pair
from scripts.downstream import evaluate_v12_generation_benchmark as b
from scripts.downstream import evaluate_v12_fixed_checkpoint as fixed
from downstream import v12_diffusion_eval as adapter
RUN=ROOT/'output/downstream_generation/v12_diffusion64000_pairing32_20261121'
BASE=ROOT/'output/downstream_generation/v12_diffusion64000_fixed_benchmark_20261121'


def generate(model,row,index,prefix):
    import torch
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample
    from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
    heavy,ref=row['h_sequence'].replace('-',''),row['l_sequence'].replace('-','')
    f,target,slots=b.input_pair(model,heavy,len(ref),8)
    drop=f['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy']) & f['position_ids'].ge(1) & f['position_ids'].le(len(heavy))
    for j in range(8):
        positions=target[j].nonzero().flatten()[:prefix]
        f['input_ids'][j,positions]=torch.tensor(model.tokenizer.encode_residues(ref[:prefix]),dtype=f['input_ids'].dtype)
        target[j,positions]=False
        drop[j,positions]=True
    assert not (drop & target).any()
    device=next(model.parameters()).device
    f={k:v.to(device) for k,v in f.items()};scope=target.to(device)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        result=sample(pair.GuidedNative(model,drop,1.5),f,scope,steps=32,seed=42+8*index,
                      temperature=.1,estimator='weighted',algorithm='entropy',allow_eos=True)
    assert torch.equal(result['input_ids'][~scope],f['input_ids'][~scope])
    ids=result['input_ids'].cpu();values=[]
    for j in range(8):
        raw=b.parse(model,ids[j,slots[j]].tolist())
        assert raw['raw_token_ids'][len(ref)]==model.tokenizer.eos_token_id
        assert all(x==model.tokenizer.mask_token_id for x in raw['raw_token_ids'][len(ref)+1:])
        assert raw['sequence'].startswith(ref[:prefix])
        values.append(dict(row_index=index,variant_idx=j,h_sequence=heavy,raw_l_sequence=ref,
            gen_l_sequence=raw['sequence'],raw=raw,batch_seed=42+8*index,conditions_unchanged=True))
    return values


def main():
    import pandas as pd
    fixed.verify(BASE)
    RUN.mkdir(parents=True,exist_ok=True)
    model,identity=adapter.load(BASE/'checkpoint')
    assert identity['step']==64000
    plan=dict(identity=identity,checkpoint=str(BASE/'checkpoint'),base_plan_sha256=b.sha(BASE/'plan.json'),
        sources={str(Path(m.__file__)):b.sha(m.__file__) for m in (pair,b,adapter)},
        runner_sha256=b.sha(__file__),data_sha256=b.sha(b.PAIR_DATA),prefixes=[0,3],
        config=dict(checkpoint=64000,steps=32,temperature=.1,cfg=1.5,continuous=True,estimator='weighted'),
        count=500,candidates=8,length='reference',seed='42+8*row_index',
        cfg_drop='Observed heavy residues and supplied light prefix; preserve reference EOS and current generated state; shared continuous latent')
    if (RUN/'plan.json').exists():assert b.read(RUN/'plan.json')==plan
    else:b.write(RUN/'plan.json',plan)
    b.write(RUN/'snapshots.json',b.read(BASE/'snapshots.json'))
    ph=b.sha(RUN/'plan.json');data=pd.read_csv(b.PAIR_DATA,keep_default_na=False).to_dict('records');assert len(data)==500
    # Prefix0 must reproduce the existing generator exactly at the new settings.
    a=generate(model,data[0],0,0)
    assert a==pair.generate(model,data[0],0,plan['config'])
    b.write(RUN/'preflight.json',dict(status='passed',prefix0_exact_native_replay=8,identity=identity,plan_sha256=ph))
    summary={};pair.RUN=RUN
    for prefix in plan['prefixes']:
        out=RUN/f'p{prefix}';out.mkdir(exist_ok=True);pred=[]
        config=dict(plan['config'],prefix=prefix)
        for i,row in enumerate(data):
            path=out/'batches'/f'{i:05d}.json'
            if path.exists():
                saved=b.read(path);assert saved['plan_sha256']==ph;values=saved['records']
            else:
                values=a if prefix==0 and i==0 else generate(model,row,i,prefix)
                b.write(path,dict(plan_sha256=ph,records=values))
            pred.extend(values)
            b.write(RUN/'status.json',dict(status='running',prefix=prefix,completed=i+1,total=500,updated_utc=b.now()))
            if (i+1)%25==0:print('prefix',prefix,i+1,'/500',flush=True)
        (out/'predictions.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in pred))
        pair.score(out,data,list(range(500)),config)
        summary[f'p{prefix}']={k:b.read(out/'metrics.json')[k] for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean')}
        b.write(RUN/'summary.json',summary)
        print('SCORED',prefix,summary[f'p{prefix}'],flush=True)
    fixed.verify(BASE)
    assert b.sha(__file__)==plan['runner_sha256']
    for path,digest in plan['sources'].items():assert b.sha(path)==digest
    b.write(RUN/'COMPLETE.json',dict(status='passed',plan_sha256=ph,summary_sha256=b.sha(RUN/'summary.json'),candidates=8000,updated_utc=b.now()))
    b.write(RUN/'status.json',dict(status='complete',updated_utc=b.now()))


if __name__=='__main__':
    for kind in ('kappa','lambda'):os.environ['IMMUNOMATCH_'+kind.upper()+'_PATH']=str(ROOT/'data/downstream/immunomatch'/('immunomatch-'+kind))
    try:main()
    except BaseException:
        b.write(RUN/'failure.json',dict(traceback=traceback.format_exc(),updated_utc=b.now()));raise
