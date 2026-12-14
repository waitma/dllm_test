"""Activate pllm/protenix_abtcr; run python -B ABS_FILE for frozen OAS probes.

Use the frozen validation plan of audit_pairing_architecture.py. True endpoints
only locate offline interventions; these are not deployable generation rules.
"""
from pathlib import Path
import json
import hashlib
import torch
from scripts.downstream.audit_pairing_architecture import RUN, setup, inputs, forward, metrics, write, sha


def main():
    plan=json.loads((RUN/'plan.json').read_text())
    for path,expected in plan['source_sha256'].items():assert sha(path)==expected
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    model,identity,common=setup('oas')
    rows=[];position_probe={}
    with torch.inference_mode():
        for prefix in [0,3]:
            for rate in [.5,.9,1.]:
                for start in range(0,len(plan['examples']),4):
                    examples=plan['examples'][start:start+4]
                    f,labels,selected,cdr,lpos,hpos=inputs(model,'oas',examples,prefix,rate)
                    with torch.autocast('cuda',dtype=torch.bfloat16):base=forward(model,'oas',f)
                    tail=torch.zeros_like(f['attention_mask']);htail=torch.zeros_like(tail)
                    for b,e in enumerate(examples):
                        h,l=e['record']['chains']
                        tail[b,lpos[b,len(l)+1:]]=True
                        htail[b,hpos[len(h)+1:]]=True
                    for condition in ['native_mask_tail','greedy_filled_light_tail','light_tail_no_keys','all_tail_no_keys']:
                        feat={k:v.clone() for k,v in f.items()}
                        if condition=='greedy_filled_light_tail':feat['input_ids'][tail]=base.argmax(-1)[tail]
                        if condition=='light_tail_no_keys':feat['attention_mask'][tail]=False
                        if condition=='all_tail_no_keys':feat['attention_mask'][tail|htail]=False
                        with torch.autocast('cuda',dtype=torch.bfloat16):logits=base if condition=='native_mask_tail' else forward(model,'oas',feat)
                        per,_=metrics(logits,labels,selected,cdr,common,lpos)
                        for j,r in enumerate(per):
                            rows.append(dict(**r,condition=condition,prefix=prefix,noise=rate,validation_index=examples[j]['validation_index']))
                    if prefix==0 and rate==1. and start==0:
                        # Full FP32 distinguishes genuine relative-position effects
                        # from bf16 rounding. Include grammar tokens in uniform shift.
                        logits=forward(model,'oas',f)
                        shifted={k:v.clone() for k,v in f.items()};shifted['position_ids']+=32
                        equal_shift=forward(model,'oas',shifted)
                        difference=float((logits[:,lpos[0]][:,:,common]-equal_shift[:,lpos[0]][:,:,common]).abs().max())
                        assert difference<1e-3,difference
                        position_probe['uniform_all_tokens_shift32_fp32_max_logit_delta']=difference
                        from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
                        shifted={k:v.clone() for k,v in f.items()}
                        shifted['position_ids'][shifted['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy'])]+=32
                        moved=forward(model,'oas',shifted)
                        position_probe['heavy_only_shift32_fp32_max_logit_delta']=float((logits[:,lpos[0]][:,:,common]-moved[:,lpos[0]][:,:,common]).abs().max())
                print('DONE',prefix,rate,flush=True)
    groups=[]
    for prefix in [0,3]:
        for rate in [.5,.9,1.]:
            for condition in ['native_mask_tail','greedy_filled_light_tail','light_tail_no_keys','all_tail_no_keys']:
                sub=[r for r in rows if (r['prefix'],r['noise'],r['condition'])==(prefix,rate,condition)]
                n=sum(r['tokens'] for r in sub);c=sum(r['cdr3_tokens'] for r in sub)
                groups.append(dict(prefix=prefix,noise=rate,condition=condition,aa_nll=sum(r['nll_sum'] for r in sub)/n,
                    aa_accuracy=sum(r['correct'] for r in sub)/n,cdr3_nll=sum(r['cdr3_nll_sum'] for r in sub)/c,
                    cdr3_accuracy=sum(r['cdr3_correct'] for r in sub)/c))
    write(RUN/'context_probes.json',dict(status='complete',identity=identity,groups=groups,rows=rows,
        positions=position_probe,script_sha256=sha(Path(__file__)),plan_sha256=sha(RUN/'plan.json'),
        caveat='Oracle endpoint-based offline interventions; no candidate generation, selection, training, or test scores.'))


if __name__=='__main__':main()
