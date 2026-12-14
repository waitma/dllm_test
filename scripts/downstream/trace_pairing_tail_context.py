"""Activate pllm/protenix_abtcr; python -B ABS_FILE for native validation traces.

Reuse the unmodified native free-EOS sampler and record only its forward inputs.
Reference length is used for offline diagnostics and never passed to the sampler.
"""
import importlib.util
import json
from pathlib import Path
from scripts.downstream.audit_pairing_architecture import RUN, ROOT, setup, sha, write


def main():
    import torch
    torch.set_num_threads(4)
    plan=json.loads((RUN/'plan.json').read_text())
    model,identity,_=setup('oas')
    path=ROOT/'scripts/downstream/explore_oas300k_pairing_eos.py'
    spec=importlib.util.spec_from_file_location('native_oas_trace',path)
    sampler=importlib.util.module_from_spec(spec);spec.loader.exec_module(sampler)
    native=model.denoise
    traces=[];gate=None
    for steps in [16,64]:
        for prefix in [0,3]:
            for i,ex in enumerate(plan['examples'][:8]):
                h,l=ex['record']['chains']
                f,t,pos=sampler.inputs(model,h,l[:prefix])
                states=[]
                def observe(**kwargs):
                    ids=kwargs['input_ids'][0,pos.to(kwargs['input_ids'].device)]
                    mask=ids.eq(model.tokenizer.mask_token_id)
                    eos=ids.eq(model.tokenizer.eos_token_id).nonzero().flatten()
                    after_first=int((~mask[int(eos[0])+1:] & ids[int(eos[0])+1:].ne(model.tokenizer.eos_token_id)).sum()) if len(eos) else 0
                    states.append(dict(forward=len(states)+1,reference_residues_pending=int(mask[:len(l)].sum()),
                        reference_tail_committed=int((~mask[len(l)+1:]).sum()),
                        reference_tail_committed_non_eos=int((~mask[len(l)+1:] & ids[len(l)+1:].ne(model.tokenizer.eos_token_id)).sum()),
                        first_committed_eos=int(eos[0]) if len(eos) else None,
                        non_eos_after_committed_eos=after_first))
                    return native(**kwargs)
                if gate is None:
                    expected=sampler.eos.decode(model,f,t,pos,seed=42+i,steps=steps)
                model.denoise=observe
                try:result=sampler.eos.decode(model,f,t,pos,seed=42+i,steps=steps)
                finally:model.denoise=native
                if gate is None:
                    assert result==expected
                    gate=dict(instrumentation_preserves_raw_tokens_and_rng=True)
                traces.append(dict(validation_index=ex['validation_index'],prefix=prefix,steps=steps,seed=42+i,
                    reference_length=len(l),generated=result,forward_inputs=states))
                print('TRACE',steps,prefix,i,result['status'],flush=True)
    write(RUN/'tail_traces.json',dict(status='complete',identity=identity,gates=gate,traces=traces,
        source_sha256={str(p):sha(p) for p in [Path(__file__),path,sampler.EOS_SOURCE]},
        plan_sha256=sha(RUN/'plan.json'),
        traces_with_tail_filled_while_real_residues_pending=sum(any(x['reference_residues_pending']>0 and x['reference_tail_committed_non_eos']>0 for x in t['forward_inputs']) for t in traces),
        traces_reading_non_eos_after_committed_eos=sum(any(x['non_eos_after_committed_eos']>0 for x in t['forward_inputs']) for t in traces),
        caveat='True lengths used only to label saved states after constructing sampler inputs. No scoring or hyperparameter selection.'))


if __name__=='__main__':main()
