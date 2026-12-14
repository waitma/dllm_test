"""Probe local edit/mask gradient effects without saving or continuing training.

Activate pllm; python THIS_FILE --run ABS_CDR58000_RUN. Uses eight training
OAS records and eight development H3 records. Temporary normalized SGD steps
are restored exactly; this is not a causal ablation of the full training run.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import load,verified,cases_for,inputs,sha,write


def main():
    import torch
    from torch.nn import functional as F
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');args=p.parse_args();assert args.run.is_absolute()
    model,bridge,plan=load(args)
    from scripts.research.diffusion_continuation_objective import DiffusionEditCollator,corrupt
    trainplan=json.loads((ROOT/'output/diffusion_bert287000_cdr_4gpu_wandbfix_20261026/launch/plan.json').read_text())
    index=json.loads(Path(trainplan['data_index']).read_text())
    source=next(Path(r['path']) for r in index['shards'] if r['split']=='train' and r['source']=='oas')
    records=[]
    with source.open() as f:
        for line in f:
            r=json.loads(line)
            if r['chain_roles']==['antibody_heavy','antibody_light']:records.append(r)
            if len(records)==8:break
    cases=cases_for(args,{'round1'},['H3'])[:8]
    f,target,gold=inputs(model,cases,args.device)
    model.requires_grad_(True);params=[p for p in model.parameters() if p.requires_grad]
    backup=[p.detach().clone() for p in params]
    def val_loss():
        logits,_=model.denoise(**f)
        return torch.stack([F.cross_entropy(logits[i,target[i]].float(),gold[i,target[i]]) for i in range(len(cases))]).mean()
    def gradient(loss):
        g=torch.autograd.grad(loss,params,allow_unused=True)
        return [torch.zeros_like(p) if v is None else v.detach() for p,v in zip(params,g)]
    reference=gradient(val_loss());refnorm=torch.sqrt(sum(v.square().sum() for v in reference))
    baseline=float(val_loss().detach())
    collator=DiffusionEditCollator(model.config);clean=collator(records)
    report=[];steps=[]
    def stats(name,grads,ratio):
        norm=torch.sqrt(sum(g.square().sum() for g in grads))
        dot=sum((a*b).sum() for a,b in zip(reference,grads))
        info=dict(component=name,noise_ratio=ratio,gradient_norm=float(norm),dot_with_cdr_gradient=float(dot),
            cosine_with_cdr_gradient=float(dot/(norm*refnorm)) if norm>0 else None,
            predicted_ce_change_per_unit_l2_step=float(-dot/norm) if norm>0 else None)
        report.append(info);return float(norm)
    def virtual(name,grads,ratio):
        norm=stats(name,grads,ratio)
        if not norm:return
        for delta in (.001,.01):
            with torch.no_grad():
                for p,b,g in zip(params,backup,grads):p.copy_(b-delta/norm*g)
                value=float(val_loss())
                for p,b in zip(params,backup):p.copy_(b)
            steps.append(dict(component=name,noise_ratio=ratio,parameter_l2_step=delta,
                              baseline_ce=baseline,temporary_ce=value,ce_change=value-baseline))
    try:
        for ratio in (.15,.5):
            gradients={}
            for edit in (False,True):
                noisy=corrupt(clean,model.tokenizer,torch.Generator().manual_seed(20261029),model.recipe,
                              mode='joint',ratio=ratio,edit=edit,paired=True,mask_scope='chain')
                batch={k:v.to(args.device) for k,v in noisy.items()}
                for kind,name in ([(2,'edit_replaced'),(3,'edit_kept')] if edit else [(1,'mask_receptor')]):
                    selected=batch['noise_kind'].eq(kind)
                    logits,_=model.denoise(**model.feature_args(batch))
                    ce=F.cross_entropy(logits[selected].float(),batch['labels'][selected],reduction='none')
                    loss=(ce*batch['loss_weights'][selected]).sum()/len(batch['input_ids'])
                    g=gradient(loss);stats(name,g,ratio);gradients[name]=g
            wrong,kept=gradients['edit_replaced'],gradients['edit_kept']
            current=[a+b for a,b in zip(wrong,kept)]
            balanced=[a+10*b for a,b in zip(wrong,kept)]
            virtual('edit_keep0.1',current,ratio)
            virtual('edit_keep1.0',balanced,ratio)
            virtual('mask_receptor_step',gradients['mask_receptor'],ratio)
    finally:
        with torch.no_grad():
            for p,b in zip(params,backup):p.copy_(b)
        assert all(torch.equal(p,b) for p,b in zip(params,backup))
    with torch.no_grad():restored=float(val_loss())
    assert abs(restored-baseline)<1e-5
    result=dict(status='complete',model_sha=plan['snapshot']['model_sha256'],source_sha=sha(__file__),
        training_source=str(source),training_records=records,development_keys=[c['case_id'] for c in cases],
        baseline_cdr_ce=baseline,restored_cdr_ce=restored,reference_gradient_norm=float(refnorm),
        gradients=report,temporary_updates=steps,parameters_restored_exactly=True,checkpoint_files_untouched=True,
        protocol='FP32, fixed joint chain tasks, complementary views, eight records, fixed ratios .15/.5; '
                 'relation gradient omitted to isolate receptor components; raw trained full-token vocabulary',
        limitation='Local directional probe with normalized SGD steps, not AdamW continuation or matched full-training ablation',
        updated_utc=datetime.now(timezone.utc).isoformat())
    write(args.run/'edit_gradient_probe.json',result);print(json.dumps({k:result[k] for k in ['status','gradients','temporary_updates','parameters_restored_exactly']}),flush=True)


if __name__=='__main__':main()
