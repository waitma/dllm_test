"""Activate pllm; python -u -B THIS_FILE for real CDR monitor/backward checks.

Compare identical legacy decoder predictions with the standalone inference
context, then run real training-mode CE backward on a separately loaded model.
No optimizer step or original checkpoint write is performed.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test');sys.path.insert(0,str(ROOT))
OUT=ROOT/'output/research/diffusion_cdr_monitor_20261101'


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    import torch
    torch.set_num_threads(1)
    bridge=module(ROOT/'output/downstream_generation/diffusion_cdr62500_retrieval_20261029/bound_diffusion_eval.py','_resume_monitor_bound')
    checkpoint=ROOT/'output/diffusion_bert287000_cdr_4gpu_wandbfix_20261026/train/checkpoint-62000'
    old_model,identity=bridge.load(checkpoint,'cuda:0')
    old=module(OUT/'inference_context_reference/diffusion_cdr_monitor.py','_reference_monitor')
    config=json.loads((ROOT/'output/downstream_generation/diffusion_cdr_checkpoint_monitor_20261101/observe_only_config.json').read_text())
    manifest,full=old.load_monitor(config);rows=[];seen=set()
    for row in full:
        key=row['dataset'],row['mode'],row['fold']
        if key not in seen:rows.append(row);seen.add(key)
    expected=old.evaluate(old_model,manifest,rows,torch.device('cuda:0'))
    model,_=bridge.load(checkpoint,'cuda:0');model.requires_grad_(True).train()
    current=module(ROOT/'scripts/research/diffusion_cdr_monitor.py','_resume_monitor_current')
    def digest():
        h=hashlib.sha256()
        for name,value in model.state_dict().items():h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before=digest();rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
    actual=current.evaluate(model,manifest,rows,torch.device('cuda:0'))
    assert expected['predictions']==actual['predictions'] and expected['values']==actual['values']
    assert model.training and torch.equal(rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state())
    native=current.module(manifest['native_inputs'],'_resume_native_inputs')
    f,virtual,gold,target,maps=native.airgen_inputs(model,[next(r for r in rows if r['dataset']=='sab23' and r['mode']=='cdrh3')])
    native_target=torch.zeros_like(f['input_ids'],dtype=torch.bool);native_gold=f['input_ids'].clone()
    for v,n in maps[0]:
        if target[0,v]:native_target[0,n]=True;native_gold[0,n]=gold[0,v]
    f={k:v.to('cuda:0') for k,v in f.items()};native_target=native_target.to('cuda:0');native_gold=native_gold.to('cuda:0')
    model.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits,_=model.denoise(**f);loss=torch.nn.functional.cross_entropy(logits[native_target].float(),native_gold[native_target])
    loss.backward();gradients=[p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and torch.isfinite(loss) and all(torch.isfinite(g).all() for g in gradients)
    model.zero_grad(set_to_none=True);assert before==digest()
    current.write(OUT/'training_resume_check.json',dict(status='passed',model_sha256=identity['model_sha256'],
        cases=len(rows),same_predictions_as_full_standalone_decoder=True,monitor_rng_and_training_mode_restored=True,
        subsequent_training_backward_passed=True,no_optimizer_step=True,parameters_unchanged=True,sample_forwards=85,
        training_runtime_sha256=current.sha(ROOT/'scripts/research/diffusion_cdr_monitor.py'),
        reference_runtime_sha256=old.sha(OUT/'inference_context_reference/diffusion_cdr_monitor.py'),worker_sha256=current.sha(__file__)))
    print('REAL MONITOR -> TRAINING BACKWARD PASSED',float(loss.detach()),flush=True)


if __name__=='__main__':main()
