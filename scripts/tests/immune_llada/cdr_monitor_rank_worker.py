"""Activate pllm; torchrun --standalone --nproc_per_node=4 THIS_FILE.

Four real-weight ranks share this machine's one GPU and use CPU/Gloo transport.
Checks CDR partition/merge and exact single-rank parity; it does NOT claim a
four-physical-GPU/NCCL production profile or replace the launcher's smoke gate.
"""
from datetime import timedelta
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test');sys.path.insert(0,str(ROOT))
OUTPUT=ROOT/'output/research/diffusion_cdr_monitor_20261101'


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    import torch
    torch.set_num_threads(1);torch.cuda.set_device(0)
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);assert world==4
    torch.distributed.init_process_group('gloo',timeout=timedelta(minutes=5))
    try:
        parent=ROOT/'output/downstream_generation/diffusion_cdr62500_retrieval_20261029'
        bridge=module(parent/'bound_diffusion_eval.py','_monitor_rank_bound')
        model,identity=bridge.load(ROOT/'output/diffusion_bert287000_cdr_4gpu_wandbfix_20261026/train/checkpoint-62000','cuda:0')
        m=module(ROOT/'scripts/research/diffusion_cdr_monitor.py','_monitor_rank_runtime')
        config=json.loads((ROOT/'output/downstream_generation/diffusion_cdr_checkpoint_monitor_20261101/observe_only_config.json').read_text())
        manifest,full=m.load_monitor(config);rows=[];seen=set()
        for row in full:
            key=row['dataset'],row['mode'],row['fold']
            if key not in seen:rows.append(row);seen.add(key)
        assert len(rows)==36
        model.train();allowed=model.allowed_target.clone();cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state()
        result=m.evaluate(model,manifest,rows,torch.device('cuda:0'),rank,world,64)
        assert model.training and torch.equal(allowed,model.allowed_target)
        assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
        m.write(OUTPUT/f'rank-{rank}.json',dict(status='passed',rank=rank,world=world,cases=len(result['predictions']),values=result['values']))
        if rank==0:
            single=m.evaluate(model,manifest,rows,torch.device('cuda:0'),0,1,64)
            assert result['predictions']==single['predictions'] and result['values']==single['values']
            m.write(OUTPUT/'four_rank_check.json',dict(status='passed',ranks=4,physical_gpus=1,transport='gloo',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),model_sha256=identity['model_sha256'],
                all36_tasks_exactly_match_single_rank=True,mode_vocabulary_and_rng_restored=True,
                sample_forwards=84,production_four_GPU_NCCL_qualification=False))
        torch.distributed.barrier()
    finally:torch.distributed.destroy_process_group()


if __name__=='__main__':main()
