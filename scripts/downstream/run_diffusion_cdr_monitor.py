"""Prepare a training CDR monitor and reconstruct a real retained-checkpoint curve.

Activate pllm; bash /project_c20250601/251105016/project/dllm_test/scripts/
downstream/run_diffusion_cdr_monitor.sh. Does not start or resume training.
Uses audited historical raw predictions at32500/59500/62500; evaluates62000
with the same immutable decoder. Missing checkpoints are never interpolated.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
DEFAULT=ROOT/'output/downstream_generation/diffusion_cdr_checkpoint_monitor_20261101'
PARENT=ROOT/'output/downstream_generation/diffusion_cdr62500_retrieval_20261029'
TRAIN=ROOT/'output/diffusion_bert287000_cdr_4gpu_wandbfix_20261026/train'
sys.path.insert(0,str(ROOT))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def runtime():return module(ROOT/'scripts/research/diffusion_cdr_monitor.py','_cdr_monitor_runtime')


def prepare(args):
    m=runtime();out=args.output;out.mkdir(parents=True,exist_ok=False);assets=out/'assets';assets.mkdir()
    reader_source=ROOT/'output/downstream_generation/diffusion_cdr_v7_75m_best32500_20261028/airgen_evaluate.py'
    reader=module(reader_source,'_prepare_cdr_curve');rows=[];files={}
    for dataset in ['kong','sab23']:
        records,paths=reader.records(dataset);files.update(paths)
        rows.extend(dict(r,dataset=dataset,case_id=f'{dataset}:{r["mode"]}:{r["fold"]}:{r["row"]}') for r in records)
    m.write(out/'rows.json',rows)
    copies={reader_source:assets/'airgen_evaluate.py',ROOT/'downstream/fixed_chain_eval.py':assets/'fixed_chain_eval.py'}
    for name in ['dplm_multichain.py','model_utils.py']:
        copies[ROOT.parent/'airgen/AirGen-Dev/src/byprot/models/lm'/name]=assets/'airgen/src/byprot/models/lm'/name
    for source,target in copies.items():target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    manifest=dict(schema='training_cdr_monitor_v1',utc=now(),split_role='test',counts=dict(Counter(r['dataset'] for r in rows)),
        rows=str(out/'rows.json'),rows_sha256=sha(out/'rows.json'),assets={str(p):sha(p) for p in copies.values()},data_files=files,
        reader=str(assets/'airgen_evaluate.py'),native_inputs=str(assets/'fixed_chain_eval.py'),airgen_root=str(assets/'airgen'),
        steps={'kong':1,'sab23':2},selection_audit=None,aggregation='per sequence then equally weighted folds; equal dataset H3 weight',
        caveat='These are previously used formal benchmarks; observation is not checkpoint selection. Explicit benchmark_development retention forfeits independent-test status.')
    m.write(out/'manifest.json',manifest)
    for scope in ['observe_only','benchmark_development']:
        config=dict(manifest=str(out/'manifest.json'),manifest_sha256=sha(out/'manifest.json'),selection_scope=scope,every_steps=2500,batch_size=64)
        m.load_monitor(config);m.write(out/(scope+'_config.json'),config)
    paths={32500:ROOT/'output/downstream_generation/diffusion_cdr_v7_75m_best32500_20261028/checkpoint',
           59500:TRAIN/'checkpoint-59500',62000:TRAIN/'checkpoint-62000',62500:TRAIN/'checkpoint-62500'}
    identities={};contract=None
    for step,path in paths.items():
        receipt=json.loads((path/'checkpoint_receipt.json').read_text());provenance=json.loads((path/'run_provenance.json').read_text())
        assert receipt['status']=='complete' and receipt['step']==step and sha(path/'model.safetensors')==receipt['files']['model.safetensors']
        current={k:provenance[k] for k in ['source_root','recipe','training','parent_model_sha256','data_index_sha256']}
        if contract is None:contract=current
        assert current==contract,'Cannot combine checkpoints with different training contracts'
        identities[str(step)]=dict(path=str(path),model_sha256=receipt['files']['model.safetensors'],provenance_sha256=sha(path/'run_provenance.json'))
    plan=dict(status='prepared',utc=now(),model_family='same BERT287000 initialized CDR diffusion run',checkpoints=identities,
        manifest_sha256=sha(out/'manifest.json'),sources={str(p):sha(p) for p in [Path(__file__),Path(__file__).with_suffix('.sh'),ROOT/'scripts/research/diffusion_cdr_monitor.py']},
        history_scope='observe_only',retention_for_future_training='explicit validation or benchmark_development config; no live or frozen run modified')
    m.write(out/'plan.json',plan);print('MONITOR PREPARED',identities.keys(),flush=True)


def verify(args):
    plan=json.loads((args.output/'plan.json').read_text())
    for p,h in plan['sources'].items():assert sha(p)==h,p
    assert sha(args.output/'manifest.json')==plan['manifest_sha256']
    config=json.loads((args.output/'observe_only_config.json').read_text());m=runtime();manifest,rows=m.load_monitor(config)
    return m,plan,config,manifest,rows


def existing_predictions(step):
    root=ROOT/'output/downstream_generation'
    if step==32500:
        base=root/'diffusion_cdr_v7_75m_best32500_20261028'
        paths={d:base/'cdr'/d/'predictions.jsonl' for d in ['kong','sab23']};audits=[base/'cdr/protocol_audit.json']
    elif step==59500:
        base=root/'diffusion_cdr59500_all_4gpu_20261029'
        paths={'kong':base/'cdr-kong/kong/predictions.jsonl','sab23':base/'cdr-sab23/sab23/predictions.jsonl'}
        audits=[base/'cdr-kong/protocol_audit.json',base/'cdr-sab23/protocol_audit.json']
    elif step==62500:
        base=root/'diffusion_cdr62500_soft_benchmarks_20261101'
        paths={'both':base/'predictions.jsonl'};audits=[base/'plan.json',base/'audit.json',base/'completion_receipt.json']
    else:raise ValueError('No prequalified historical source')
    return paths,audits


def import_step(args,step):
    m,plan,config,manifest,expected=verify(args);paths,audits=existing_predictions(step);rows=[]
    by={r['case_id']:r for r in expected};vocab=json.loads((Path(plan['checkpoints'][str(step)]['path'])/'vocabulary.json').read_text())
    file_ids={str(p):sha(p) for p in [*paths.values(),*audits]}
    if step in [32500,59500]:
        for audit in audits:
            data=json.loads(audit.read_text());union={p:h for x in data['datasets'].values() for p,h in x['files'].items()}
            assert all(union.get(p)==h for p,h in manifest['data_files'].items())
            assert all(data['datasets'][d]['steps']==manifest['steps'][d] for d in ['kong','sab23'])
        for dataset,path in paths.items():
            identity_file=path.parent/'identity.json' if step==32500 else path.parent.parent/'model_identity.json'
            identity=json.loads(identity_file.read_text());identity=identity.get('model',identity)
            assert identity['model_sha256']==plan['checkpoints'][str(step)]['model_sha256'] and identity['step']==step
            file_ids[str(identity_file)]=sha(identity_file)
    else:
        original=json.loads(audits[0].read_text())
        assert original['model_sha']==plan['checkpoints'][str(step)]['model_sha256'] and original['data_files']==manifest['data_files']
        assert json.loads(audits[1].read_text())['status']=='passed'
        for p,h in json.loads(audits[2].read_text())['artifacts'].items():assert sha(p)==h,p
    for dataset,path in paths.items():
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if step==62500:
                if r['config']!='airgen_original':continue
                d=r['dataset'];pred=r['prediction'];truth=r['truth']
            else:d=dataset;pred=r['prediction_ids'];truth=r['reference_ids']
            key=f'{d}:{r["mode"]}:{r["fold"]}:{r["row"]}';source=by[key]
            if 'masked_positions' in r:
                assert r['masked_positions']==[p+1 for p in source['mask_h']]+[p+151 for p in source['mask_l']]
            expected_truth=[vocab.index(source['gold_h'][p]) for p in source['mask_h']]+[vocab.index(source['gold_l'][p]) for p in source['mask_l']]
            assert truth==expected_truth and len(pred)==len(truth)
            rows.append(dict(case_id=key,dataset=d,mode=r['mode'],fold=r['fold'],prediction=pred,truth=truth,
                correct=sum(a==b for a,b in zip(pred,truth)),tokens=len(truth)))
    values,folds=m.aggregate(rows,expected)
    packet=dict(status='complete',values=values,fold_means=folds,predictions=rows,world_size=1,batch_size=64,**plan['checkpoints'][str(step)])
    packet['checkpoint']=packet.pop('path');state=json.loads((args.output/'history/state.json').read_text()) if (args.output/'history/state.json').exists() else {}
    state['step']=step;m.record_selection(state,packet,config);m.save_report(args.output/'history',state,packet,config);m.write(args.output/'history/state.json',state)
    m.write(args.output/f'import-{step}.json',dict(status='passed',step=step,files=file_ids,all_raw_predictions_and_source_truths_recomputed=True,
        model_sha256=packet['model_sha256'],values=values))
    print('IMPORTED REAL PREDICTIONS',step,values['kong/H3/aar_percent'],values['sab23/H3/aar_percent'],flush=True)


def evaluate_step(args):
    # Bind the exact checkpoint implementation before importing research modules.
    loader=module(PARENT/'bound_diffusion_eval.py','_history_bound_diffusion')
    model,identity=loader.load(args.checkpoint,args.device)
    import numpy as np
    import torch
    torch.set_num_threads(4)
    m,plan,config,manifest,rows=verify(args);assert identity['model_sha256']==plan['checkpoints'][str(identity['step'])]['model_sha256']
    def parameter_digest():
        h=hashlib.sha256()
        for name,p in model.state_dict().items():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before=parameter_digest();model.train();allowed=model.allowed_target.clone();torch.manual_seed(20261101);np.random.seed(20261101)
    cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state(args.device);np_rng=np.random.get_state()
    packet=m.evaluate(model,manifest,rows,torch.device(args.device),batch_size=config['batch_size'])
    assert model.training and torch.equal(model.allowed_target,allowed) and before==parameter_digest()
    assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state(args.device))
    after_np=np.random.get_state();assert np_rng[0]==after_np[0] and np.array_equal(np_rng[1],after_np[1]) and np_rng[2:]==after_np[2:]
    packet.update(model_sha256=identity['model_sha256'],checkpoint=str(args.checkpoint),provenance_sha256=sha(args.checkpoint/'run_provenance.json'))
    state=json.loads((args.output/'history/state.json').read_text());state['step']=identity['step']
    m.record_selection(state,packet,config);m.save_report(args.output/'history',state,packet,config);m.write(args.output/'history/state.json',state)
    m.write(args.output/f'evaluation-{identity["step"]}.json',dict(status='passed',values=packet['values'],model_sha256=identity['model_sha256'],
        records=len(packet['predictions']),model_mode_vocabulary_parameters_and_CPU_CUDA_numpy_RNG_restored=True))
    print('REAL FULL MONITOR EVALUATED',identity['step'],packet['values'],flush=True)


def history(args):
    m,plan,*_=verify(args)
    for step in [32500,59500,62000,62500]:
        marker=args.output/(f'evaluation-{step}.json' if step==62000 else f'import-{step}.json')
        if marker.exists():assert json.loads(marker.read_text())['status']=='passed';continue
        if step==62000:
            subprocess.run([sys.executable,'-u','-B',str(Path(__file__)),'--output',str(args.output),'--action','evaluate-step',
                '--checkpoint',plan['checkpoints'][str(step)]['path'],'--device',args.device],check=True)
        else:import_step(args,step)
    m.write(args.output/'history_complete.json',dict(status='complete',utc=now(),steps=[32500,59500,62000,62500],
        curve=str(args.output/'history/cdr_monitor/h3_curves.png'),selection_scope='observe_only',
        no_training_or_optimizer_updates=True,earlier_pruned_checkpoints_not_reconstructed=True))


def publish(args):
    m,plan,*_=verify(args);assert json.loads((args.output/'history_complete.json').read_text())['status']=='complete'
    result=ROOT/'downstream/benchmark/RESULTS.md';anchor='diffusion-cdr-checkpoint-curves-20261101';assert f'id="{anchor}"' not in result.read_text()
    rows=json.loads((args.output/'history/cdr_monitor/history.json').read_text());text=f'\n\n<a id="{anchor}"></a>\n### CDR训练step与下游H3曲线（已保留真实checkpoint）\n\n{now()} 同一BERT287000起始CDR run，只记录真实保留的32500／59500／62000／62500。Kong固定实际AirGen1／bf16／十折宏平均，SAb23H2固定AirGen2／fp32／逐序列平均，batch64。32500、59500、62500从已完成原始逐例预测重算并核对来源真值／数据SHA，62000执行完整同协议推理。缺失历史不插值，不按每个step更换采样策略。该图为test观测，未改变原run的valid-loss最佳、权重或当前保存点。\n\n| diffusion step | Kong H3 / % | SAb23H2 H3 / % | 两数据集等权H3 / % |\n|---|---:|---:|---:|\n'
    for r in rows:
        v=r['values'];text+=f'| {r["step"]} | {v["kong/H3/aar_percent"]:.6f} | {v["sab23/H3/aar_percent"]:.6f} | {v["balanced/H3/aar_percent"]:.6f} |\n'
    text+=f'\n[H3曲线PNG]({args.output}/history/cdr_monitor/h3_curves.png)、[SVG]({args.output}/history/cdr_monitor/h3_curves.svg)、[全部CDR曲线]({args.output}/history/cdr_monitor/all_cdr_curves.png)、[逐点数据]({args.output}/history/cdr_monitor/history.json)、[完整推理与状态保护检查]({args.output}/evaluation-62000.json)。不同指标的最佳观测点可不同；有限保留点不能证明全部训练历史的全局最佳。\n'
    result.write_text(result.read_text()+text);link=str(result)+'#'+anchor
    for name in ['downstream/benchmark/PROGRESS.md','docs/EXPERIMENT_LOG.md']:
        p=ROOT/name;p.write_text(p.read_text()+f'\n\n{now()} CDR固定解码的真实保留checkpoint曲线已补齐，旧预测均回读核对，新增完整推理通过参数／模式／词表／RNG恢复检查。原训练及选模不改。[唯一数字与图]({link})。\n')
    m.write(args.output/'publication.json',dict(status='complete',utc=now(),results=link,history_sha256=sha(args.output/'history/cdr_monitor/history.json')))
    print('CURVES PUBLISHED',link,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--action',required=True,choices=['prepare','history','evaluate-step','publish']);p.add_argument('--checkpoint',type=Path);p.add_argument('--device',default='cuda:0')
    args=p.parse_args();assert args.output.is_absolute();globals()[args.action.replace('-','_')](args)


if __name__=='__main__':main()
