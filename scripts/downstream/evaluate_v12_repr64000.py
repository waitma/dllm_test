"""Activate pllm; use protenix_abtcr Python: evaluate_v12_repr64000.py prepare|run.

Reuse the verified 18k four-task/three-readout protocols at immutable step64000.
Run sequential workers, verify each, and publish a paired checkpoint comparison.
"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_diffusion_local as driver
from scripts.downstream import evaluate_v12_fixed_checkpoint as fixed
read,write,sha,now=driver.read,driver.write,driver.sha,driver.now
RUN=ROOT/'output/downstream_generation/v12_diffusion64000_representation_20261121'
OLD=ROOT/'output/downstream_generation/v12_diffusion18000_continuous_local_20261118'
BASE=ROOT/'output/downstream_generation/v12_diffusion64000_fixed_benchmark_20261121'
MARKER='v12-repr64000-20261121'


def sync(message):
    import re
    block=f'<!-- {MARKER} -->\n{now()} {message} 四项任务×clean/mask_mc/continuous_mc，共12组；固定64k，MC t0.15×4视图，沿用18k数据/划分/seed/监督头；不是全部十一项。本地单GPU串行，独立快照，训练不改。[进度]({RUN}/status.json) · [入口]({RUN}/entrypoint.sh) · [结果]({ROOT}/downstream/benchmark/RESULTS.md#{MARKER})。\n<!-- /{MARKER} -->'
    for name in ('PROJECT_PROCESS.md','downstream/benchmark/EVALUATION_PROCESS.md','downstream/benchmark/PROGRESS.md','docs/EXPERIMENT_LOG.md'):
        p=ROOT/name;s=p.read_text();pattern=rf'<!-- {MARKER} -->[\s\S]*?<!-- /{MARKER} -->'
        p.write_text(re.sub(pattern,lambda _:block,s,count=1) if re.search(pattern,s) else block+'\n\n'+s)


def prepare():
    fixed.verify(BASE);RUN.mkdir(parents=True,exist_ok=True)
    assert not (RUN/'plan.json').exists(),'Already prepared'
    ck=RUN/'checkpoint';ck.mkdir()
    receipt=read(BASE/'checkpoint/checkpoint_receipt.json')
    for p in (BASE/'checkpoint').iterdir():
        if p.is_file():os.link(p,ck/p.name)
    for name,digest in receipt['files'].items():assert sha(ck/name)==digest
    model,identity=driver.adapter.load(ck,'cpu');assert identity['step']==64000
    assert read(OLD/'FINAL_VERIFIED.json')['status'] in ('passed','success')
    code=read(OLD/'plan.json')['code_sha256'].copy()
    for p,digest in code.items():assert sha(p)==digest,p
    code[str(Path(__file__).resolve())]=sha(__file__)
    for mode in driver.adapter.MODES:
        original=read(OLD/'representation'/mode/'plan.json')
        for p,digest in original['data_sha256'].items():assert sha(p)==digest,p
        sub=RUN/'representation'/mode;sub.mkdir(parents=True)
        (sub/'checkpoint').symlink_to(ck,target_is_directory=True)
        (sub/'paper').mkdir();(sub/'paper/data').symlink_to((OLD/'representation'/mode/'paper/data').resolve(),target_is_directory=True)
        p=dict(original,frozen_utc=now(),model=f'v12_diffusion64000_{mode}',paper_method=f'v12_diffusion64000_{mode}',step=64000,
            model_sha256=identity['model_sha256'],checkpoint=str(sub/'checkpoint'),code_sha256=code,
            source_script=str(Path(__file__).resolve()),source_script_sha256=sha(__file__),
            selection='User requested fixed64000; unchanged18k protocols; no tuning',selection_used_final_test=False)
        write(sub/'plan.json',p)
    write(RUN/'plan.json',dict(checkpoint=identity,code_sha256=code,tasks=list(driver.TASKS),modes=list(driver.adapter.MODES),
        old_run=str(OLD),old_final_sha256=sha(OLD/'FINAL_VERIFIED.json'),mc_time=.15,mc_views=4,
        scope='Four full representation tasks; three readouts; no generation or training',created_utc=now()))
    write(RUN/'status.json',dict(status='prepared',completed=0,total=12,at_utc=now()))
    sync('64k完整快照及旧协议哈希已核验，表征评测已准备。')


def verify():
    p=read(RUN/'plan.json')
    for name,digest in p['code_sha256'].items():assert sha(name)==digest,name
    assert sha(RUN/'checkpoint/model.safetensors')==p['checkpoint']['model_sha256']
    assert sha(OLD/'FINAL_VERIFIED.json')==p['old_final_sha256']
    return p


def launch(arguments,log):
    with log.open('a') as f:
        child=subprocess.Popen([sys.executable,'-B','-u',str(driver.DRIVER),'--run',str(RUN),*arguments],stdout=f,stderr=subprocess.STDOUT)
        while child.poll() is None:
            write(RUN/'heartbeat.json',dict(at_utc=now(),driver_pid=os.getpid(),worker_pid=child.pid,arguments=arguments))
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:pass
        if child.returncode:raise RuntimeError(f'Worker exit{child.returncode}: {log}')


def report():
    import pandas as pd
    from scripts.downstream.report_v10_representation_local import metric_entries
    frames=[]
    for ck,run in [('18000',OLD),('64000',RUN)]:
        for mode in driver.adapter.MODES:
            sub=run/'representation'/mode;driver.configure(sub)
            for task in driver.TASKS:
                if ck=='64000':driver.shared.verify_task(sub,task)
                else:
                    receipt=read(sub/task/'completion.json')
                    assert receipt['plan_sha256']==sha(sub/'plan.json')
                    for name,digest in receipt['artifacts_sha256'].items():assert sha(sub/name)==digest
            frame=pd.DataFrame(metric_entries(sub,driver.TASKS)).rename(columns={'v10_25000':f'ck{ck}_{mode}'})
            frames.append(frame)
    joined=frames[0]
    for f in frames[1:]:joined=joined.merge(f,on=['task','setting','metric'],validate='one_to_one')
    assert not joined.isna().any().any()
    for mode in driver.adapter.MODES:joined[f'delta_{mode}']=joined[f'ck64000_{mode}']-joined[f'ck18000_{mode}']
    joined.to_csv(RUN/'representation_comparison.csv',index=False)
    specs=[('gdp_a1','cv_mean_spearman','Four paper properties; Tm2 separate'),('specificity','accuracy','Five folds'),
        ('specificity','f1_macro','Five folds'),('sceptr-paper','macro_auroc','Eight shot counts'),('t1-cdr3ab','auroc_mean','Three splits')]
    rows=[]
    for task,metric,aggregation in specs:
        f=joined[(joined.task==task)&(joined.metric==metric)]
        if task=='gdp_a1':f=f[f.setting!='Tm2']
        assert len(f)>0
        rows.append(dict(task=task,metric=metric,aggregation=aggregation,**{k:float(f[k].mean()) for k in joined.columns if k.startswith(('ck','delta_'))}))
    write(RUN/'representation_summary.json',dict(status='passed',tasks=list(driver.TASKS),verified_task_mode_pairs=12,summary=rows,
        limits='Four tasks only; original GDP reference CV and pretraining exposure limitations remain. Fixed MC time/views, no outcome-based tuning.'))
    result=ROOT/'downstream/benchmark/RESULTS.md';s=result.read_text()
    marker=f'<!-- {MARKER} -->'
    if marker not in s:
        block=f'{marker}\n<a id="{MARKER}"></a>\n2026-11-21 V12 diffusion64000表征：原18k四项任务×三种读出全部重测，原数据/划分/随机种子/任务头保持，MC t0.15×4；只换权重，不调参。表中为各任务协议汇总，逐属性/shot/split见[完整CSV]({RUN}/representation_comparison.csv)。不是全部十一项，GDP参考CV与预训练曝光限制沿用。\n\n| 任务/指标 | 18k clean | 64k clean | 18k mask MC | 64k mask MC | 18k continuous MC | 64k continuous MC |\n|---|---:|---:|---:|---:|---:|---:|\n'
        for row in rows:
            nums=[row[f'ck{ck}_{m}'] for m in driver.adapter.MODES for ck in ('18000','64000')]
            block+='| '+row['task']+'/'+row['metric']+' | '+' | '.join(f'{v:.6f}' for v in nums)+' |\n'
        result.write_text(block+f'\n[验收]({RUN}/FINAL_VERIFIED.json)。\n<!-- /{MARKER} -->\n\n'+s)
    write(RUN/'FINAL_VERIFIED.json',dict(status='passed',task_mode_pairs=12,plan_sha256=sha(RUN/'plan.json'),
        artifacts={str(RUN/f):sha(RUN/f) for f in ('representation_comparison.csv','representation_summary.json')},at_utc=now()))


def run():
    with (RUN/'driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);verify();done=[]
        try:
            for device in ('cpu','cuda'):
                if not (RUN/f'{device}_qualification.json').exists():launch(['--qualify','--device',device],RUN/f'{device}_qualification.log')
                assert read(RUN/f'{device}_qualification.json')['status']=='passed'
            sync('CPU/CUDA连续输入与确定性资格通过，本地12组表征评测已启动。')
            # Clean first gives an early complete default-readout comparison.
            for mode in driver.adapter.MODES:
                for task in driver.TASKS:
                    sub=RUN/'representation'/mode;out=sub/task;out.mkdir(exist_ok=True);driver.configure(sub)
                    if (out/'completion.json').exists():driver.shared.verify_task(sub,task);done.append([mode,task]);continue
                    if (out/'dispatch_status.json').exists():
                        archive=RUN/'interrupted'/now().replace(':','-')/mode/task;archive.parent.mkdir(parents=True);out.rename(archive);out.mkdir()
                    write(out/'dispatch_status.json',dict(status='running',started_utc=now(),task=task))
                    write(RUN/'status.json',dict(status='running',mode=mode,task=task,completed=len(done),total=12,at_utc=now()))
                    print('START',mode,task,flush=True);launch(['--task',task,'--mode',mode],out/'run.log')
                    driver.shared.verify_task(sub,task)
                    write(out/'dispatch_status.json',dict(status='success',finished_utc=now(),task=task,returncode=0))
                    driver.summarize(sub);done.append([mode,task]);print('VERIFIED',mode,task,flush=True)
                    write(RUN/'completed.json',done)
            verify();report()
            write(RUN/'status.json',dict(status='success',completed=12,total=12,at_utc=now()));sync('四项×三种读出全部完成并独立评分核验，18k/64k对照已发布。')
        except BaseException:
            write(RUN/'status.json',dict(status='failed',completed=len(done),total=12,traceback=traceback.format_exc(),at_utc=now()));sync('评测遇到错误停止，已完成产物保留，详见status/log。');raise


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='run':run()
    else:raise ValueError('Expected prepare or run')
