"""Evaluate a pinned CADD checkpoint locally without changing training.

Activate pllm, then use protenix_abtcr/bin/python -B THIS_FILE --run ABS
--prepare; repeat with --run ABS to execute the frozen local comparisons.
The run must already contain an independent complete inference snapshot.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from downstream import v12_diffusion_eval as adapter
from scripts.downstream import run_v12_representation_suite as shared

DRIVER = Path(__file__).resolve()
TEMPLATE = ROOT / 'output/v12_representation_best_20261111'
TASKS = ('gdp_a1', 'sceptr-paper', 't1-cdr3ab', 'specificity')
GEN_MODES = ('parent_discrete', 'diffusion_discrete', 'diffusion_continuous')
MARKER = 'v12-diffusion-continuous-local-20261118'
read, write, sha, now = shared.read, shared.write, adapter.sha, shared.now


def prepare(run):
    import torch
    from dllm.pipelines.immune_llada.data.records import BioSeqRecord, CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import V12Collator
    if (run / 'plan.json').exists():
        raise FileExistsError('Evaluation already frozen')
    model, identity = adapter.load(run / 'checkpoint', 'cpu')
    provenance = read(run / 'checkpoint/run_provenance.json')
    index = read(Path(provenance['data_index']))
    source = Path(index['files']['token_valid']['path'])
    assert sha(source) == index['files']['token_valid']['sha256']
    raw = [json.loads(x) for x in source.read_text().splitlines()]
    raw.sort(key=lambda r: sha_bytes(json.dumps(r['record'], sort_keys=True).encode()))
    collator = V12Collator(model.config, hide_relation=True)
    definitions = (
        ('oas_h3', 'oas_paired', 'antibody_heavy', False, 49),
        ('oas_heavy_to_light', 'oas_paired', 'antibody_light', True, 49),
        ('tcr_beta_cdr3', 'tcrdiff_repertoire_paired', 'tcr_beta', False, 64),
        ('vhh_cdr3', 'vhh_repertoire/dannyang_indi', 'nanobody_vhh', False, 64),
        ('vnar_cdr3', 'vnar_repertoire/PRJNA953503', 'nanobody_vnar', False, 64))
    cases, coverage = [], {}
    for group, source_name, role, whole, budget in definitions:
        selected = []
        for row in raw:
            rec = BioSeqRecord.from_prepared_dict(row['record'])
            if rec.source != source_name or any(r in rec.chain_roles for r in ('antigen', 'peptide', 'mhc')):
                continue
            if role not in rec.chain_roles:
                continue
            batch = collator([rec])
            if not whole:
                scope = (batch['residue_mask'] & batch['cdr_region_ids'].eq(3)
                         & batch['role_ids'].eq(CHAIN_ROLE_TO_ID['nanobody_vhh' if role == 'nanobody_vnar' else role]))
                if not scope.any():
                    continue
            selected.append(dict(case_id=group + '_' + str(len(selected)), group=group,
                role=role, whole_chain=whole, record=row['record'],
                record_sha256=sha_bytes(json.dumps(row['record'], sort_keys=True).encode())))
            if len(selected) == budget:
                break
        if not selected:
            raise ValueError('No eligible generation cases: ' + group)
        coverage[group] = dict(requested=budget, eligible_selected=len(selected), source=source_name)
        cases.extend(selected)
    write(run / 'generation_cases.json', cases)
    original = read(TEMPLATE / 'plan.json')
    final = read(TEMPLATE / 'FINAL_VERIFIED.json')
    assert final['status'] == 'success' and final['verification_sha256'] == sha(TEMPLATE / 'verification.json')
    inference = adapter.audit_source(run / 'checkpoint')
    code = dict(original['code_sha256'])
    changes = []
    for name, expected in list(code.items()):
        actual = sha(name)
        if actual != expected:
            if inference.get(name) != actual:
                raise ValueError('Reference evaluation code changed: ' + name)
            changes.append(dict(path=name, reference=expected, current=actual))
    code.update(inference)
    code.update({str(p): sha(p) for p in (DRIVER, Path(adapter.__file__))})
    for name, expected in original['data_sha256'].items():
        if sha(name) != expected:
            raise ValueError('Reference evaluation data changed: ' + name)
    for mode in adapter.MODES:
        sub = run / 'representation' / mode
        sub.mkdir(parents=True)
        (sub / 'checkpoint').symlink_to(run / 'checkpoint', target_is_directory=True)
        (sub / 'paper').mkdir()
        (sub / 'paper/data').symlink_to(TEMPLATE / 'paper/data', target_is_directory=True)
        plan = dict(original, frozen_utc=now(), model=f'v12_diffusion18000_{mode}',
            paper_method=f'v12_diffusion18000_{mode}', step=identity['step'],
            model_sha256=identity['model_sha256'], checkpoint=str(sub / 'checkpoint'),
            tasks=list(TASKS), representation_mode=mode, view_count=adapter.VIEW_COUNT,
            view_time=adapter.VIEW_TIME, view_seed=adapter.VIEW_SEED,
            code_sha256=code, source_script=str(DRIVER), source_script_sha256=sha(DRIVER),
            selection='Latest complete checkpoint pinned before outcomes; fixed modes/time/seeds',
            selection_used_final_test=False, scope='Four complete existing representation protocols; not all eleven tasks',
            training_source_audit_sha256=None)
        write(sub / 'plan.json', plan)
    write(run / 'plan.json', dict(frozen_utc=now(), checkpoint=identity,
        representation_tasks=list(TASKS), representation_modes=list(adapter.MODES),
        continuous_time=adapter.VIEW_TIME, mc_views=adapter.VIEW_COUNT,
        generation_modes=list(GEN_MODES), generation_coverage=coverage,
        generation_steps=64, generation_seeds=[42, 43, 44], generation_temperature=1.,
        generation_algorithm='entropy', continuous_estimator='weighted',
        generation_cases_sha256=sha(run / 'generation_cases.json'),
        generation_source_sha256=sha(source), generation_source=str(source),
        code_sha256=code, reference=str(TEMPLATE), inference_changes=changes,
        design='No outcome-dependent tuning; masked-only and CADD use same masks/noise seeds and forward counts',
        limits=['Generation uses held-out training-development repertoire records, not an independent benchmark',
                'Fixed-length CDR recovery and H-to-L free-EOS generation; no antigen-conditioned design',
                'Representation protocols retain original exposure/reference-CV limitations',
                'Representation clean input is available at inference; generation never uses missing target truth']))
    print('PREPARED', json.dumps(coverage), flush=True)
    sync(run, '固定18000快照及三种表征/三种生成对照，原任务划分与随机种子已冻结，等待本地执行。')


def sha_bytes(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()


def configure(sub):
    plan = read(sub / 'plan.json')
    shared.TASKS = TASKS
    shared.load = lambda checkpoint, device='cuda': adapter.load(checkpoint, device, plan['representation_mode'])
    shared.V12Backbone = adapter.DiffusionBackbone


def qualify(run, device):
    import numpy as np
    import torch
    from dllm.pipelines.immune_llada.data.records import BioSeqRecord, BioSeqChain
    torch.set_num_threads(4)
    model, identity = adapter.load(run / 'checkpoint', device)
    records = [BioSeqRecord([BioSeqChain('ACDEFGHIKLMNPQRSTVWY' * 3, 'antibody_heavy'),
                            BioSeqChain('ACDEFGHIKLMNPQRSTVWY' * 2, 'antibody_light')],
                            task_type='antibody', source='evaluation_qualification')]
    values, evidence = {}, {}
    for mode in adapter.MODES:
        bb = adapter.DiffusionBackbone(model, dict(identity, representation_mode=mode), batch_size=1)
        first, second = bb.vectors(records), bb.vectors(records)
        assert first.shape == (1, 1280) and np.isfinite(first).all() and np.array_equal(first, second)
        values[mode] = first
        evidence[mode] = dict(shape=list(first.shape), deterministic_repeat=True, finite=True)
    assert not np.array_equal(values['clean'], values['continuous_mc'])
    assert not np.array_equal(values['mask_mc'], values['continuous_mc'])
    b = bb.collator(records)
    b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
    with torch.inference_mode():
        f, z, mask = adapter.view_inputs(model, b, 0, continuous=True)
        h, output = adapter.continuous_hidden(model, f, z, mask)
        direct = model.denoise_continuous(f, z, mask)
        assert torch.equal(output, direct)
    write(run / f'{device}_qualification.json', dict(status='passed', device=device,
        modes=evidence, training_continuous_logits_exact=True,
        continuous_vs_mask_max_feature_delta=float(np.abs(values['continuous_mc']-values['mask_mc']).max()),
        allocated_gib=torch.cuda.max_memory_allocated()/2**30 if device == 'cuda' else None))
    print('QUALIFIED', device, flush=True)


def generation(run):
    import torch
    from dllm.pipelines.immune_llada.data.records import BioSeqRecord, BioSeqChain, CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import V12DiffusionModel, V12Collator, generation_batch, sample
    torch.set_num_threads(4)
    plan, cases = read(run / 'plan.json'), read(run / 'generation_cases.json')
    assert sha(run / 'generation_cases.json') == plan['generation_cases_sha256']
    out = run / 'generation'
    out.mkdir(exist_ok=True)
    for mode in GEN_MODES:
        path = out / f'{mode}.jsonl'
        if path.exists():
            raise FileExistsError('Inspect existing generation before retry: ' + str(path))
        if mode == 'parent_discrete':
            model = V12DiffusionModel.from_parent(TEMPLATE / 'checkpoint').to('cuda').eval().requires_grad_(False)
        else:
            model, _ = adapter.load(run / 'checkpoint')
        wrapper = adapter.SamplingControl(model, enabled=mode == 'diffusion_continuous')
        collator = V12Collator(model.config, hide_relation=True)
        start = time.monotonic()
        with path.open('x') as stream:
            for group in plan['generation_coverage']:
                group_cases = [c for c in cases if c['group'] == group]
                for seed in plan['generation_seeds']:
                    for left in range(0, len(group_cases), 8):
                        chunk = group_cases[left:left+8]
                        records = [BioSeqRecord.from_prepared_dict(c['record']) for c in chunk]
                        role, whole = chunk[0]['role'], chunk[0]['whole_chain']
                        if whole:
                            references = [next(c.sequence for c in r.chains if c.role == role) for r in records]
                            # Remove missing-chain sequence AND its annotations before constructing a canvas.
                            requests = [BioSeqRecord([BioSeqChain('A', c.role) if c.role == role else c
                                for c in r.chains], task_type=r.task_type, source='cadd_eval_canvas') for r in records]
                            batch = generation_batch(model.config, requests, [role])
                            scope = batch['target_slot_mask'] & batch['attention_mask'] & batch['role_ids'].eq(CHAIN_ROLE_TO_ID[role])
                        else:
                            batch = collator(records)
                            scope = (batch['residue_mask'] & batch['cdr_region_ids'].eq(3)
                                     & batch['role_ids'].eq(CHAIN_ROLE_TO_ID['nanobody_vhh' if role == 'nanobody_vnar' else role]))
                            references = [''.join(model.tokenizer.token(int(t)) for t in batch['input_ids'][i, scope[i]])
                                          for i in range(len(chunk))]
                        assert scope.any(1).all()
                        batch = {k: v.to('cuda') if torch.is_tensor(v) else v for k, v in batch.items()}
                        scope = scope.to('cuda')
                        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                            result = sample(wrapper, batch, scope, steps=plan['generation_steps'],
                                seed=seed+left*1009, temperature=plan['generation_temperature'],
                                estimator='weighted', algorithm='entropy', allow_eos=whole)
                        relation = batch.get('explicit_relation_mask', torch.zeros_like(scope))
                        fixed = ~scope & ~relation
                        assert torch.equal(result['input_ids'][fixed], batch['input_ids'][fixed])
                        for i, case in enumerate(chunk):
                            ids = result['input_ids'][i, scope[i]].tolist()
                            eos = model.tokenizer.eos_token_id in ids
                            if eos:
                                ids = ids[:ids.index(model.tokenizer.eos_token_id)]
                            sequence = ''.join(model.tokenizer.token(t) for t in ids)
                            row = dict(case_id=case['case_id'], group=group, mode=mode, seed=seed,
                                sequence=sequence, reference=references[i], whole_chain=whole,
                                eos_found=eos, conditions_unchanged=True,
                                canonical=bool(sequence) and all(x in 'ACDEFGHIKLMNPQRSTVWY' for x in sequence),
                                length=len(sequence), reference_length=len(references[i]))
                            if not whole:
                                assert len(sequence) == len(references[i])
                                row['amino_acid_recovery'] = sum(a==b for a,b in zip(sequence,references[i])) / len(sequence)
                            row['edit_similarity'] = 1 - edit_distance(sequence, references[i])/max(len(sequence),len(references[i]),1)
                            stream.write(json.dumps(row)+'\n')
                        stream.flush()
                print('GEN', mode, group, 'done', flush=True)
        write(out / f'{mode}_completion.json', dict(status='success', elapsed_seconds=time.monotonic()-start,
            records=len(cases)*len(plan['generation_seeds']), output_sha256=sha(path),
            checkpoint_sha256=sha(TEMPLATE/'checkpoint/model.safetensors') if mode=='parent_discrete' else plan['checkpoint']['model_sha256']))
        del wrapper, model
        torch.cuda.empty_cache()
    write(out / 'COMPLETE.json', dict(status='success', modes=list(GEN_MODES), at_utc=now()))


def edit_distance(a, b):
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(x != y)))
        previous = current
    return previous[-1]


def summarize(sub):
    from scripts.downstream.report_v10_representation_local import metric_entries
    import pandas as pd
    summary = shared.report(sub)
    done = [t for t in TASKS if summary['tasks'][t]['status'] == 'success']
    write(sub / 'verification.json', dict(status='passed', completed_tasks=done,
        all_tasks_complete=len(done)==len(TASKS),
        checks={t: read(sub/t/'verification.json') for t in done}))
    entries = metric_entries(sub, done)
    if entries:
        frame = pd.DataFrame(entries).rename(columns={'v10_25000':'value'})
        frame.to_csv(sub/'comparison.csv', index=False)


def sync(run, message):
    import re
    owner = ROOT/'downstream/benchmark/EVALUATION_PROCESS.md'
    brief = f'<!-- {MARKER} -->\n{now()} {message} [本地测试记录]({owner}#{MARKER})。\n<!-- /{MARKER} -->'
    pattern = rf'<!-- {MARKER} -->[\s\S]*?<!-- /{MARKER} -->'
    for p in (ROOT/'PROJECT_PROCESS.md', ROOT/'docs/EXPERIMENT_LOG.md', ROOT/'downstream/benchmark/PROGRESS.md'):
        s = p.read_text()
        s = re.sub(pattern, lambda _:brief, s, count=1) if re.search(pattern,s) else brief+'\n\n'+s
        if p.name=='PROJECT_PROCESS.md':
            s = re.sub(r'Last updated \(UTC\): [^\n]+', 'Last updated (UTC): '+now(), s, count=1)
        p.write_text(s)
    detail = f'''<!-- {MARKER} -->
<a id="{MARKER}"></a>
## 2026-11-18 V12 diffusion18000：本地生成与continuous表征对照

{now()} {message}

固定训练中完整18000快照，77M、四rank回执与全部推理源码逐字节核对。生成使用冻结CADD sample；父BERT关闭连续分支、diffusion关闭/开启连续分支共享64步、entropy、temperature1、三种子。按模型无关顺序固定OAS H3/H→L、无抗原TCRβ CDR3、VHH CDR3、VNAR CDR3记录；条件不变，H→L目标序列及注释在建画布前移除。该集合是训练内固定验证记录，不是独立生成benchmark；CDR同长恢复/序列格式有效不代表实验功能或结构有效。

表征覆盖GDPa1、SCEPTR全部6950 episodes、T1 cdr3ab原划分和specificity五折四项。clean单前向；mask_mc和continuous_mc固定t=0.15、四视图、同掩码/噪声种子、相同前向次数，末层隐状态平均后沿用原任务池化与头。continuous仅接收推理时已观测序列的embedding，不使用下游标签；关系标签隐藏。不根据测试结果调时间/视图数。沿用原预训练曝光、GDP参考CV等限制，不声称完成全部十一项。本地单A100串行，无云提交，不修改运行中的训练。

[冻结计划]({run}/plan.json) · [状态]({run}/status.json) · [生成产物]({run}/generation) · [表征产物]({run}/representation) · [日志]({run}/entrypoint.log)
<!-- /{MARKER} -->'''
    s = owner.read_text()
    owner.write_text(re.sub(pattern,lambda _:detail,s,count=1) if re.search(pattern,s) else detail+'\n\n'+s)


def execute(run):
    with (run/'driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=read(run/'plan.json')
        for p,digest in plan['code_sha256'].items():
            if sha(p)!=digest: raise ValueError('Frozen code changed: '+p)
        def launch(arguments, log):
            with log.open('x') as stream:
                p=subprocess.Popen([sys.executable,'-B','-u',str(DRIVER),'--run',str(run),*arguments],stdout=stream,stderr=subprocess.STDOUT)
                while p.poll() is None:
                    write(run/'heartbeat.json',dict(at_utc=now(),driver_pid=os.getpid(),worker_pid=p.pid,arguments=arguments))
                    try: p.wait(timeout=20)
                    except subprocess.TimeoutExpired: pass
                if p.returncode: raise RuntimeError('Worker failed: '+str(log))
        try:
            for device in ('cpu','cuda'):
                launch(['--qualify','--device',device],run/f'{device}_qualification.log')
            sync(run,'实际CPU/CUDA连续分支与确定性检查通过，本地生成和四项表征三路对照开始执行。')
            write(run/'status.json',dict(status='running',phase='generation',at_utc=now(),pid=os.getpid()))
            launch(['--generation'],run/'generation.log')
            for task in TASKS:
                for mode in adapter.MODES:
                    sub=run/'representation'/mode; out=sub/task; out.mkdir(exist_ok=True)
                    state=dict(status='running',task=task,started_utc=now())
                    write(out/'dispatch_status.json',state)
                    write(run/'status.json',dict(status='running',phase='representation',task=task,mode=mode,at_utc=now(),pid=os.getpid()))
                    launch(['--task',task,'--mode',mode],out/'run.log')
                    configure(sub)
                    shared.verify_task(sub,task)
                    state.update(status='success',finished_utc=now(),returncode=0)
                    write(out/'dispatch_status.json',state); summarize(sub)
                    print('VERIFIED',mode,task,flush=True)
            write(run/'status.json',dict(status='success',at_utc=now(),generation_complete=True,representation_tasks=12))
            sync(run,'本地生成三路对照及四项表征×三模式全部执行并逐项验收完成，汇总分析待整理。')
        except BaseException as error:
            write(run/'status.json',dict(status='failed',at_utc=now(),error=repr(error)))
            sync(run,'本地测试遇到错误并停止，已完成产物和日志保留，正在诊断。')
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--generation',action='store_true')
    p.add_argument('--qualify',action='store_true')
    p.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    p.add_argument('--task',choices=TASKS)
    p.add_argument('--mode',choices=adapter.MODES)
    a=p.parse_args()
    if not a.run.is_absolute(): p.error('Use absolute run paths')
    if a.prepare: prepare(a.run)
    elif a.qualify: qualify(a.run,a.device)
    elif a.generation: generation(a.run)
    elif a.task:
        sub=a.run/'representation'/a.mode
        configure(sub); shared.worker(sub,a.task)
    else: execute(a.run)


if __name__=='__main__': main()
