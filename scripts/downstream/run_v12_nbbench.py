"""Run the six selected NbBench endpoints for all transferred V12 checkpoints.

Activate pllm and use protenix_abtcr/bin/python -B THIS_FILE --prepare --run ABS,
then repeat with --run ABS. --verify independently rescores saved predictions.
The backbone stays frozen. Only validation selects task heads; test is read once
per selected seed. This is an explicitly documented local NbBench adaptation.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
import csv
import fcntl
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream.run_v12_representation_suite import read, write, now
from downstream.v12_airgen_eval import sha, load, check, V12Backbone, INFERENCE_FILES, audit_training_source

DATA = ROOT / 'data/nanobody_raw/nbbench/hf_data'
OFFICIAL = ROOT / 'data/nanobody_raw/nbbench'
ESM = ROOT / 'model_weights/esm2/esm2_t33_650M_UR50D'
TASKS = ('thermo-seq', 'thermo-tm', 'Paratope', 'SARS-CoV-2', 'hIL6', 'polyreaction')
STEPS = (82688, 109000, 110000, 182000)
SEEDS = (1234, 1235, 1236)
SPLITS = ('train', 'val', 'test')
DRIVER = Path(__file__).resolve()
MARKER = 'v12-nbbench-four-checkpoints-20261114'
PROTOCOL = dict(schema='v12.nbbench.local_frozen_heads.v1', endpoints=list(TASKS), seeds=list(SEEDS),
    backbone='V12 actual training architecture; frozen eval; BF16 feature extraction',
    sequence_readout='final hidden mean over all observed nanobody residues; no CLS exists in V12',
    paratope_readout='one final hidden vector per actual residue; exact original order; padding excluded',
    antigen='binding: local ESM2-650M full sequence including BOS/EOS mean, no truncation; '
            'Paratope: mean of the exact official stored padded tensor, as author code',
    heads='binding linear 2560->1; polyreactivity linear 1280->2; thermo linear 1280->1; '
          'Paratope 3 author ResidualBlocks(2560) followed by linear 2560->2',
    losses='author focal(gamma2,alpha0.25) binding; CE polyreactivity/Paratope; raw temperature MSE',
    optimizer='AdamW lr0.005, eps1e-8, weight_decay0.01 except biases; grad_norm1; '
              'linear schedule, warmup50; microbatch32, accumulation2, effective64',
    budget='50 epochs except hIL6 30; evaluate every200 optimizer updates and final; patience20 evaluations',
    selection='validation accuracy max for classification; validation RMSE min for thermo; earlier wins ties',
    probabilities='binding sigmoid; polyreactivity softmax[:,1]; Paratope author sigmoid(logit1) '
                  'primary plus softmax[:,1] secondary, both saved',
    scope='original released splits; local architecture/readout/inference/seed adaptation, not exact paper reproduction',
    test_used_for_head_selection=False, final_test_used_for_checkpoint_comparison=True)


def checkpoint(step):
    batch = '20261112' if step == 182000 else '20261111'
    return ROOT / f'output/v12_checkpoint_transfer_{batch}/train/checkpoint-{step}'


def sync_documents(run, message):
    owner = ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md'
    stamp = now()
    pattern = r'<!-- ' + MARKER + r' -->[\s\S]*?<!-- /' + MARKER + r' -->'
    short = (f'<!-- {MARKER} -->\n{stamp} {message} '
             f'[NbBench四checkpoint评测]({owner}#{MARKER})。\n<!-- /{MARKER} -->')
    for path in (ROOT / 'PROJECT_PROCESS.md', ROOT / 'downstream/benchmark/PROGRESS.md'):
        text = path.read_text()
        text = re.sub(pattern, lambda _: short, text, count=1) if re.search(pattern, text) else short + '\n\n' + text
        if path.name == 'PROJECT_PROCESS.md':
            text = re.sub(r'Last updated \(UTC\): [^\n]+', 'Last updated (UTC): ' + stamp, text, count=1)
        path.write_text(text)
    block = (f'<!-- {MARKER} -->\n<a id="{MARKER}"></a>\n'
        '## 2026-11-14：V12四checkpoint纳米抗体四类任务\n\n'
        f'当前：{stamp} {message}\n\n'
        '用户授权直接测试纳米抗体；固定82688/109000/110000/182000全部权重，四类六端点，每端点三个seed。'
        '沿用原始18份CSV和官方预存Paratope抗原表征；其他抗原由本地ESM2-650M完整序列编码，无截断。'
        'V12专用加载器、CPU/CUDA真实架构和纳米抗体逐残基坐标门禁先行；骨干冻结、隐藏关系、不加噪。'
        '任务头/损失按作者VHHBERT实现，batch64、LR0.005、warmup50、线性衰减，50epoch（hIL6 30）；'
        '每200更新及最后一步验证，分类按valid accuracy、回归按valid RMSE选模，test不选头。'
        'seed1234来自作者脚本，1235/1236为预先固定的本地补充seed。\n\n'
        '本地适配差异：V12没有CLS，用真实观测残基末层均值；残基任务精确对齐原序列；'
        '冻结推理BF16、任务头FP32。Paratope同时保留作者sigmoid(logit1)与标准softmax正类分数，'
        '二者分别报告，不能混用。完整参数/哈希与限制由计划和任务手册维护。'
        '本轮沿用已验收的本机A100执行方式；既往云CreateCustomTask权限拒绝，本轮不重复提交。\n\n'
        f'[计划]({run / "plan.json"}) · [状态]({run / "status.json"}) · '
        f'[报告]({run / "README.md"}) · [对照]({run / "comparison.csv"}) · '
        f'[日志]({run / "entrypoint.log"})\n<!-- /{MARKER} -->')
    text = owner.read_text()
    owner.write_text(re.sub(pattern, lambda _: block, text, count=1) if re.search(pattern, text) else block + '\n\n' + text)


def frame(task, split):
    import pandas as pd
    data = pd.read_csv(DATA / task / f'{split}.csv', dtype={'paratope': str}).fillna('')
    if task == 'Paratope':
        seq = data.seq_nanobody.astype(str).tolist()
        antigens = data.seq_antigen.astype(str).tolist()
        targets = [[int(c) for c in value] for value in data.paratope.astype(str)]
        if any(len(s) != len(y) or set(y) - {0, 1} for s, y in zip(seq, targets)):
            raise ValueError('Invalid residue labels')
    else:
        seq = data['VHH_sequence' if task in ('SARS-CoV-2', 'hIL6') else 'seq'].astype(str).tolist()
        antigens = data.Ag_sequence.astype(str).tolist() if 'Ag_sequence' in data else [''] * len(data)
        targets = data.label.to_numpy().astype(float if task.startswith('thermo') else int)
    if any(not s or len(s) > 167 or set(s) - set('ACDEFGHIKLMNPQRSTVWY') for s in seq):
        raise ValueError('Invalid or over-capacity nanobody sequence')
    return dict(sequences=seq, antigens=antigens, targets=targets)


def verify_plan(run):
    plan = read(run / 'plan.json')
    if plan['protocol'] != PROTOCOL or plan['steps'] != list(STEPS):
        raise ValueError('Evaluation protocol changed')
    for field in ('code_sha256', 'data_sha256', 'asset_sha256'):
        for name, expected in plan[field].items():
            if sha(name) != expected:
                raise ValueError('Frozen asset changed: ' + name)
    return plan


def prepare(run):
    if run.exists():
        raise FileExistsError('Use a fresh run directory')
    run.mkdir(parents=True)
    sync_documents(run, '开始构建原始六端点、三seed独立计划，核对完整权重和数据；性能测试待门禁通过后执行。')
    inventory = read(ROOT / 'downstream/benchmark/outputs/nbbench_selected_20261106/integration/audit/inventory.json')['files']
    data_sha = {}
    for task in TASKS:
        for split in SPLITS:
            path = DATA / task / f'{split}.csv'
            if sha(path) != inventory[str(path)]:
                raise ValueError('Original NbBench data changed')
            frame(task, split)
            data_sha[str(path)] = inventory[str(path)]
    code = {str(DRIVER): sha(DRIVER)}
    for path in (ROOT / 'downstream/v12_airgen_eval.py',
        ROOT / 'scripts/downstream/run_v12_nbbench.sh',
        ROOT / 'scripts/downstream/verify_v12_nbbench.py',
        OFFICIAL / 'model/vhhbert/modeling_vhhbert.py', OFFICIAL / 'model/modeling_utils.py',
        OFFICIAL / 'scripts/opensource/vhhbert/all_tasks_head_only_hf.sh',
        *[OFFICIAL / 'downstream' / f'train_{task}_hug.py' for task in ('interaction', 'paratope', 'thermo', 'polyreaction')]):
        code[str(path)] = sha(path)
    identities = {}
    for step in STEPS:
        source = checkpoint(step)
        receipt = read(source / 'checkpoint_receipt.json')
        if receipt['status'] != 'complete' or receipt['step'] != step or receipt['world_size'] != 8 or len(set(receipt['rank_parameter_sha256'])) != 1:
            raise ValueError('Incomplete checkpoint')
        for name, expected in receipt['files'].items():
            if sha(source / name) != expected:
                raise ValueError('Checkpoint asset changed: ' + str(source / name))
        audit = audit_training_source(source)
        code.update({name: item['sha256'] for name, item in audit['files'].items()})
        identities[str(step)] = dict(path=str(source), model_sha256=receipt['files']['model.safetensors'], receipt_sha256=sha(source / 'checkpoint_receipt.json'))
    assets = {str(DATA / 'Paratope/antigen_embeddings.pt'): sha(DATA / 'Paratope/antigen_embeddings.pt')}
    for name in ('config.json', 'model.safetensors', 'vocab.txt', 'tokenizer_config.json', 'special_tokens_map.json'):
        assets[str(ESM / name)] = sha(ESM / name)
    plan = dict(schema='v12.nbbench.run.v1', frozen_utc=now(), steps=list(STEPS), protocol=PROTOCOL,
        checkpoints=identities, code_sha256=code, data_sha256=data_sha, asset_sha256=assets,
        execution='single local A100, subprocess per antigen/features/task, sequential; fail stops queue')
    write(run / 'plan.json', plan)
    (run / 'README.md').write_text('# V12 NbBench四checkpoint评测\n\n已冻结六端点、三seed协议。正在执行，未完成不计成功。\n')
    status(run, 'prepared')
    sync_documents(run, '四份权重、18份CSV、官方抗原表征与本地ESM2已核验SHA，六端点三seed协议冻结，等待真实模型门禁。')


def residue_features(backbone, sequences):
    import numpy as np
    import torch
    from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
    records = [BioSeqRecord([BioSeqChain(seq, 'nanobody_vhh')], 'antibody', 'nbbench_v12') for seq in sequences]
    batch = backbone.collator(records)
    mask = batch['residue_mask'] & batch['attention_mask']
    tok = backbone.tokenizer
    for i, seq in enumerate(sequences):
        positions = mask[i].nonzero().flatten()
        if len(positions) != len(seq) or not batch['role_ids'][i, positions].eq(3).all():
            raise ValueError('Nanobody residue map differs from original sequence')
        expected = torch.tensor(tok.encode_residues(seq), dtype=torch.long)
        if not torch.equal(batch['input_ids'][i, positions], expected):
            raise ValueError('Nanobody residues changed or reordered')
    batch = {k: v.to(backbone.device) if torch.is_tensor(v) else v for k, v in batch.items()}
    hidden, _ = backbone._final_hidden(batch)
    mask = mask.to(hidden.device)
    return [hidden[i, mask[i]].float().cpu().numpy() for i in range(len(sequences))]


def feature_worker(run, step):
    import numpy as np
    import torch
    plan = verify_plan(run)
    out = run / f'step{step}'
    out.mkdir(exist_ok=True)
    for device in ('cpu', 'cuda'):
        gate = check(checkpoint(step), device)
        if gate['status'] != 'passed':
            raise ValueError('V12 architecture check failed')
        write(out / f'{device}_adapter_checks.json', gate)
    model, identity = load(checkpoint(step))
    backbone = V12Backbone(model, identity, batch_size=32)
    sequences, paratope_seqs = set(), set()
    for task in TASKS:
        for split in SPLITS:
            seq = frame(task, split)['sequences']
            sequences.update(seq)
            if task == 'Paratope':
                paratope_seqs.update(seq)
    ordered = sorted(sequences)
    # Real-model qualification includes singleton/batched parity, source residue
    # order, and distinct relation labels (checked by the dedicated adapter).
    sample = sorted(paratope_seqs)[:2]
    together = residue_features(backbone, sample)
    single = residue_features(backbone, sample[:1])[0]
    if not np.allclose(single, together[0], atol=0.04, rtol=0.02):
        raise ValueError('Frozen features depend unexpectedly on batch padding')
    write(out / 'nanobody_input_checks.json', dict(status='passed', step=step,
        model_sha256=identity['model_sha256'], no_truncation=True, exact_residue_order=True,
        singleton_batch_agree=True, labels_never_given_to_backbone=True))
    vectors = np.lib.format.open_memmap(out / 'vectors.partial.npy', mode='w+', dtype='float32', shape=(len(ordered), 1280))
    residues = {}
    start_time = time.monotonic()
    for start in range(0, len(ordered), 32):
        group = ordered[start:start+32]
        features = residue_features(backbone, group)
        for j, (seq, values) in enumerate(zip(group, features)):
            if values.shape != (len(seq), 1280) or not np.isfinite(values).all():
                raise ValueError('Invalid sequence features')
            vectors[start+j] = values.mean(0)
            if seq in paratope_seqs:
                residues[seq] = values
        if start % 2048 == 0:
            vectors.flush()
            write(out / 'feature_progress.json', dict(utc=now(), rows_done=min(start+32, len(ordered)), total=len(ordered), rows_per_second=(start+32)/(time.monotonic()-start_time)))
            print(now(), 'FEATURES', step, start+32, '/', len(ordered), flush=True)
    vectors.flush()
    del vectors
    (out / 'vectors.partial.npy').replace(out / 'vectors.npy')
    write(out / 'sequences.json', ordered)
    packed = sorted(residues)
    offsets = np.cumsum([0] + [len(seq) for seq in packed])
    np.savez(out / 'residue_features.npz', values=np.concatenate([residues[seq] for seq in packed]), offsets=offsets)
    write(out / 'residue_sequences.json', packed)
    write(out / 'features.json', dict(status='complete', step=step, model_sha256=identity['model_sha256'],
        plan_sha256=sha(run / 'plan.json'), unique_sequences=len(ordered), unique_residue_sequences=len(packed),
        files_sha256={name: sha(out / name) for name in ('vectors.npy', 'sequences.json', 'residue_features.npz', 'residue_sequences.json', 'cpu_adapter_checks.json', 'cuda_adapter_checks.json', 'nanobody_input_checks.json')}))
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('Backbone was unfrozen')


def antigen_worker(run):
    import numpy as np
    import torch
    from transformers import AutoTokenizer, EsmModel
    verify_plan(run)
    out = run / 'antigens'
    out.mkdir(exist_ok=True)
    path = DATA / 'Paratope/antigen_embeddings.pt'
    try:
        original = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    except RuntimeError:
        original = torch.load(path, map_location='cpu', weights_only=True)
    sequences = sorted({s for split in SPLITS for s in frame('Paratope', split)['antigens']})
    means = []
    for seq in sequences:
        tensor = original[seq]
        if tensor.ndim != 3 or tensor.shape[0] != 1 or tensor.shape[-1] != 1280 or not torch.isfinite(tensor).all():
            raise ValueError('Invalid author antigen tensor')
        means.append(tensor.squeeze(0).mean(0).numpy())
    np.save(out / 'paratope.npy', np.stack(means))
    write(out / 'paratope_sequences.json', sequences)
    del original
    model = EsmModel.from_pretrained(ESM, local_files_only=True).cuda().eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(ESM, local_files_only=True)
    sequences = sorted({s for task in ('SARS-CoV-2', 'hIL6') for split in SPLITS for s in frame(task, split)['antigens']})
    means = []
    for i, seq in enumerate(sequences):
        batch = tokenizer(seq, return_tensors='pt', truncation=False)
        if int(batch['attention_mask'].sum()) != len(seq)+2:
            raise ValueError('Antigen tokenizer changed sequence length')
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            values = model(**{k: v.cuda() for k, v in batch.items()}).last_hidden_state
        value = values[0].float().mean(0).cpu().numpy()
        if value.shape != (1280,) or not np.isfinite(value).all():
            raise ValueError('Invalid ESM antigen feature')
        means.append(value)
        print(now(), 'ANTIGEN', i+1, '/', len(sequences), 'length', len(seq), flush=True)
    np.save(out / 'binding.npy', np.stack(means))
    write(out / 'binding_sequences.json', sequences)
    names = ('paratope.npy', 'paratope_sequences.json', 'binding.npy', 'binding_sequences.json')
    write(out / 'COMPLETE.json', dict(status='complete', plan_sha256=sha(run / 'plan.json'), files_sha256={name: sha(out / name) for name in names}))


@lru_cache(maxsize=None)
def author_class(name, path):
    """Reuse the exact author class without importing unrelated old HF models."""
    import torch
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name]
    if len(nodes) != 1:
        raise ValueError('Ambiguous author implementation')
    space = dict(torch=torch, nn=torch.nn, F=torch.nn.functional)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), space)
    return space[name]


def make_head(task):
    import torch
    nn = torch.nn
    if task == 'Paratope':
        block = author_class('ResidualBlock', OFFICIAL / 'model/vhhbert/modeling_vhhbert.py')
        model = nn.Sequential(block(2560), block(2560), block(2560), nn.Linear(2560, 2))
    else:
        model = nn.Linear(2560 if task in ('SARS-CoV-2', 'hIL6') else 1280,
                          1 if task != 'polyreaction' else 2)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0, std=0.02)
            nn.init.zeros_(module.bias)
    return model


def probabilities(task, logits):
    import numpy as np
    from scipy.special import expit, softmax
    if task.startswith('thermo'):
        return np.asarray(logits).reshape(-1)
    if task in ('SARS-CoV-2', 'hIL6'):
        return expit(np.asarray(logits).reshape(-1))
    if task == 'Paratope':
        return expit(logits[:, 1])
    return softmax(logits, axis=-1)[:, 1]


def metrics(task, y, logits):
    import numpy as np
    from scipy.special import softmax
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, mean_squared_error
    pred = probabilities(task, logits)
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite model prediction')
    if task.startswith('thermo'):
        return dict(spearman=float(spearmanr(y, pred).statistic), rmse=float(np.sqrt(mean_squared_error(y, pred))))
    labels = (pred >= 0.5).astype(int) if task in ('SARS-CoV-2', 'hIL6') else logits.argmax(-1)
    result = dict(auroc=float(roc_auc_score(y, pred)), auprc=float(average_precision_score(y, pred)), accuracy=float(accuracy_score(y, labels)))
    if task == 'Paratope':
        result['softmax_auroc'] = float(roc_auc_score(y, softmax(logits, axis=-1)[:, 1]))
        result['softmax_auprc'] = float(average_precision_score(y, softmax(logits, axis=-1)[:, 1]))
    return result


class Features:
    def __init__(self, run, step, task):
        import numpy as np
        import torch
        self.task = task
        out = run / f'step{step}'
        receipt = read(out / 'features.json')
        if (receipt['status'] != 'complete' or receipt['plan_sha256'] != sha(run / 'plan.json')
                or receipt['step'] != step or receipt['model_sha256'] != read(run / 'plan.json')['checkpoints'][str(step)]['model_sha256']):
            raise ValueError('Feature checkpoint identity mismatch')
        for name, expected in receipt['files_sha256'].items():
            if sha(out / name) != expected:
                raise ValueError('Frozen feature cache changed')
        ag_receipt = read(run / 'antigens/COMPLETE.json')
        if ag_receipt['plan_sha256'] != sha(run / 'plan.json'):
            raise ValueError('Antigen features belong to another run')
        for name, expected in ag_receipt['files_sha256'].items():
            if sha(run / 'antigens' / name) != expected:
                raise ValueError('Frozen antigen cache changed')
        self.lookup = {s: i for i, s in enumerate(read(out / 'sequences.json'))}
        self.vectors = torch.from_numpy(np.load(out / 'vectors.npy')).cuda()
        self.data = {split: frame(task, split) for split in SPLITS}
        self.seq_ids = {split: torch.tensor([self.lookup[s] for s in d['sequences']], device='cuda') for split, d in self.data.items()}
        if task == 'Paratope':
            z = np.load(out / 'residue_features.npz')
            keys = read(out / 'residue_sequences.json')
            values, offsets = z['values'], z['offsets']
            self.residues = {s: torch.from_numpy(values[offsets[i]:offsets[i+1]].copy()).cuda() for i, s in enumerate(keys)}
            z.close()
        if task in ('Paratope', 'SARS-CoV-2', 'hIL6'):
            kind = 'paratope' if task == 'Paratope' else 'binding'
            lookup = {s: i for i, s in enumerate(read(run / 'antigens' / f'{kind}_sequences.json'))}
            self.ag = torch.from_numpy(np.load(run / 'antigens' / f'{kind}.npy')).cuda()
            self.ag_ids = {split: torch.tensor([lookup[s] for s in d['antigens']], device='cuda') for split, d in self.data.items()}
        self.targets = {} if task == 'Paratope' else {split: torch.tensor(d['targets'], device='cuda', dtype=torch.float32 if task.startswith('thermo') else torch.long) for split, d in self.data.items()}

    def batch(self, split, indices):
        import torch
        if self.task == 'Paratope':
            data = self.data[split]
            seq = [data['sequences'][i] for i in indices]
            maximum = max(map(len, seq))
            x = torch.zeros((len(indices), maximum, 2560), device='cuda')
            y = torch.full((len(indices), maximum), -100, device='cuda', dtype=torch.long)
            for j, (index, sequence) in enumerate(zip(indices, seq)):
                n = len(sequence)
                x[j, :n, :1280] = self.residues[sequence]
                x[j, :n, 1280:] = self.ag[self.ag_ids[split][index]]
                y[j, :n] = torch.tensor(data['targets'][index], device='cuda')
            return x, y
        idx = torch.as_tensor(indices, device='cuda')
        x = self.vectors[self.seq_ids[split][idx]]
        if self.task in ('SARS-CoV-2', 'hIL6'):
            x = torch.cat((x, self.ag[self.ag_ids[split][idx]]), dim=-1)
        return x, self.targets[split][idx]


def loss_value(task, logits, y):
    import torch
    if task.startswith('thermo'):
        return torch.nn.functional.mse_loss(logits.flatten(), y)
    if task in ('SARS-CoV-2', 'hIL6'):
        cls = author_class('FocalLoss', OFFICIAL / 'model/modeling_utils.py')
        return cls(gamma=2, alpha=0.25)(logits.flatten(), y.float())
    return torch.nn.functional.cross_entropy(logits.reshape(-1, 2), y.flatten(), ignore_index=-100)


def predict(head, features, split):
    import numpy as np
    import torch
    head.eval()
    predictions, targets, row_ids, positions = [], [], [], []
    size = len(features.data[split]['sequences'])
    with torch.inference_mode():
        for start in range(0, size, 32 if features.task == 'Paratope' else 2048):
            ids = list(range(start, min(size, start+(32 if features.task == 'Paratope' else 2048))))
            x, y = features.batch(split, ids)
            logits = head(x)
            if features.task == 'Paratope':
                mask = y.ne(-100)
                where = mask.nonzero()
                predictions.append(logits[mask].cpu().numpy())
                targets.append(y[mask].cpu().numpy())
                row_ids.extend(start+where[:, 0].cpu().numpy())
                positions.extend(where[:, 1].cpu().numpy())
            else:
                predictions.append(logits.cpu().numpy())
                targets.append(y.cpu().numpy())
                row_ids.extend(ids)
    return dict(logits=np.concatenate(predictions), y=np.concatenate(targets), row_id=np.asarray(row_ids), position=np.asarray(positions))


def task_worker(run, step, task, *, resume_seeds=False):
    import numpy as np
    import torch
    verify_plan(run)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = run / f'step{step}' / task
    out.mkdir(exist_ok=True)
    features = Features(run, step, task)
    n = len(features.data['train']['sequences'])
    for seed in SEEDS:
        target = out / f'seed{seed}'
        target.mkdir(exist_ok=True)
        if (target / 'metrics.json').exists():
            if resume_seeds:
                previous = read(target / 'metrics.json')
                if (previous['status'] == 'complete' and previous['step'] == step
                        and previous['task'] == task and previous['seed'] == seed
                        and previous['plan_sha256'] == sha(run / 'plan.json')
                        and previous['model_sha256'] == read(run / 'plan.json')['checkpoints'][str(step)]['model_sha256']
                        and all(sha(target / name) == digest for name, digest in previous['files_sha256'].items())):
                    continue
            raise ValueError('Inspect existing task attempt before restarting')
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        head = make_head(task).cuda()
        groups = [dict(params=[p for name, p in head.named_parameters() if name.endswith('weight')], weight_decay=.01),
                  dict(params=[p for name, p in head.named_parameters() if name.endswith('bias')], weight_decay=0.)]
        optimizer = torch.optim.AdamW(groups, lr=.005, eps=1e-8)
        epochs = 30 if task == 'hIL6' else 50
        total = math.ceil(n/64)*epochs
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: s/50 if s < 50 else max(0., (total-s)/max(1, total-50)))
        update, best, bad, best_state, history, best_update = 0, None, 0, None, [], None
        start_time = time.monotonic()
        for epoch in range(epochs):
            order = np.random.permutation(n)
            for start in range(0, n, 64):
                head.train()
                optimizer.zero_grad(set_to_none=True)
                ids = order[start:start+64].tolist()
                for micro in range(0, len(ids), 32):
                    x, y = features.batch('train', ids[micro:micro+32])
                    loss = loss_value(task, head(x), y)
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite task-head loss')
                    (loss * (len(ids[micro:micro+32])/len(ids))).backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                update += 1
                if update % 200 == 0 or update == total:
                    prediction = predict(head, features, 'val')
                    score = metrics(task, prediction['y'], prediction['logits'])
                    value = -score['rmse'] if task.startswith('thermo') else score['accuracy']
                    if best is None or value > best:
                        best, bad, best_update = value, 0, update
                        best_state = {name: p.detach().cpu().clone() for name, p in head.state_dict().items()}
                        torch.save(best_state, target / 'best_head.pt')
                        np.savez(target / 'validation_predictions.npz', **prediction)
                    else:
                        bad += 1
                    history.append(dict(update=update, epoch=epoch+1, validation=score, selected=update == best_update, elapsed_s=time.monotonic()-start_time))
                    write(target / 'train_history.json', history)
                    write(run / 'heartbeat.json', dict(utc=now(), status='running', step=step, task=task, seed=seed, update=update, total=total))
                    print(now(), 'HEAD', step, task, seed, update, '/', total, 'val', score, flush=True)
                    if bad >= 20:
                        break
            if bad >= 20:
                break
        if best_state is None:
            raise ValueError('No validation-selected head')
        head.load_state_dict(best_state)
        # Test is evaluated only after the final validation-only selection.
        prediction = predict(head, features, 'test')
        np.savez(target / 'test_predictions.npz', **prediction)
        result = dict(status='complete', step=step, task=task, seed=seed, best_update=best_update,
            model_sha256=read(run / 'plan.json')['checkpoints'][str(step)]['model_sha256'],
            plan_sha256=sha(run / 'plan.json'), test=metrics(task, prediction['y'], prediction['logits']),
            test_rows=len(features.data['test']['sequences']), scored_positions=len(prediction['y']),
            validation_selection='min_RMSE' if task.startswith('thermo') else 'max_accuracy',
            test_used_for_head_selection=False,
            files_sha256={name: sha(target / name) for name in ('best_head.pt', 'validation_predictions.npz', 'test_predictions.npz', 'train_history.json')})
        write(target / 'metrics.json', result)
        print(now(), 'TEST', step, task, seed, result['test'], flush=True)
    summaries = [read(out / f'seed{seed}/metrics.json')['test'] for seed in SEEDS]
    write(out / 'metrics.json', dict(status='complete', step=step, task=task, seeds=list(SEEDS),
        mean={key: float(np.mean([x[key] for x in summaries])) for key in summaries[0]},
        std={key: float(np.std([x[key] for x in summaries], ddof=0)) for key in summaries[0]}))


def status(run, phase, **extra):
    counts = Counter()
    tasks = {}
    for step in STEPS:
        tasks[str(step)] = {}
        for task in TASKS:
            path = run / f'step{step}' / task / 'VERIFIED.json'
            state = 'verified' if path.exists() else 'pending'
            counts[state] += 1
            tasks[str(step)][task] = state
    write(run / 'status.json', dict(status=phase, updated_utc=now(), pid=os.getpid(), counts=dict(counts), tasks=tasks, **extra))


def child(run, *arguments):
    logname = '_'.join(map(str, arguments)).replace('--', '') + '.log'
    log = run / 'logs' / logname
    log.parent.mkdir(exist_ok=True)
    with log.open('a') as stream:
        proc = subprocess.Popen([sys.executable, '-B', '-u', str(DRIVER), '--run', str(run), *map(str, arguments)], stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
        while True:
            write(run / 'process.json', dict(utc=now(), child_pid=proc.pid, arguments=arguments, log=str(log)))
            try:
                code = proc.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                pass
    if code:
        raise RuntimeError(f'Worker exited {code}: {log}')


def sequential(run):
    verify_plan(run)
    from scripts.downstream.verify_v12_nbbench import verify_task, final_report
    with (run / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if not (run / 'antigens/COMPLETE.json').exists():
                status(run, 'antigens')
                child(run, '--antigens')
            for step in STEPS:
                if not (run / f'step{step}/features.json').exists():
                    status(run, 'features', active_step=step)
                    child(run, '--features', step)
                for task in TASKS:
                    if not (run / f'step{step}' / task / 'metrics.json').exists():
                        status(run, 'running', active_step=step, active_task=task)
                        child(run, '--task', task, '--step', step)
                    verify_task(run, step, task)
                    status(run, 'running', active_step=step, last_completed_task=task)
                    print(now(), 'VERIFIED', step, task, flush=True)
                sync_documents(run, f'{step}步六端点均完成三seed测试并独立验收；继续剩余checkpoint。')
            final_report(run)
            status(run, 'complete')
            sync_documents(run, '四份checkpoint、四类六端点、三个seed全部完成；24/24端点、72/72种子已独立重评分并核验选模与原始行/残基对齐。')
        except BaseException:
            status(run, 'failed', traceback=traceback.format_exc())
            sync_documents(run, 'NbBench执行或独立验收失败，队列停止，错误与已完成结果保留，待定位后继续。')
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--antigens', action='store_true')
    parser.add_argument('--features', type=int, choices=STEPS)
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--step', type=int, choices=STEPS)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if not args.run.is_absolute():
        parser.error('Use an absolute run path')
    if args.prepare:
        prepare(args.run)
    elif args.antigens:
        antigen_worker(args.run)
    elif args.features:
        feature_worker(args.run, args.features)
    elif args.task:
        if args.step is None:
            parser.error('--task requires --step')
        task_worker(args.run, args.step, args.task)
    elif args.verify:
        from scripts.downstream.verify_v12_nbbench import final_report
        final_report(args.run)
    else:
        sequential(args.run)


if __name__ == '__main__':
    main()
