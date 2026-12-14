"""Publish verified paper-task curves without changing other result sections.

Activate pllm/protenix_abtcr; python -B SCRIPT --run ABS. Saves PNG/PDF figures,
curve CSVs, and updates only the T2/T3 anchors under the existing results lock.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from downstream.benchmark.tcr_paper.protocols import SHOTS, sha, write_json

NAMES = {'tcrvalid': 'TCR-VALID', 'sceptr': 'SCEPTR', 'tcrdist': 'TCRdist',
         'levenshtein': 'CDR3-Levenshtein', 'bert287000': 'Ours BERT287000',
         'diffusion_cdr57500': 'Ours Diffusion/CDR57500'}


def link(title, path):
    return f'[{title}]({path})'


def clustering(run, checks, out):
    official_path = ROOT / 'downstream/benchmark/baselines/TCR-VALID/comparitor_tooling/master_score.csv'
    paper = pd.read_csv(official_path)
    paper = paper[(paper.minsize == 3) & (paper.chain == 'TRB') &
                  paper.label_reference.isin(('tcrvalid', 'gliph')) & paper.spike_x.between(0, 5)].copy()
    paper = paper.rename(columns={'label_reference': 'reference', 'eps': 'epsilon',
                         'c-CSI': 'csi_mean', 'c-precision': 'precision_mean'})
    paper['series'] = paper.method.astype(str) + ' [A]'
    columns = ['series', 'reference', 'spike_x', 'epsilon', 'precision_mean', 'csi_mean']
    curves = [paper[columns]]
    methods = []
    for folder in sorted((run / 'results').glob('*/tcrvalid')):
        name = folder.parent.name
        if name + '_tcrvalid' not in checks:
            continue
        if sha(folder / 'manifest.json') != checks[name + '_tcrvalid']['manifest_sha256']:
            raise ValueError('Clustering results changed after verification')
        table = pd.read_csv(folder / 'curve_summary.csv')
        table = table[table.minsize == 3].copy()
        table['series'] = NAMES.get(name, name) + (' [R]' if name == 'tcrvalid' else ' [L]')
        curves.append(table[columns])
        methods.append((name, folder))
    frame = pd.concat(curves, ignore_index=True)
    colors = dict(zip(sorted(frame.series.unique()), plt.cm.tab20.colors))
    xmax = max(10, np.ceil(frame.csi_mean.max() / 10) * 10)
    frame.to_csv(out / 'tcrvalid_curves.csv', index=False)
    zero = frame[frame.spike_x == 0][['series', 'reference', 'epsilon', 'precision_mean', 'csi_mean']]
    changes = frame.merge(zero, on=['series', 'reference', 'epsilon'], suffixes=('', '_zero'))
    changes['delta_precision_pp'] = changes.precision_mean - changes.precision_mean_zero
    changes['delta_CSI_pp'] = changes.csi_mean - changes.csi_mean_zero
    changes.to_csv(out / 'tcrvalid_noise_deltas_all_radii.csv', index=False)
    for name, spikes in [('tcrvalid_main', (0, 2, 4)), ('tcrvalid_all_noise', tuple(range(6)))]:
        fig, axes = plt.subplots(2, len(spikes), figsize=(4 * len(spikes), 7), squeeze=False, sharex=True, sharey=True)
        for i, ref in enumerate(('tcrvalid', 'gliph')):
            for j, spike in enumerate(spikes):
                ax = axes[i, j]
                selected = frame[(frame.reference == ref) & (frame.spike_x == spike)]
                for series, rows in selected.groupby('series', sort=True):
                    rows = rows.sort_values('epsilon')
                    ax.plot(rows.csi_mean, rows.precision_mean, '.-', markersize=3, linewidth=1.2,
                            color=colors[series], label=series)
                ax.set(title=f'{ref} reference, {spike}x irrelevant TCRs', xlabel='c-CSI (%)', xlim=(0, xmax), ylim=(0, 101))
                if j == 0:
                    ax.set_ylabel('c-precision (%)')
                ax.grid(alpha=.2)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8)
        fig.tight_layout(rect=(0, .12, 1, 1))
        for extension in ('png', 'pdf'):
            fig.savefig(out / f'{name}.{extension}', dpi=170)
        plt.close(fig)
    text = '\n\n'.join([
        '冻结 embedding，按作者两套参考集、102个split、>90%纯度成功簇评分；主图最小簇大小3，补充保留大小2。TCR-VALID参考3012条、GLIPH参考3262条；原始1–5×噪声每档10份。',
        link('precision–CSI主图：0/2/4×', out / 'tcrvalid_main.png') + ' · ' +
        link('完整0–5×图', out / 'tcrvalid_all_noise.pdf') + ' · ' +
        link('完整曲线CSV', out / 'tcrvalid_curves.csv') + ' · ' +
        link('各固定半径相对0×的性能变化', out / 'tcrvalid_noise_deltas_all_radii.csv'),
        '来源：[A]作者发布曲线；[R]官方模型/本轮CPU重跑；[L]Ours适配。曲线保留全部半径，不按测试标签选择单一最优点。作者TCR-VALID使用原始16维z-mean/Manhattan；Ours使用CDR2β+CDR3β、末层观测残基均值/原始Euclidean，半径由无标签参考集邻居距离一次确定，加入噪声后固定。',
    ])
    calibration = checks.get('tcrvalid_full_author_calibration', {})
    if calibration:
        text += '\n\n' + (f'完整校准4080个操作点：CSI最大差{calibration["CSI_max_delta_pp"]:.6g}百分点；'
            f'precision有{calibration["discrepant_metrics_above_1e6"]}处超过1e-6百分点的差异，最大{calibration["maximum_absolute_percentage_point_delta"]:.6f}，'
            f'主协议最小簇3最大差{calibration["primary_minsize3_max_delta_pp"]:.6f}。'
            '因此保留[A]/[R]两条来源，不宣称全量逐点完全复现。' +
            link('校准回执', run / 'results/tcrvalid/tcrvalid/full_calibration.json'))
    text += '\n\n' + '| 本轮完成方法 | 证据 |\n|---|---|\n'
    for name, folder in methods:
        text += f'| {NAMES.get(name, name)} | {link("102 splits与完整曲线", folder / "manifest.json")} |\n'
    missing = [NAMES[m] for m in ('bert287000', 'diffusion_cdr57500') if m not in [n for n, _ in methods]]
    if missing:
        text += '\n待完成：' + '、'.join(missing) + '。'
    return text


def fewshot(run, checks, out):
    rows, curves = [], []
    for folder in sorted((run / 'results').glob('*/sceptr')):
        name = folder.parent.name
        check = checks.get(name + '_sceptr')
        if not check:
            continue
        if sha(folder / 'metrics.json') != check['metrics_sha256']:
            raise ValueError('Few-shot results changed after verification')
        meta = json.loads((folder / 'metrics.json').read_text())
        values = [meta['auroc_by_shot'][str(k)] for k in SHOTS]
        source = '[L]' if name.startswith(('bert', 'diffusion')) else '[R]'
        label = NAMES.get(name, name) + ' ' + source
        rows.append('| ' + link(label, folder / 'metrics.json') + ' | ' + ' | '.join(f'{x:.6f}' for x in values) + ' |')
        curves.extend({'method': label, 'shot': k, 'macro_auroc': v} for k, v in zip(SHOTS, values))
    frame = pd.DataFrame(curves)
    frame.to_csv(out / 'sceptr_shot_curves.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    if len(frame):
        for name, group in frame.groupby('method'):
            ax.plot(group.shot, group.macro_auroc, 'o-', label=name)
    ax.set(xscale='log', xlabel='Support TCRs per target', ylabel='Six-target macro AUROC',
           title='SCEPTR author episodes: frozen representations')
    ax.set_xticks(SHOTS, labels=list(map(str, SHOTS)))
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(out / f'sceptr_fewshot.{extension}', dpi=180)
    plt.close(fig)
    text = ('论文历史VDJdb release经作者筛选得到7168条记录、864个pMHC；固定六目标，1-shot穷举，其余每目标100次，所有方法共用6950个episode。冻结表征/原生距离、最近support评分、按目标平均后macro。\n\n'
            '| 本轮方法 | k=1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 |\n'
            '|---|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows))
    text += '\n\n' + link('shot曲线', out / 'sceptr_fewshot.png') + ' · ' + link('曲线CSV', out / 'sceptr_shot_curves.csv')
    text += ('\n\nSCEPTR v1.1.0和Ours均输入六个CDR区域；SCEPTR从V推导CDR1/2，Ours使用相同区域并按训练格式补框架、只池化真实观测残基。PLM距离为原始Euclidean。CDR3-Levenshtein和TCRdist保留各自原生输入；不同方法输入范围仍需结合协议阅读。'
             '\n\n**数据边界：** 作者仅排除support行，数据保留236条重复完整V/CDR3αβ受体；1972/6950个episode有相同受体跨support/query，最大43个query行。此处保留原论文规则，不声称克隆隔离或预训练完全未见。' + link('数据与重复审计', run / 'data/sceptr/manifest.json'))
    text += ('\n\n#### 论文参考值 [P]，k=200\n\n'
             '| 模型 | 六目标macro AUROC |\n|---|---|\n'
             '| CDR3-Levenshtein | 0.736833 |\n| ESM2-T6-8M | 0.716667 |\n'
             '| ProtBERT | 0.705333 |\n| SCEPTR | 0.798167 |\n| TCR-BERT | 0.734667 |\n| TCRdist | 0.783167 |\n\n'
             '[P]沿用arXiv v2 Table SI三位小数印刷值，不能代替本轮共享episode实跑；其余论文PLM仍为[P]。' +
             link('逐目标校准与完整性验证', run / 'verification.json'))
    return text


def publish(run):
    verification = json.loads((run / 'verification.json').read_text())
    if verification['status'] != 'passed':
        raise ValueError('Verification must pass before publication')
    out = run / 'published'
    out.mkdir(exist_ok=True)
    t2 = clustering(run, verification['checks'], out)
    t3 = fewshot(run, verification['checks'], out)
    process = link('数据、协议与执行过程', ROOT / 'downstream/benchmark/EVALUATION_PROCESS.md#tcr-paper-execution-20261029')
    lock_path = ROOT / 'output/downstream_generation/v5_native_best_20261008/results_update.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    changed = []
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for filename in ('RESULTS.md', 'RESULTS_SUMMARY.md'):
            path = ROOT / 'downstream/benchmark' / filename
            original = path.read_text()
            start = original.index('<a id="tcr-clustering"></a>')
            end = original.index('<a id="tcr-generation"></a>', start) if filename == 'RESULTS.md' else original.index('### T4 Generation', start)
            prefix, suffix = original[:start], original[end:]
            section = ('<a id="tcr-clustering"></a>\n\n### ' + ('§0.2 ' if filename == 'RESULTS.md' else '') +
                       'T2 TCR-VALID：原论文聚类\n\n' + t2 + '\n\n' + process +
                       '\n\n<a id="tcr-representation"></a>\n\n### ' + ('§0.3 ' if filename == 'RESULTS.md' else '') +
                       'T3 SCEPTR：原论文 few-shot 表征\n\n' + t3 + '\n\n' + process + '\n\n')
            path.write_text(prefix + section + suffix)
            changed.append({'path': str(path), 'sha256': sha(path),
                'unrelated_sections_sha256': hashlib.sha256((prefix + suffix).encode()).hexdigest()})
    write_json(run / 'publication.json', {'status': 'success', 'published_utc': datetime.now(timezone.utc).isoformat(),
        'verification_sha256': sha(run / 'verification.json'), 'updated': changed,
        'artifacts_sha256': {str(p): sha(p) for p in sorted(out.glob('*')) if p.is_file()}})
    print('Published verified T2/T3 curves:', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    publish(parser.parse_args().run.resolve())
