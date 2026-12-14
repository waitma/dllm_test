"""Activate pllm; python -B THIS_FILE after corrected ten-cell sweep completes.

Independently check saved scores/membership/identity before publishing into the
original pairing sections. Historical defective scores and diagnostic tables
remain intact. This script does not generate, train, or select a test setting.
"""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
RUN=ROOT/'output/downstream_generation/cdr57500_pairing_relation_aligned_20261101'
ANCHOR='pairing-cdr57500-relation-aligned-results'
EXECUTION=f'{ROOT}/downstream/benchmark/EVALUATION_PROCESS.md#pairing57500-relation-rerun-20261101'
CANONICAL=f'{ROOT}/downstream/benchmark/RESULTS.md#{ANCHOR}'


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plan=read(RUN/'plan.json');summary=read(RUN/'summary.json')
    assert read(RUN/'status.json')['phase']=='complete' and summary['status']=='complete'
    assert plan['step']==57500 and 'MASK every relation' in plan['relation_input']
    assert summary['plan_sha256']==sha(RUN/'plan.json')
    assert sha(Path(plan['checkpoint'])/'model.safetensors')==plan['checkpoint_sha256']
    assert sha(Path(plan['data']))==plan['data_sha256']
    with Path(plan['data']).open() as f:benchmark=list(csv.DictReader(f))
    helper=ROOT/'scripts/downstream/summarize_pairing_sampler_debug.py'
    spec=importlib.util.spec_from_file_location('independent_pairing_publication',helper)
    independent=importlib.util.module_from_spec(spec);spec.loader.exec_module(independent)
    keys=['gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean']
    assert len(summary['results'])==len(plan['matrix'])==10
    audits=[]
    for cell,row in zip(plan['matrix'],summary['results']):
        assert cell['name']==row['name']
        folder=RUN/cell['name'];identity=read(folder/'identity.json');verification=read(folder/'verification.json')
        assert identity['model']['step']==57500 and identity['model']['model_sha256']==plan['checkpoint_sha256']
        assert identity['cell']==cell and identity['plan_sha256']==sha(RUN/'plan.json')
        assert verification['status']=='passed' and verification['predictions_sha256']==sha(folder/'predictions.jsonl')
        with (folder/'generated.csv').open() as f:frame=list(csv.DictReader(f))
        predictions=[json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
        scores=read(folder/'immunomatch_scores.json')['gen_l_sequence'];metrics=read(folder/'metrics.json')
        assert len(frame)==len(predictions)==len(scores)==metrics['total_pairs']==4000
        groups=defaultdict(list)
        for i,(r,p) in enumerate(zip(frame,predictions)):
            assert int(r['row_index'])==i//8 and int(r['variant_idx'])==i%8
            assert r['h_sequence']==benchmark[i//8]['h_sequence'].replace('-','')
            assert r['raw_l_sequence']==benchmark[i//8]['l_sequence'].replace('-','')
            assert r['gen_l_sequence']==p['gen_l_sequence'] and p['raw']['conditions_unchanged']
            if r['gen_l_sequence']:assert r['gen_l_sequence'][:cell['prefix']]==r['raw_l_sequence'][:cell['prefix']]
            groups[r['h_sequence']].append(r['gen_l_sequence'])
        details=metrics['detailed_results'];assert len(details)==4000
        assert all(0<=v<=1 for v in scores)
        recomputed=[sum(scores)/4000,sum(bool(d['gen_valid']) for d in details)/4000,
            sum(bool(d['chain_match']) for d in details)/4000,
            sum(independent.independent_diversity(g) for g in groups.values())/len(groups)]
        for key,value in zip(keys,recomputed):assert abs(value-metrics[key])<1e-10 and metrics[key]==row[key]
        audits.append(dict(cell=cell['name'],predictions_sha256=sha(folder/'predictions.jsonl'),
            metrics_sha256=sha(folder/'metrics.json'),scores_sha256=sha(folder/'immunomatch_scores.json'),status='passed'))
    now=datetime.now(timezone.utc).isoformat()
    audit=RUN/'completion_verification.json'
    audit.write_text(json.dumps(dict(status='passed',updated=now,candidates=40000,plan_sha256=sha(RUN/'plan.json'),
        summary_sha256=sha(RUN/'summary.json'),cells=audits,
        scope='Independent saved-score aggregation, identity, hashes and membership; no new neural scoring.'),indent=2)+'\n')
    start='<!-- pairing-cdr57500-relation-aligned-results-20261101 -->'
    end='<!-- /pairing-cdr57500-relation-aligned-results-20261101 -->'
    full=start+f'\n<a id="{ANCHOR}"></a>\n\n#### 新版57500：修正relation后的自由EOS、CFG0\n\n'
    full+='相同57500权重、500重链×8候选、种子、原Gumbel/margin采样器和评分器，只将relation从unknown改为训练使用的MASK。不给参考长度、不强制EOS，不启用edit；十组共40000候选。测试集步数扫描只作探索，不把测试最高档作为独立选型成绩。\n\n'
    full+=f'[summary]({RUN}/summary.json)、[独立复核]({audit})、[执行记录]({EXECUTION})。旧unknown输入分数保留在下方缺陷对照。\n\n'
    full+='| steps | prefix | IM ↑ | 有效率 ↑ | 轻链类型匹配 ↑ | Diversity |\n|---:|---:|---:|---:|---:|---:|\n'
    for c in summary['results']:
        full+=f"| [{c['steps']}]({RUN/c['name']/'metrics.json'}) | {c['prefix']} | "+' | '.join(f'{c[k]:.6f}' for k in keys)+' |\n'
    full+=end+'\n\n'
    short=start+'\n#### 新版57500：修正relation后的自由EOS、CFG0\n\n'
    short+=f'十组已完成并独立复核，仅修正relation为训练MASK，原权重/采样器/种子不变，无edit；每组500×8。下表为IM，[完整指标及证据]({CANONICAL})。测试步数扫描为探索。\n\n'
    short+='| steps | 无前缀 p0 | 前三残基 p3 |\n|---:|---:|---:|\n'
    for step in (16,32,64,96,128):
        cells=[c for c in summary['results'] if c['steps']==step]
        assert [c['prefix'] for c in cells]==[0,3]
        short+=f"| {step} | {cells[0]['gen_immunomatch_mean']:.6f} | {cells[1]['gen_immunomatch_mean']:.6f} |\n"
    short+=end+'\n\n'
    changed={}
    for name,block in [('RESULTS.md',full),('RESULTS_SUMMARY.md',short)]:
        path=ROOT/'downstream/benchmark'/name;text=path.read_text();before=sha(path)
        if start in text:text=re.sub(re.escape(start)+r'.*?'+re.escape(end)+r'\n*',lambda _:block,text,count=1,flags=re.S)
        else:
            old='<!-- pairing57500-debug-results-20261101 -->'
            if old not in text:old='<!-- pairing-cdr57500-free-eos-results-20261101 -->'
            assert old in text
            text=text.replace(old,block+old,1)
        text=text.replace('重测已后台运行，用来单独量化缺陷影响。','重测已完成，结果在本节修正输入表维护。')
        text=text.replace('修正输入的500条十组全量复测正在后台执行。','修正输入的500条十组全量复测已完成，见本节修正版表。')
        path.write_text(text);changed[str(path)]=dict(before=before,after=sha(path))
    for name in ('downstream/benchmark/EVALUATION_PROCESS.md','PROJECT_PROCESS.md'):
        path=ROOT/name;text=path.read_text();before=sha(path)
        a='<!-- pairing57500-relation-run-status -->';b='<!-- /pairing57500-relation-run-status -->'
        assert text.count(a)==text.count(b)==1
        update=f'{a}\n{now} 修正relation的57500自由EOS十组已完成并独立复核发布；[结果]({CANONICAL})、[复核]({audit})。\n{b}'
        text=re.sub(re.escape(a)+r'.*?'+re.escape(b),lambda _:update,text,count=1,flags=re.S)
        if path.name=='PROJECT_PROCESS.md':text=re.sub(r'^Last updated \(UTC\): .+$','Last updated (UTC): '+now,text,count=1,flags=re.M)
        path.write_text(text);changed[str(path)]=dict(before=before,after=sha(path))
    entry=f'{now} 修正relation的57500 pairing十组全量重测已完成，40000候选独立复核通过，原任务表及摘要已发布；旧输入缺陷分数保留。[结果]({CANONICAL}) · [执行]({EXECUTION})。\n\n'
    for name in ('downstream/benchmark/PROGRESS.md','docs/EXPERIMENT_LOG.md'):
        path=ROOT/name;text=path.read_text();path.write_text(entry+text)
    (RUN/'publication_receipt.json').write_text(json.dumps(dict(status='published',updated=now,
        publisher_sha256=sha(Path(__file__)),verification_sha256=sha(audit),documents=changed),indent=2)+'\n')
    print('VERIFIED AND PUBLISHED',flush=True)


if __name__=='__main__':main()
