"""Activate pllm/protenix_abtcr; python -B THIS_FILE --run ABS_FULL_EDIT_RUN.

Publish all fourteen independently verified500-heavy cells at the existing
pairing task location. Do not select a method using these test scores.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
ANCHOR='pairing57500-full-edit-results-20261101'
EXECUTION=f'{ROOT}/downstream/benchmark/EVALUATION_PROCESS.md#pairing57500-full-edit-20261101'
CANONICAL=f'{ROOT}/downstream/benchmark/RESULTS.md#{ANCHOR}'
LABELS=dict(legacy='旧输入／原采样（缺陷对照）',relation_only='修正relation／原采样',
    probability='修正＋模型概率排序',tail_mask='修正＋生成EOS后尾部MASK',
    t2t_native='修正＋T2T edit',t2t_masktail='修正＋尾部MASK＋T2T',remask_masktail='修正＋尾部MASK＋remask')


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();run=args.run
    if not run.is_absolute():parser.error('Absolute run path required')
    plan=read(run/'plan.json');summary=read(run/'summary.json');verification=read(run/'verification.json')
    assert summary['status']=='complete' and verification['status']=='passed'
    assert summary['plan_sha256']==verification['plan_sha256']==sha(run/'plan.json')
    assert verification['summary_sha256']==sha(run/'summary.json')
    assert len(summary['results'])==14 and summary['candidates']==56000 and plan['step']==57500
    for cell,digest in verification['cells'].items():
        folder=run/cell;assert sha(folder/'verification.json')==digest
        v=read(folder/'verification.json');assert v['status']=='passed'
        for name,key in [('predictions.jsonl','predictions_sha256'),('metrics.json','metrics_sha256'),('immunomatch_scores.json','scores_sha256')]:assert sha(folder/name)==v[key]
    start='<!-- pairing57500-full-edit-results-20261101 -->';end='<!-- /pairing57500-full-edit-results-20261101 -->'
    full=start+f'\n<a id="{ANCHOR}"></a>\n\n#### 57500全部500重链：七种输入/采样设置验证\n\n'
    full+='原500条重链×8候选×七方法×prefix0/3，共56000候选。固定57500、CFG0、自由EOS、16步初稿、相同原始行种子；原unknown和修正relation的两项基线逐字节复用已核验结果，共16000候选，其余40000为本轮新增生成。三种后处理共享修正后初稿，固定H/prefix/初稿EOS，配置与前32条验证一致，最多额外4前向。失败候选保留。全部预定方法均展示，重复使用测试集的探索不作为独立选型或未观察测试结论。\n\n'
    full+=f'[冻结计划]({run}/plan.json)、[完整summary/配对区间]({run}/summary.json)、[逐组独立复核]({run}/verification.json)、[执行记录]({EXECUTION})。\n\n'
    full+='| 设置 | prefix | IM ↑ | 有效率 ↑ | 轻链类型匹配 ↑ | Diversity | IM差值（对修正原采样） | 重链配对95%区间 |\n|---|---:|---:|---:|---:|---:|---:|---|\n'
    short=start+'\n#### 57500全部500重链：七设置验证\n\n'
    short+=f'七设置/两prefix共14组、56000候选均完成；固定16步初稿、CFG0、自由EOS，沿用预定参数。两基线16000候选复用同权重/种子核验产物，其余40000新增；[全部指标与独立复核]({CANONICAL})。测试集探索不替换独立选型。\n\n'
    short+='| 设置 | 无前缀 p0 IM | 前三残基 p3 IM |\n|---|---:|---:|\n'
    lookup={(r['prefix'],r['policy']):r for r in summary['results']}
    for policy in plan['policies']:
        for prefix in plan['prefixes']:
            row=lookup[prefix,policy];folder=run/f'p{prefix}_{policy}';lo,hi=row['paired_heavy_bootstrap_ci95']
            full+=f"| [{LABELS[policy]}]({folder}/metrics.json) | {prefix} | "+' | '.join(f'{row[k]:.6f}' for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean'))+f" | {row['delta_im']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |\n"
        a,b=lookup[0,policy],lookup[3,policy]
        short+=f"| {LABELS[policy]} | {a['gen_immunomatch_mean']:.6f} | {b['gen_immunomatch_mean']:.6f} |\n"
    full+='\n区间仅描述固定种子下500条重链的配对变动；多设置比较为探索。旧unknown输入仅作为已知协议缺陷对照，不能代表修正后性能。\n'+end+'\n\n'
    short+=end+'\n\n';changed={};now=datetime.now(timezone.utc).isoformat()
    for name,block in [('RESULTS.md',full),('RESULTS_SUMMARY.md',short)]:
        path=ROOT/'downstream/benchmark'/name;text=path.read_text();before=sha(path)
        if start in text:text=re.sub(re.escape(start)+r'.*?'+re.escape(end)+r'\n*',lambda _:block,text,count=1,flags=re.S)
        else:
            anchor='<!-- pairing-cdr57500-relation-aligned-results-20261101 -->'
            if anchor not in text:anchor='<!-- pairing57500-debug-results-20261101 -->'
            assert anchor in text;text=text.replace(anchor,block+anchor,1)
        path.write_text(text);changed[str(path)]=dict(before=before,after=sha(path))
    for name in ('PROJECT_PROCESS.md','downstream/benchmark/EVALUATION_PROCESS.md'):
        path=ROOT/name;text=path.read_text();before=sha(path)
        a='<!-- pairing57500-full-edit-status -->';b='<!-- /pairing57500-full-edit-status -->';assert text.count(a)==text.count(b)==1
        replacement=f'{a}\n{now} 57500七设置/两prefix全部500重链验证已完成，56000候选逐组独立核验并发布。[结果]({CANONICAL})、[复核]({run}/verification.json)。\n{b}'
        text=re.sub(re.escape(a)+r'.*?'+re.escape(b),lambda _:replacement,text,count=1,flags=re.S)
        if path.name=='PROJECT_PROCESS.md':text=re.sub(r'^Last updated \(UTC\): .+$','Last updated (UTC): '+now,text,count=1,flags=re.M)
        path.write_text(text);changed[str(path)]=dict(before=before,after=sha(path))
    entry=f'{now} 57500 pairing七设置/两prefix已完成全部500条/56000候选核验与发布；16000基线候选精确复用，40000新增生成，预定配置未改。[结果]({CANONICAL}) · [执行]({EXECUTION})。\n\n'
    for name in ('downstream/benchmark/PROGRESS.md','docs/EXPERIMENT_LOG.md'):
        path=ROOT/name;path.write_text(entry+path.read_text())
    (run/'publication_receipt.json').write_text(json.dumps(dict(status='published',updated=now,publisher_sha256=sha(Path(__file__)),
        summary_sha256=sha(run/'summary.json'),verification_sha256=sha(run/'verification.json'),documents=changed),indent=2)+'\n')
    print('FULL500 VERIFIED AND PUBLISHED',flush=True)


if __name__=='__main__':main()
