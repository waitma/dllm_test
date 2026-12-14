"""Activate pllm; python -B THIS_FILE to refresh the unified T4 summary.

Preserve canonical detailed tables, fill verified baseline views from per-target
artifacts, and render benchmark14 as primary with held20 supplementary.
Use --summary-only to change presentation while preserving every metric/link.
"""
from pathlib import Path
import hashlib,json,math,re
from datetime import datetime,timezone
import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
BENCH=ROOT/'downstream/benchmark'
OUT=ROOT/'output/tcr_table_audit_20261028'
HEADINGS={'benchmark14':'#### T4-1 benchmark14：','paper_sparse13':'#### 论文主视图 sparse13：','common6':'#### common6：','held20':'#### T4-2 held20：'}
KEYS=('d_edit','seq_recovery','f1')

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fmt(x):return '—' if x is None or not math.isfinite(x) else f'{x:.6f}'
def name(cell):return re.sub(r'\[([^\]]+)\]\([^)]*\)',r'\1',cell)
def bounds(text,heading):
    start=text.index('\n|',text.index(heading))+1
    end=text.find('\n\n',start)
    return start,len(text) if end<0 else end

def put(text,view,label,values,source):
    start,end=bounds(text,HEADINGS[view]);lines=text[start:end].splitlines()
    row='| '+' | '.join([label,*values,source])+' |'
    for i,line in enumerate(lines):
        if name(line.split('|')[1].strip())==name(label):lines[i]=row;break
    else:
        i=next((i for i,line in enumerate(lines) if name(line.split('|')[1].strip()).startswith('Ours')),len(lines)) if not name(label).startswith('Ours') else len(lines)
        lines.insert(i,row)
    return text[:start]+'\n'.join(lines)+text[end:]

def main():
    OUT.mkdir(exist_ok=True)
    canonical=BENCH/'RESULTS.md';summary=BENCH/'RESULTS_SUMMARY.md'
    for p in (canonical,summary):
        backup=OUT/(p.name+'.before')
        if not backup.exists():backup.write_bytes(p.read_bytes())
    entries=read(BENCH/'data/tcr_generation_bench/eval_conditional.json')
    reserved='RVRAYTYSK_HLA-A*03:01'
    bench=[k for k,v in entries.items() if v['category']=='benchmark14']
    sparse=[k for k in bench if k!=reserved]
    unseen=set(read(BENCH/'data/tcr_generation_bench/bioseq_unseen_pmhc.json'))
    members={'benchmark14':bench,'paper_sparse13':sparse,'common6':[k for k in sparse if k in unseen],
             'held20':[k for k,v in entries.items() if v['category']=='held20']}
    assert [len(members[k]) for k in ('benchmark14','paper_sparse13','common6','held20')]==[14,13,6,20]
    base=BENCH/'outputs/tcr_generation_bench/setting_B'
    specifications={'TCRT5':['tcrt5_official_benchmark14_control'], 'GRATCR':['gratcr_official_benchmark14_control'],
                    'ER':['er_official_benchmark14_control'],'TcrDesign':['tcrdesign'],
                    'TCRDiff':['tcrdiff','tcrdiff_held20'],'OLGA':['olga']}
    derived={}; text=canonical.read_text(); sources={}
    for model,folders in specifications.items():
        per={}
        for folder in folders:
            path=base/folder/'metrics.json';m=read(path);sources[str(path)]=sha(path);per.update(m['per_pmhc'])
        views={}
        for view,keys in members.items():
            if not set(keys)<=per.keys():continue
            vals={k:[per[p][k] for p in keys if per[p].get(k) is not None and math.isfinite(per[p][k])] for k in KEYS}
            s={k:float(np.mean(v)) if v else None for k,v in vals.items()}
            s.update(n_pmhc=len(keys),n_pmhc_scored=len(vals['d_edit']),members=keys,
                     candidate_min=min(per[p]['n_generated'] for p in keys),candidate_max=max(per[p]['n_generated'] for p in keys))
            views[view]=s
        derived[model]=views
    artifact=OUT/'baseline_views.json'
    artifact.write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),sources=sources,
        aggregation='unweighted arithmetic mean over finite per-target metrics, unchanged candidate pools',models=derived),indent=2,allow_nan=False)+'\n')
    for model,views in derived.items():
        for view,s in views.items():
            budget=str(s['candidate_min']) if s['candidate_min']==s['candidate_max'] else f"{s['candidate_min']}–{s['candidate_max']}"
            prefix=[] if view=='common6' else [budget] if view=='paper_sparse13' else [f"{s['n_pmhc_scored']}/{s['n_pmhc']}"]
            evidence='[A] 官方预测重评分' if model in ('TCRT5','GRATCR','ER') else '[C] 无条件' if model=='OLGA' else '[R] 历史本地生成'
            if model=='TcrDesign':evidence+='；held20与发布G数据池重叠，非独立泛化'
            if model=='TCRDiff':evidence+='；使用目标参考β长度分布；held20有训练文件重叠'
            text=put(text,view,model,[*prefix,*[fmt(s[k]) for k in KEYS]],f'{evidence}；[逐目标汇总]({artifact})')
    text=text.replace('完整14目标；官方TCRT5/GRATCR/ER当前仅有下表13目标评分。','完整14目标；TCRT5/GRATCR/ER的14目标官方预测重评分已核实并补入。sparse13排除独立simulation目标，不能与本视图直接混用均值。各行候选预算仍不同。')
    text=text.replace('F1@100 ↑','F1 ↑')
    for folder,label in [
        ('diffusion_edit_v7_76500_joint_ab_local_20261027','Ours diffusion/edit V7 / 76500，αβ联合生成 / iter=32（探索性）'),
        ('diffusion_edit_v7_76500_cdr3_only_local_20261027','Ours diffusion/edit V7 / 76500，固定生成框架仅CDR3β / iter=32（探索性）')]:
        run=ROOT/'output/downstream_generation'/folder;verify=read(run/'verification.json');assert verify['status']=='passed'
        for view in HEADINGS:
            task='tcr-held20' if view=='held20' else 'tcr-benchmark14';path=run/task/'metrics.json'
            receipt=next(t for t in verify['tasks'] if t['task']==task);assert sha(path)==receipt['files']['metrics.json']
            m=read(path);s=m['summary']['historical_bioseq_unseen_common' if view=='common6' else view]
            prefix=[] if view=='common6' else [f"≤100（覆盖{s['n_pmhc_scored']}/{s['n_pmhc']}）"] if view=='paper_sparse13' else [f"{s['n_pmhc_scored']}/{s['n_pmhc']}"]
            text=put(text,view,f'[{label}]({path})',[*prefix,*[fmt(s[k]) for k in KEYS]],f'[复核报告]({run}/REPORT.md)；协议不同，不作同条件排名')
    extra=base/'ours_tcr_v2_noesmc_v6_150000_20260928_benchmark14_pmhc_beta_v2/metrics.json'
    m=read(extra);sources[str(extra)]=sha(extra)
    for view,key in [('paper_sparse13','paper_sparse13'),('common6','historical_bioseq_unseen_common')]:
        q=m['summary'][key];prefix=['≤100'] if view=='paper_sparse13' else []
        text=put(text,view,'Ours V6 no-ESMC 150000',prefix+[fmt(q[k]) for k in KEYS],f'[既有逐目标评测]({extra})')
    canonical.write_text(text)
    merged={};order=[]
    for view,heading in HEADINGS.items():
        start,end=bounds(text,heading)
        for line in text[start:end].splitlines()[2:]:
            cells=[x.strip() for x in line.strip('|').split('|')];label=name(cells[0])
            if label not in merged:merged[label]={};order.append(label)
            offset=1 if view=='common6' else 2
            merged[label][view]=dict(label=cells[0],prefix=None if view=='common6' else cells[1],values=cells[offset:offset+3],source=cells[-1])
    # Baselines first; all historical and exploratory Ours remain together.
    order=list(specifications)+[n for n in order if n not in specifications]
    lines=['### T4 Generation：表位条件 CDR3β', '',
        '统一以 **benchmark14 为主评测、held20 为补充**，所有baseline与Ours放在同一张表。单元格格式为 **有效目标覆盖；d_edit ↓ / seq-rec ↑ / F1 ↑**，分数不跨集合混算。', '',
        '- **benchmark14（主评测）**：使用全部14个目标；held20是另外20个目标的验证来源补充集合。sparse13/common6为同批生成结果的历史子集，仅保留在详细结果表。',
        '- **预算不相同**：TCRT5/GRATCR使用作者发布的1000条/目标，ER的benchmark14为956–1000；Ours请求100条随机候选，失败过滤后可能少于100；TCRDiff按参考长度分配，实际数量见其单元格来源。因此F1不统一标成F1@100。',
        '- **条件不相同**：TcrDesign仅表位；TCRDiff还使用目标参考β长度分布；Ours生成框架CDR3补全固定了先前生成的框架与长度。合表便于查看，不代表同信息、同预算的公平排名。',
        '- **held20限定**：TcrDesign公开G数据池与其参考有52,897/68,482条表位–β完全重叠（尚无checkpoint级训练split证明）；TCRDiff配置指向的训练文件也含11,919/68,482条held20表位–β组合；旧无α占位行仅作诊断；覆盖不足的均值仅针对可评分目标。',
        f'- 来源和训练规模核查见 [T4任务记录]({ROOT}/downstream/tasks/TCR_T4_GENERATION.md#713-2026-10-28训练规模与统一汇总表核查)；详细分项与协议保留在 [RESULTS.md]({canonical})。', '',
        '| 方法 / checkpoint | 候选/目标及口径 | benchmark14（主评测） | held20（补充） |',
        '| --- | --- | --- | --- |']
    for label in order:
        row=merged[label];display=next(iter(row.values()))['label']
        budget='100请求；有效≤100'
        if label in specifications:
            ranges=[(s['candidate_min'],s['candidate_max']) for s in derived[label].values()]
            low=min(x[0] for x in ranges);high=max(x[1] for x in ranges);budget=str(low) if low==high else f'{low}–{high}'
            budget+= '；官方预测[A]' if label in ('TCRT5','GRATCR','ER') else '；无条件[C]' if label=='OLGA' else '；本地生成[R]'
        if '旧输入' in label:budget+='；历史无效输入'
        if '仅CDR3' in label:budget+='；固定框架/长度'
        values=[]
        for view in ('benchmark14','held20'):
            if view not in row:values.append('—');continue
            cell=row[view];coverage=None;link=None
            if label in specifications:
                s=derived[label][view];coverage=f"{s['n_pmhc_scored']}/{s['n_pmhc']}";link=str(artifact)
            else:
                paths=re.findall(r'\]\(([^)]+/metrics.json)\)',cell['label']+' '+cell['source'])
                if paths:
                    link=paths[0];m=read(link);alias='historical_bioseq_unseen_common' if view=='common6' else view
                    s=m.get('summary',{}).get(alias) or m.get('summary',{}).get('bioseq_unseen_common' if view=='common6' else view)
                    if s:coverage=f"{s['n_pmhc_scored']}/{s['n_pmhc']}"
                if coverage is None:
                    if view in ('held20','benchmark14'):coverage=cell['prefix']
                    elif row.get('benchmark14',{}).get('prefix')=='14/14':coverage='13/13' if view=='paper_sparse13' else '6/6'
                    else:coverage='覆盖待核'
            rendered=coverage+'；'+' / '.join(cell['values'])
            values.append(f'[{rendered}]({link})' if link else rendered)
        lines.append('| '+' | '.join([display,budget,*values])+' |')
    old=summary.read_text();start=old.index('### T4 Generation：');end=old.index('## 三、AB–Ag 结果',start)
    new=old[:start]+'\n'.join(lines)+'\n\n'+old[end:]
    assert new[start:new.index('## 三、AB–Ag 结果',start)].count('| 方法 / checkpoint')==1
    summary.write_text(new)
    (OUT/'table_merge_receipt.json').write_text(json.dumps(dict(at_utc=datetime.now(timezone.utc).isoformat(),
        methods=len(order),source_hashes=sources,outputs={str(p):sha(p) for p in (canonical,summary,artifact)},
        backup_directory=str(OUT)),indent=2)+'\n')
    print(json.dumps(dict(methods=len(order),baseline_views=derived),ensure_ascii=False))

def summary_only():
    """Select existing benchmark14/held20 columns without touching canonical scores."""
    summary=BENCH/'RESULTS_SUMMARY.md'
    old=summary.read_text();start=old.index('### T4 Generation：');end=old.index('## 三、AB–Ag 结果',start)
    block=old[start:end];lines=block.splitlines()
    header=next(i for i,line in enumerate(lines) if line.startswith('| 方法 / checkpoint |'))
    columns=[c.strip() for c in lines[header].strip('|').split('|')]
    selected=[0,1,next(i for i,c in enumerate(columns) if c.startswith('benchmark14')),
                    next(i for i,c in enumerate(columns) if c.startswith('held20'))]
    rows=[]
    for line in lines[header+2:]:
        if not line.startswith('|'):continue
        cells=[c.strip() for c in line.strip('|').split('|')]
        assert len(cells)==len(columns)
        rows.append([cells[i] for i in selected])
    assert {name(r[0]) for r in rows} >= {'TCRT5','GRATCR','ER','TcrDesign','TCRDiff','OLGA'}
    intro='\n'.join(lines[:header])
    intro=intro.replace('统一展示所有方法与四个评测视图。',
        '统一以 **benchmark14 为主评测、held20 为补充**，所有baseline与Ours放在同一张表。')
    intro=re.sub(r'^- \*\*sparse13（主视图）\*\*.*$',
        '- **benchmark14（主评测）**：使用全部14个目标；held20是另外20个目标的验证来源补充集合。sparse13/common6为同批生成结果的历史子集，仅保留在详细结果表。',intro,flags=re.M)
    intro=intro.replace('ER的sparse13为970–1000、benchmark14为956–1000','ER的benchmark14为956–1000')
    table=['| 方法 / checkpoint | 候选/目标及口径 | benchmark14（主评测） | held20（补充） |',
           '| --- | --- | --- | --- |']+['| '+' | '.join(r)+' |' for r in rows]
    new=old[:start]+intro.rstrip()+'\n\n'+'\n'.join(table)+'\n\n'+old[end:]
    assert new[:start]==old[:start] and new[new.index('## 三、AB–Ag 结果',start):]==old[end:]
    summary.write_text(new)
    OUT.mkdir(exist_ok=True)
    receipt=dict(at_utc=datetime.now(timezone.utc).isoformat(),primary='benchmark14',supplementary='held20',
        methods=len(rows),metrics_links_labels_and_budgets_unchanged=True,canonical_untouched=True,
        summary_sha256=sha(summary),rows=rows)
    (OUT/'benchmark14_primary_receipt_20261029.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='rows'},ensure_ascii=False))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--summary-only',action='store_true')
    args=parser.parse_args()
    summary_only() if args.summary_only else main()
