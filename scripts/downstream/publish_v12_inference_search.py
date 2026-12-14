"""Activate pllm; run THIS_FILE --check-layout, then run without flags after report.

Append verified full-search rows to the existing six task tables, retaining all
historical and published baselines. Keeps TCR summary in one combined table.
No scores are fitted, generated, recomputed or selected by this publisher.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
from scripts.downstream.report_v12_inference_search import OUT
BENCH=ROOT/'downstream/benchmark'
TAG='Ours V12 参数搜索'
HEADINGS={'kong':'#### SAbDab Kong：','sab23':'#### SAb23H2：',
          'pairing':'AB Light-chain pairing','tcr-benchmark14':'#### T4-1 benchmark14：',
          'tcr-held20':'#### T4-2 held20：','chimera-imgt':'### CHIMERA：官方 epitope-group / H3 design'}


def bounds(text,heading):
    # Select actual headings rather than links or table cell mentions.
    line=next(line for line in text.splitlines() if line.startswith('#') and heading in line)
    start=text.index('\n|',text.index(line))+1;end=text.index('\n\n',start)
    return start,end


def fmt(value):
    return '—' if value is None else f'{value:.6f}'


def label(row,path=None):
    c=row['configuration'];name=f"{TAG} / {c['checkpoint']} / s{c['steps']} / T{c['temperature']:g} / cont={'on' if c['continuous'] else 'off'}"
    if c.get('cfg'):name+=f" / CFG{c['cfg']:g}"
    if c.get('greedy'):name+=' / argmax'
    return f"[{name}]({path or row['source']})"


def cells(row,summary=False):
    task=row['task'];m=row['metrics'];result=[label(row)]
    if task in ('kong','sab23'):
        modes=['cdrh1','cdrh2','cdrh3']+(['cdrl1','cdrl2','cdrl3'] if task=='sab23' else [])
        result += [fmt(m[k]) for k in modes]
        if task=='kong' and not summary:result+=['[C] 原全量协议；bf16；探索性参数选择']
    elif task=='pairing':result += [fmt(m[k]) for k in ('immunomatch','valid_rate','chain_match','diversity')]
    elif task.startswith('tcr-'):
        result += [f"{m['scored_targets']}/{m['total_targets']}"]+[fmt(m[k]) for k in ('d_edit','seq_recovery','f1')]
        raw=b.read(row['source'])['generation_validity']
        result += [f"[C] 原100+1；全β/αMASK；有效{raw['valid']}/{raw['requested']}；diversity={fmt(m['diversity'])}；探索性参数选择"]
    else:
        result += [fmt(100*m['aar']),fmt(100*m['caar'])]
        if not summary:result += ['—','[C] 原IMGT H3；K1；292 test；探索性参数选择']
    return result


def replace_table(text,heading,rows,task):
    start,end=bounds(text,heading);old=text[start:end].splitlines();kept=[line for line in old if TAG not in line]
    width=len(kept[0].split('|'))
    rendered=['| '+' | '.join(c)+' |' for c in rows]
    assert all(len(line.split('|'))==width for line in rendered),(task,width,rendered)
    text=text[:start]+'\n'.join(kept+rendered)+text[end:]
    marker='v12-standard-search-'+task+'-20261119'
    comment=f'<!-- {marker} -->\n<a id="{marker}"></a>\n本轮为原benchmark上的常规推理参数探索，三个checkpoint分别标注；仅列已验收全量结果。筛选面板不代替全量，测试集选参不作独立泛化或SOTA声明。[完整参数/指标]({OUT}/comparison.csv) · [全量验收]({OUT}/FINAL_SEARCH_VERIFIED.json)。\n<!-- /{marker} -->'
    if '<!-- '+marker+' -->' in text:
        a=text.index('<!-- '+marker+' -->');z=text.index('<!-- /'+marker+' -->',a)+len('<!-- /'+marker+' -->');text=text[:a]+comment+text[z:]
    else:
        _,end=bounds(text,heading);text=text[:end]+'\n\n'+comment+text[end:]
    return text


def check_layout():
    for filename in ('RESULTS.md','RESULTS_SUMMARY.md'):
        text=(BENCH/filename).read_text();summary=filename=='RESULTS_SUMMARY.md'
        tasks=['kong','sab23','pairing','chimera-imgt']+([] if summary else ['tcr-benchmark14','tcr-held20'])
        for task in tasks:
            a,z=bounds(text,HEADINGS[task]);lines=text[a:z].splitlines()
            assert lines[0].startswith('|') and lines[1].startswith('|')
            expected={'kong':4 if summary else 5,'sab23':7,'pairing':5,'chimera-imgt':3 if summary else 5,'tcr-benchmark14':6,'tcr-held20':6}[task]
            assert len(lines[0].strip('|').split('|'))==expected,(filename,task)
        if summary:
            a,z=bounds(text,'### T4 Generation：');assert len(text[a:z].splitlines()[0].strip('|').split('|'))==4
    print('All target table layouts verified')


def main():
    check_layout()
    proof=b.read(OUT/'REPORT_VERIFIED.json');assert proof['status']=='passed'
    for path,digest in proof['artifacts'].items():assert b.sha(path)==digest
    assert proof['final_verification_sha256']==b.sha(OUT/'FINAL_SEARCH_VERIFIED.json')
    comparison=b.read(OUT/'comparison.json');rows=[r for r in comparison['rows'] if r['origin']=='new full native V12 search']
    assert {r['task'] for r in rows}==set(b.TASKS)
    for row in rows:assert b.sha(row['source'])==row['source_sha256']
    changes={};before={}
    for filename in ('RESULTS.md','RESULTS_SUMMARY.md'):
        path=BENCH/filename;old=path.read_text();text=old;summary=filename=='RESULTS_SUMMARY.md'
        for task in ['kong','sab23','pairing','chimera-imgt']+([] if summary else ['tcr-benchmark14','tcr-held20']):
            table=[cells(r,summary) for r in rows if r['task']==task]
            text=replace_table(text,HEADINGS[task],table,task)
        if summary:
            table=[]
            for row in rows:
                if row['task']!='tcr-benchmark14':continue
                held=next(r for r in rows if r['task']=='tcr-held20' and r['configuration']==row['configuration'])
                def tcr_cell(r):
                    m=r['metrics'];return f"[{m['scored_targets']}/{m['total_targets']}；"+' / '.join(fmt(m[k]) for k in ('d_edit','seq_recovery','f1'))+f"]({r['source']})"
                table.append([label(row),'100随机＋1argmax；原全β/αMASK；探索性参数选择',tcr_cell(row),tcr_cell(held)])
            text=replace_table(text,'### T4 Generation：',table,'tcr-combined')
        old_rows=Counter(line for line in old.splitlines() if line.startswith('|') and TAG not in line)
        new_rows=Counter(line for line in text.splitlines() if line.startswith('|') and TAG not in line)
        assert all(new_rows[line]>=count for line,count in old_rows.items()),'An existing baseline/history row was lost'
        before[str(path)]=b.sha(path);changes[path]=text
    backup=OUT/'documents_before_publication';backup.mkdir(exist_ok=True)
    for path,text in changes.items():
        p=backup/path.name
        if not p.exists():p.write_text(path.read_text())
        temp=path.with_suffix('.md.v12-search.tmp');temp.write_text(text);temp.replace(path)
    b.write(OUT/'PUBLICATION_VERIFIED.json',dict(status='published',documents={str(p):b.sha(p) for p in changes},
            before=before,rows_added=len(rows),preserved_existing_table_rows=True,report_sha256=b.sha(OUT/'REPORT_VERIFIED.json'),publisher_sha256=b.sha(Path(__file__)),updated_utc=b.now()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-layout',action='store_true');args=parser.parse_args()
    check_layout() if args.check_layout else main()
