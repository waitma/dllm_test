"""Activate pllm; run publish_v12_pairing32.py after the paired evaluation finishes.

Verify full saved artifacts and prefix conditions, then publish original-table rows.
"""
import csv
import json
from pathlib import Path
import sys
ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
RUN=ROOT/'output/downstream_generation/v12_diffusion64000_pairing32_20261121'
BASE=ROOT/'output/downstream_generation'


def main():
    complete=b.read(RUN/'COMPLETE.json');assert complete['status']=='passed'
    assert b.sha(RUN/'summary.json')==complete['summary_sha256']
    assert b.sha(RUN/'plan.json')==complete['plan_sha256']
    rows=[]
    for name,folder in [
        ('V7 76500 p0 s32',BASE/'diffusion_edit_v7_76500_pairing_explore_20261027/s32_p0_cfg1.5'),
        ('V7 76500 p3 s32',BASE/'diffusion_edit_v7_76500_pairing_explore_20261027/s32_p3_cfg1.5'),
        ('CDR 57500 p0 s32',BASE/'cdr57500_pairing_reference_cfg32_20261106/s32_p0_cfg1.5'),
        ('CDR 57500 p3 s32',BASE/'cdr57500_pairing_reference_cfg32_20261106/s32_p3_cfg1.5'),
        ('V12 24000 p0 s128',BASE/'v12_standard_inference_search_20261119/pairing-full/ck24000_s128_t0.1_cfg1.5'),
        ('V12 64000 p0 s128',BASE/'v12_diffusion64000_fixed_benchmark_20261121/pairing'),
        ('V12 64000 p0 s32',RUN/'p0'),('V12 64000 p3 s32',RUN/'p3')]:
        m=b.read(folder/'metrics.json')
        rows.append(dict(name=name,**{k:m[k] for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean')},metrics=str(folder/'metrics.json')))
    for prefix in (0,3):
        out=RUN/f'p{prefix}';proof=b.read(out/'VERIFIED.json')
        assert b.read(out/'metrics.json')['plan_sha256']==complete['plan_sha256'] and proof['candidates']==4000
        for path,digest in proof['artifacts'].items():assert b.sha(path)==digest
        records=[json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
        assert [(v['row_index'],v['variant_idx']) for v in records]==[(i,j) for i in range(500) for j in range(8)]
        assert all(v['gen_l_sequence'].startswith(v['raw_l_sequence'][:prefix]) for v in records)
        scores=b.read(out/'immunomatch_scores.json')['gen_l_sequence']
        assert abs(sum(scores)/len(scores)-rows[-2+prefix//3]['gen_immunomatch_mean'])<1e-10
    b.write(RUN/'comparison.json',rows)
    with (RUN/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=ROOT/'downstream/benchmark/RESULTS.md';s=result.read_text()
    marker='<!-- v12-pairing32-results-20261121 -->'
    if marker not in s:
        new=[]
        for prefix,row in zip((0,3),rows[-2:]):
            new.append(f"| [Ours V12 / 64000 / s32 / T0.1 / cont=on / CFG1.5 / p{prefix}]({row['metrics']}) | {row['gen_immunomatch_mean']:.6f} | {row['gen_valid_rate']:.6f} | {row['overall_chain_match_rate']:.6f} | {row['diversity_mean']:.6f} |")
        lines=s.splitlines();idx=next(i for i,line in enumerate(lines) if 'v12_diffusion64000_fixed_benchmark_20261121/pairing/metrics.json' in line)
        lines[idx+1:idx+1]=new;s='\n'.join(lines)+'\n'
        block=f'''{marker}
<a id="v12-pairing32-results-20261121"></a>
2026-11-21：V12完整checkpoint64000，固定32步/T0.1/CFG1.5/continuous weighted开启，参考长度，prefix0/3各500×8候选。复用原生CADD entropy采样与原评分；CFG无条件分支遮H残基和给定L前缀，保留EOS/布局/当前生成状态及共享连续latent。p0相对此前64k/128步只改步数；旧57500/76500采样器不同，历史仅并列参考，非匹配模型消融。没有重新训练或搜索温度；全部候选计分，非best-of-8。新结果见原配对表。[比较CSV]({RUN}/comparison.csv) · [验收]({RUN}/PUBLICATION_VERIFIED.json)。
<!-- /v12-pairing32-results-20261121 -->

'''
        result.write_text(block+s)
    for name in ('PROJECT_PROCESS.md','downstream/benchmark/EVALUATION_PROCESS.md'):
        p=ROOT/name;t=p.read_text();start=t.index('<!-- v12-pairing32-20261121 -->');end=t.index('<!-- /v12-pairing32-20261121 -->',start)+len('<!-- /v12-pairing32-20261121 -->')
        t=t[:start]+f'''<!-- v12-pairing32-20261121 -->
2026-11-21 用户授权的V12 checkpoint64000、32步CFG1.5、continuous ON、T0.1、prefix0/3全量测试已完成，本地单GPU、两组共8000候选。原生成入口等价、给定前缀保持、完整候选/评分独立均值与产物哈希核验通过；两行追加到原表，历史行保留。未修改训练。[结果]({result}#v12-pairing32-results-20261121) · [验收]({RUN}/PUBLICATION_VERIFIED.json)。
<!-- /v12-pairing32-20261121 -->'''+t[end:];p.write_text(t)
    b.write(RUN/'PUBLICATION_VERIFIED.json',dict(status='passed',candidates=8000,prefix_preservation=True,score_mean_recomputed=True,artifacts={str(RUN/f):b.sha(RUN/f) for f in ('comparison.json','comparison.csv','COMPLETE.json')},updated_utc=b.now()))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
