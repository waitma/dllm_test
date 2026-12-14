"""Activate pllm/protenix_abtcr; run this file after the six-cell panel finishes.
Verify saved artifacts, add matching-panel historical references, and publish
only in the light-chain pairing task's results section.
"""
import json
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
from scripts.downstream.test_v12_legacy_continuous_pairing import RUN, OLD, BASE, PANEL, CONFIGS, verify


def main():
    import numpy as np
    from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
    verify()
    receipt = b.read(RUN/'FINAL_VERIFIED.json')
    assert receipt['status'] == 'passed'
    assert receipt['summary_sha256'] == b.sha(RUN/'summary.json')
    for path, digest in receipt['artifacts'].items():
        assert b.sha(path) == digest
    summary = b.read(RUN/'summary.json')
    sources = {}
    for label, out, proof in [
        ('old57500_cfg0_panel', OLD/'s32_p0_cfg0', b.read(OLD/'s32_p0_cfg0/verification.json')),
        ('old57500_cfg1.5_panel', OLD/'s32_p0_cfg1.5', b.read(OLD/'s32_p0_cfg1.5/verification.json')),
        ('native64_on_panel', BASE/'continuous_on/pairing', b.read(BASE/'FINAL_VERIFIED.json')['verified']['continuous_on/pairing']),
        ('native64_off_panel', BASE/'continuous_off/pairing', b.read(BASE/'FINAL_VERIFIED.json')['verified']['continuous_off/pairing']),
    ]:
        assert b.sha(out/'predictions.jsonl') == proof['predictions_sha256']
        if 'metrics_sha256' in proof:
            assert b.sha(out/'metrics.json') == proof['metrics_sha256']
        values = [json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
        m = b.read(out/'metrics.json')
        scores = b.read(out/'immunomatch_scores.json')['gen_l_sequence']
        assert len(scores) == len(values) == m['total_pairs'] == 4000
        assert abs(np.mean(scores)-m['gen_immunomatch_mean']) < 1e-10
        selected = [i for i,v in enumerate(values) if v['row_index'] in PANEL]
        assert len(selected) == 256
        details = [m['detailed_results'][i] for i in selected]
        div = np.mean([independent_diversity([v['gen_l_sequence'] for v in values if v['row_index']==index]) for index in PANEL])
        summary['metrics'][label] = dict(gen_immunomatch_mean=float(np.mean([scores[i] for i in selected])),
            gen_valid_rate=float(np.mean([bool(d['gen_valid']) for d in details])),
            overall_chain_match_rate=float(np.mean([bool(d['chain_match']) for d in details])), diversity_mean=float(div))
        for file in ('metrics.json','predictions.jsonl','immunomatch_scores.json'):
            sources[str(out/file)] = b.sha(out/file)
    b.write(RUN/'comparison_summary.json', summary)
    labels = [('旧57500 / CFG0，保存产物', 'old57500_cfg0_panel'),
              ('旧57500 / CFG1.5，保存产物', 'old57500_cfg1.5_panel'),
              ('V12 原native64 / continuous off / CFG0', 'native64_off_panel'),
              ('V12 原native64 / continuous on / CFG0', 'native64_on_panel')]
    labels += [(f'V12 保留旧解码32 / CFG{c["cfg"]:g} / '+('off' if c['estimator'] is None else c['estimator']), name) for name,c in CONFIGS.items()]
    marker = 'v12-legacy-cadd-panel-results-20261119'
    lines = [f'<a id="{marker}"></a>', '#### 在原Gumbel/margin/CFG解码上增加continuous：固定面板诊断', '',
        '原500条中预先固定32条等间隔重链，每条8候选；所有行均取同一面板。V12固定checkpoint18000，p0/reference长度。六个新设置直接复用原decode，候选集合为原生25残基+EOS；CFG0/1.5×off/weighted/hard全部报告。历史native64使用不同提案/选位/批次及20残基+EOS，不是仅continuous不同的单因素对照。', '',
        '| 配置 | IM ↑ | 有效率 ↑ | 类型匹配 ↑ | Diversity |', '| --- | --- | --- | --- | --- |']
    for label,key in labels:
        m = summary['metrics'][key]
        lines.append('| '+label+' | '+' | '.join(f'{m[k]:.6f}' for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean'))+' |')
    lines += ['', '| 同一V12和CFG内，continuous减off | IM差值 | 32重链配对bootstrap 95%区间 |', '| --- | --- | --- |']
    for key,c in summary['comparisons'].items():
        lines.append(f'| {key} | {c["delta"]:+.6f} | [{c["ci95"][0]:+.6f}, {c["ci95"][1]:+.6f}] |')
    lines += ['', f'[指标与区间]({RUN}/comparison_summary.json) · [验收]({RUN}/FINAL_VERIFIED.json) · [图]({RUN}/legacy_continuous_comparison.pdf)。', '',
        '验证：V12适配器off与原解码逐token一致；零continuous与原前向logits一致；配对on/off各步Gumbel RNG哈希一致；所有1536候选与独立指标重算通过。旧57500权重于11月15日依用户要求删除，不能重新前向回放；旧行仅来自核验过哈希的保存产物。', '',
        '本面板结论：两种CFG下continuous均提高IM，四项配对区间均在零以上，但同时降低候选多样性。恢复原解码并开启CFG后，当前连续模型仍未达到旧57500同面板的IM；不能把当前V12的弱off分支当成原57500模型基线来宣称超过历史方法。剩余差距尚未由匹配训练对照归因。', '',
        '解释边界：仅同V12/同CFG的on/off差值隔离连续输入干预；旧57500与V12的架构及训练不同。32条已观察测试面板为机制诊断，不替代500条主榜，不作为测试后选型/SOTA结论；训练与现有生产默认未修改。']
    block='<!-- '+marker+' -->\n'+'\n'.join(lines)+'\n<!-- /'+marker+' -->\n\n'
    p=ROOT/'downstream/benchmark/RESULTS.md';s=p.read_text();anchor='<a id="pairing-cfg-scan-76500-20261102"></a>'
    if '<!-- '+marker+' -->' in s:
        start=s.index('<!-- '+marker+' -->');end=s.index('<!-- /'+marker+' -->',start)+len('<!-- /'+marker+' -->')
        s=s[:start]+block.rstrip()+s[end:]
    else:
        assert anchor in s;s=s.replace(anchor,block+anchor,1)
    p.write_text(s)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,cfg in zip(axes,(0.,1.5)):
        keys=[f'cfg{cfg:g}_{k}' for k in ('off','soft','hard')]
        vals=[summary['metrics'][k]['gen_immunomatch_mean'] for k in keys]
        bars=ax.bar(['Original loop\nCADD off','Same loop\nCADD soft','Same loop\nCADD hard'],vals,color=['#64748b','#008080','#4c9cce'])
        ax.bar_label(bars,fmt='%.4f',padding=3);ax.set_ylim(0,1);ax.set_ylabel('ImmunoMatch');ax.set_title(f'V12 checkpoint18000 | CFG={cfg:g}')
        old = summary['metrics'][f'old57500_cfg{cfg:g}_panel']['gen_immunomatch_mean']
        ax.axhline(old, color='#994a14', linestyle='--', label=f'Historical57500: {old:.4f} (different weights)')
        ax.legend(loc='upper left', fontsize=8)
    fig.suptitle('Controlled 32-heavy panel | 8 candidates each | unchanged legacy decoder')
    fig.tight_layout();fig.savefig(RUN/'legacy_continuous_comparison.pdf');fig.savefig(RUN/'legacy_continuous_comparison.png',dpi=150)
    b.write(RUN/'REPORT_VERIFIED.json',dict(status='passed',sources=sources,summary_sha256=b.sha(RUN/'comparison_summary.json'),
            pdf_sha256=b.sha(RUN/'legacy_continuous_comparison.pdf'),reporter_sha256=b.sha(Path(__file__)),updated_utc=b.now()))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
