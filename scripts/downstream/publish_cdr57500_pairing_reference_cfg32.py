"""Activate pllm/protenix_abtcr; python -B THIS_FILE after all six cells finish.

Verify the saved57500 reference/free-EOS pairs, summarize paired length and CFG
effects, and publish in existing pairing sections. No neural rescoring occurs.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
RUN = ROOT/'output/downstream_generation/cdr57500_pairing_reference_cfg32_20261106'
ANCHOR = 'pairing57500-reference-cfg32-results-20261106'
EXECUTION = f'{ROOT}/downstream/benchmark/EVALUATION_PROCESS.md#pairing57500-reference-cfg32-20261106'
CANONICAL = f'{ROOT}/downstream/benchmark/RESULTS.md#{ANCHOR}'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def replace_document(path, original, updated):
    assert path.read_text() == original, 'Concurrent document edit; retry publication: '+str(path)
    before = sha(path)
    path.write_text(updated)
    return dict(before=before, after=sha(path))


def main():
    import numpy as np
    p = read(RUN/'plan.json'); summary = read(RUN/'summary.json'); base = Path(p['baseline_source'])
    assert summary['status'] == 'complete' and summary['plan_sha256'] == sha(RUN/'plan.json')
    assert p['step'] == 57500 and p['total_candidates'] == p['new_generated_candidates'] == 24000
    assert len(summary['results']) == len(p['matrix']) == 6
    for path, digest in p['sources'].items():
        assert sha(Path(path)) == digest, path
    for name, digest in p['baseline_artifacts'].items():
        assert sha(base/name) == digest, name
    assert sha(Path(p['checkpoint'])/'model.safetensors') == p['checkpoint_sha256']
    assert sha(Path(p['data'])) == p['data_sha256']
    source = ROOT/'scripts/downstream/summarize_pairing_sampler_debug.py'
    spec = importlib.util.spec_from_file_location('reference_cfg32_independent', source)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    all_scores, audits, results = {}, {}, []
    for cell, row in zip(p['matrix'], summary['results']):
        assert cell['name'] == row['name']
        for label, parent in [('reference', RUN), ('free_eos', base)]:
            folder = parent/cell['name']; verified = read(folder/'verification.json')
            assert verified['status'] == 'passed' and verified['candidates'] == 4000
            assert verified['plan_sha256'] == sha(parent/'plan.json')
            identity = read(folder/'identity.json')
            assert identity['model']['step'] == 57500 and identity['model']['model_sha256'] == p['checkpoint_sha256']
            assert identity['cell'] == cell and identity['plan_sha256'] == sha(parent/'plan.json')
            for name, key in [('predictions.jsonl', 'predictions_sha256'), ('metrics.json', 'metrics_sha256'), ('immunomatch_scores.json', 'scores_sha256')]:
                assert sha(folder/name) == verified[key]
            scores = np.asarray(read(folder/'immunomatch_scores.json')['gen_l_sequence'])
            metrics = read(folder/'metrics.json'); details = metrics['detailed_results']
            assert scores.shape == (4000,) and len(details) == metrics['total_pairs'] == 4000
            assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
            assert abs(scores.mean()-metrics['gen_immunomatch_mean']) < 1e-10
            for key, field in [('gen_valid_rate', 'gen_valid'), ('overall_chain_match_rate', 'chain_match')]:
                assert abs(sum(bool(d[field]) for d in details)/4000-metrics[key]) < 1e-10
            records = [json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines()]
            groups = defaultdict(list)
            for i, record in enumerate(records):
                assert (record['row_index'], record['variant_idx']) == (i//8, i%8)
                groups[record['h_sequence']].append(record['gen_l_sequence'])
            assert len(records) == 4000 and len(groups) == 500 and all(len(g) == 8 for g in groups.values())
            assert abs(sum(helper.independent_diversity(g) for g in groups.values())/500-metrics['diversity_mean']) < 1e-10
            all_scores[(label, cell['name'])] = scores
            audits[label+'/'+cell['name']] = dict(verification_sha256=sha(folder/'verification.json'),
                predictions_sha256=sha(folder/'predictions.jsonl'), metrics_sha256=sha(folder/'metrics.json'),
                scores_sha256=sha(folder/'immunomatch_scores.json'))
            if label == 'reference':
                for key in ('gen_immunomatch_mean', 'gen_valid_rate', 'overall_chain_match_rate', 'diversity_mean'):
                    assert row[key] == metrics[key]
                reference_records = records
                early = sum(r['raw']['early_eos'] for r in records)
                assert early == verified['early_eos_count']
                assert 4000-early == verified['reference_length_match_count']
            else:
                assert all((a['h_sequence'], a['raw_l_sequence']) == (b['h_sequence'], b['raw_l_sequence'])
                           for a,b in zip(reference_records, records))
        def interval(values):
            heavy = values.reshape(500, 8).mean(1)
            rng = np.random.default_rng(20261106)
            boot = heavy[rng.integers(0, 500, size=(10000, 500))].mean(1)
            return np.quantile(boot, [.025, .975]).tolist()
        ref = all_scores[('reference', cell['name'])]; free = all_scores[('free_eos', cell['name'])]
        ref0 = all_scores[('reference', f"s32_p{cell['prefix']}_cfg0")]
        free0 = all_scores[('free_eos', f"s32_p{cell['prefix']}_cfg0")]
        interaction = (ref-ref0)-(free-free0)
        results.append({**row, 'free_eos_im':float(free.mean()), 'delta_im_vs_free_eos':float((ref-free).mean()),
            'length_effect_paired_heavy_ci95':interval(ref-free),
            'reference_cfg_gain':float((ref-ref0).mean()), 'free_eos_cfg_gain':float((free-free0).mean()),
            'cfg_gain_difference':float(interaction.mean()), 'cfg_gain_difference_paired_heavy_ci95':interval(interaction),
            'early_eos_rate':early/4000, 'reference_length_match_rate':1-early/4000})
    summary.update(results=results, candidates=24000, new_generated_candidates=24000, reused_candidates=0,
        external_free_eos_comparator_candidates=24000,
        scope='Same57500 and32-step CFG; only reference EOS/target span changes. Paired500-heavy bootstrap at fixed seeds,10000 replicates,seed20261106; exploratory test-set comparison, not training/seed uncertainty.')
    write(RUN/'summary.json', summary)
    write(RUN/'completion_verification.json', dict(status='passed', plan_sha256=sha(RUN/'plan.json'),
        summary_sha256=sha(RUN/'summary.json'), cells=audits,
        scope='Independent saved-score aggregation, diversity, paired membership and frozen artifact checks; no neural rescoring.'))
    now = datetime.now(timezone.utc).isoformat()
    start, end = f'<!-- {ANCHOR} -->', f'<!-- /{ANCHOR} -->'
    full = start+f'\n<a id="{ANCHOR}"></a>\n\n#### 新版57500：32步参考长度与自由EOS配对对照\n\n'
    full += '同一57500、修正relation、原500重链×8/组、32步、CFG0/1/1.5×prefix0/3。六组reference全部新增24000候选，与既有自由EOS六组24000候选配对；相同权重、数据、前缀、种子规则和采样器。唯一干预为参考长度处预置EOS、仅生成此前残基，尾部固定为受关注MASK；仍允许提前生成EOS，不强制生成序列等长。两CFG分支都保留参考EOS，uncond只遮H观察残基/给定L前缀。无edit。\n\n'
    full += f'[计划]({RUN}/plan.json) · [summary/全部配对区间]({RUN}/summary.json) · [核验]({RUN}/completion_verification.json) · [执行]({EXECUTION})。区间为固定种子下500重链配对bootstrap；测试集探索，不作为独立选型，也不能单独归因旧76500与新版训练差异。\n\n'
    full += '| CFG | prefix | reference IM ↑ | 自由EOS IM ↑ | 差值 | 配对重链95%区间 |\n|---:|---:|---:|---:|---:|---|\n'
    short = start+'\n#### 新版57500：32步参考长度与自由EOS对照\n\n'
    short += f'同一57500、修正relation、500×8/组；六组reference新增24000候选已全部完成并核验，与已完成自由EOS结果配对。reference预置EOS并限定生成区域，允许提前EOS；[协议、完整指标和区间]({CANONICAL})。\n\n'
    short += '| CFG | prefix | 自由EOS IM | reference IM | 差值 |\n|---:|---:|---:|---:|---:|\n'
    for r in results:
        lo, hi = r['length_effect_paired_heavy_ci95']
        full += f"| [{r['cfg']:g}]({RUN/r['name']}/metrics.json) | {r['prefix']} | {r['gen_immunomatch_mean']:.6f} | {r['free_eos_im']:.6f} | {r['delta_im_vs_free_eos']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |\n"
        short += f"| {r['cfg']:g} | {r['prefix']} | {r['free_eos_im']:.6f} | {r['gen_immunomatch_mean']:.6f} | {r['delta_im_vs_free_eos']:+.6f} |\n"
    full += '\n| CFG | prefix | reference有效率 ↑ | 轻链类型匹配 ↑ | Diversity | 提前EOS比例 |\n|---:|---:|---:|---:|---:|---:|\n'
    for r in results:
        full += f"| {r['cfg']:g} | {r['prefix']} | "+' | '.join(f'{r[k]:.6f}' for k in ('gen_valid_rate', 'overall_chain_match_rate', 'diversity_mean', 'early_eos_rate'))+' |\n'
    full += '\nCFG增益均相对各自长度条件下的CFG0；增益差为reference增益减自由EOS增益。\n\n| CFG | prefix | reference CFG增益 | 自由EOS CFG增益 | 增益差 | 配对重链95%区间 |\n|---:|---:|---:|---:|---:|---|\n'
    for r in results:
        if r['cfg']:
            lo, hi = r['cfg_gain_difference_paired_heavy_ci95']
            full += f"| {r['cfg']:g} | {r['prefix']} | {r['reference_cfg_gain']:+.6f} | {r['free_eos_cfg_gain']:+.6f} | {r['cfg_gain_difference']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |\n"
    full += end+'\n\n'; short += end+'\n\n'; changed = {}
    for name, block in [('RESULTS.md', full), ('RESULTS_SUMMARY.md', short)]:
        path = ROOT/'downstream/benchmark'/name; original = text = path.read_text()
        if start in text:
            text = re.sub(re.escape(start)+r'.*?'+re.escape(end)+r'\n*', lambda _:block, text, count=1, flags=re.S)
        else:
            anchor = '<!-- pairing57500-cfg32-results-20261105 -->'
            assert text.count(anchor) == 1; text = text.replace(anchor, block+anchor, 1)
        changed[str(path)] = replace_document(path, original, text)
    for name in ('PROJECT_PROCESS.md', 'downstream/benchmark/EVALUATION_PROCESS.md'):
        path = ROOT/name; original = text = path.read_text()
        a, b = '<!-- pairing57500-reference-cfg32-status -->', '<!-- /pairing57500-reference-cfg32-status -->'
        assert text.count(a) == text.count(b) == 1
        status = f'{a}\n{now} 同一57500／32步参考长度CFG六组已全部完成并核验，新增24000候选，与既有24000自由EOS候选配对发布。[结果]({CANONICAL}) · [核验]({RUN}/completion_verification.json)。\n{b}'
        text = re.sub(re.escape(a)+r'.*?'+re.escape(b), lambda _:status, text, count=1, flags=re.S)
        if path.name == 'PROJECT_PROCESS.md':
            text = re.sub(r'^Last updated \(UTC\): .+$', 'Last updated (UTC): '+now, text, count=1, flags=re.M)
        changed[str(path)] = replace_document(path, original, text)
    marker = '<!-- pairing57500-reference-cfg32-complete -->'
    entry = f'{marker}\n{now} 57500／32步reference六组全部完成，24000新增候选与自由EOS全量配对核验后发布；包含长度效应、CFG增益差及配对区间。[结果]({CANONICAL}) · [执行]({EXECUTION})。\n\n'
    for name in ('downstream/benchmark/PROGRESS.md', 'docs/EXPERIMENT_LOG.md'):
        path = ROOT/name; original = path.read_text()
        if marker not in original:
            changed[str(path)] = replace_document(path, original, entry+original)
    write(RUN/'publication_receipt.json', dict(status='published', updated=now, publisher_sha256=sha(Path(__file__)),
        verification_sha256=sha(RUN/'completion_verification.json'), documents=changed))
    print('REFERENCE CFG32 VERIFIED AND PUBLISHED', flush=True)


if __name__ == '__main__':
    main()
