"""Compare CDR59500 CHIMERA relation conditions without changing its sampler.

Activate pllm/protenix_abtcr, then run the matching absolute-path Shell entry
with prepare, check-cpu or run. Every variant regenerates all 292 test rows.
"""
import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import traceback
from datetime import datetime, timezone

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
BASE = ROOT / 'output/downstream_generation/diffusion_cdr59500_all_4gpu_20261029'
RUN = ROOT / 'output/downstream_generation/chimera_cdr59500_relation_comparison_20261101'
DATA = ROOT / 'data/downstream/chimera_h3_epitope_group_v1'
BENCH = ROOT / 'downstream/benchmark'
VARIANTS = ('unknown', 'mask', 'binding')
ANCHOR = 'chimera-relation-comparison-20261101'
EXPECTED_MODEL = 'b0f3fafd5c0c9b058955d58a3001c4b70ba938de31384985389c135557524064'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare():
    if (RUN / 'plan.json').exists():
        verify_assets()
        return
    RUN.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, RUN / 'driver.py')
    receipt = read(BASE / 'checkpoint/checkpoint_receipt.json')
    assert receipt['step'] == 59500 and receipt['status'] == 'complete'
    assert receipt['files']['model.safetensors'] == EXPECTED_MODEL
    paths = [RUN / 'driver.py', BASE / 'bound_diffusion_eval.py',
             ROOT / 'scripts/downstream/run_chimera_relation_comparison.sh',
             BENCH / 'ab_antigen/chimera_h3.py', ROOT / 'downstream/v7_native.py',
             ROOT / 'downstream/v5_layout.py', ROOT / 'downstream/bert_full_token_eval.py',
             DATA / 'imgt.jsonl', DATA / 'imgt.manifest.json',
             BASE / 'ag-chimera/predictions.jsonl', BASE / 'ag-chimera/metrics.json',
             BASE / 'ag-chimera/completion.json']
    paths += [BASE / 'checkpoint' / name for name in receipt['files']
              if (BASE / 'checkpoint' / name).is_file()]
    official = BENCH / 'baselines/chimera_bench_official'
    paths += [official / name for name in read(DATA / 'imgt.manifest.json')['official_source_sha256']]
    plan = dict(schema='chimera.relation.single_factor.v1', created_utc=now(),
                checkpoint=str(BASE / 'checkpoint'), step=59500, model_sha256=EXPECTED_MODEL,
                variants=list(VARIANTS), scheme='imgt', split='epitope_group', subset='test',
                candidates=1, steps=32, temperature=1., seed=42, expected_records=292,
                execution='Regenerate every variant; no historical prediction reuse',
                sole_variable='Exactly one relation token: unknown / MASK / binding',
                interpretation='Prespecified test-set diagnostic; do not select a new default from its maximum',
                assets_sha256={str(p): sha(p) for p in paths})
    write(RUN / 'plan.json', plan)
    write(RUN / 'status.json', dict(status='prepared', updated_utc=now(), variants={}))
    print('Prepared', RUN, flush=True)


def verify_assets():
    plan = read(RUN / 'plan.json')
    assert plan['step'] == 59500 and plan['model_sha256'] == EXPECTED_MODEL
    assert plan['variants'] == list(VARIANTS)
    for path, expected in plan['assets_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Frozen asset changed: ' + path)
    return plan


def load_model(device):
    spec = importlib.util.spec_from_file_location('downstream.diffusion_edit_eval', BASE / 'bound_diffusion_eval.py')
    loader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loader
    spec.loader.exec_module(loader)
    model, identity = loader.load(BASE / 'checkpoint', device)
    assert identity['step'] == 59500 and identity['model_sha256'] == EXPECTED_MODEL
    return loader, model, identity


def variant_inputs(model, features, name):
    """Change only the relation position; H3 and all other features stay fixed."""
    import torch
    from dllm.pipelines.immune_llada.data.grammar import GRAMMAR_RELATION_TOKENS
    if name not in VARIANTS:
        raise ValueError(name)
    relation = torch.zeros_like(features['input_ids'], dtype=torch.bool)
    for token in GRAMMAR_RELATION_TOKENS:
        relation |= features['input_ids'].eq(model.tokenizer.special_id(token))
    if int(relation.sum()) != 1:
        raise ValueError('Expected exactly one relation token')
    result = {key: value.clone() for key, value in features.items()}
    token_id = model.tokenizer.mask_token_id if name == 'mask' else model.tokenizer.special_id(f'<{name}>')
    result['input_ids'][relation] = token_id
    assert torch.equal(result['input_ids'][~relation], features['input_ids'][~relation])
    assert all(torch.equal(result[k], features[k]) for k in features if k != 'input_ids')
    return result, int(relation[0].nonzero().flatten()[0])


def seed_for(cid):
    return 42 + int(hashlib.sha256(cid.encode()).hexdigest()[:8], 16)


def qualification(model, identity, device):
    import torch
    from downstream.benchmark.ab_antigen import chimera_h3 as task
    from downstream.v7_native import input_fingerprint
    rows, manifest = task.load_dataset(DATA, 'imgt')
    assert len(rows) == 292
    saved = {r['complex_id']: r for r in map(json.loads, (BASE / 'ag-chimera/predictions.jsonl').read_text().splitlines())}
    fingerprints = 0
    lengths = []
    for row in rows:
        features, mask = task.model_inputs(model, row)
        assert input_fingerprint(features) == saved[row['complex_id']]['audit']['actual_forward_input_sha256']
        fingerprints += 1
        assert seed_for(row['complex_id']) == saved[row['complex_id']]['seed']
        for name in VARIANTS:
            modified, position = variant_inputs(model, features, name)
            assert not mask[0, position] and modified['input_ids'][mask].eq(model.tokenizer.mask_token_id).all()
        changed = dict(row, native_h3='G' * len(row['native_h3']), h3_contact_indices=[])
        changed['heavy'] = row['heavy'][:row['h3_start']] + 'G' * len(row['native_h3']) + row['heavy'][row['h3_end']:]
        alternate, other_mask = task.model_inputs(model, changed)
        assert torch.equal(mask, other_mask) and input_fingerprint(alternate) == input_fingerprint(features)
        lengths.append(int(features['input_ids'].numel()))
    # Real finite-logit and sampling checks for the longest supported input.
    row = rows[max(range(len(rows)), key=lengths.__getitem__)]
    features, mask = task.model_inputs(model, row)
    finite_checks = {}
    for name in VARIANTS:
        modified, _ = variant_inputs(model, features, name)
        sequence, audit = task.sample_h3(model, modified, mask, seed_for(row['complex_id']), steps=1, temperature=1.)
        assert len(sequence) == len(row['native_h3']) and not audit['labels_provided']
        finite_checks[name] = audit
    _, _, _, scorer_hashes = task.official_modules()
    assert scorer_hashes == manifest['official_source_sha256']
    result = dict(status='passed', checked_utc=now(), identity=identity, device=device,
                  verified_saved_input_fingerprints=fingerprints, all_variant_inputs_checked=292 * 3,
                  native_target_invariance=True, longest_input=max(lengths), sampling_checks=finite_checks,
                  plan_sha256=sha(RUN / 'plan.json'))
    write(RUN / f'{device}_checks.json', result)
    print(device, 'qualification passed', flush=True)
    return rows, manifest


def independent_metrics(rows, predictions, metric):
    """Recompute per-complex AAR/CAAR without calling the author aggregator."""
    assert len(rows) == len(predictions) == 292
    aar, caar = [], []
    for row, pred in zip(rows, predictions):
        assert row['complex_id'] == pred['complex_id'] and pred['candidate'] == 0
        assert pred['seed'] == seed_for(row['complex_id'])
        assert pred['status'] == 'ok' and len(pred['pred_sequence']) == len(row['native_h3'])
        hits = [a == b for a, b in zip(pred['pred_sequence'], row['native_h3'])]
        aar.append(sum(hits) / len(hits))
        contacts = row['h3_contact_indices']
        caar.append(sum(hits[i] for i in contacts) / len(contacts) if contacts else 0.)
    for name, values in [('best_aar', aar), ('best_caar', caar)]:
        assert math.isclose(sum(values) / len(values), metric['summary'][name]['mean'], rel_tol=1e-12)
    return dict(status='passed', n_complexes=292, aar=sum(aar)/292, caar=sum(caar)/292)


def generate_variant(model, identity, rows, manifest, name):
    from downstream.benchmark.ab_antigen import chimera_h3 as task
    from downstream.v7_native import input_fingerprint
    folder = RUN / name
    folder.mkdir(exist_ok=True)
    write(folder / 'provenance.json', dict(native_identity=identity, relation_condition=name,
          plan_sha256=sha(RUN / 'plan.json'), execution='fresh_generation', candidates=1,
          steps=32, temperature=1., seed=42, dataset_sha256=manifest['dataset_sha256']))
    journal = folder / 'predictions.jsonl'
    predictions = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if len(predictions) > len(rows):
        raise ValueError('Too many saved predictions')
    # Resume only an exact prefix with unchanged inputs and seed allocation.
    for row, pred in zip(rows, predictions):
        features, _ = task.model_inputs(model, row)
        modified, _ = variant_inputs(model, features, name)
        assert pred['complex_id'] == row['complex_id'] and pred['relation_condition'] == name
        assert pred['candidate'] == 0 and pred['seed'] == seed_for(row['complex_id'])
        assert pred['audit']['actual_forward_input_sha256'] == input_fingerprint(modified)
    with journal.open('a') as stream:
        for row in rows[len(predictions):]:
            features, mask = task.model_inputs(model, row)
            modified, position = variant_inputs(model, features, name)
            sequence, audit = task.sample_h3(model, modified, mask, seed_for(row['complex_id']), steps=32, temperature=1.)
            pred = dict(complex_id=row['complex_id'], candidate=0, seed=seed_for(row['complex_id']),
                        status='ok', failure_reason=None, pred_sequence=sequence, audit=audit,
                        relation_condition=name, relation_position=position)
            stream.write(json.dumps(pred, allow_nan=False) + '\n')
            stream.flush()
            predictions.append(pred)
            write(RUN / 'status.json', dict(status='running', updated_utc=now(),
                  current_variant=name, completed_rows=len(predictions), total_rows=292))
            if len(predictions) % 20 == 0:
                print(name, len(predictions), '/', len(rows), flush=True)
    metric = task.score(rows, predictions, candidates=1)
    metric.update(native_identity=identity, relation_condition=name, numbering_scheme='imgt',
                  split='epitope_group', subset='test', status='complete',
                  dataset_sha256=manifest['dataset_sha256'], plan_sha256=sha(RUN / 'plan.json'))
    verification = independent_metrics(rows, predictions, metric)
    write(folder / 'metrics.json', metric)
    write(folder / 'verification.json', verification)
    write(folder / 'completion.json', dict(status='success', completed_utc=now(),
          relation_condition=name, model_sha256=EXPECTED_MODEL, plan_sha256=sha(RUN / 'plan.json'),
          artifacts_sha256={p.name: sha(p) for p in (journal, folder/'metrics.json', folder/'verification.json', folder/'provenance.json')}))
    print(name, 'complete', verification, flush=True)
    return metric


def update_text(path, text):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(text)
    temp.replace(path)


def replace_block(path, tag, block, *, prepend=False, after=None):
    path = Path(path)
    content = path.read_text()
    begin, end = f'<!-- {tag} -->', f'<!-- /{tag} -->'
    value = begin + '\n' + block.rstrip() + '\n' + end
    if begin in content:
        start = content.index(begin)
        stop = content.index(end, start) + len(end)
        content = content[:start] + value + content[stop:]
    elif prepend:
        content = value + '\n\n' + content
    else:
        assert after in content, (str(path), after)
        at = content.index(after) + len(after)
        content = content[:at] + '\n\n' + value + content[at:]
    update_text(path, content)


def publish(metrics):
    rows = []
    for name in VARIANTS:
        m = metrics[name]
        rows.append(dict(relation=name, aar_percent=100*m['summary']['best_aar']['mean'],
                         caar_percent=100*m['summary']['best_caar']['mean'],
                         metrics=str(RUN/name/'metrics.json')))
    summary = dict(status='verified', completed_utc=now(), model_sha256=EXPECTED_MODEL,
                   plan_sha256=sha(RUN/'plan.json'), results=rows,
                   interpretation='Three prespecified conditions; do not turn the test maximum into a selected default')
    write(RUN / 'comparison.json', summary)
    with (RUN / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    marker = '2026-11-01 输入核查更正：59500全部292条实际前向的relation为`<unknown>`'
    canonical = (BENCH/'RESULTS.md').read_text()
    paragraph = next(p for p in canonical.split('\n\n') if p.startswith(marker))
    body = f'<a id="{ANCHOR}"></a>\n\n#### CDR59500：relation三条件同权重对照（测试集诊断）\n\n'
    body += '三组均重新生成全部292条，固定同一59500、K1、32步、temperature1及每复合物原seed；唯一改变为relation输入。MASK与当前diffusion训练一致；binding为指定结合目标的独立条件对照，不能据测试最高值改默认。原unknown缺陷结果保留。\n\n'
    body += '| relation输入 | H3 AAR (%) ↑ | H3 CAAR (%) ↑ | 执行 |\n|---|---:|---:|---|\n'
    for row in rows:
        body += f"| [{row['relation']}]({row['metrics']}) | {row['aar_percent']:.4f} | {row['caar_percent']:.4f} | 新生成292/292，独立复算通过 |\n"
    body += f'\n[完整对照]({RUN}/comparison.json) · [执行与验收]({BENCH}/EVALUATION_PROCESS.md#{ANCHOR})。'
    replace_block(BENCH/'RESULTS.md', ANCHOR, body, after=paragraph)
    short = '#### CDR59500：relation三条件同权重对照\n\n| relation输入 | H3 AAR (%) ↑ | H3 CAAR (%) ↑ |\n|---|---:|---:|\n'
    for row in rows:
        short += f"| {row['relation']} | {row['aar_percent']:.4f} | {row['caar_percent']:.4f} |\n"
    short += f'\n三组各重新生成292条、独立复算通过；属于固定测试集诊断。[完整口径与证据]({BENCH}/RESULTS.md#{ANCHOR})。'
    existing = (BENCH/'RESULTS_SUMMARY.md').read_text()
    note = next(p for p in existing.split('\n\n') if p.startswith('2026-11-01 补同步后发现59500'))
    replace_block(BENCH/'RESULTS_SUMMARY.md', ANCHOR, short, after=note)
    status = f'{now()} 三条件已全部完成并独立复算发布；三组均重新生成，当前权重、采样器、数据与种子保持。唯一变化是relation。'
    status += f' [结果]({BENCH}/RESULTS.md#{ANCHOR}) · [完整验收]({RUN}/comparison.json)。'
    replace_block(BENCH/'EVALUATION_PROCESS.md', ANCHOR+'-status', status)
    replace_block(ROOT/'PROJECT_PROCESS.md', ANCHOR+'-status', status)
    process = (ROOT/'PROJECT_PROCESS.md').read_text()
    process = re.sub(r'Last updated \(UTC\): [^\n]+', 'Last updated (UTC): '+now(), process, count=1)
    update_text(ROOT/'PROJECT_PROCESS.md', process)
    for path in (BENCH/'PROGRESS.md', ROOT/'docs/EXPERIMENT_LOG.md'):
        replace_block(path, ANCHOR+'-status', status, prepend=True)
    write(RUN/'publication.json', dict(status='published', published_utc=now(),
          documents_sha256={str(BENCH/name): sha(BENCH/name) for name in ('RESULTS.md','RESULTS_SUMMARY.md')}))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','check-cpu','run'))
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(); return
    verify_assets()
    import torch
    torch.set_num_threads(4)
    device = 'cpu' if args.action == 'check-cpu' else 'cuda'
    with (RUN/'driver.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        loader, model, identity = load_model(device)
        with loader.sequence_vocabulary(model):
            if device == 'cuda':
                cpu = read(RUN/'cpu_checks.json')
                assert cpu['status']=='passed' and cpu['plan_sha256']==sha(RUN/'plan.json')
            rows, manifest = qualification(model, identity, device)
            if args.action == 'check-cpu': return
            write(RUN/'launch_receipt.json',dict(started_utc=now(),pid=os.getpid(),
                  device=torch.cuda.get_device_name(),plan_sha256=sha(RUN/'plan.json')))
            metrics = {name: generate_variant(model, identity, rows, manifest, name) for name in VARIANTS}
        verify_assets()
        summary = publish(metrics)
        write(RUN/'COMPLETE.json',summary)
        write(RUN/'status.json',dict(status='success',updated_utc=now(),completed_variants=3,total_variants=3))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        if RUN.exists():
            write(RUN/'status.json',dict(status='failed',updated_utc=now(),error=repr(exc),traceback=traceback.format_exc()))
        raise
