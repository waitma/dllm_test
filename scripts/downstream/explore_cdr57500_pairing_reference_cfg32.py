"""Activate pllm/protenix_abtcr; run --action prepare/check/driver.

Same frozen57500 and 32-step CFG sampler as the completed free-EOS sweep.
Only reveal the reference light length/EOS and restrict the generation span.
All six reference cells are new; existing free-EOS artifacts are read-only.
"""
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
BASE = ROOT/'output/downstream_generation/cdr57500_pairing_cfg32_free_eos_20261105'
SOURCE = ROOT/'scripts/downstream/explore_cdr57500_pairing_cfg32.py'
spec = importlib.util.spec_from_file_location('reference_cfg32_shared', SOURCE)
cfg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cfg)
core = cfg.core
core.RUN = ROOT/'output/downstream_generation/cdr57500_pairing_reference_cfg32_20261106'
core.__file__ = str(Path(__file__).resolve())


def prepare():
    core.RUN.mkdir(parents=True, exist_ok=True)
    assert not (core.RUN/'plan.json').exists(), 'Never overwrite a frozen plan'
    p = json.loads((BASE/'plan.json').read_text())
    baseline = json.loads((BASE/'completion_verification.json').read_text())
    assert baseline['status'] == 'passed'
    assert baseline['plan_sha256'] == core.sha(BASE/'plan.json')
    assert baseline['summary_sha256'] == core.sha(BASE/'summary.json')
    # A shared source change would invalidate the claim of a length-only control.
    for path, digest in p['sources'].items():
        assert core.sha(path) == digest, 'Free-EOS source changed: '+path
    for path in (Path(__file__), ROOT/'scripts/downstream/run_cdr57500_pairing_reference_cfg32.sh',
                 ROOT/'scripts/downstream/publish_cdr57500_pairing_reference_cfg32.py'):
        p['sources'][str(path)] = core.sha(path)
    files = {'plan.json', 'summary.json', 'completion_verification.json'}
    for cell in p['matrix']:
        for name in ('identity.json', 'verification.json', 'predictions.jsonl', 'metrics.json', 'immunomatch_scores.json'):
            files.add(cell['name']+'/'+name)
    p.update(length_condition='reference length; native135 slots, visible EOS at reference length',
        eos='preplaced reference EOS fixed; AA+EOS generation allows earlier EOS; parse first EOS after filling residue span',
        reference_usage='reference length and optional prefix[:3] only; no hidden reference suffix residues',
        tail='attended MASK after reference EOS, fixed throughout generation',
        baseline_source=str(BASE), baseline_plan_sha256=core.sha(BASE/'plan.json'),
        baseline_artifacts={name:core.sha(BASE/name) for name in sorted(files)},
        total_candidates=24000, new_generated_candidates=24000, reused_candidates=0,
        external_comparator_candidates=24000,
        sole_change_from_original='Compared with corrected57500 free-EOS CFG32: supply reference EOS and restrict target span; no other input or sampling changes',
        comparison='Six matched reference/free-EOS pairs; same weights, data, prefix, CFG, seed allocation and32 steps. Conditional and unconditional branches both retain the supplied EOS.',
        selection='User requested length ablation on57500; all CFG0/1/1.5 x prefix0/3 reported, exploratory test-set comparison')
    assert p['step'] == 57500 and len(p['matrix']) == 6
    core.write(core.RUN/'plan.json', p)
    core.state(phase='prepared', cells_total=6)


def inputs(model, heavy, length, prefix):
    assert type(length) is int and len(prefix) < length < 135
    f, target, pos, drop = cfg.inputs(model, heavy, prefix)
    f['input_ids'][0, pos[length]] = model.tokenizer.eos_token_id
    target[0, pos[length:]] = False
    assert int(target.sum()) == length-len(prefix)
    assert not (target & drop).any()
    return f, target, pos, drop


def sample(model, f, target, pos, drop, scale, seed, length, prefix):
    raw = cfg.sample(model, f, target, pos, drop, scale, seed)
    ids = raw['raw_light_token_ids']
    tok = model.tokenizer
    assert ids[:len(prefix)] == tok.encode_residues(prefix)
    assert ids[length] == tok.eos_token_id and tok.mask_token_id not in ids[:length]
    assert all(t == tok.mask_token_id for t in ids[length+1:])
    raw.update(length_condition='reference', reference_length=length,
        early_eos=ids.index(tok.eos_token_id) < length, prefix_residues=len(prefix))
    return raw


def check(p, device):
    import torch
    from downstream.diffusion_edit_eval import sequence_vocabulary
    from downstream.diffusion_generation_inputs import hide_relation
    from downstream.fixed_chain_pairing import decode as reference_decode
    core.state(phase='checking', device=device, cells_total=6)
    model, identity, frame = core.load(p, device)
    reports, branches = [], []
    with sequence_vocabulary(model), torch.inference_mode():
        for row in frame.itertuples():
            h, l = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
            for n in (0, 3):
                f, t, pos, d = inputs(model, h, len(l), l[:n])
                historical, ht, hp, hd = core.inputs(model, h, len(l), l[:n])
                historical = hide_relation(model, historical)
                assert all(torch.equal(f[k], historical[k]) for k in f)
                assert torch.equal(t, ht) and torch.equal(pos, hp) and torch.equal(d, hd)
                free, ft, fp, fd = cfg.inputs(model, h, l[:n])
                expected = free['input_ids'].clone()
                expected[0, pos[len(l)]] = model.tokenizer.eos_token_id
                assert torch.equal(f['input_ids'], expected)
                assert all(torch.equal(f[k], free[k]) for k in f if k != 'input_ids')
                assert torch.equal(pos, fp) and torch.equal(d, fd)
                ft[0, pos[len(l):]] = False
                assert torch.equal(t, ft)
        row = frame.iloc[0]
        h, l = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
        for n in (0, 3):
            f, t, pos, drop = inputs(model, h, len(l), l[:n])
            a = sample(model, f, t, pos, drop, 0., 42, len(l), l[:n])
            b = reference_decode(model, f, t, pos, seed=42, steps=32)
            assert a['raw_light_token_ids'] == b['raw_light_token_ids']
            if device == 'cuda':
                for scale in (0., 1.5):
                    ff, tt, pp, dd = cfg.inputs(model, h, l[:n])
                    free = cfg.sample(model, ff, tt, pp, dd, scale, 42)
                    with (BASE/f's32_p{n}_cfg{scale:g}/predictions.jsonl').open() as stream:
                        saved = json.loads(next(stream))
                    assert free['raw_light_token_ids'] == saved['raw']['raw_light_token_ids']
            features = {k:v.to(device).clone() for k,v in f.items()}
            features['input_ids'][0, pos[n:n+2].to(device)] = torch.tensor(model.tokenizer.encode_residues('AG'), device=device)
            observed, native = [], model.denoise
            def capture(**kwargs):
                observed.append({k:v.clone() for k,v in kwargs.items()})
                return native(**kwargs)
            model.denoise = capture
            try:
                precision = torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()
                with precision:
                    guided, _ = core.Guided(model, drop, 1.5).denoise(**features)
            finally:
                model.denoise = native
            assert len(observed) == 2
            d = drop.to(device)
            assert torch.equal(observed[0]['input_ids'], features['input_ids'])
            assert observed[1]['input_ids'][d].eq(model.tokenizer.mask_token_id).all()
            assert torch.equal(observed[0]['input_ids'][~d], observed[1]['input_ids'][~d])
            assert all(torch.equal(observed[0][k], observed[1][k]) for k in features if k != 'input_ids')
            for obs in observed:
                assert obs['input_ids'][0, pos[len(l)]] == model.tokenizer.eos_token_id
            precision = torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()
            with precision:
                c, _ = model.denoise(**observed[0]); u, _ = model.denoise(**observed[1])
            allowed = model.allowed_target
            expected = (c[..., allowed].float()+1.5*(c[..., allowed].float()-u[..., allowed].float())).to(c.dtype)
            assert torch.equal(guided[..., allowed], expected) and torch.isfinite(guided[..., allowed]).all()
            branches.append(dict(prefix=n, actual_two_queries=True, observed_residues_only_dropped=True,
                reference_eos_tail_and_generated_state_preserved=True, guidance_formula_exact=True))
        for cell in p['matrix']:
            prefix = l[:cell['prefix']]
            f, t, pos, drop = inputs(model, h, len(l), prefix)
            a = sample(model, f, t, pos, drop, cell['cfg'], 42, len(l), prefix)
            reports.append(dict(**cell, status=a['status'], length=a.get('length'), early_eos=a['early_eos'],
                conditional_calls=a['conditional_forward_calls'], unconditional_calls=a['unconditional_forward_calls']))
        assert a == sample(model, f, t, pos, drop, cell['cfg'], 42, len(l), prefix)
    core.write(core.RUN/f'{device}_checks.json', dict(status='passed', identity=identity,
        plan_sha256=core.sha(core.RUN/'plan.json'), layouts_checked=1000,
        historical_reference_input_exact=True, only_eos_and_target_changed=True,
        reference_decoder_token_parity=True, free_eos_saved_cuda_token_parity=device == 'cuda',
        real_cfg_branches=branches, cells=reports, deterministic=True))
    print('REFERENCE CFG32 CHECK PASSED', device, flush=True)


def generate(p, cell):
    from downstream.diffusion_edit_eval import sequence_vocabulary
    model, identity, frame = core.load(p, 'cuda')
    out = core.RUN/cell['name']; out.mkdir(exist_ok=True)
    core.write(out/'identity.json', dict(model=identity, cell=cell, plan_sha256=core.sha(core.RUN/'plan.json')))
    rows, statuses = [], Counter()
    with sequence_vocabulary(model), (out/'predictions.jsonl').open('x') as stream:
        for i, row in frame.iterrows():
            h, l = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
            prefix = l[:cell['prefix']]
            f, t, pos, drop = inputs(model, h, len(l), prefix)
            for variant in range(8):
                raw = sample(model, f, t, pos, drop, cell['cfg'], 42+8*i+variant, len(l), prefix)
                statuses[raw['status']] += 1
                item = dict(row_index=int(i), variant_idx=variant, h_sequence=h,
                    raw_l_sequence=l, gen_l_sequence=raw.get('sequence') or '', raw=raw)
                stream.write(json.dumps(item)+'\n')
                rows.append({k:v for k,v in item.items() if k != 'raw'})
            stream.flush()
            core.write(out/'progress.json', dict(heavy_completed=int(i)+1, candidates=len(rows), statuses=dict(statuses)))
            print(cell['name'], i+1, '/500', flush=True)
    with (out/'generated.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    core.write(out/'generation_manifest.json', dict(status='complete', candidates=len(rows), statuses=dict(statuses),
        predictions_sha256=core.sha(out/'predictions.jsonl'), plan_sha256=core.sha(core.RUN/'plan.json')))


def score_cell(p, cell):
    cfg.old_score(p, cell)
    out = core.RUN/cell['name']
    metrics = json.loads((out/'metrics.json').read_text())
    identity = json.loads((out/'identity.json').read_text())
    assert identity['model']['step'] == 57500 and identity['model']['model_sha256'] == p['checkpoint_sha256']
    assert identity['cell'] == cell and identity['plan_sha256'] == core.sha(core.RUN/'plan.json')
    with (out/'generated.csv').open() as stream: rows = list(csv.DictReader(stream))
    with Path(p['data']).open() as stream: benchmark = list(csv.DictReader(stream))
    predictions = [json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    assert len(rows) == len(predictions) == metrics['total_pairs'] == 4000
    vocab = json.loads((Path(p['checkpoint'])/'vocabulary.json').read_text()); lookup = {s:i for i,s in enumerate(vocab)}
    groups, early, exact = defaultdict(list), 0, 0
    for i, (r, c) in enumerate(zip(predictions, rows)):
        h, l = benchmark[i//8]['h_sequence'].replace('-', ''), benchmark[i//8]['l_sequence'].replace('-', '')
        assert (r['row_index'], r['variant_idx']) == (i//8, i%8)
        assert (r['h_sequence'], r['raw_l_sequence'], r['gen_l_sequence']) == (h, l, c['gen_l_sequence'])
        assert (c['h_sequence'], c['raw_l_sequence']) == (h, l)
        raw = r['raw']; tokens = raw['raw_light_token_ids']
        assert len(tokens) == 135 and lookup['<mask>'] not in tokens[:len(l)]
        assert tokens[len(l)] == lookup['<eos>'] and all(t == lookup['<mask>'] for t in tokens[len(l)+1:])
        assert raw['conditions_unchanged'] and raw['cfg_scale'] == cell['cfg'] and raw['length_condition'] == 'reference'
        assert raw['reference_length'] == len(l) and raw['relation_input'] == 'MASK'
        assert tokens[:cell['prefix']] == [lookup[a] for a in l[:cell['prefix']]]
        eos = tokens.index(lookup['<eos>'])
        assert r['gen_l_sequence'] == ''.join(vocab[t] for t in tokens[:eos])
        assert raw['early_eos'] == (eos < len(l))
        assert raw['conditional_forward_calls'] == raw['steps'] == 32
        assert raw['unconditional_forward_calls'] == (32 if cell['cfg'] else 0)
        groups[h].append(r['gen_l_sequence']); early += eos < len(l); exact += eos == len(l)
    scores = json.loads((out/'immunomatch_scores.json').read_text())['gen_l_sequence']
    details = metrics['detailed_results']
    assert len(scores) == len(details) == 4000 and all(0 <= v <= 1 for v in scores)
    assert abs(sum(scores)/4000-metrics['gen_immunomatch_mean']) < 1e-10
    for key, field in [('gen_valid_rate', 'gen_valid'), ('overall_chain_match_rate', 'chain_match')]:
        assert abs(sum(bool(d[field]) for d in details)/4000-metrics[key]) < 1e-10
    from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
    assert len(groups) == 500 and all(len(g) == 8 for g in groups.values())
    assert abs(sum(independent_diversity(g) for g in groups.values())/500-metrics['diversity_mean']) < 1e-10
    assert [d['gen_length'] for d in details] == [len(r['gen_l_sequence']) for r in predictions]
    core.write(out/'verification.json', dict(status='passed', cell=cell, candidates=4000,
        predictions_sha256=core.sha(out/'predictions.jsonl'), metrics_sha256=core.sha(out/'metrics.json'),
        scores_sha256=core.sha(out/'immunomatch_scores.json'), plan_sha256=core.sha(core.RUN/'plan.json'),
        early_eos_count=early, reference_length_match_count=exact,
        checks='Source-bound57500,500x8 membership, fixed reference EOS/tail and prefix, actual CFG call counts, independent saved-score aggregation/diversity.'))


def driver(p):
    cfg.old_driver(p)
    try:
        core.state(phase='publishing', cells_completed=6)
        subprocess.run([sys.executable, '-B', str(ROOT/'scripts/downstream/publish_cdr57500_pairing_reference_cfg32.py')], check=True)
        core.state(phase='complete', cells_completed=6, candidates=24000, new_generated_candidates=24000,
            external_free_eos_comparator_candidates=24000)
    except Exception as exc:
        core.state(phase='publication_failed', error=repr(exc)); raise


core.prepare, core.check, core.generate, core.score_cell, core.driver = prepare, check, generate, score_cell, driver

if __name__ == '__main__':
    core.main()
