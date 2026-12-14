"""Activate pllm/protenix_abtcr; run with --action prepare|check|driver.

Local controlled pairing sweep; source-bound 76500, original sampler/scorer.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
RUN = ROOT / 'output/downstream_generation/diffusion_edit_v7_76500_pairing_explore_20261027'
BASE = ROOT / 'output/downstream_generation/diffusion_edit_v7_75m_step76500_single_gpu_20261023'
DATA = ROOT / 'data/oas_previous_clean/splits/holdout_select_500_eval_OAS.csv'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def state(**values):
    write(RUN / 'status.json', dict(updated=datetime.now(timezone.utc).isoformat(), **values))


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    assert not (RUN / 'plan.json').exists(), 'Plan already exists'
    sources = [Path(__file__), ROOT / 'downstream/diffusion_edit_eval.py',
               ROOT / 'downstream/fixed_chain_pairing.py',
               ROOT / 'scripts/downstream/run_fixed_chain_pairing_reference.py',
               ROOT / 'scripts/downstream/debug_pairing_sampler.py',
               ROOT / 'scripts/downstream/summarize_pairing_sampler_debug.py',
               ROOT / 'scripts/downstream/run_diffusion_pairing_explore.sh']
    sources += sorted((ROOT / 'downstream/comp_chain/eval_scripts').rglob('*.py'))
    matrix = [dict(name=f's{s}_p{p}_cfg{g:g}', steps=s, prefix=p, cfg=g)
              for s in (16, 32) for p in (0, 3) for g in (0., 1., 1.5)]
    write(RUN / 'plan.json', dict(checkpoint=str(BASE / 'checkpoint'),
          checkpoint_sha256=sha(BASE / 'checkpoint/model.safetensors'),
          data=str(DATA), data_sha256=sha(DATA), sources={str(p): sha(p) for p in sources},
          matrix=matrix, heavy_count=500, candidates_per_heavy=8,
          seed='42 + 8*row_index + variant_idx', length_condition='reference',
          cfg_formula='conditional + scale*(conditional - unconditional)',
          unconditional='mask observed heavy and supplied light prefix residues only; retain layout, EOS and generated light',
          selection='exploratory test-set sweep, not independent model selection'))
    state(phase='prepared')


def plan():
    p = json.loads((RUN / 'plan.json').read_text())
    for path, expected in p['sources'].items():
        assert sha(path) == expected, 'Source changed: ' + path
    assert sha(p['data']) == p['data_sha256']
    assert sha(Path(p['checkpoint']) / 'model.safetensors') == p['checkpoint_sha256']
    return p


def inputs(model, heavy, length, prefix):
    import torch
    from scripts.downstream.run_fixed_chain_pairing_reference import reference_input
    from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
    assert len(prefix) in (0, 3) and len(prefix) < length
    features, target, positions = reference_input(model, heavy, length)
    prefix_ids = model.tokenizer.encode_residues(prefix)
    features['input_ids'][0, positions[:len(prefix)]] = torch.tensor(prefix_ids, dtype=torch.long)
    target[0, positions[:len(prefix)]] = False
    drop = (features['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy'])
            & features['position_ids'].ge(1) & features['position_ids'].le(len(heavy)))
    assert features['input_ids'][drop].tolist() == model.tokenizer.encode_residues(heavy)
    drop[0, positions[:len(prefix)]] = True
    assert not (drop & target).any()
    assert int(target.sum()) == length - len(prefix)
    return features, target, positions, drop


class Guided:
    def __init__(self, model, drop, scale):
        self.model, self.drop, self.scale = model, drop, scale

    def __getattr__(self, key):
        return getattr(self.model, key)

    def denoise(self, **features):
        import torch
        conditional, hidden = self.model.denoise(**features)
        if self.scale == 0:
            return conditional, hidden
        ids = features['input_ids'].clone()
        ids[self.drop.to(ids.device)] = self.tokenizer.mask_token_id
        unconditional, _ = self.model.denoise(**{**features, 'input_ids': ids})
        allowed = self.allowed_target
        # Restrict arithmetic to allowed vocabulary: -inf - -inf would be NaN.
        c, u = conditional[..., allowed].float(), unconditional[..., allowed].float()
        guided = conditional.clone()
        guided[..., allowed] = (c + self.scale * (c - u)).to(conditional.dtype)
        assert torch.isfinite(guided[..., allowed]).all()
        return guided, hidden


def sample(model, features, target, positions, drop, cfg, steps, seed, length, prefix):
    from downstream.fixed_chain_pairing import decode
    raw = decode(Guided(model, drop, cfg), features, target, positions, seed=seed, steps=steps)
    ids = raw['raw_light_token_ids']
    tok = model.tokenizer
    assert ids[:len(prefix)] == tok.encode_residues(prefix)
    assert ids[length] == tok.eos_token_id
    assert tok.mask_token_id not in ids[:length]
    assert all(t == tok.mask_token_id for t in ids[length + 1:])
    raw.update(reference_length=length, early_eos=ids.index(tok.eos_token_id) < length,
               prefix_residues=len(prefix), cfg_scale=cfg)
    return raw


def load(p, device):
    import pandas as pd
    import types
    from downstream.diffusion_edit_eval import load as load_model
    provenance = json.loads((Path(p['checkpoint']) / 'run_provenance.json').read_text())
    # The live scripts package is regular; bind research explicitly to the
    # checkpoint while retaining current, hashed downstream helper modules.
    for name, folder in [('scripts', ROOT / 'scripts'),
                         ('scripts.research', Path(provenance['source_root']) / 'scripts/research')]:
        assert name not in sys.modules, 'Fresh process required for source binding'
        module = types.ModuleType(name)
        module.__path__ = [str(folder)]
        sys.modules[name] = module
    model, identity = load_model(p['checkpoint'], device)
    assert identity['step'] == 76500 and identity['model_sha256'] == p['checkpoint_sha256']
    frame = pd.read_csv(p['data'], keep_default_na=False)
    assert len(frame) == 500
    return model, identity, frame


def check(p, device):
    import torch
    from downstream.diffusion_edit_eval import sequence_vocabulary
    from downstream.fixed_chain_pairing import decode
    model, identity, frame = load(p, device)
    with sequence_vocabulary(model):
        for row in frame.itertuples():
            h, l = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
            for n in (0, 3):
                inputs(model, h, len(l), l[:n])
        row = frame.iloc[0]
        h, l = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
        f, t, pos, d = inputs(model, h, len(l), '')
        direct = decode(model, f, t, pos, seed=42, steps=16)
        control = sample(model, f, t, pos, d, 0., 16, 42, len(l), '')
        assert direct['raw_light_token_ids'] == control['raw_light_token_ids']
        if device == 'cuda':
            with (BASE / 'pairing/predictions.jsonl').open() as stream:
                historical = json.loads(next(stream))
            assert historical['raw']['raw_light_token_ids'] == control['raw_light_token_ids'], 'Historical baseline mismatch'
        checks = []
        for cell in p['matrix']:
            prefix = l[:cell['prefix']]
            f, t, pos, d = inputs(model, h, len(l), prefix)
            a = sample(model, f, t, pos, d, cell['cfg'], cell['steps'], 42, len(l), prefix)
            checks.append(dict(**cell, status=a['status'], prefix_preserved=True))
        # Repeated guided inference must use the same random stream.
        b = sample(model, f, t, pos, d, cell['cfg'], cell['steps'], 42, len(l), prefix)
        assert a == b
    write(RUN / f'{device}_checks.json', dict(status='passed', identity=identity,
          layouts_checked=1000, baseline_exact=True, historical_exact=device == 'cuda',
          deterministic_guidance=True, cells=checks))
    print('CHECK PASSED', device, flush=True)


def generate(p, cell):
    from downstream.diffusion_edit_eval import sequence_vocabulary
    model, identity, frame = load(p, 'cuda')
    out = RUN / cell['name']
    out.mkdir(exist_ok=True)
    write(out / 'identity.json', dict(model=identity, cell=cell, plan_sha256=sha(RUN / 'plan.json')))
    rows = []
    with sequence_vocabulary(model), (out / 'predictions.jsonl').open('x') as stream:
        for i, row in frame.iterrows():
            heavy, light = row.h_sequence.replace('-', ''), row.l_sequence.replace('-', '')
            prefix = light[:cell['prefix']]
            f, t, pos, drop = inputs(model, heavy, len(light), prefix)
            for v in range(8):
                raw = sample(model, f, t, pos, drop, cell['cfg'], cell['steps'], 42 + 8*i + v, len(light), prefix)
                item = dict(row_index=int(i), variant_idx=v, h_sequence=heavy,
                            raw_l_sequence=light, gen_l_sequence=raw.get('sequence') or '', raw=raw)
                stream.write(json.dumps(item) + '\n')
                rows.append({k: value for k, value in item.items() if k != 'raw'})
            stream.flush()
            write(out / 'progress.json', dict(heavy_completed=int(i)+1, candidates=len(rows)))
            print(cell['name'], i+1, '/500', flush=True)
    assert len(rows) == 4000
    with (out / 'generated.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_cell(p, cell):
    import pandas as pd
    from scripts.downstream.debug_pairing_sampler import score
    from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
    out = RUN / cell['name']
    sys.path.insert(0, str(ROOT / 'downstream/comp_chain/eval_scripts'))
    os.chdir(out)
    score(out)
    metrics = json.loads((out / 'metrics.json').read_text())
    assert metrics['total_pairs'] == 4000
    details = metrics['detailed_results']
    assert [r['index'] for r in details] == list(range(4000))
    for key, field in [('gen_valid_rate', 'gen_valid'), ('overall_chain_match_rate', 'chain_match')]:
        assert abs(sum(bool(r[field]) for r in details) / 4000 - metrics[key]) < 1e-10
    data = pd.read_csv(out / 'generated.csv', keep_default_na=False)
    assert len(data) == 4000 and data.groupby('row_index').size().eq(8).all()
    diversity = sum(independent_diversity(g.gen_l_sequence.tolist()) for _, g in data.groupby('h_sequence')) / data.h_sequence.nunique()
    assert abs(diversity - metrics['diversity_mean']) < 1e-10
    write(out / 'verification.json', dict(status='passed', predictions_sha256=sha(out / 'predictions.jsonl'),
          independent_metric_aggregation=True, candidates=4000, cell=cell))


def driver(p):
    with (RUN / 'driver.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            assert json.loads((RUN / 'cuda_checks.json').read_text())['status'] == 'passed'
            for cell in p['matrix']:
                for action in ('generate', 'score'):
                    state(phase=action, cell=cell['name'], pid=os.getpid())
                    with (RUN / f"{cell['name']}_{action}.log").open('x') as log:
                        subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--action', action,
                                        '--cell', cell['name']], stdout=log, stderr=subprocess.STDOUT, check=True)
            keys = ('gen_immunomatch_mean', 'gen_valid_rate', 'overall_chain_match_rate', 'diversity_mean')
            results = []
            for cell in p['matrix']:
                metrics = json.loads((RUN / cell['name'] / 'metrics.json').read_text())
                results.append(dict(**cell, **{k: metrics[k] for k in keys}))
            write(RUN / 'summary.json', dict(status='complete', plan_sha256=sha(RUN/'plan.json'), results=results))
            state(phase='complete', cells_completed=len(results))
        except Exception as exc:
            state(phase='failed', error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', required=True, choices=('prepare', 'check', 'driver', 'generate', 'score'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--cell')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
        return
    p = plan()
    if args.action == 'check':
        check(p, args.device)
    elif args.action == 'driver':
        driver(p)
    else:
        cell = next(c for c in p['matrix'] if c['name'] == args.cell)
        (generate if args.action == 'generate' else score_cell)(p, cell)


if __name__ == '__main__':
    main()
