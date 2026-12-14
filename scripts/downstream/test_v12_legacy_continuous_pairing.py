"""Activate pllm/protenix_abtcr; run THIS_FILE prepare|old-check|run.

Reproduce the validated57500 decoder, then test CADD as an additive adapter
on trained V12 weights. Fixed32-heavy panel, 8 candidates, CFG0/1.5 x off/
weighted/hard. All cells are scored; no test-selected configuration is hidden.
"""
import argparse
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b

RUN = ROOT/'output/diagnostics/v12_legacy_continuous_pairing_20261119'
OLD = ROOT/'output/downstream_generation/cdr57500_pairing_reference_cfg32_20261106'
BASE = ROOT/'output/downstream_generation/v12_diffusion18000_generation_benchmark_20261119'
PANEL = [round(i*499/31) for i in range(32)]
CONFIGS = {f'cfg{cfg:g}_{mode}': dict(cfg=cfg, estimator=estimator)
           for cfg in (0., 1.5) for mode, estimator in [('off', None), ('soft', 'weighted'), ('hard', 'argmax')]}


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify():
    p = b.read(RUN/'plan.json')
    assert p['panel'] == PANEL and p['configs'] == CONFIGS
    for path, digest in p['source_sha256'].items():
        assert b.sha(path) == digest, path
    for path, digest in p['artifacts_sha256'].items():
        assert b.sha(path) == digest, path
    return p


def prepare():
    b.verify(BASE)
    old = b.read(OLD/'plan.json')
    for path, digest in old['sources'].items():
        assert b.sha(path) == digest, path
    assert b.read(OLD/'completion_verification.json')['status'] == 'passed'
    paths = [Path(__file__), ROOT/'downstream/v12_legacy_continuous_pairing.py',
             ROOT/'downstream/fixed_chain_pairing.py', ROOT/'scripts/downstream/explore_diffusion_pairing.py',
             ROOT/'scripts/downstream/explore_cdr57500_pairing_reference_cfg32.py',
             ROOT/'scripts/downstream/explore_diffusion_pairing_eos.py', ROOT/'scripts/downstream/debug_pairing_sampler.py',
             ROOT/'scripts/downstream/summarize_pairing_sampler_debug.py',
             ROOT/'dllm/pipelines/qwen3_vl_arch/sampling_bioseq.py']
    artifacts = [b.PAIR_DATA, Path(old['data']), OLD/'plan.json', OLD/'completion_verification.json', BASE/'plan.json']
    for cfg in (0, 1.5):
        folder = OLD/f's32_p0_cfg{cfg:g}'
        for name in ('predictions.jsonl', 'metrics.json', 'immunomatch_scores.json', 'verification.json'):
            artifacts.append(folder/name)
        assert b.sha(folder/'predictions.jsonl') == b.read(folder/'verification.json')['predictions_sha256']
    plan = dict(panel=PANEL, configs=CONFIGS, steps=32, prefix=0, candidates_per_heavy=8,
                source_sha256={str(p): b.sha(p) for p in paths},
                artifacts_sha256={str(p): b.sha(p) for p in artifacts},
                baseline57500=str(OLD), checkpoint=str(BASE/'checkpoint'), checkpoint_sha256=b.EXPECTED_SHA,
                method='Original Gumbel/noisy-margin/linear commit/CFG decoder unchanged; CADD adapter is sole within-V12 intervention',
                continuous='Only target MASK positions; linear flow; fresh private Gaussian RNG; guided logits estimate; shared latent for CFG branches',
                vocabulary='original native25 residues+EOS, no vocabulary change among new arms',
                panel_selection='32 evenly spaced original row indices, fixed before predictions; diagnostic panel, not full benchmark',
                limitations=['57500 and V12 differ in architecture and training; only within-V12 on/off isolates this sampler intervention',
                             'Panel uses previously observed test set; no independent selection claim',
                             'No training changes; absence of gain does not prove every continuous training recipe ineffective'])
    if (RUN/'plan.json').exists():
        assert b.read(RUN/'plan.json') == plan
    else:
        b.write(RUN/'plan.json', plan)


def old_check():
    verify()
    import torch
    from downstream.diffusion_edit_eval import load, sequence_vocabulary
    old = b.read(OLD/'plan.json')
    checkpoint = Path(old['checkpoint'])
    if not (checkpoint/'model.safetensors').exists():
        removal = b.read(checkpoint/'WEIGHTS_REMOVED_20261115.json')
        assert removal['checkpoint_loadable'] is False
        b.write(RUN/'old_baseline_replay.json', dict(status='artifacts_verified_weights_removed',
                forward_replay_performed=False, removal=removal,
                removal_receipt_sha256=b.sha(checkpoint/'WEIGHTS_REMOVED_20261115.json'),
                note='Historical prediction hashes verified; original weights cannot be replayed. V12 original-loop parity is checked separately.',
                updated_utc=b.now()))
        return
    model, identity = load(old['checkpoint'])
    ref = import_path('validated_reference_pairing', ROOT/'scripts/downstream/explore_cdr57500_pairing_reference_cfg32.py')
    from downstream.v12_legacy_continuous_pairing import sample
    import pandas as pd
    frame = pd.read_csv(old['data'], keep_default_na=False)
    h, l = frame.iloc[0].h_sequence.replace('-', ''), frame.iloc[0].l_sequence.replace('-', '')
    checks = []
    with sequence_vocabulary(model):
        for cfg in (0., 1.5):
            saved = [json.loads(s) for s in (OLD/f's32_p0_cfg{cfg:g}'/'predictions.jsonl').read_text().splitlines()]
            f, target, pos, drop = ref.inputs(model, h, len(l), '')
            for variant in (0, 1):
                a = sample(model, f, target, pos, drop, seed=42+variant, cfg=cfg, estimator=None)
                assert a['raw_light_token_ids'] == saved[variant]['raw']['raw_light_token_ids']
                checks.append(dict(cfg=cfg, variant=variant, exact_tokens=True))
    b.write(RUN/'old_baseline_replay.json', dict(status='passed', identity=identity, checks=checks, updated_utc=b.now()))


def inputs(model, row):
    import torch
    from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
    h, l = row['h_sequence'].replace('-', ''), row['l_sequence'].replace('-', '')
    f, target, slots = b.input_pair(model, h, len(l), 1)
    pos = slots[0].nonzero().flatten()
    drop = f['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy']) & f['position_ids'].ge(1) & f['position_ids'].le(len(h))
    assert f['input_ids'][drop].tolist() == model.tokenizer.encode_residues(h)
    assert not (drop & target).any()
    return f, target, pos, drop


def run():
    p = verify()
    assert b.read(RUN/'old_baseline_replay.json')['status'] in ('passed', 'artifacts_verified_weights_removed')
    b.verify(BASE)
    import torch
    import pandas as pd
    from downstream.v12_diffusion_eval import load
    from downstream.diffusion_edit_eval import sequence_vocabulary
    from downstream.v12_legacy_continuous_pairing import sample, Guided, legacy_decode
    data = pd.read_csv(b.PAIR_DATA, keep_default_na=False).to_dict('records')
    old_data = pd.read_csv(b.read(OLD/'plan.json')['data'], keep_default_na=False).to_dict('records')
    assert [(r['h_sequence'].replace('-', ''), r['l_sequence'].replace('-', '')) for r in data] == [(r['h_sequence'].replace('-', ''), r['l_sequence'].replace('-', '')) for r in old_data]
    model, identity = load(BASE/'checkpoint')
    b.write(RUN/'identity.json', identity)
    with sequence_vocabulary(model):
        f, t, pos, drop = inputs(model, data[0])
        for cfg in (0., 1.5):
            native = legacy_decode(Guided(model, drop, cfg), f, t, pos, seed=42, steps=32)
            wrapped = sample(model, f, t, pos, drop, seed=42, cfg=cfg, estimator=None)
            assert native['raw_light_token_ids'] == wrapped['raw_light_token_ids']
        features = {k:v.cuda() for k,v in f.items()}
        z = torch.zeros((*features['input_ids'].shape, model.config.d_model), device='cuda')
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            a, _ = model.denoise(**features)
            c = model.denoise_continuous(features, z, t.cuda())
            assert torch.equal(a, c)
        b.write(RUN/'v12_preflight.json', dict(status='passed', wrapper_off_exact=True, zero_continuous_logits_exact=True, updated_utc=b.now()))
        for name, config in CONFIGS.items():
            out = RUN/name
            out.mkdir(parents=True, exist_ok=True)
            values = []
            for done, index in enumerate(PANEL):
                row = data[index]
                f, t, pos, drop = inputs(model, row)
                path = out/'batches'/f'{index:05d}.json'
                if path.exists():
                    saved = b.read(path)
                    assert saved['plan_sha256'] == b.sha(RUN/'plan.json')
                    batch = saved['records']
                else:
                    batch = []
                    for variant in range(8):
                        raw = sample(model, f, t, pos, drop, seed=42+8*index+variant, **config)
                        batch.append(dict(row_index=index, variant_idx=variant,
                            h_sequence=row['h_sequence'].replace('-', ''), raw_l_sequence=row['l_sequence'].replace('-', ''),
                            gen_l_sequence=raw.get('sequence') or '', raw=raw))
                    b.write(path, dict(records=batch, plan_sha256=b.sha(RUN/'plan.json')))
                values.extend(batch)
                b.write(RUN/'status.json', dict(status='running', config=name, heavies_completed=done+1, heavies_total=32, updated_utc=b.now()))
                print(name, done+1, '/32', flush=True)
            (out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in values))
            pd.DataFrame([{k:v for k,v in row.items() if k!='raw'} for row in values]).to_csv(out/'generated.csv', index=False)
    del model
    torch.cuda.empty_cache()
    score_all(data)


def score_all(data):
    import numpy as np
    from scripts.downstream.debug_pairing_sampler import score
    from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
    sys.path.insert(0, str(ROOT/'downstream/comp_chain/eval_scripts'))
    summary, artifacts, paired = {}, {}, {}
    predictions = {}
    for name, config in CONFIGS.items():
        out = RUN/name
        values = [json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
        assert [(x['row_index'],x['variant_idx']) for x in values] == [(i,v) for i in PANEL for v in range(8)]
        for value in values:
            row = data[value['row_index']]
            assert value['raw_l_sequence'] == row['l_sequence'].replace('-', '')
            assert value['h_sequence'] == row['h_sequence'].replace('-', '')
            assert value['raw']['conditions_unchanged'] and value['raw']['steps'] == 32
        predictions[name] = values
        b.write(RUN/'status.json', dict(status='running', config=name, stage='scoring', updated_utc=b.now()))
        cwd = Path.cwd()
        try:
            os.chdir(out)
            score(out)
        finally:
            os.chdir(cwd)
        m = b.read(out/'metrics.json')
        scores = b.read(out/'immunomatch_scores.json')['gen_l_sequence']
        assert m['total_pairs'] == len(values) == len(scores) == 256
        assert abs(np.mean(scores)-m['gen_immunomatch_mean']) < 1e-10
        for key, field in [('gen_valid_rate','gen_valid'),('overall_chain_match_rate','chain_match')]:
            assert abs(sum(bool(x[field]) for x in m['detailed_results'])/256-m[key]) < 1e-10
        diversity = np.mean([independent_diversity([x['gen_l_sequence'] for x in values if x['row_index']==i]) for i in PANEL])
        assert abs(diversity-m['diversity_mean']) < 1e-10
        summary[name] = {k:m[k] for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean')}
        paired[name] = np.asarray(scores).reshape(32,8).mean(1)
        for filename in ('metrics.json','predictions.jsonl','immunomatch_scores.json'):
            artifacts[str(out/filename)] = b.sha(out/filename)
    comparisons = {}
    for cfg in (0.,1.5):
        off = f'cfg{cfg:g}_off'
        old_scores = b.read(OLD/f's32_p0_cfg{cfg:g}'/'immunomatch_scores.json')['gen_l_sequence']
        summary[f'old57500_cfg{cfg:g}_panel'] = dict(gen_immunomatch_mean=float(np.asarray(old_scores).reshape(500,8)[PANEL].mean()))
        for mode in ('soft','hard'):
            key = f'cfg{cfg:g}_{mode}'
            assert all([x['proposal_rng_sha256'] for x in a['raw']['continuous_trace']] == [x['proposal_rng_sha256'] for x in c['raw']['continuous_trace']] for a,c in zip(predictions[off],predictions[key]))
            d = paired[key]-paired[off]
            rng = np.random.default_rng(191119)
            boot = d[rng.integers(0,32,size=(10000,32))].mean(1)
            comparisons[key+'_minus_off'] = dict(delta=float(d.mean()), ci95=np.quantile(boot,[.025,.975]).tolist(), paired_gumbel_rng=True)
    verify()
    b.verify(BASE)
    b.write(RUN/'summary.json', dict(metrics=summary, comparisons=comparisons, panel=PANEL, n_new_candidates=1536))
    b.write(RUN/'FINAL_VERIFIED.json', dict(status='passed', artifacts=artifacts, plan_sha256=b.sha(RUN/'plan.json'),
        summary_sha256=b.sha(RUN/'summary.json'), original57500_replay=b.read(RUN/'old_baseline_replay.json'), paired_gumbel_rng=True,
        complete_panel=True, updated_utc=b.now()))
    b.write(RUN/'status.json', dict(status='success', updated_utc=b.now()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','old-check','run'))
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    for kind in ('kappa','lambda'):
        os.environ['IMMUNOMATCH_'+kind.upper()+'_PATH'] = str(ROOT/'data/downstream/immunomatch'/('immunomatch-'+kind))
    try:
        {'prepare': prepare, 'old-check': old_check, 'run': run}[args.action]()
    except BaseException:
        b.write(RUN/'failure.json', dict(action=args.action, traceback=traceback.format_exc(), updated_utc=b.now()))
        raise
