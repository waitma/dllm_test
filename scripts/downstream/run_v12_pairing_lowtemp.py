"""Activate pllm, then protenix_abtcr/bin/python -B THIS_FILE prepare|check|run.

Frozen checkpoint18000, full 500x8 light-chain pairing at T0.1. Native
CADD sampler, original reference-length protocol and original scorers.
Atomic per-heavy recovery; this entrypoint never trains or submits jobs.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b

RUN = ROOT/'output/downstream_generation/v12_diffusion18000_pairing_lowtemp_1gpu_20261119'
BASE = ROOT/'output/downstream_generation/v12_diffusion18000_generation_benchmark_20261119'
CONFIGS = {
    'soft_t01_on': dict(estimator='weighted', temperature=0.1, continuous=True),
    'hard_t01_on': dict(estimator='argmax', temperature=0.1, continuous=True),
    't01_off': dict(estimator='weighted', temperature=0.1, continuous=False),
}


def verify():
    b.verify(BASE)
    plan = b.read(RUN/'plan.json')
    assert plan['configs'] == CONFIGS
    assert b.sha(BASE/'plan.json') == plan['baseline_plan_sha256']
    for path, digest in plan['source_sha256'].items():
        assert b.sha(path) == digest, path
    assert b.sha(b.PAIR_DATA) == plan['data_sha256']
    return plan


def rows():
    import pandas as pd
    values = pd.read_csv(b.PAIR_DATA, keep_default_na=False).to_dict('records')
    assert len(values) == 500
    return values


def generate(model, row, index, config):
    import torch
    from downstream.v12_diffusion_eval import SamplingControl
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample
    heavy = row['h_sequence'].replace('-', '')
    reference = row['l_sequence'].replace('-', '')
    features, scope, slots = b.input_pair(model, heavy, len(reference), 8)
    device = next(model.parameters()).device
    features = {k: v.to(device) for k, v in features.items()}
    target = scope.to(device)
    seed = 42 + 8*index
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        result = sample(SamplingControl(model, config['continuous']), features, target,
                        steps=64, seed=seed, temperature=config['temperature'],
                        estimator=config['estimator'], algorithm='entropy', allow_eos=True)
    assert torch.equal(result['input_ids'][~target], features['input_ids'][~target])
    ids = result['input_ids'].cpu()
    outputs = []
    for variant in range(8):
        parsed = b.parse(model, ids[variant, slots[variant]].tolist())
        assert parsed['raw_token_ids'][len(reference)] == model.tokenizer.eos_token_id
        assert all(t == model.tokenizer.mask_token_id for t in parsed['raw_token_ids'][len(reference)+1:])
        outputs.append(dict(row_index=index, variant_idx=variant, h_sequence=heavy,
                            raw_l_sequence=reference, gen_l_sequence=parsed['sequence'],
                            raw=parsed, batch_seed=seed, conditions_unchanged=True))
    return outputs


def check(model, data, stage):
    import torch
    from abnumber import Chain
    from transformers import RoFormerTokenizer, RoFormerForSequenceClassification
    assert torch.cuda.device_count() == 1
    for row in data:
        b.input_pair(model, row['h_sequence'].replace('-', ''), len(row['l_sequence'].replace('-', '')), 1)
    proof = b.read(BASE/'FINAL_VERIFIED.json')['verified']['continuous_on/pairing']
    oldpath = BASE/'continuous_on/pairing/predictions.jsonl'
    assert b.sha(oldpath) == proof['predictions_sha256']
    old = [json.loads(s) for s in oldpath.read_text().splitlines()][:8]
    replay = generate(model, data[0], 0, dict(estimator='weighted', temperature=1., continuous=True))
    assert replay == old, 'Original native pairing predictions must replay exactly'
    for config in CONFIGS.values():
        assert len(generate(model, data[0], 0, config)) == 8
    heavy = data[0]['h_sequence'].replace('-', '')
    light = data[0]['l_sequence'].replace('-', '')
    assert Chain(heavy, scheme='imgt').chain_type == 'H'
    assert Chain(light, scheme='imgt').chain_type in ('K', 'L')
    for kind in ('kappa', 'lambda'):
        path = ROOT/'data/downstream/immunomatch'/('immunomatch-'+kind)
        tokenizer = RoFormerTokenizer.from_pretrained(path, local_files_only=True)
        scorer = RoFormerForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
        features = tokenizer(' '.join(heavy), ' '.join(light), return_tensors='pt', truncation=True, max_length=256)
        with torch.no_grad():
            assert torch.isfinite(scorer(**features).logits).all()
    b.write(RUN/(stage+'_preflight.json'), dict(status='passed', original_exact_replay=8,
            all_input_checks=500, new_config_cuda_checks=3, scorers='ANARCI and both ImmunoMatch forwards',
            gpu=torch.cuda.get_device_name(0), plan_sha256=b.sha(RUN/'plan.json'), updated_utc=b.now()))


def execute(action):
    import torch
    from downstream.v12_diffusion_eval import load
    torch.set_num_threads(4)
    for kind in ('kappa', 'lambda'):
        os.environ['IMMUNOMATCH_'+kind.upper()+'_PATH'] = str(ROOT/'data/downstream/immunomatch'/('immunomatch-'+kind))
    os.environ.setdefault('COMP_CHAIN_ANARCI_N_JOBS', '4')
    RUN.mkdir(parents=True, exist_ok=True)
    if action == 'prepare':
        b.verify(BASE)
        sources = [Path(__file__), RUN/'entrypoint.sh']
        plan = dict(checkpoint=str(BASE/'checkpoint'), checkpoint_sha256=b.EXPECTED_SHA, step=18000,
                    configs=CONFIGS, steps=64, algorithm='entropy', precision='bf16',
                    counts=dict(heavies=500, candidates_per_heavy=8, total_candidates=12000),
                    protocol='p0, reference length and fixed terminal EOS; early EOS retained; all candidates scored',
                    seeds='42+8*heavy_index; same original batches',
                    baseline_plan_sha256=b.sha(BASE/'plan.json'), data_sha256=b.sha(b.PAIR_DATA),
                    source_sha256={str(p): b.sha(p) for p in sources})
        if (RUN/'plan.json').exists():
            assert b.read(RUN/'plan.json') == plan
        else:
            b.write(RUN/'plan.json', plan)
        return
    plan = verify()
    data = rows()
    model, identity = load(BASE/'checkpoint')
    b.write(RUN/(action+'_identity.json'), identity)
    check(model, data, 'local' if action == 'check' else 'worker')
    if action == 'check':
        return
    artifacts = {}
    for name, config in CONFIGS.items():
        out = RUN/name/'pairing'
        out.mkdir(parents=True, exist_ok=True)
        predictions = []
        for index, row in enumerate(data):
            path = out/'batches'/f'{index:05d}.json'
            if path.exists():
                saved = b.read(path)
                assert saved['plan_sha256'] == b.sha(RUN/'plan.json')
                values = saved['records']
            else:
                values = generate(model, row, index, config)
                b.write(path, dict(records=values, plan_sha256=b.sha(RUN/'plan.json')))
            assert len(values) == 8 and [p['variant_idx'] for p in values] == list(range(8))
            for item in values:
                assert item['row_index'] == index and item['batch_seed'] == 42+8*index
                assert item['h_sequence'] == row['h_sequence'].replace('-', '')
                assert item['raw_l_sequence'] == row['l_sequence'].replace('-', '')
            predictions.extend(values)
            b.write(RUN/'status.json', dict(status='running', config=name, stage='generation',
                    heavies_completed=index+1, heavies_total=500, updated_utc=b.now()))
            if (index+1) % 25 == 0:
                print(name, index+1, '/500', flush=True)
        (out/'predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in predictions))
        b.write(RUN/'status.json', dict(status='running', config=name, stage='scoring', updated_utc=b.now()))
        b.score_task(RUN, 'pairing', name, data)
        metrics = b.read(out/'metrics.json')
        metrics.update(sampling_config=config, continuous_mode='continuous_on' if config['continuous'] else 'continuous_off',
                       native_sampler='v12_diffusion.sample/entropy/'+config['estimator']+'/64/T0.1')
        b.write(out/'metrics.json', metrics)
        proof = b.read(out/'verification.json')
        proof['metrics_sha256'] = b.sha(out/'metrics.json')
        b.write(out/'verification.json', proof)
        for filename in ('predictions.jsonl', 'metrics.json', 'verification.json', 'immunomatch_scores.json'):
            artifacts[str(out/filename)] = b.sha(out/filename)
    verify()
    b.write(RUN/'COMPLETE.json', dict(status='success', artifacts=artifacts, plan_sha256=b.sha(RUN/'plan.json'), updated_utc=b.now()))
    b.write(RUN/'status.json', dict(status='success', updated_utc=b.now()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'check', 'run'))
    args = parser.parse_args()
    try:
        execute(args.action)
    except BaseException:
        b.write(RUN/'failure.json', dict(action=args.action, traceback=traceback.format_exc(), updated_utc=b.now()))
        raise
