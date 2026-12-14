"""Evaluate LLaDA2.1-style editing on the frozen Diffusion/CDR32500 model.

Activate pllm, then run this file with --action check|cdr|pairing|score|summarize
--run /project_c20250601/251105016/project/dllm_test/output/downstream_generation/NEW_RUN.
Use protenix_abtcr for --action score. The accompanying .sh runs the pilot.
CDR uses all SAb23 targets plus first two rows per Kong mode/fold by default;
pairing uses first sixteen heavies, eight seeded candidates each. No selection
on scores, training, overwrite, or modification of historical artifacts occurs.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
BASE = ROOT / 'output/downstream_generation/diffusion_cdr_v7_75m_best32500_20261028'
UPSTREAM = ROOT / 'output/research/llada21_edit_sampling_20261028/upstream_manifest.json'
DATA = ROOT / 'data/oas_previous_clean/splits/holdout_select_500_eval_OAS.csv'
sys.path.insert(0, str(ROOT))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def setup(args):
    import torch
    from downstream.editable_sampling import EditSamplingConfig
    torch.set_num_threads(4)
    args.run.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT / 'downstream/editable_sampling.py',
               ROOT / 'downstream/fixed_chain_eval.py',
               ROOT / 'scripts/downstream/run_fixed_chain_pairing_reference.py',
               BASE / 'bound_diffusion_eval.py', BASE / 'airgen_evaluate.py']
    config = EditSamplingConfig()
    plan = dict(checkpoint=str(BASE / 'checkpoint'),
                model_sha256=sha(BASE / 'checkpoint/model.safetensors'),
                upstream=json.loads(UPSTREAM.read_text()), config=asdict(config),
                source_sha256={str(p): sha(p) for p in sources},
                pairing_data=str(DATA), pairing_data_sha256=sha(DATA),
                kong_per_fold=args.kong_per_fold, pairing_heavies=args.pairing_heavies,
                candidates=8, device=args.device,
                cdr_vocabulary='20 standard amino acids; excludes EOS in known loop spans',
                pairing_vocabulary='existing native residues + EOS',
                scope='exploratory predeclared pilot, no threshold selection',
                attention='unchanged trained bidirectional topology; one target region',
                comparisons=['legacy', 'm2t_only', 'm2t_t2t'],
                limits='legacy CDR additionally differs in vocabulary and forward budget; '
                       'M2T-only vs M2T+T2T isolates editing policy, with actual cost reported')
    path = args.run / 'plan.json'
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError('Run plan or source changed; use a new run directory')
    else:
        write(path, plan)
    return plan


def load(args):
    plan = setup(args)
    bridge = module(BASE / 'bound_diffusion_eval.py', '_bound_edit_model')
    model, identity = bridge.load(BASE / 'checkpoint', args.device)
    assert identity['step'] == 32500 and identity['model_sha256'] == plan['model_sha256']
    write(args.run / 'model_identity.json', identity)
    return model, bridge


def cdr_inputs(model, rows):
    import torch
    from downstream.fixed_chain_eval import airgen_inputs
    features, virtual, gold, virtual_target, maps = airgen_inputs(model, rows)
    target = torch.zeros_like(features['input_ids'], dtype=torch.bool)
    native_gold = features['input_ids'].clone()
    for row, mapping in enumerate(maps):
        for v, n in mapping:
            target[row, n] = virtual_target[row, v]
            native_gold[row, n] = gold[row, v]
    device = next(model.parameters()).device
    return ({k: v.to(device) for k, v in features.items()}, target.to(device),
            native_gold.to(device), virtual, virtual_target, maps)


def altered_targets(rows):
    result = []
    for row in rows:
        other = dict(row)
        for field, masks in [('heavy', 'mask_h'), ('light', 'mask_l')]:
            seq = list(row[field])
            for position in row[masks]:
                seq[position] = 'G'
            other[field] = ''.join(seq)
        other['gold_h'], other['gold_l'] = 'G' * len(row['gold_h']), 'G' * len(row['gold_l'])
        result.append(other)
    return result


def pairing_inputs(model, heavy, length, count):
    from scripts.downstream.run_fixed_chain_pairing_reference import reference_input
    from dllm.pipelines.immune_llada.data.records import BioSeqChain, CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.v3.layout import GenerationRequest
    from dllm.pipelines.immune_llada.fixed_chain.layout import FixedChainCollator
    import torch
    if length is not None:
        features, target, positions = reference_input(model, heavy, length)
    else:
        request = GenerationRequest((BioSeqChain(heavy, 'antibody_heavy'),),
                                    (('antibody_light', 'full'),))
        features = model.feature_args(FixedChainCollator(model.config, mode='generation')([request]))
        target = features['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light']) & features['attention_mask']
        positions = target[0].nonzero().flatten()
    device = next(model.parameters()).device
    features = {k: v.repeat(count, 1).to(device) for k, v in features.items()}
    return features, target.repeat(count, 1).to(device), positions.to(device)


def check(args):
    import pandas as pd
    import torch
    from downstream.editable_sampling import sample, EditSamplingConfig
    model, bridge = load(args)
    evaluator = module(BASE / 'airgen_evaluate.py', '_edit_cdr_data')
    rows, _ = evaluator.records('sab23')
    chosen = [next(r for r in rows if r['mode'] == mode) for mode in ('cdrh1', 'cdrh3', 'cdrl3')]
    joined = {**chosen[0], 'heavy': chosen[0]['gold_h'], 'light': chosen[0]['gold_l'],
              'mask_h': sorted(set(chosen[0]['mask_h'] + chosen[1]['mask_h'])),
              'mask_l': chosen[2]['mask_l']}
    chosen.append(joined)
    features, target, gold, *_ = cdr_inputs(model, chosen)
    alternative, alt_target, *_ = cdr_inputs(model, altered_targets(chosen))
    assert all(torch.equal(v, alternative[k]) for k, v in features.items())
    assert torch.equal(target, alt_target)
    allowed = model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY')
    with bridge.sequence_vocabulary(model):
        ids, trace = sample(model, features, target, allowed_ids=allowed, seeds=[42] * len(chosen))
        again, _ = sample(model, features, target, allowed_ids=allowed, seeds=[42] * len(chosen))
        assert torch.equal(ids, again) and torch.equal(ids[~target], features['input_ids'][~target])
        frame = pd.read_csv(DATA, keep_default_na=False)
        heavy, ref = (frame.iloc[0][c].replace('-', '') for c in ('h_sequence', 'l_sequence'))
        checks = {}
        for length in (len(ref), None):
            f, t, positions = pairing_inputs(model, heavy, length, 2)
            x, report = sample(model, f, t, allowed_ids=model.allowed_target.nonzero().flatten().tolist(),
                               seeds=[42, 43], config=EditSamplingConfig(temperature=1., max_post_steps=2))
            assert torch.equal(x[~t], f['input_ids'][~t])
            checks['reference' if length else 'free_eos'] = report
    write(args.run / 'checks.json', dict(status='passed', device=args.device,
          hidden_letters_and_gold_invariant=True, single_and_multiple_cdr=True,
          context_unchanged=True, deterministic=True, cdr_trace=trace, pairing=checks))
    print('CHECKS PASSED', flush=True)


def cdr(args):
    import torch
    from downstream.editable_sampling import sample, EditSamplingConfig
    model, bridge = load(args)
    evaluator = module(BASE / 'airgen_evaluate.py', '_edit_cdr_eval')
    out = args.run / 'cdr'
    out.mkdir(exist_ok=False)
    all_rows, files = [], {}
    for dataset in ('kong', 'sab23'):
        rows, sources = evaluator.records(dataset)
        files.update(sources)
        groups = defaultdict(list)
        for row in rows:
            groups[(row['mode'], row['fold'])].append(row)
        for group in groups.values():
            selected = group[:args.kong_per_fold] if dataset == 'kong' and args.kong_per_fold else group
            all_rows.extend(dict(r, dataset=dataset) for r in selected)
        if dataset == 'sab23':
            # Same first eight antibodies; jointly hide H1/H2/H3 using given spans.
            for key in list(dict.fromkeys(r['key'] for r in rows))[:8]:
                parts = [r for r in rows if r['key'] == key and r['mode'].startswith('cdrh')]
                assert len(parts) == 3
                r = parts[0]
                all_rows.append(dict(r, dataset='sab23_multi', mode='H1_H2_H3',
                    heavy=r['gold_h'], light=r['gold_l'],
                    mask_h=sorted(set(p for part in parts for p in part['mask_h'])), mask_l=[]))
    write(out / 'data_identity.json', dict(files=files, row_count=len(all_rows)))
    groups = defaultdict(list)
    for r in all_rows:
        groups[(r['dataset'], r['mode'], r['fold'])].append(r)
    scores = defaultdict(lambda: defaultdict(list))
    with bridge.sequence_vocabulary(model), (out / 'predictions.jsonl').open('x') as stream:
        for (dataset, mode, fold), rows in groups.items():
            for offset in range(0, len(rows), 16):
                chunk = rows[offset:offset+16]
                features, target, gold, virtual, vtarget, maps = cdr_inputs(model, chunk)
                alternate, *_ = cdr_inputs(model, altered_targets(chunk))
                assert all(torch.equal(v, alternate[k]) for k, v in features.items())
                precision = (torch.autocast('cuda', dtype=torch.bfloat16)
                             if dataset == 'kong' and args.device.startswith('cuda') else nullcontext())
                with precision:
                    for arm in ('legacy', 'm2t_only', 'm2t_t2t'):
                        if arm == 'legacy':
                            decoder = evaluator.decoder(model, features, maps)
                            b = {k: v.to(args.device) for k, v in virtual.items()}
                            steps = 1 if dataset == 'kong' else 2
                            with torch.inference_mode():
                                vpred, _ = decoder.generate(b, max_iter=steps, temperature=1.,
                                    partial_masks=(~vtarget.to(args.device) & b['input_ids'].ne(decoder.bos_id)),
                                    sampling_strategy='argmax', cfg_scale=0.)
                            ids = features['input_ids'].clone()
                            for i, mapping in enumerate(maps):
                                for v, n in mapping:
                                    ids[i, n] = vpred[i, v]
                            trace = {'rows': [dict(forward_calls=steps, edits=0, trace=[]) for _ in chunk]}
                        else:
                            config = EditSamplingConfig(edit_threshold=None if arm == 'm2t_only' else .5)
                            ids, trace = sample(model, features, target,
                                allowed_ids=model.tokenizer.encode_residues('ACDEFGHIKLMNPQRSTVWY'),
                                seeds=[42 + r['row'] for r in chunk], config=config)
                        assert torch.equal(ids[~target], features['input_ids'][~target])
                        for i, row in enumerate(chunk):
                            correct = int(ids[i, target[i]].eq(gold[i, target[i]]).sum())
                            n = int(target[i].sum())
                            item = dict(dataset=dataset, mode=mode, fold=fold, row=row['row'], key=row['key'],
                                arm=arm, correct=correct, tokens=n, aar=correct/n,
                                prediction_ids=ids[i, target[i]].tolist(), reference_ids=gold[i, target[i]].tolist(),
                                sampling=trace['rows'][i])
                            stream.write(json.dumps(item) + '\n')
                            scores[(dataset, mode, arm)][fold].append(item)
                stream.flush()
            print('CDR', dataset, mode, fold, 'completed', flush=True)
    metrics = []
    for (dataset, mode, arm), folds in scores.items():
        rows = [r for values in folds.values() for r in values]
        fold_means = [sum(r['aar'] for r in v)/len(v) for v in folds.values()]
        metrics.append(dict(dataset=dataset, mode=mode, arm=arm, n=len(rows),
            aar_percent=100*sum(fold_means)/len(fold_means),
            mean_forward_calls=sum(r['sampling']['forward_calls'] for r in rows)/len(rows),
            edits=sum(r['sampling']['edits'] for r in rows)))
    write(out / 'metrics.json', dict(status='complete', results=metrics,
          predictions_sha256=sha(out / 'predictions.jsonl'), model_sha256=sha(BASE / 'checkpoint/model.safetensors')))


def pairing(args):
    import pandas as pd
    import torch
    from downstream.editable_sampling import sample, EditSamplingConfig
    model, bridge = load(args)
    from dllm.pipelines.immune_llada.fixed_chain.generation import parse_chain
    frame = pd.read_csv(DATA, keep_default_na=False).iloc[:args.pairing_heavies]
    historical = [json.loads(line) for line in (BASE / 'pairing/predictions.jsonl').read_text().splitlines()]
    for length_mode in ('reference', 'free_eos'):
        selected = frame if length_mode == 'reference' else frame.iloc[:4]
        for arm in ('legacy', 'm2t_only', 'm2t_t2t'):
            if length_mode == 'free_eos' and arm == 'legacy':
                continue
            out = args.run / 'pairing' / length_mode / arm
            out.mkdir(parents=True, exist_ok=False)
            records = []
            with bridge.sequence_vocabulary(model), (out / 'predictions.jsonl').open('x') as stream:
                for index, row in selected.iterrows():
                    heavy, ref = (row[c].replace('-', '') for c in ('h_sequence', 'l_sequence'))
                    if arm == 'legacy':
                        items = [r for r in historical if r['row_index'] == index]
                        assert len(items) == 8 and all(r['h_sequence'] == heavy and r['raw_l_sequence'] == ref for r in items)
                    else:
                        features, target, positions = pairing_inputs(model, heavy,
                            len(ref) if length_mode == 'reference' else None, 8)
                        config = EditSamplingConfig(edit_threshold=None if arm == 'm2t_only' else .5, temperature=1.)
                        precision = torch.autocast('cuda', dtype=torch.bfloat16) if args.device.startswith('cuda') else nullcontext()
                        with precision:
                            ids, trace = sample(model, features, target,
                                allowed_ids=model.allowed_target.nonzero().flatten().tolist(),
                                seeds=[42 + 8*int(index) + v for v in range(8)], config=config)
                        items = []
                        for v in range(8):
                            raw_ids = ids[v, positions].tolist()
                            parsed = parse_chain(model.tokenizer, raw_ids)
                            items.append(dict(row_index=int(index), variant_idx=v, h_sequence=heavy,
                                raw_l_sequence=ref, gen_l_sequence=parsed.get('sequence') or '',
                                raw=dict(**parsed, raw_light_token_ids=raw_ids,
                                         conditions_unchanged=True, sampling=trace['rows'][v])))
                    for item in items:
                        stream.write(json.dumps(item) + '\n')
                        records.append({k: v for k, v in item.items() if k != 'raw'})
                    stream.flush()
                    print('PAIRING', length_mode, arm, int(index)+1, '/', len(selected), flush=True)
            pd.DataFrame(records).to_csv(out / 'generated.csv', index=False)
            write(out / 'generation_receipt.json', dict(status='complete', candidates=len(records),
                predictions_sha256=sha(out / 'predictions.jsonl'),
                historical_reuse=arm == 'legacy', hidden_reference_letters_supplied=False,
                length_condition=length_mode, model_sha256=sha(BASE / 'checkpoint/model.safetensors')))


def score(args):
    # A fresh scorer process/environment keeps its imports separate from model binding.
    setup(args)
    sys.path.insert(0, str(ROOT / 'downstream/comp_chain/eval_scripts'))
    from scripts.downstream.debug_pairing_sampler import score as score_existing
    for p in sorted((args.run / 'pairing').glob('*/*')):
        if (p / 'metrics.json').exists():
            continue
        os.chdir(p)
        score_existing(p)


def summarize(args):
    setup(args)
    report = dict(status='complete', checkpoint=str(BASE / 'checkpoint'),
                  model_sha256=sha(BASE / 'checkpoint/model.safetensors'),
                  cdr=json.loads((args.run / 'cdr/metrics.json').read_text()), pairing=[])
    for p in sorted((args.run / 'pairing').glob('*/*')):
        d = json.loads((p / 'metrics.json').read_text())
        rows = [json.loads(line) for line in (p / 'predictions.jsonl').read_text().splitlines()]
        item = {k: d[k] for k in ['total_pairs', 'gen_immunomatch_mean', 'gen_valid_rate',
                                  'overall_chain_match_rate', 'diversity_mean']}
        item.update(length=p.parent.name, arm=p.name)
        if p.name != 'legacy':
            item['mean_forward_calls'] = sum(r['raw']['sampling']['forward_calls'] for r in rows)/len(rows)
            item['edits'] = sum(r['raw']['sampling']['edits'] for r in rows)
        report['pairing'].append(item)
    report['updated_utc'] = datetime.now(timezone.utc).isoformat()
    write(args.run / 'summary.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--action', choices=('check', 'cdr', 'pairing', 'score', 'summarize'), required=True)
    parser.add_argument('--kong-per-fold', type=int, default=2, help='0 means full Kong')
    parser.add_argument('--pairing-heavies', type=int, default=16)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not args.run.is_absolute() or args.kong_per_fold < 0 or not 1 <= args.pairing_heavies <= 500:
        parser.error('Use an absolute run path and valid cohort sizes')
    globals()[args.action](args)


if __name__ == '__main__':
    main()
